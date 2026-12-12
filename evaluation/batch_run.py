"""Generate once on Tinker, then score saved Inspect logs with Terra Batch."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from inspect_ai import score_async
from inspect_ai.log import read_eval_log_async, write_eval_log_async
import tinker

from synthesis.batch import BatchResponsesClient, atomic_json, batch_lock
from synthesis.io import drop_incomplete_tail
from .batch_judge import make_batch_judge, scoring_context
from .core import sha256
from .provider import offline_judge, register_local_tokenizer
from .runner import local_inspect_runtime, make_plan_tasks, sample_task, target_generation, target_model, verify_samplers


def load_run(output, prepared, plan, profile):
    path = output / "run.json"
    judge = plan["config"]["judge"]
    identity = {"plan_sha256": plan["plan_sha256"], "profile": profile,
                "judge": {key: judge[key] for key in ("provider", "model", "reasoning_effort")}}
    if path.exists():
        run = json.loads(path.read_bytes())
        if any(run.get(key) != value for key, value in identity.items()):
            raise ValueError("Run directory belongs to a different evaluation plan or profile")
        return run
    if any(item.name != ".batch.lock" for item in output.iterdir()):
        raise ValueError("Use a fresh output directory")
    return {"schema_version": 1, **identity, "prepared": str(prepared),
            "answer_logs": {target: {} for target in plan["targets"]},
            "logs": {target: {} for target in plan["targets"]}}


async def checked_log(path, plan, profile, target, benchmark):
    log = await read_eval_log_async(path)
    expected = {"plan_sha256": plan["plan_sha256"], "target": target, "benchmark": benchmark, "profile": profile}
    if any((log.eval.metadata or {}).get(key) != value for key, value in expected.items()):
        raise ValueError(f"Inspect log does not match the frozen evaluation: {path}")
    if (log.status != "success" or log.results is None or log.samples is None
            or log.results.completed_samples != log.results.total_samples
            or len(log.samples) != log.results.total_samples):
        raise ValueError(f"Incomplete Inspect log: {path}")
    return log


async def collect_answers(root, prepared, output, profile, plan, run):
    pending = [(target, name) for target in plan.get("target_order", plan["targets"]) for name in plan["benchmarks"]
               if name not in run["answer_logs"][target]]
    if not pending:
        return
    if not os.environ.get("TINKER_API_KEY"):
        raise ValueError("Answer generation requires TINKER_API_KEY")
    register_local_tokenizer(plan["model"], root / plan["tokenizer_snapshot"])
    generation, retry = target_generation(plan["config"])
    tasks = make_plan_tasks(root, prepared / "data", offline_judge(), plan)
    with tinker.ServiceClient(project_id=plan["project_id"], display_name="spec2behavior-eval-answers") as service:
        await verify_samplers(service, plan)
        clients = {}
        for target, name in pending:
            directory = output / "answers" / target / name
            existing = list(directory.glob("*.eval"))
            if len(existing) > 1:
                raise ValueError(f"More than one answer log in {directory}")
            if existing:
                path = str(existing[0])
            else:
                checkpoint = plan["targets"][target]
                if target not in clients:
                    arguments = {"model_path": checkpoint} if checkpoint else {"base_model": plan["model"]}
                    clients[target] = await service.create_sampling_client(**arguments, retry_config=retry)
                model = target_model(plan, target, checkpoint, clients[target], generation, name)
                logs = await sample_task(tasks[name], model, generation, plan, target, name, profile, directory, score=False)
                if len(logs) != 1:
                    raise ValueError(f"Expected one answer log for {target}/{name}")
                path = logs[0].location
            await checked_log(path, plan, profile, target, name)
            run["answer_logs"][target][name] = {"location": str(path), "sha256": sha256(Path(path))}
            atomic_json(output / "run.json", run)


async def collect_scores(root, prepared, output, profile, plan, run, api_key):
    settings = plan["config"]["judge"]
    trace = output / "judge_api.jsonl"
    drop_incomplete_tail(trace)
    client = BatchResponsesClient(output / "batch", api_key=api_key, max_tokens=settings["max_tokens"],
                                  effort=settings["reasoning_effort"], timeout=plan["config"]["execution"]["timeout_seconds"])
    judge = make_batch_judge(settings, client, trace)

    async def grade(target, name):
        answer = run["answer_logs"][target][name]
        if sha256(Path(answer["location"])) != answer["sha256"]:
            raise ValueError(f"Saved answer log changed: {target}/{name}")
        destination = output / "scored" / target / f"{name}.eval"
        if not destination.exists():
            log = await checked_log(answer["location"], plan, profile, target, name)
            scorers = [scoring_context(scorer, target, name) for scorer in tasks[name].scorer]
            scored = await score_async(log, scorers=scorers, model=judge, action="overwrite", copy=False)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp.eval")
            await write_eval_log_async(scored, temporary, format="eval")
            temporary.replace(destination)
        log = await checked_log(destination, plan, profile, target, name)
        run["logs"][target][name] = [{"location": str(destination), "status": log.status}]
        atomic_json(output / "run.json", run)

    try:
        async with judge:
            tasks = make_plan_tasks(root, prepared / "data", judge, plan)
            work = [asyncio.create_task(grade(target, name)) for target in plan["targets"] for name in plan["benchmarks"]]
            try:
                await asyncio.gather(*work)
            except BaseException:
                for task in work:
                    task.cancel()
                await asyncio.gather(*work, return_exceptions=True)
                raise
    finally:
        await client.aclose()


async def execute_batch(root, prepared, output, profile, plan):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Batch scoring requires OPENAI_API_KEY")
    with batch_lock(output):
        run = load_run(output, prepared, plan, profile)
        path = output / "run.json"
        run["phase"] = "answering"
        atomic_json(path, run)
        with local_inspect_runtime(output):
            await collect_answers(root, prepared, output, profile, plan, run)
            run["phase"] = "scoring"
            atomic_json(path, run)
            await collect_scores(root, prepared, output, profile, plan, run, key)
        run["phase"] = "complete"
        atomic_json(path, run)
        return run
