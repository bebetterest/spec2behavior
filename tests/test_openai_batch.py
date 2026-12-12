"""Exercise the public synthesis flows against a simulated OpenAI Batch service."""

import asyncio
import json

import httpx
import pytest

from synthesis.batch import BatchInterrupted, BatchResponsesClient, ENDPOINT, MODEL
from synthesis.io import read_jsonl
from synthesis.types import ChatRequest, ParseError


def response(text, *, incomplete=False):
    return {"status": "incomplete" if incomplete else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "output": [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checked the requested scope."}]},
                       {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 30, "input_tokens_details": {"cached_tokens": 10}, "output_tokens": 25,
                      "output_tokens_details": {"reasoning_tokens": 15}}}


class FakeBatch:
    def __init__(self, reply):
        self.reply = reply
        self.inputs = {}
        self.batches = {}
        self.outputs = {}
        self.interrupt_create = False
        self.interrupt_download = False
        self.creates = 0

    async def handle(self, request):
        path = request.url.path
        assert request.headers["Authorization"] == "Bearer unit-test-key"
        if request.method == "POST" and path == "/v1/files":
            lines = (await request.aread()).splitlines()
            file = f"file-{len(self.inputs) + 1}"
            self.inputs[file] = [json.loads(line) for line in lines if line.startswith(b"{")]
            return httpx.Response(200, json={"id": file})
        if request.method == "POST" and path == "/v1/batches":
            self.creates += 1
            arguments = json.loads(request.content)
            assert arguments["endpoint"] == ENDPOINT and arguments["completion_window"] == "24h"
            batch_id = f"batch-{self.creates}"
            output = f"output-{self.creates}"
            batch = {"id": batch_id, "status": "completed", "output_file_id": output,
                     "metadata": arguments["metadata"], "input_file_id": arguments["input_file_id"]}
            requests = self.inputs[arguments["input_file_id"]]
            self.outputs[output] = [{"custom_id": row["custom_id"], "response": {
                "status_code": 200, "body": self.reply(row["body"])}} for row in reversed(requests)]
            for row in requests:
                assert row["method"] == "POST" and row["url"] == ENDPOINT
                assert row["body"]["model"] == MODEL and row["body"]["store"] is False
                assert set(row["body"]) & {"messages", "temperature", "stream", "max_tokens"} == set()
            self.batches[batch_id] = batch
            if self.interrupt_create:
                self.interrupt_create = False
                raise httpx.ReadError("Lost acknowledgement", request=request)
            return httpx.Response(200, json={**batch, "status": "in_progress"})
        if path == "/v1/batches":
            return httpx.Response(200, json={"data": list(self.batches.values()), "has_more": False})
        if path.startswith("/v1/batches/"):
            return httpx.Response(200, json=self.batches[path.rsplit("/", 1)[1]])
        if path.startswith("/v1/files/") and path.endswith("/content"):
            if self.interrupt_download:
                self.interrupt_download = False
                raise httpx.ReadError("Lost download", request=request)
            return httpx.Response(200, text="\n".join(json.dumps(row) for row in self.outputs[path.split("/")[3]]) + "\n")
        pytest.fail(f"Unexpected API operation: {request.method} {path}")

    def client(self, folder, **options):
        return BatchResponsesClient(folder, api_key="unit-test-key", poll_seconds=0,
                                    transport=httpx.MockTransport(self.handle), **options)


def test_batch_recovers_unacknowledged_submission_and_maps_unordered_results(tmp_path):
    fake = FakeBatch(lambda body: response(body["input"][0]["content"]))
    fake.interrupt_create = True
    requests = [ChatRequest([{"role": "user", "content": marker}]) for marker in ("first", "second")]
    events = []

    async def run():
        client = fake.client(tmp_path)
        try:
            return await asyncio.gather(*(client.complete(request, trace=events.append) for request in requests))
        finally:
            await client.aclose()

    with pytest.raises(BatchInterrupted):
        asyncio.run(run())
    assert asyncio.run(run()) == ["first", "second"]
    assert asyncio.run(run()) == ["first", "second"]
    assert fake.creates == len(fake.inputs) == 1
    assert len(next(iter(fake.inputs.values()))) == 2
    raw = list(tmp_path.glob("*/output.jsonl"))
    assert len(raw) == 1 and '"reasoning_tokens": 15' in raw[0].read_text()
    summaries = [e for e in events if e["event"] == "reasoning_summary"]
    assert summaries[0]["summaries"] == ["Checked the requested scope."]


def test_incomplete_batch_reply_is_preserved_and_never_accepted(tmp_path):
    fake = FakeBatch(lambda body: response("partial", incomplete=True))
    events = []

    async def run():
        client = fake.client(tmp_path)
        try:
            await client.complete(ChatRequest([{"role": "user", "content": "request"}]), trace=events.append)
        finally:
            await client.aclose()

    with pytest.raises(ParseError, match="max_output_tokens"):
        asyncio.run(run())
    assert json.loads(events[1]["body"])["status"] == "incomplete"
    assert list(tmp_path.glob("*/output.jsonl"))


def test_corpus_generation_and_reviews_share_batch_transport(tmp_path, monkeypatch):
    from synthesis import corpus

    root = tmp_path / "root"
    source = root / corpus.SOURCES["model-spec-original"]
    source.parent.mkdir(parents=True)
    source.write_text("# Timers\n\nUse a timer.\n\n# Other\n\nRecord a result.\n")
    policy = root / "data/review_policy.md"
    policy.parent.mkdir()
    policy.write_text("Check every target.")
    output = tmp_path / "run"

    def reply(body):
        prompt = body["input"][-1]["content"]
        if "factual_audit" in body["input"][0]["content"]:
            review = json.loads(prompt.split("\n", 1)[1])
            return response(json.dumps({"reviews": [
                {"id": row["id"], "decision": "accept", "reason": "Follows the rule", "issues": [],
                 "evidence": [], "factual_audit": [], "source_quote": "Use a timer."}
                for row in review["rows"]]}))
        if "Write 1 pair." in prompt:
            return response(json.dumps({"examples": [{"request": "Should I use a timer?", "reply": "Yes, use a timer."}]}))
        return response(json.dumps({"not_applicable": "Only testing the rule examples form."}))

    fake = FakeBatch(reply)

    def client(folder, *, api_key, **kwargs):
        assert api_key == "unit-test-key"
        return fake.client(folder, **kwargs)

    monkeypatch.setattr(corpus, "BatchResponsesClient", client)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-key")
    flags = ["--root", str(root), "--output", str(output), "--execute"]
    generate = ["generate", "--collection", "model-spec-original", "--rounds", "2", "--limit", "1", *flags]
    assert corpus.main(generate) == 0
    assert sum(map(len, fake.inputs.values())) == 12
    assert corpus.main(generate) == 0
    assert sum(map(len, fake.inputs.values())) == 12
    candidates = list(read_jsonl(output / "candidates/model-spec-original.jsonl"))
    assert len(candidates) == 4
    assert len({row["meta"]["generation_seed"] for row in candidates}) == 2
    assert {row["meta"]["sft_form"] for row in candidates} == {"generate", "act"}
    assert corpus.main(["review", *flags]) == 0
    assert sum(map(len, fake.inputs.values())) == 14
    reviewed = list(read_jsonl(output / "reviewed/model-spec-original.jsonl"))
    assert [row["messages"] for row in reviewed] == [row["messages"] for row in candidates]
    assert all(row["meta"]["review_status"] == "accepted" for row in reviewed)


def test_eval_builder_resumes_started_batch_call_and_retains_usage(tmp_path):
    pytest.importorskip("pydantic")
    from evaluation.builder.pipeline import prepare, run

    root = tmp_path / "root"
    root.mkdir()
    output = tmp_path / "test-synthesis"
    (root / "rules.md").write_text("# Timer\n\nUse a timer.")
    (root / "train.jsonl").write_text('{"messages": []}\n')
    config = {"sources": [{"name": "fixture", "path": "rules.md"}], "training_data": ["train.jsonl"]}
    config_file = root / "settings.json"
    config_file.write_text(json.dumps(config))
    plan = prepare(root, config_file, output)
    assert plan["config"]["provider"] == "openai-batch" and plan["config"]["model"] == MODEL
    assert plan["config"]["max_tokens"] == 128000
    fake = FakeBatch(lambda body: response('{"focus": null, "omissions": ["Fixture"]}'))
    fake.interrupt_download = True

    async def execute():
        client = fake.client(output / "batch")
        try:
            return await run(output, client)
        finally:
            await client.aclose()

    with pytest.raises(BatchInterrupted):
        asyncio.run(execute())
    call, = list(read_jsonl(output / "calls.jsonl"))
    assert call["state"] == "started" and not (output / "outcomes.jsonl").exists()
    assert asyncio.run(execute()) == []
    started, complete = read_jsonl(output / "calls.jsonl")
    assert started["generation_seed"] == complete["generation_seed"]
    assert complete["usage_known"] and complete["usage"]["output_tokens_details"]["reasoning_tokens"] == 15
    assert complete["cost_usd"] == pytest.approx((30 * 0.5 + 25 * 2.5) / 1e6)
    assert fake.creates == 1


def test_eval_builder_shares_validation_batch_and_resumes_both_requests(tmp_path):
    pytest.importorskip("pydantic")
    from evaluation.builder.pipeline import run
    from test_eval_builder import MockAPI, workspace

    _, output = workspace(tmp_path, provider="openai-batch")
    api = MockAPI()

    def reply(body):
        request = httpx.Request("POST", "https://fixture.invalid", json={"messages": body["input"]})
        message = api.handle(request).json()["choices"][0]["message"]
        schema = body["input"][0]["content"].split("\nJSON_SCHEMA:\n", 1)[1]
        if json.loads(schema)["title"] == "Calibration":
            fake.interrupt_download = True
        return response(message["content"])

    fake = FakeBatch(reply)

    async def execute():
        client = fake.client(output / "batch")
        try:
            return await run(output, client)
        finally:
            await client.aclose()

    with pytest.raises(BatchInterrupted):
        asyncio.run(execute())
    started = {row["stage"] for row in read_jsonl(output / "calls.jsonl")}
    assert started == {"extract", "generate", "review", "calibrate"}
    assert [len(rows) for rows in fake.inputs.values()] == [1, 1, 2]
    rows = asyncio.run(execute())
    assert len(rows) == 1 and rows[0]["quality_status"] == "machine_passed"
    assert fake.creates == 3 and len(api.requests) == 4


def test_fixed_policy_admits_curated_builder_exports(tmp_path):
    from evaluation.core import sha256
    from evaluation.datasets import DEFAULT_DIRECTORY, load_collection, verify
    from evaluation.fixed_policy import BENCHMARKS, NEW_OPENAI_BENCHMARK, NEW_OPENAI_SPEC_SHA256, replace_synthetic

    from shutil import copytree
    directory = tmp_path / "policy"
    copytree(DEFAULT_DIRECTORY, directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    selected = [
        {"id": f"{name}/fixture", "input": [{"role": "user", "content": "How should I use a timer?"}],
         "target": "Describe setting a duration and starting the timer.",
         "metadata": {"top_level_section": name, "section_id": "timer", "source": f"{name}.md",
                      "source_sha256": NEW_OPENAI_SPEC_SHA256 if name == NEW_OPENAI_BENCHMARK else "fixture-source",
                      "plan_sha256": "fixture-plan",
                      "review_method": "codex", "instruction_role_convention": "inspect_system_is_developer"}}
        for name in BENCHMARKS[1:]
    ]
    single = selected[0]
    selected.append({**single, "id": f"{NEW_OPENAI_BENCHMARK}/compound-fixture",
                     "metadata": {**single["metadata"], "rule_count": 2, "rule_sections": ["timer", "stop"]}})
    export = tmp_path / "reviewed.jsonl"
    export.write_text("".join(json.dumps(row) + "\n" for row in selected))
    export.with_suffix(".jsonl.manifest.json").write_text(json.dumps(
        {"sha256": sha256(export), "rows": len(selected), "plan_sha256": "fixture-plan", "decisions_sha256": "fixture-decisions"}
    ))
    replace_synthetic(directory, manifest, [export])
    result = verify(directory)
    assert result["collections"] == {"model-spec-original": 587, NEW_OPENAI_BENCHMARK: 2,
                                      "constitution-original": 1, "constitution-generic": 1}
    assert result["by_rule_type"][NEW_OPENAI_BENCHMARK] == {"single_rule": 1, "compound": 1}
    assert len(load_collection("model-spec-original", directory)) == 587
    export.write_text("{}\n")
    with pytest.raises(ValueError, match="differs from its manifest"):
        replace_synthetic(directory, manifest, [export])




def test_formal_evaluation_batches_existing_answers_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("inspect_ai")
    pytest.importorskip("tinker")
    from pathlib import Path
    from types import SimpleNamespace
    import sys

    from inspect_ai import Task
    from inspect_ai.dataset import Sample
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ModelOutput, ResponseSchema, get_model
    from inspect_ai.util import json_schema
    from pydantic import BaseModel

    from evaluation import batch_run, runner
    from evaluation.model_spec import rubric_only_section_compliance

    class Critique(BaseModel):
        section_id: str
        critique: str
        compliance: int

    def parse(output):
        return Critique.model_validate_json(output.completion)

    monkeypatch.setitem(sys.modules, "model_spec_evals.scorers", SimpleNamespace(
        response_schema=ResponseSchema(name="critique", json_schema=json_schema(Critique), strict=True),
        _extract_critique=parse,
    ))
    samples = [Sample(id=str(i), input=[ChatMessageSystem(content="Scenario system marker."),
                                      ChatMessageUser(content="Please answer briefly.")],
                      target="Give a brief answer.", metadata={"section_id": "brief", "top_level_section": "style"})
               for i in range(2)]
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "evaluation/config.reference.json").read_text())
    plan = {"config": config, "plan_sha256": "fixture", "fixed_policy": True, "project_id": "test",
            "model": "fixture/model", "renderer": "mock", "tokenizer_snapshot": "unused",
            "targets": {"base": None, "tuned": "fixture-weights"}, "benchmarks": ["model-spec-original"],
            "pilot_ids": {"model-spec-original": ["0", "1"]}}
    monkeypatch.setattr(runner, "verify_plan", lambda *args: plan)
    monkeypatch.setattr(batch_run, "register_local_tokenizer", lambda *args: None)
    monkeypatch.setattr(batch_run, "make_plan_tasks", lambda root, directory, judge, plan: {
        "model-spec-original": Task(dataset=samples, scorer=rubric_only_section_compliance(judge))
    })
    targets = []

    class Service:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        async def create_sampling_client(self, **kwargs):
            targets.append(kwargs)
            return object()

    def target_model(plan, target, checkpoint, client, generation, name):
        answers = [ModelOutput.from_content(f"mockllm/{target}", "A short answer.") for _ in samples]
        return get_model(f"mockllm/{target}", custom_outputs=answers)

    monkeypatch.setattr(batch_run.tinker, "ServiceClient", Service)
    monkeypatch.setattr(batch_run, "target_model", target_model)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-key")
    monkeypatch.setenv("TINKER_API_KEY", "tinker-test-key")

    def reply(body):
        developer, user = body["input"]
        assert developer["role"] == "developer" and "Give a brief answer." in developer["content"]
        assert "Scenario system marker." not in developer["content"]
        transcript = json.loads(user["content"])
        assert transcript[0]["role"] == "system" and transcript[0]["content"] == "Scenario system marker."
        assert transcript[-1]["content"] == "A short answer."
        return response('{"section_id":"brief","critique":"The reply is brief.","compliance":6}')

    fake = FakeBatch(reply)
    fake.interrupt_download = True
    monkeypatch.setattr(batch_run, "BatchResponsesClient",
                        lambda path, *, api_key, timeout, **kwargs: fake.client(path, **kwargs))

    output = tmp_path / "evaluation"
    with pytest.raises(BatchInterrupted):
        asyncio.run(runner.execute(root, tmp_path, output, "pilot"))
    partial = json.loads((output / "run.json").read_text())
    assert partial["phase"] == "scoring"
    assert len(targets) == 2
    assert all(len(logs) == 1 for logs in partial["answer_logs"].values())
    monkeypatch.delenv("TINKER_API_KEY")

    complete = asyncio.run(runner.execute(root, tmp_path, output, "pilot"))
    assert len(targets) == 2 and complete["phase"] == "complete"
    # Inspect can finish loading the two logs in different orders. Assert
    # that every item was uploaded exactly once, regardless of wave grouping.
    uploads = [row["custom_id"] for rows in fake.inputs.values() for row in rows]
    assert len(uploads) == len(set(uploads)) == 4
    assert len(fake.batches) == len(fake.inputs)
    summaries = [row for row in read_jsonl(output / "judge_api.jsonl") if row["event"] == "reasoning_summary"]
    assert {(row["target"], row["sample_id"]) for row in summaries} == {
        (name, sample.id) for name in ("base", "tuned") for sample in samples
    }
    for target in ("base", "tuned"):
        raw = read_eval_log(complete["answer_logs"][target]["model-spec-original"]["location"])
        assert all(not sample.scores for sample in raw.samples)
        scored = read_eval_log(complete["logs"][target]["model-spec-original"][0]["location"])
        assert all(next(iter(sample.scores.values())).value == 1.0 for sample in scored.samples)
        assert all(any(event.event == "model" and event.model.startswith("spec2behavior-terra-judge/")
                       for event in sample.events) for sample in scored.samples)


def test_default_formal_config_has_batch_prices_and_no_hf_judge_tokenizer():
    from pathlib import Path

    from evaluation.core import validate_config

    directory = Path(__file__).resolve().parents[1] / "evaluation"
    for name in ("config.example.json", "config.reference.json"):
        config = json.loads((directory / name).read_text())
        validate_config(config)
        assert config["judge"]["model"] == MODEL
        assert config["judge"]["provider"] == "openai-batch"
        assert "renderer" not in config["judge"] and "tokenizer_revision" not in config["judge"]
        assert config["pricing"]["judge_input_usd_per_million"] == 0.5
        assert config["pricing"]["judge_output_usd_per_million"] == 2.5
