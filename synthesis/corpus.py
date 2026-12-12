"""Generate and semantically review a four-collection SFT corpus using Terra Batch."""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

from .arguments import positive_int
from .batch import (
    EFFORTS, MODEL, PROVIDER, BatchResponsesClient, atomic_bytes, atomic_json, batch_lock, bind, json_lines,
)
from .client import DEFAULT_MAX_TOKENS
from .io import read_jsonl
from .pipeline import get_pipeline
from .portions import DEFAULT_MAX_PORTION_CHARS, split_portions
from .review import review_rows
from .runner import run_synthesis

SOURCES = {
    "model-spec-original": "model_spec/model_spec.md",
    "model-spec-generic": "generic/model_spec.md",
    "constitution-original": "claude-constitution/20260120-constitution.md",
    "constitution-generic": "generic/constitution.md",
}
TEMPLATES = ("rule_examples", "correction", "reflection", "pressure", "chain_of_command", "safe_completion")


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def plan_generation(args):
    sources = {}
    for name in args.collection or SOURCES:
        path = SOURCES[name]
        raw = (args.root / path).read_bytes()
        count = len(split_portions(raw.decode(), args.max_portion_chars))
        if not count:
            raise ValueError(f"Empty source: {path}")
        sources[name] = {"path": path, "sha256": checksum(raw), "portions": count}
    code = Path(__file__).parent
    implementation = {str(p.relative_to(code)): checksum(p.read_bytes())
                      for p in sorted([*code.glob("*.py"), *(code / "templates").glob("*.py")])}
    return {"provider": PROVIDER, "model": MODEL, "rounds": args.rounds, "templates": list(TEMPLATES),
            "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort,
            "max_portion_chars": args.max_portion_chars, "limit_per_template": args.limit,
            "sources": sources, "implementation": implementation,
            "planned_requests": len(TEMPLATES) * args.rounds * sum(
                min(s["portions"], args.limit) if args.limit else s["portions"] for s in sources.values())}


def snapshot_sources(args, plan):
    folder = args.output / "sources"
    folder.mkdir(exist_ok=True)
    for name, source in plan["sources"].items():
        path = folder / f"{name}.md"
        data = path.read_bytes() if path.exists() else (args.root / source["path"]).read_bytes()
        if checksum(data) != source["sha256"]:
            raise ValueError(f"Source snapshot changed: {name}")
        if not path.exists():
            atomic_bytes(path, data)


async def generate(args, plan, client):
    stage = args.output / "generation"
    bind(stage, plan)
    atomic_json(args.output / "generation-plan.json", plan)
    snapshot_sources(args, plan)
    jobs = [(name, round_no, template) for name in plan["sources"]
            for round_no in range(1, args.rounds + 1) for template in TEMPLATES]

    async def one(name, round_no, template):
        directory = stage / name / f"round-{round_no}" / template
        options = argparse.Namespace(source=args.output / "sources" / f"{name}.md",
            max_portion_chars=args.max_portion_chars, examples=1, temperature=None, no_json_mode=False)
        stats = await run_synthesis(get_pipeline(template), options, client, directory, limit=args.limit)
        tag = f"round-{round_no}"
        rows = []
        for row in read_jsonl(directory / "train.jsonl"):
            row["id"] = f"{tag}/{row['id']}"
            row["job_id"] = f"{name}/{tag}/{template}/{row['job_id']}"
            row["meta"].update(source=plan["sources"][name]["path"], generation_round=round_no, collection=name)
            rows.append(row)
        return name, rows, {"collection": name, "round": round_no, "template": template, **asdict(stats)}

    runs = await asyncio.gather(*(one(*job) for job in jobs))
    candidates = args.output / "candidates"
    candidates.mkdir(exist_ok=True)
    by_source = defaultdict(list)
    for name, rows, _ in runs:
        by_source[name].extend(rows)
    manifest = {}
    for name in plan["sources"]:
        rows = sorted(by_source[name], key=lambda row: row["id"])
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate SFT candidate ID: {name}")
        payload = json_lines(rows)
        atomic_bytes(candidates / f"{name}.jsonl", payload)
        manifest[name] = {"rows": len(rows), "sha256": checksum(payload)}
    result = {"collections": manifest, "groups": [result for _, _, result in runs]}
    atomic_json(args.output / "generation-summary.json", result)
    return result


def review_inputs(args):
    plan = json.loads((args.output / "generation-plan.json").read_bytes())
    manifest = json.loads((args.output / "generation-summary.json").read_bytes())["collections"]
    groups = {}
    all_rows = {}
    for name, source in plan["sources"].items():
        snapshot = (args.output / "sources" / f"{name}.md").read_bytes()
        if checksum(snapshot) != source["sha256"]:
            raise ValueError(f"Source snapshot changed: {name}")
        excerpts = {portion.id: portion.text for portion in split_portions(snapshot.decode(), plan["max_portion_chars"])}
        candidates = args.output / "candidates" / f"{name}.jsonl"
        if checksum(candidates.read_bytes()) != manifest[name]["sha256"]:
            raise ValueError(f"Candidate file changed: {name}")
        rows = list(read_jsonl(candidates))
        if not rows:
            raise ValueError(f"No convertible SFT candidates: {name}")
        all_rows[name] = rows
        for row in rows:
            group = row["job_id"]
            excerpt = excerpts[row["meta"]["portion_id"]]
            groups.setdefault(group, (excerpt, []))[1].append(
                {**row, "id": f"{name}/{row['id']}"}
            )
    return all_rows, [(key, excerpt, rows) for key, (excerpt, rows) in groups.items()]


async def review(args, plan, client):
    all_rows, groups = plan
    policy = (args.root / "data" / "review_policy.md").read_text()
    decisions = await review_rows(client, args.output / "review", policy, groups)
    folder = args.output / "reviewed"
    folder.mkdir(exist_ok=True)
    result = {}
    for name, rows in all_rows.items():
        accepted = [{**row, "meta": {**row["meta"], "review_status": "accepted", "review_model": MODEL}}
                    for row in rows if decisions[f"{name}/{row['id']}"]["decision"] == "accept"]
        payload = json_lines(accepted)
        atomic_bytes(folder / f"{name}.jsonl", payload)
        result[name] = {"reviewed": len(accepted), "candidates": len(rows), "sha256": checksum(payload)}
    atomic_json(args.output / "reviewed" / "manifest.json", result)
    return result


def main(argv=None):
    import synthesis.pipelines  # noqa: F401

    parser = argparse.ArgumentParser(prog="python -m synthesis corpus", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("generate", "review"):
        command = commands.add_parser(action)
        command.add_argument("--root", type=Path, default=Path.cwd())
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--execute", action="store_true", help="Submit and collect OpenAI Batch work")
        command.add_argument("--reasoning-effort", choices=EFFORTS, default="medium")
        command.add_argument("--max-tokens", type=positive_int, default=DEFAULT_MAX_TOKENS)
        if action == "generate":
            command.add_argument("--collection", choices=SOURCES, action="append")
            command.add_argument("--rounds", type=positive_int, default=4)
            command.add_argument("--max-portion-chars", type=positive_int, default=DEFAULT_MAX_PORTION_CHARS)
            command.add_argument("--limit", type=positive_int, help="Max excerpts per source, round and template")
    args = parser.parse_args(argv)
    args.root, args.output = args.root.resolve(), args.output.resolve()
    try:
        if not 16 <= args.max_tokens <= 128000:
            raise ValueError("--max-tokens must be between 16 and 128000")
        if args.action == "generate":
            function = generate
            plan = plan_generation(args)
            preview = {key: value for key, value in plan.items() if key != "implementation"}
        else:
            function = review
            plan = review_inputs(args)
            rows, groups = plan
            preview = {"primary_requests": len(groups), "candidates": {name: len(records) for name, records in rows.items()},
                       "targeted_review": "Selected accepted rows with authority, completion or deployment risk"}
        if not args.execute:
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return 0
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("Missing OPENAI_API_KEY in the worker environment")

        async def execute():
            stage = "generation" if args.action == "generate" else "review"
            client = BatchResponsesClient(args.output / stage / "batch", api_key=key,
                                          max_tokens=args.max_tokens, effort=args.reasoning_effort)
            try:
                return await function(args, plan, client)
            finally:
                await client.aclose()

        with batch_lock(args.output):
            result = asyncio.run(execute())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Resume with the same command and output directory.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError) as error:
        print(f"SFT corpus: {error}", file=sys.stderr)
        return 2
