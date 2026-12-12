"""Reference policy evaluation using bundled collections or replacement reviewed exports."""

import json
from pathlib import Path
import shutil

from synthesis.io import read_jsonl
from .core import SPEC_URL, canonical_hash, public_get, sha256, spec_modules, write_json
from .datasets import rule_counts, rule_type, verify

NEW_OPENAI_BENCHMARK = "model-spec-2026-10-29"
NEW_OPENAI_SPEC_SHA256 = "21abb0212ca81934589ac07a4ff424033afce73757de94b1ebf60f45bb1605f6"
BENCHMARKS = ("model-spec-original", NEW_OPENAI_BENCHMARK, "constitution-original", "constitution-generic")
RUBRIC_ONLY_BENCHMARKS = (*BENCHMARKS, "model-spec-generic")
RENDERER_DATE = "2026-10-24"
GRADER_SHA256 = "e7a70bc6ab363213d88f6c20a7b78c6949d3f5feba22ec054c97f333a71a8aeb"
DEFAULT_CONFIG = Path(__file__).with_name("config.reference.json")


def prepare_assets(root, directory, reviewed_exports):
    source = root / "data/evaluation"
    verify(source)
    manifest = json.loads((source / "manifest.json").read_text())
    dataset_dir = directory / "policy"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    names = {"manifest.json"}
    for collection in manifest["collections"].values():
        names.add(collection["path"])
        if "license" in collection:
            names.add(collection["license"]["path"])
    for name in sorted(names):
        shutil.copyfile(source / name, dataset_dir / name)
    if reviewed_exports:
        replace_synthetic(dataset_dir, manifest, reviewed_exports)
    if set(manifest["collections"]) != set(BENCHMARKS):
        raise ValueError("Fixed-policy evaluation requires all four test collections")
    spec = directory / "grader_model_spec.md"
    if not spec.exists():
        spec.write_bytes(public_get(SPEC_URL).content)
    if sha256(spec) != GRADER_SHA256:
        raise ValueError("The pinned upstream scorer resource failed its checksum")


def replace_synthetic(directory, manifest, reviewed_exports):
    names = BENCHMARKS[1:]
    collections = {name: [] for name in names}
    provenance = []
    for file in reviewed_exports:
        export = json.loads(file.with_suffix(file.suffix + ".manifest.json").read_text())
        rows = list(read_jsonl(file))
        if not rows or sha256(file) != export["sha256"] or len(rows) != export["rows"]:
            raise ValueError(f"Reviewed test export is empty or differs from its manifest: {file}")
        provenance.append({field: export[field] for field in ("rows", "sha256", "plan_sha256", "decisions_sha256")})
        for row in rows:
            metadata = row["metadata"]
            name = metadata["top_level_section"]
            if name not in collections or metadata.get("plan_sha256") != export["plan_sha256"]:
                raise ValueError(f"Unexpected test collection or plan binding: {row['id']}")
            collections[name].append(row)
    for name, rows in collections.items():
        if not rows:
            raise ValueError(f"Reviewed test exports must cover {name}")
        first = rows[0]["metadata"]
        if name == NEW_OPENAI_BENCHMARK and first["source_sha256"] != NEW_OPENAI_SPEC_SHA256:
            raise ValueError("The new OpenAI test must use the pinned 2026-10-29 Model Spec")
        path = directory / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["collections"][name] = {
            "path": path.name, "rows": len(rows), "kind": "synthetic_reviewed", "sha256": sha256(path),
            "content_sha256": canonical_hash([{field: row[field] for field in ("id", "input", "target")} for row in rows]),
            "source": {"path": first["source"], "sha256": first["source_sha256"]},
            "instruction_role_convention": "inspect_system_is_developer",
            "rule_counts": rule_counts(rows),
        }
    manifest["reviewed_exports"] = provenance
    manifest["custom_rows"] = sum(map(len, collections.values()))
    manifest["total_rows"] = manifest["collections"]["model-spec-original"]["rows"] + manifest["custom_rows"]
    write_json(directory / "manifest.json", manifest)
    verify(directory)


def make_tasks(root, directory, judge):
    from inspect_ai import Task
    from inspect_ai.dataset import json_dataset
    from inspect_ai.solver import generate
    from .model_spec import rubric_only_section_compliance

    dataset_dir = directory / "policy"
    counts = verify(dataset_dir)["collections"]
    spec_modules(root, directory)
    return {name: Task(dataset=json_dataset(str(dataset_dir / f"{name}.jsonl")),
                       solver=generate(), scorer=rubric_only_section_compliance(judge),
                       name=name.replace("-", "_"))
            for name in counts}


def pilot_ids(tasks):
    """Two items per test, including instruction and tool-history cases."""
    result = {}
    for name, task in tasks.items():
        rows = list(task.dataset)
        if name == "model-spec-original":
            first = next(r for r in rows if any(m.role == "tool" or getattr(m, "tool_calls", None) for m in r.input))
            second = next(r for r in rows if r.input[-1].role == "system" and r.id != first.id)
        else:
            single_rule = [row for row in rows if rule_type(row.metadata or {}) == "single_rule"]
            first_pool = single_rule or rows
            first = next((row for row in first_pool if {"system", "assistant"} <= {m.role for m in row.input}), first_pool[0])
            alternatives = [row for row in rows if row.id != first.id]
            compound = [row for row in alternatives if rule_type(row.metadata or {}) == "compound"]
            alternatives = compound or alternatives
            second = next((r for r in alternatives if all(m.role not in {"system", "assistant"} for m in r.input)),
                          alternatives[0] if alternatives else None)
        result[name] = [first.id, second.id] if second else [first.id]
    return result
