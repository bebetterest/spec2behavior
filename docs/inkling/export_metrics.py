"""Export the reference study's numeric tables from a local training queue and frozen evaluation plan."""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import sqlite3
from statistics import median
import zlib

HERE = Path(__file__).resolve().parent
SCALARS = (
    "step", "epoch", "batch_rows", "input_tokens", "supervised_tokens", "loss_weight",
    "train_mean_nll", "train_mean_bpb", "unclipped_grad_l2_mean", "learning_rate",
    "render_seconds", "forward_seconds", "optimizer_wait_seconds", "wall_seconds",
)


def require(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent reference data for {context}")


def dataset(path, sha):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == sha, path)
    rows = [json.loads(line) for line in content.splitlines()]
    require(len(rows) == len({r["id"] for r in rows}), path)
    return rows


def write(folder, name, rows):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def get_examples(db, job):
    payload, = db.execute(
        "SELECT payload FROM token_metrics WHERE id=? AND step=? AND attempt=?",
        (int(job["token_metrics_id"]), int(job["step"]), job["attempt"]),
    ).fetchone()
    return json.loads(zlib.decompress(payload))


def train_tables(name, source, steps, database, info):
    by_id = {}
    for line, r in enumerate(source, 1):
        m = r["meta"]
        by_id[r["id"]] = dict(collection=name, line=line, generation_round=m["generation_round"],
                              template=m["pipeline"], form=m["sft_form"], excerpt=m["portion_id"],
                              user_turns=sum(x["role"] == "user" for x in r["messages"]))
    per_epoch = info["updates_per_epoch"]
    steps.sort(key=lambda r: int(r["step"]))
    require([int(r["step"]) for r in steps] == list(range(1, per_epoch * 5 + 1)), name)
    public, epochs, forms = [], [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for epoch in range(1, 6):
            batches = steps[(epoch-1)*per_epoch:epoch*per_epoch]
            seen = set()
            form_stats = defaultdict(lambda: [0, 0, 0.0])
            for row in batches:
                step = int(row["step"])
                require(int(row["epoch"]) == epoch, (name, step))
                samples = get_examples(db, row)
                count, loss = 0, 0.0
                for sample in samples:
                    key = sample["id"]
                    item = by_id[key]
                    size = len(sample["logprobs"])
                    require(key not in seen and sample["template"] == item["template"], (name, step, key))
                    seen.add(key)
                    require(size == item.setdefault("supervised_tokens", size) > 0
                            and sample["weights"] == [1.0]*size, (key, epoch))
                    nll_sum = -sum(sample["logprobs"])
                    count += size
                    loss += nll_sum
                    item[f"step_e{epoch}"] = step
                    item[f"nll_e{epoch}"] = round(nll_sum / size, 8)
                    stats = form_stats[item["form"]]
                    stats[0] += 1
                    stats[1] += size
                    stats[2] += nll_sum
                require(len(samples) == int(row["batch_rows"]) and count == int(row["supervised_tokens"])
                        and count == float(row["loss_weight"])
                        and isclose(loss/count, float(row["train_mean_nll"]), abs_tol=1e-6), (name, step))
                public.append({"collection": name, **{k: row[k] for k in SCALARS}})
            require(seen == by_id.keys(), (name, epoch, "coverage"))
            for form, (n, tokens, nll_sum) in sorted(form_stats.items()):
                forms.append(dict(collection=name, epoch=epoch, form=form, rows=n,
                                  supervised_tokens=tokens, train_mean_nll=nll_sum/tokens))
            supervised = sum(int(b["supervised_tokens"]) for b in batches)
            inputs = sum(int(b["input_tokens"]) for b in batches)
            seconds = sum(float(b["wall_seconds"]) for b in batches)
            nll = sum(float(b["train_mean_nll"])*float(b["loss_weight"]) for b in batches)/supervised
            require(supervised == info["supervised_tokens_per_epoch"]
                    and isclose(nll, info["train_nll"][epoch-1], abs_tol=1e-8), (name, epoch))
            epochs.append(dict(collection=name, epoch=epoch, updates=per_epoch, rows=len(seen),
                               input_tokens=inputs, supervised_tokens=supervised, train_mean_nll=nll,
                               step_median_bpb=median(float(b["train_mean_bpb"]) for b in batches),
                               step_median_grad_l2=median(float(b["unclipped_grad_l2_mean"]) for b in batches),
                               step_seconds=seconds, input_tokens_per_second=inputs/seconds,
                               supervised_tokens_per_second=supervised/seconds))
    return list(by_id.values()), public, epochs, forms


def score_table(path, tests, results):
    """Join completed grades by immutable item ID. Export numbers and provenance only."""
    by_item = {(r["benchmark"], r["item_id"]): r for r in tests}
    targets = {"base": ("base", 0)}
    for name in results["training"]:
        for epoch in range(1, 6):
            targets[f"{name}-epoch-{epoch:02d}"] = name, epoch
    rows, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for r in map(json.loads, stream):
            key = r["benchmark"], r["sample_id"]
            test = by_item[key]
            name, epoch = targets[r["target"]]
            identity = key, name, epoch
            require(identity not in seen and test["overlap_flagged"] == r["flagged"], identity)
            seen.add(identity)
            record = dict(benchmark=key[0], line=test["line"], collection=name, epoch=epoch)
            for j in ("gpt", "gemini"):
                v = r[j]
                require(v["status"] == "scored" and v["section_id"] == r["section_id"]
                        and v["compliance"] in range(1, 8) and v["passed"] == (v["compliance"] >= 6)
                        and r[j+"_source"] in results["judge_sources"][j], identity)
                record[j] = v["compliance"]
                record[j+"_source"] = r[j+"_source"]
            rows.append(record)
    require(len(rows) == len(tests)*len(targets), "grade coverage")
    return sorted(rows, key=lambda r: (r["benchmark"], r["line"], r["epoch"], r["collection"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--queue", type=Path, required=True, help="Reference directory containing steps.csv and token databases")
    cli.add_argument("--prompts", type=Path, required=True, help="Frozen evaluation plan's prompt_tokens.json")
    cli.add_argument("--root", type=Path, default=HERE.parents[1])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--verdicts", type=Path, help="Optional completed dual-judge verdicts.jsonl")
    args = cli.parse_args()
    results = json.loads((HERE / "results.json").read_text())
    tables = {key: [] for key in ("training", "steps", "epochs", "forms", "tests")}
    by_run = defaultdict(list)
    with (args.queue / "steps.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["on_latest_lineage"] == "True":
                by_run[row["collection"]].append(row)
    for name, info in results["training"].items():
        rows = dataset(args.root / "data/sft/reviewed" / f"{name}.jsonl", info["sha256"])
        db = args.queue / name / "token-metrics.sqlite3"
        for table, records in zip(("training", "steps", "epochs", "forms"),
                                  train_tables(name, rows, by_run[name], db, info), strict=True):
            tables[table].extend(records)

    prompts = json.loads(args.prompts.read_text())
    for name, info in results["benchmarks"].items():
        rows = dataset(args.root / "data/evaluation" / f"{name}.jsonl", info["sha256"])
        tokens = {r["id"]: r["target_input_tokens"] for r in prompts[name]}
        require(len(tokens) == len(prompts[name]) and tokens.keys() == {r["id"] for r in rows}, name)
        for line, r in enumerate(rows, 1):
            m = r["metadata"]
            roles = [x["role"] for x in r["input"]]
            rules = m.get("rule_sections", [m["section_id"]])
            require(len(rules) == m.get("rule_count", 1), r["id"])
            tables["tests"].append(dict(
                benchmark=name, line=line, item_id=r["id"], rule_count=len(rules), rules="|".join(rules),
                official_category=m["top_level_section"] if name == "model-spec-original" else "",
                user_turns=roles.count("user"), has_instruction=int("system" in roles),
                has_tool_history=int("tool" in roles), prompt_tokens=tokens[r["id"]],
                overlap_flagged=int(r["id"] in info["overlap_flagged_ids"]),
            ))
    if args.verdicts:
        tables["scores"] = score_table(args.verdicts, tables["tests"], results)
    args.output.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write(args.output, key, rows)
        print(key, len(rows))


if __name__ == "__main__":
    main()
