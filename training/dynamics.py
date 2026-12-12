"""Report the serial queue's training lineage and verify its saved samplers."""

from collections import defaultdict
from contextlib import closing
import csv
import fcntl
from io import StringIO
import json
import math
import shutil
import sqlite3
from urllib.request import urlopen
from uuid import UUID

from evaluation.core import sha256
from synthesis.batch import atomic_bytes, atomic_json
from synthesis.io import read_jsonl
from training.inkling import checkpoint_run_id, verify_mini_checkpoint


def checkpoint_epochs(config):
    total = config["num_epochs"]
    interval = config.get("save_every_epochs", 1)
    return [*range(interval, total, interval), total] if interval else [total]


def latest_steps(rows, starts):
    """Discard the abandoned suffix whenever a new attempt resumes."""
    by_attempt = defaultdict(list)
    for row in rows:
        by_attempt[row["attempt"]].append(row)
    lineage = {}
    for start in starts:
        lineage = {step: row for step, row in lineage.items() if step <= start["resume_step"]}
        for row in by_attempt[start["attempt"]]:
            lineage[row["step"]] = row
    return lineage


def epoch_metrics(rows):
    weight = sum(row.get("loss_weight", row["supervised_tokens"]) for row in rows)
    return {
        "steps": len(rows),
        "samples": sum(row["batch_rows"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        "train_mean_nll": sum(row["train_mean_nll"] * row.get("loss_weight", row["supervised_tokens"])
                              for row in rows) / weight if weight else None,
        "wall_seconds": sum(row["wall_seconds"] for row in rows),
    }


def describe(output, configs):
    events = list(read_jsonl(output / "runner.jsonl", ignore_incomplete_tail=True))
    columns = ("collection", "on_latest_lineage", "time", "attempt", "step", "epoch", "batch_rows",
               "input_tokens", "supervised_tokens", "loss_weight", "train_mean_nll", "train_mean_bpb",
               "unclipped_grad_l2_mean", "learning_rate", "render_seconds", "forward_seconds",
               "optimizer_wait_seconds", "wall_seconds", "token_metrics_id")
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    groups = {}
    for config in configs:
        name = config["name"]
        directory = output / name
        rows = list(read_jsonl(directory / "metrics.jsonl", ignore_incomplete_tail=True))
        starts = [event for event in events if event["event"] == "training_started" and event["job"] == name]
        lineage = latest_steps(rows, starts)
        for row in rows:
            writer.writerow({"collection": name, "on_latest_lineage": lineage.get(row["step"]) is row, **row})
        epochs = defaultdict(list)
        for row in lineage.values():
            epochs[row["epoch"]].append(row)
        groups[name] = {
            "planned_steps": config["optimizer_updates"], "latest_lineage_steps": len(lineage),
            "attempts": len(starts), "recorded_steps": len(rows), "totals": epoch_metrics(list(lineage.values())),
            "epochs": {epoch: epoch_metrics(rows) for epoch, rows in sorted(epochs.items())},
        }
    report = {"collections": groups, "latest_lineage_steps": sum(d["latest_lineage_steps"] for d in groups.values())}
    with (output / "dynamics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_bytes(output / "steps.csv", buffer.getvalue().encode())
        atomic_json(output / "dynamics.json", report)
    return report


def check_metrics(directory, events, config):
    rows = list(read_jsonl(directory / "metrics.jsonl"))
    starts = [event for event in events if event["event"] == "training_started" and event["job"] == config["name"]]
    lineage = latest_steps(rows, starts)
    expected = set(range(1, config["optimizer_updates"] + 1))
    ids = set()
    if set(lineage) != expected:
        raise ValueError(f"{config['name']}: missing training steps on the latest lineage")
    with closing(sqlite3.connect((directory / "token-metrics.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        token_rows = {identity: (step, attempt) for identity, step, attempt in
                      db.execute("SELECT id, step, attempt FROM token_metrics")}
    for step, row in lineage.items():
        identity = row["token_metrics_id"]
        values = [row.get(key) for key in ("train_mean_nll", "train_mean_bpb", "unclipped_grad_l2_mean")]
        if (identity in ids or token_rows.get(identity) != (step, row["attempt"])
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)):
            raise ValueError(f"{config['name']}: missing scalar or token telemetry at step {step}")
        ids.add(identity)
    return {"scalar_steps": len(lineage), "token_steps": len(ids)}


def archive_trace(rest, directory, session):
    session = str(UUID(session))
    path = directory / f"{session}.pftrace"
    if not path.is_file() or not path.stat().st_size:
        temporary = path.with_suffix(".partial")
        try:
            with urlopen(rest.export_session_trace(session).result(), timeout=60) as source, temporary.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            if not temporary.stat().st_size:
                raise ValueError(f"Empty Tinker trace for {session}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"session_id": session, "path": f"traces/{path.name}", "sha256": sha256(path),
            "size_bytes": path.stat().st_size}


def verify_completed(output, configs, rest):
    events = list(read_jsonl(output / "runner.jsonl", ignore_incomplete_tail=True))
    inventory = {}
    checks = {"collections": {}, "traces": [], "complete": False}
    try:
        for config in configs:
            name = config["name"]
            directory = output / name
            status = json.loads((directory / "status.json").read_text())
            if status["state"] != "complete" or status["completed_steps"] != config["optimizer_updates"]:
                raise ValueError(f"{name}: training is incomplete")
            report = {"metrics": check_metrics(directory, events, config), "samplers": []}
            checks["collections"][name] = report
            epochs = checkpoint_epochs(config)
            samplers = list(read_jsonl(directory / "checkpoints.jsonl"))
            if [row["epoch"] for row in samplers] != epochs:
                raise ValueError(f"{name}: sampler epochs differ from the training schedule")
            config_hash = sha256(directory / "config.json")
            for row in samplers:
                path, epoch = row["sampler_path"], row["epoch"]
                step = math.ceil(config["rows"] / config["batch_size"]) * epoch
                if (row["step"] != step or row["binding"] !=
                        {"config_sha256": config_hash, "dataset_sha256": config["data_sha256"]}):
                    raise ValueError(f"{name}: sampler is not bound to epoch {epoch}")
                run_id = checkpoint_run_id(path)
                if run_id not in inventory:
                    inventory[run_id] = rest.list_checkpoints(run_id).result().checkpoints
                verify_mini_checkpoint(inventory[run_id], path, "sampler", config_sha=config_hash,
                                       spec2behavior_group=name, step=str(step), epoch=str(epoch))
                weights = rest.get_weights_info_by_tinker_path(path).result()
                if (not weights.is_lora or weights.lora_rank != config["lora_rank"]
                        or weights.base_model.split(":peft:", 1)[0] != config["model"].split(":peft:", 1)[0]):
                    raise ValueError(f"{path}: sampler weights differ from the training recipe")
                report["samplers"].append({"epoch": epoch, "step": step, "path": path, "readable": True})
        directory = output / "traces"
        directory.mkdir(exist_ok=True)
        sessions = dict.fromkeys(event["session_id"] for event in events if event["event"] == "session_started")
        if not sessions:
            raise ValueError("No Tinker sessions were recorded for this queue")
        for session in sessions:
            checks["traces"].append(archive_trace(rest, directory, session))
        checks["complete"] = True
    finally:
        atomic_json(output / "checks.json", checks)
    atomic_json(output / "complete.json", checks)
    return checks
