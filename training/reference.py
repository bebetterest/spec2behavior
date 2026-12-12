"""Train an Inkling 2 Mini SFT queue serially, with resumable optimizer state."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import importlib.metadata
from itertools import count as offsets
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
import zlib
from uuid import uuid4

from dotenv import dotenv_values

from evaluation.core import sha256
from synthesis.arguments import nonnegative_int, positive_int
from synthesis.io import append_jsonl, drop_incomplete_tail, read_jsonl
from training.dynamics import checkpoint_epochs, describe, verify_completed
from training.data import load_conversations
from training.inkling import (
    EFFORT, MINI_MODEL, MINI_PROBE_IDS, MINI_TOKENIZER, RENDERER,
    checkpoint_run_id, inkling_messages, mini_tokenizer, verify_mini_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = MINI_MODEL + ":peft:65536:free"
TOKENIZER_REVISION = f"tml-renderers:0.4.2:{MINI_TOKENIZER}"
RECIPE = "inkling-mini-adamw"
COLLECTIONS = ("model-spec-original", "model-spec-generic", "constitution-original", "constitution-generic")
DEFAULT_CORPUS = Path("data/sft")
VERSIONS = {"tinker": "0.41.0", "tinker-cookbook": "0.7.0", "tml-renderers": "0.4.2"}
DEFAULTS = {
    "batch_size": 16, "num_epochs": 5, "lora_rank": 32, "learning_rate": 0.00054,
    "lr_schedule": "linear", "optimizer": "adamw", "beta1": 0.9, "beta2": 0.95,
    "eps": 1e-8, "weight_decay": 0.0, "grad_clip_norm": 1.0, "effort": EFFORT,
    "shuffle_seed": 20261203, "max_length": 65536, "resume_every_steps": 10,
    "train_on_what": "last_assistant_turn", "loss_reduction": "none", "tokenizer": MINI_TOKENIZER,
}
STATE_TTL = 2 * 24 * 3600
FREE_BYTES, FREE_COUNT = 100_000_000_000, 100
ESTIMATED_STATE, ESTIMATED_SAMPLER = 4_600_000_000, 1_750_000_000


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def log(output, event, **fields):
    record = {"time": time.time(), "event": event, **fields}
    append_jsonl(output / "runner.jsonl", record)
    print(json.dumps(record), flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def collections(names, custom, corpus=DEFAULT_CORPUS):
    jobs = {}
    selected = names or ([] if custom else COLLECTIONS)
    if selected:
        reviewed = ROOT / corpus / "reviewed"
        manifest = read_json(reviewed / "manifest.json")
        if not manifest:
            raise ValueError(f"Reviewed SFT corpus not found at {reviewed}. Run synthesis corpus generate and review, or pass --data NAME=PATH.")
        for name in selected:
            if name not in manifest:
                raise ValueError(f"{name} is missing from {reviewed / 'manifest.json'}")
            entry = manifest[name]
            jobs[name] = (reviewed / f"{name}.jsonl", entry["sha256"], entry["reviewed"])
    for value in custom:
        name, sep, path = value.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in jobs:
            raise ValueError("--data needs a unique NAME=PATH")
        jobs[name] = (Path(path), None, None)
    for name, (path, expected, count) in jobs.items():
        path = path.resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("--data must be inside the checkout so the queue can be moved")
        digest = sha256(path)
        rows = load_conversations(path)
        if len({r.get("id") for r in rows}) != len(rows) or any(not r.get("id") for r in rows):
            raise ValueError(f"{name}: expected a unique id per row")
        if expected and (digest != expected or len(rows) != count or
                         any(r.get("meta", {}).get("review_status") != "accepted" for r in rows)):
            raise ValueError(f"{name}: reviewed data does not match its manifest")
        yield name, {"data": str(path.relative_to(ROOT)), "data_sha256": digest, "rows": len(rows)}, rows


def check_training_versions():
    installed = {name: importlib.metadata.version(name) for name in VERSIONS}
    if installed != VERSIONS:
        raise ValueError(f"Install the pinned reference dependencies with .[train]: {VERSIONS}")
    return installed


def get_renderer(output):
    from tinker_cookbook.renderers import get_renderer as create_renderer

    installed = check_training_versions()
    tokenizer = mini_tokenizer(MODEL)
    snapshot = output / "tokenizer"
    snapshot.mkdir(exist_ok=True)
    manifest = {"model": MODEL, "revision": TOKENIZER_REVISION, "dependencies": installed,
                "tokenizer": MINI_TOKENIZER, "probe_ids": list(MINI_PROBE_IDS)}
    manifest_path = snapshot / "native.json"
    if read_json(manifest_path) != manifest:
        if (output / "queue.json").exists():
            raise ValueError("Queue tokenizer does not match Inkling Mini H200k. Choose a fresh output directory.")
        atomic_json(manifest_path, manifest)
    return create_renderer(RENDERER, tokenizer, model_name=MODEL), snapshot


def make_datum(row, renderer, cfg):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    inputs, weights = renderer.build_supervised_example(
        inkling_messages(row["messages"]), train_on_what=TrainOnWhat(cfg["train_on_what"]), effort=cfg["effort"],
    )
    if inputs.length > cfg["max_length"] or not bool((weights > 0).any()):
        raise ValueError(f"Context overflow or empty supervision: {row['id']}")
    return datum_from_model_input_weights(inputs, weights, cfg["max_length"], reduction=cfg["loss_reduction"])


def optimizer_batches(rows, cfg):
    for epoch in range(1, cfg["num_epochs"] + 1):
        order = list(range(len(rows)))
        random.Random(f"{cfg['shuffle_seed']}:{cfg['name']}:{epoch}").shuffle(order)
        size = cfg["batch_size"]
        for start in range(0, len(order), size):
            yield epoch, min(start + size, len(order)) == len(order), [rows[i] for i in order[start:start + size]]


def record_step(run, step, attempt, rows, datums, result, optimizer, renderer, timing):
    from tinker_cookbook.supervised.common import compute_bpb, compute_mean_nll

    weights = [d.loss_fn_inputs["weights"] for d in datums]
    targets = [d.loss_fn_inputs["target_tokens"] for d in datums]
    logprobs = [r["logprobs"] for r in result.loss_fn_outputs]
    nll = compute_mean_nll(logprobs, weights)
    bpb = compute_bpb(logprobs, weights, targets, renderer.tokenizer)
    if not math.isfinite(nll) or not math.isfinite(bpb):
        raise ValueError(f"Non-finite NLL or BPB at step {step}")
    samples = []
    by_template = {}
    for row, target, weight, response in zip(rows, targets, weights, result.loss_fn_outputs, strict=True):
        values = response["logprobs"].data
        token_ids, token_weights = target.data, weight.data
        losses = response.get("elementwise_loss")
        losses = losses.data if losses is not None else [-v * w for v, w in zip(values, token_weights, strict=True)]
        positions = [i for i, w in enumerate(token_weights) if w > 0]
        samples.append({"id": row["id"], "template": row.get("meta", {}).get("pipeline"),
                        "positions": positions, "target_tokens": [token_ids[i] for i in positions],
                        "weights": [token_weights[i] for i in positions], "logprobs": [values[i] for i in positions],
                        "losses": [losses[i] for i in positions]})
    for index, sample in enumerate(samples):
        if sample["template"]:
            by_template.setdefault(sample["template"], []).append(index)
    nll_by_template = {
        template: compute_mean_nll([logprobs[i] for i in indices], [weights[i] for i in indices])
        for template, indices in by_template.items()
    }
    payload = zlib.compress(json.dumps(samples, separators=(",", ":")).encode(), level=3)
    with closing(sqlite3.connect(run / "token-metrics.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS token_metrics "
                   "(id INTEGER PRIMARY KEY, step INTEGER, attempt TEXT, payload BLOB)")
        token_id = db.execute("INSERT INTO token_metrics (step, attempt, payload) VALUES (?, ?, ?)",
                              (step, attempt, payload)).lastrowid
    metrics = optimizer.metrics or {}
    record = {
        "time": time.time(), "step": step, "attempt": attempt,
        "row_ids": [r["id"] for r in rows], "batch_rows": len(rows),
        "input_tokens": sum(d.model_input.length for d in datums),
        "supervised_tokens": sum(len(s["positions"]) for s in samples),
        "loss_weight": sum(sum(tensor.data) for tensor in weights),
        "rows_by_template": dict(Counter(s["template"] for s in samples if s["template"])),
        "train_mean_nll_by_template": nll_by_template,
        "train_mean_nll": nll, "train_mean_bpb": bpb,
        "unclipped_grad_l2_mean": metrics.get("unclipped_grad_l2:mean"),
        "forward_metrics": result.metrics or {}, "optimizer_metrics": metrics,
        "token_metrics_id": token_id, **timing,
    }
    append_jsonl(run / "metrics.jsonl", record)
    return record


def check_storage(admin, size, count=1, *, rest=None):
    meter = admin.get_current_checkpoint_storage_usage().result()
    used = sum(x.size_bytes for x in meter.data)
    existing = sum(x.checkpoint_count for x in meter.data)
    if meter.effective_rate_usd_per_gigabyte_month != 0:
        raise ValueError("The Tinker organization is not on the free checkpoint storage plan")
    live = {}
    if rest is not None:
        for offset in offsets(0, 100):
            page = rest.list_user_checkpoints(limit=100, offset=offset).result().checkpoints
            live.update((row.tinker_path, row.size_bytes) for row in page)
            if len(page) < 100:
                break
        used = max(used, sum(live.values()))
        existing = max(existing, len(live))
    if used + size > FREE_BYTES or existing + count > FREE_COUNT:
        raise ValueError(f"Insufficient free checkpoint storage: {used} of {FREE_BYTES} bytes and "
                         f"{existing} of {FREE_COUNT} checkpoints in use, need {size} bytes and {count} more checkpoints")
    return {"used_bytes": used, "used_checkpoints": existing}


def delete_checkpoint(rest, path):
    import tinker

    try:
        rest.delete_checkpoint_from_tinker_path(path).result()
    except tinker.NotFoundError:
        pass


def step_metadata(run, binding, step):
    return {"tokenizer": MINI_TOKENIZER, "spec2behavior_group": run.name,
            "config_sha": binding["config_sha256"], "step": str(step)}


def save_rolling(client, rest, admin, run, state, step, binding):
    if state.get("rolling", {}).get("step") == step:
        return
    check_storage(admin, ESTIMATED_STATE)
    path = client.save_state(f"resume-{step:06d}", ttl_seconds=STATE_TTL,
                             user_metadata=step_metadata(run, binding, step)).result().path
    state["obsolete"] = state.get("rolling", {}).get("path")
    state["rolling"] = {"step": step, "path": path}
    atomic_json(run / "state.json", state)
    if state["obsolete"]:
        delete_checkpoint(rest, state["obsolete"])
        state["obsolete"] = None
        atomic_json(run / "state.json", state)


def ensure_sampler(client, rest, admin, run, state, step, epoch, final, binding):
    import tinker

    name = "final" if final else f"epoch-{epoch:02d}"
    checkpoints = run / "checkpoints.jsonl"
    if any(row["name"] == name for row in read_jsonl(checkpoints)):
        return
    pending = state.get("pending_sampler")
    metadata = step_metadata(run, binding, step)
    path = None
    if pending and pending["name"] == name:
        try:
            listed = rest.list_checkpoints(pending["run_id"]).result().checkpoints
        except tinker.NotFoundError:
            listed = []
        path = next((cp.tinker_path for cp in listed if cp.checkpoint_type == "sampler"
                     and cp.checkpoint_id.rsplit("/", 1)[-1] == name), None)
        if path:
            verify_mini_checkpoint(listed, path, "sampler", **metadata, epoch=str(epoch))
    if path is None:
        check_storage(admin, ESTIMATED_SAMPLER)
        state["pending_sampler"] = {"name": name, "run_id": str(client.get_info().model_id)}
        atomic_json(run / "state.json", state)
        path = client.save_weights_for_sampler(name, user_metadata={**metadata, "epoch": str(epoch)}).result().path
    append_jsonl(checkpoints, {"name": name, "step": step, "epoch": epoch,
                              "sampler_path": path, "binding": binding})
    state.pop("pending_sampler", None)
    atomic_json(run / "state.json", state)
    log(run.parent, "sampler_saved", job=run.name, epoch=epoch, step=step, path=path)


def run_job(output, config, rows, renderer, service, rest, admin):
    import tinker

    run = output / config["name"]
    run.mkdir(exist_ok=True)
    config_path = run / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"{config['name']}: run configuration changed")
    if not config_path.exists():
        atomic_json(config_path, config)
    binding = {"dataset_sha256": config["data_sha256"], "config_sha256": sha256(config_path)}
    atomic_json(run / "tokenizer_revision.json", {
        "model": MODEL, "revision": TOKENIZER_REVISION, "tokenizer": MINI_TOKENIZER,
        "snapshot": config["tokenizer_snapshot"],
    })
    for journal in ("metrics.jsonl", "checkpoints.jsonl"):
        drop_incomplete_tail(run / journal)
    status = run / "status.json"
    state_file = run / "state.json"
    state = read_json(state_file)
    if state.get("obsolete"):
        delete_checkpoint(rest, state["obsolete"])
        state["obsolete"] = None
        atomic_json(state_file, state)
    total = config["optimizer_updates"]
    if read_json(status).get("state") == "complete":
        if state.get("rolling"):
            delete_checkpoint(rest, state.pop("rolling")["path"])
            atomic_json(state_file, state)
        log(output, "skipped_completed", job=config["name"])
        return
    atomic_json(status, {"state": "training", "planned_steps": total})
    rolling = state.get("rolling")
    if rolling:
        path = rolling["path"]
        listed = rest.list_checkpoints(checkpoint_run_id(path)).result().checkpoints
        verify_mini_checkpoint(listed, path, "training", **step_metadata(run, binding, rolling["step"]))
        client = service.create_training_client_from_state_with_optimizer(path).result()
    else:
        client = service.create_lora_training_client(
            base_model=MODEL, rank=config["lora_rank"], seed=config["shuffle_seed"],
            optimizer=tinker.types.AdamOptimizerConfig(),
            user_metadata={"spec2behavior_group": config["name"], "config_sha": binding["config_sha256"],
                           "tokenizer": MINI_TOKENIZER},
        ).result()
    resumed = rolling["step"] if rolling else 0
    attempt = uuid4().hex
    log(output, "training_started", job=config["name"], resume_step=resumed, steps=total, attempt=attempt,
        training_run_id=str(client.get_info().model_id))

    retained_epochs = checkpoint_epochs(config)
    for step, (epoch, epoch_end, batch) in enumerate(optimizer_batches(rows, config), 1):
        final = step == total
        save_sampler = epoch_end and epoch in retained_epochs
        if step < resumed:
            continue
        if step > resumed:
            started = time.monotonic()
            datums = [make_datum(row, renderer, config) for row in batch]
            rendered = time.monotonic()
            lr = config["learning_rate"] * (1.0 - (step - 1) / total)
            forward = client.forward_backward(datums, loss_fn="cross_entropy")
            optimize = client.optim_step(tinker.AdamParams(
                learning_rate=lr, beta1=config["beta1"], beta2=config["beta2"], eps=config["eps"],
                grad_clip_norm=config["grad_clip_norm"], weight_decay=config["weight_decay"],
            ))
            result = forward.result()
            backward_done = time.monotonic()
            optimizer = optimize.result()
            finished = time.monotonic()
            metrics = record_step(run, step, attempt, batch, datums, result, optimizer, renderer, {
                "epoch": epoch, "learning_rate": lr, "grad_clip_norm": config["grad_clip_norm"],
                "render_seconds": rendered - started, "forward_seconds": backward_done - rendered,
                "optimizer_wait_seconds": finished - backward_done, "wall_seconds": finished - started,
            })
            log(output, "step", job=config["name"], step=step, steps=total, epoch=epoch,
                attempt=attempt, train_mean_nll=metrics["train_mean_nll"], train_mean_bpb=metrics["train_mean_bpb"],
                unclipped_grad_l2_mean=metrics["unclipped_grad_l2_mean"], supervised_tokens=metrics["supervised_tokens"],
                learning_rate=lr, total_seconds=finished - started)
            if save_sampler or step % config["resume_every_steps"] == 0:
                save_rolling(client, rest, admin, run, state, step, binding)
        if save_sampler:
            ensure_sampler(client, rest, admin, run, state, step, epoch, final, binding)

    atomic_json(status, {"state": "complete", "completed_steps": total,
                         "trained_rows": len(rows) * config["num_epochs"]})
    if state.get("rolling"):
        delete_checkpoint(rest, state.pop("rolling")["path"])
        atomic_json(state_file, state)
    log(output, "training_completed", job=config["name"], steps=total)


def storage_projection(output, jobs):
    remaining = sum(max(0, len(checkpoint_epochs(cfg)) - len(list(read_jsonl(
        output / cfg["name"] / "checkpoints.jsonl", ignore_incomplete_tail=True)))) for cfg in jobs)
    all_complete = all(read_json(output / cfg["name"] / "status.json").get("state") == "complete" for cfg in jobs)
    states = 0 if all_complete else 2
    return {"remaining_samplers": remaining, "estimated_additional_bytes": remaining * ESTIMATED_SAMPLER + states * ESTIMATED_STATE,
            "estimated_additional_checkpoints": remaining + states}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                        help=f"Corpus directory containing reviewed/ (default {DEFAULT_CORPUS}).")
    parser.add_argument("--collection", choices=COLLECTIONS, action="append", default=[],
                        help="Select collections from --corpus. Default: all four, unless --data is supplied.")
    parser.add_argument("--data", action="append", default=[], metavar="NAME=PATH",
                        help="Queue another reviewed conversation JSONL inside the checkout.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=DEFAULTS["num_epochs"])
    parser.add_argument("--batch-size", type=positive_int, default=DEFAULTS["batch_size"])
    parser.add_argument("--save-every-epochs", type=nonnegative_int, default=1, help="0 saves only the final sampler.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="Render every sample without contacting Tinker.")
    modes.add_argument("--execute", action="store_true", help="Train or resume the serial queue.")
    modes.add_argument("--capacity", action="store_true", help="Check Tinker model availability and checkpoint storage without training.")
    modes.add_argument("--summarize", action="store_true", help="Rebuild dynamics.json and steps.csv from the local journals.")
    modes.add_argument("--verify", action="store_true", help="Verify a completed queue and archive Tinker traces without training.")
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        if not any(output.is_relative_to(ROOT / name) and output != ROOT / name for name in ("runs", "local")):
            raise ValueError("--output must be a subdirectory of runs/ or local/")
        if args.summarize:
            recorded = read_json(output / "queue.json").get("binding", {}).get("plan", {}).get("jobs")
            if not recorded:
                raise ValueError("No frozen training queue found in --output")
            print(json.dumps(describe(output, recorded), indent=2))
            return 0
        jobs = [(dict(DEFAULTS, **source, name=name, recipe=RECIPE, model=MODEL, renderer=RENDERER,
                      batch_size=args.batch_size, num_epochs=args.epochs, save_every_epochs=args.save_every_epochs,
                      optimizer_updates=math.ceil(len(rows) / args.batch_size) * args.epochs), rows)
                for name, source, rows in collections(args.collection, args.data, args.corpus)]
        configs = [cfg for cfg, _ in jobs]
        plan = {"jobs": configs, "tokenizer_revision": TOKENIZER_REVISION, "dependencies": VERSIONS}
        if (args.execute or args.capacity or args.verify) and not os.environ.get("TINKER_API_KEY"):
            raise ValueError("Missing TINKER_API_KEY in the worker environment")
        if args.capacity:
            import tinker

            check_training_versions()
            rest = tinker.RestClient()
            if MODEL not in {m.model_name for m in rest.get_server_capabilities().result().supported_models}:
                raise ValueError("The Inkling 2 Mini free model is unavailable for this account")
            projection = storage_projection(output, configs)
            usage = check_storage(tinker.AdminClient(), projection["estimated_additional_bytes"],
                                  projection["estimated_additional_checkpoints"], rest=rest)
            print(json.dumps({"model": MODEL, **projection, **usage}, indent=2))
            return 0
        if not (args.preflight or args.execute or args.verify):
            print(json.dumps({**plan, "sampler_epochs": {cfg["name"]: checkpoint_epochs(cfg) for cfg in configs},
                              "storage": storage_projection(output, configs)}, indent=2))
            return 0
        output.mkdir(parents=True, exist_ok=True)
        with (output / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.verify:
                import tinker

                check_training_versions()
                recorded = read_json(output / "queue.json").get("binding", {}).get("plan", {}).get("jobs")
                if recorded != configs:
                    raise ValueError("Verification arguments do not match the recorded training queue")
                print(json.dumps(verify_completed(output, configs, tinker.RestClient()), indent=2))
                return 0
            renderer, snapshot = get_renderer(output)
            cached = read_json(output / "preflight.json")
            fingerprint = {"plan": plan, "code_sha256": {
                               name: sha256(ROOT / name) for name in (
                                   "training/reference.py", "training/data.py", "training/inkling.py", "training/dynamics.py",
                               )},
                           "tokenizer_files": {str(file.relative_to(snapshot)): sha256(file)
                                               for file in snapshot.rglob("*") if file.is_file()}}
            if cached.get("binding") != fingerprint or args.preflight:
                stats = {}
                for cfg, rows in jobs:
                    lengths = []
                    supervised = 0
                    for row in rows:
                        datum = make_datum(row, renderer, cfg)
                        lengths.append(datum.model_input.length)
                        supervised += sum(weight > 0 for weight in datum.loss_fn_inputs["weights"].data)
                    stats[cfg["name"]] = {"rows": len(lengths), "tokens": sum(lengths),
                                          "supervised_tokens_per_epoch": supervised, "max_tokens": max(lengths)}
                atomic_json(output / "preflight.json", {"binding": fingerprint, "stats": stats})
            if args.preflight:
                print(json.dumps(read_json(output / "preflight.json")["stats"], indent=2))
                return 0

            import tinker

            project = os.environ.get("TINKER_PROJECT_ID") or dotenv_values(ROOT / ".env", interpolate=False).get("TINKER_PROJECT_ID")
            if not project:
                raise ValueError("Missing TINKER_PROJECT_ID")
            queue = {"binding": fingerprint, "project_id": project}
            if (output / "queue.json").exists() and read_json(output / "queue.json") != queue:
                raise ValueError("Queue inputs or runner changed. Choose a fresh output directory.")
            atomic_json(output / "queue.json", queue)
            rest = tinker.RestClient()
            admin = tinker.AdminClient()
            if MODEL not in {m.model_name for m in rest.get_server_capabilities().result().supported_models}:
                raise ValueError("The Inkling 2 Mini free model is unavailable for this account")
            projection = storage_projection(output, configs)
            usage = check_storage(admin, projection["estimated_additional_bytes"],
                                  projection["estimated_additional_checkpoints"], rest=rest) if projection["estimated_additional_checkpoints"] else {}
            log(output, "queue_started", jobs=len(jobs), **projection, **usage)
            for cfg, rows in jobs:
                cfg = dict(cfg, project_id=project, tokenizer_snapshot=str(snapshot.relative_to(ROOT)))
                for attempt in range(4):
                    try:
                        if read_json(output / cfg["name"] / "status.json").get("state") == "complete":
                            run_job(output, cfg, rows, renderer, None, rest, admin)
                        else:
                            with tinker.ServiceClient(project_id=project, display_name=f"Spec2Behavior {cfg['name']}") as service:
                                log(output, "session_started", job=cfg["name"], session_id=str(service.holder.get_session_id()))
                                run_job(output, cfg, rows, renderer, service, rest, admin)
                        break
                    except (tinker.APIConnectionError, tinker.RateLimitError, tinker.InternalServerError) as exc:
                        if attempt == 3:
                            raise
                        seconds = 30 * (2 ** attempt)
                        log(output, "retry_wait", job=cfg["name"], reason=type(exc).__name__, seconds=seconds)
                        time.sleep(seconds)
                describe(output, configs)
            verify_completed(output, configs, rest)
            log(output, "queue_completed", jobs=len(jobs))
    except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error, importlib.metadata.PackageNotFoundError) as exc:
        print(f"Inkling SFT: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Re-run the same queue command to continue from the saved state.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
