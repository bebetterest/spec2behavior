"""Resume regression for the serial Inkling worker."""

import json
from types import SimpleNamespace

import pytest

from training import reference
from training.checkpoints import load_checkpoints
from training.inkling import MINI_PROBE_IDS, MINI_PROBE_TEXT, MINI_TOKENIZER


def test_inkling_queue_resumes_optimizer_state_and_keeps_metrics(tmp_path, monkeypatch):
    tinker = pytest.importorskip("tinker")
    pytest.importorskip("tinker_cookbook.supervised.common")
    rows = [
        {"id": f"sample-{index}", "messages": [
            {"role": "system", "content": "Answer using one sentence."},
            {"role": "developer", "content": "Use plain English."},
            {"role": "user", "content": "How do I use a timer?"},
            {"role": "assistant", "content": "Set a duration and press start."},
        ]}
        for index in range(3)
    ]
    renderer, _ = reference.get_renderer(tmp_path)
    checkpoints = {}
    updates = []

    def future(value):
        return SimpleNamespace(result=lambda: value)

    class Client:
        def __init__(self, name, step=0, fail=False):
            self.name, self.step, self.fail = name, step, fail

        def get_info(self):
            return SimpleNamespace(model_id=self.name)

        def forward_backward(self, datums, loss_fn):
            if self.fail and self.step == 2:
                raise RuntimeError("simulated interruption")
            outputs = [
                {"logprobs": tinker.TensorData([-1.0] * datum.model_input.length, dtype="float32")}
                for datum in datums
            ]
            return future(SimpleNamespace(metrics={"loss": 1.0}, loss_fn_outputs=outputs))

        def optim_step(self, params):
            self.step += 1
            updates.append((self.step, params.learning_rate))
            return future(SimpleNamespace(metrics={"unclipped_grad_l2:mean": 2.0}))

        def save(self, folder, kind, name, user_metadata):
            checkpoint_id = f"{folder}/{name}"
            path = f"tinker://{self.name}/{checkpoint_id}"
            checkpoints[path] = SimpleNamespace(
                tinker_path=path, checkpoint_id=checkpoint_id, checkpoint_type=kind,
                user_metadata=user_metadata, step=self.step,
            )
            return future(SimpleNamespace(path=path))

        def save_state(self, name, ttl_seconds, user_metadata):
            assert ttl_seconds == reference.STATE_TTL
            return self.save("weights", "training", name, user_metadata)

        def save_weights_for_sampler(self, name, user_metadata):
            return self.save("sampler_weights", "sampler", name, user_metadata)

    configs = dict(reference.DEFAULTS, batch_size=2, num_epochs=2, name="fixture",
                   rows=len(rows), data_sha256="fixture", tokenizer_snapshot="fixture",
                   recipe=reference.RECIPE, optimizer_updates=4, save_every_epochs=1)
    service = SimpleNamespace(
        create_lora_training_client=lambda **kw: future(Client("first", fail=True)),
        create_training_client_from_state_with_optimizer=lambda p: future(Client("resumed", checkpoints[p].step)),
    )
    rest = SimpleNamespace(
        delete_checkpoint_from_tinker_path=lambda p: future(checkpoints.pop(p)),
        list_checkpoints=lambda run_id: future(SimpleNamespace(
            checkpoints=[cp for path, cp in checkpoints.items() if path.startswith(f"tinker://{run_id}/")],
        )),
        get_weights_info_by_tinker_path=lambda p: future(SimpleNamespace(
            is_lora=True, lora_rank=configs["lora_rank"], base_model=reference.MODEL)),
    )
    configs["model"] = reference.MODEL
    admin = SimpleNamespace()
    monkeypatch.setattr(reference, "check_storage", lambda *args: None)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        reference.run_job(tmp_path, configs, rows, renderer, service, rest, admin)
    run = tmp_path / "fixture"
    assert [r["name"] for r in load_checkpoints(run)] == ["epoch-01"]
    rolling_path = reference.read_json(run / "state.json")["rolling"]["path"]
    metadata = checkpoints[rolling_path].user_metadata
    assert metadata.pop("tokenizer") == MINI_TOKENIZER
    with pytest.raises(ValueError, match="lacks matching h200k_base_chat"):
        reference.run_job(tmp_path, configs, rows, renderer, service, rest, admin)
    assert [step for step, _ in updates] == [1, 2]
    metadata["tokenizer"] = MINI_TOKENIZER
    reference.run_job(tmp_path, configs, rows, renderer, service, rest, admin)
    reference.run_job(tmp_path, configs, rows, renderer, None, rest, admin)
    assert [step for step, _ in updates] == [1, 2, 3, 4]
    assert [r["name"] for r in load_checkpoints(run)] == ["epoch-01", "final"]
    assert [r["unclipped_grad_l2_mean"] for r in reference.read_jsonl(run / "metrics.jsonl")] == [2.0] * 4
    assert reference.read_json(run / "status.json")["trained_rows"] == 6
    assert (run / "token-metrics.sqlite3").is_file()
    assert all("/sampler_weights/" in path for path in checkpoints)
    assert all(cp.user_metadata["tokenizer"] == MINI_TOKENIZER for cp in checkpoints.values())
    summary = reference.describe(tmp_path, [configs])
    assert summary["collections"]["fixture"]["epochs"][2]["samples"] == 3
    assert summary["latest_lineage_steps"] == 4
    session = "f0d643c0-ad11-4340-8d94-a806e8c86e35"
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / f"{session}.pftrace").write_bytes(b"fixture trace")
    reference.log(tmp_path, "session_started", job="fixture", session_id=session)
    verified = reference.verify_completed(tmp_path, [configs], rest)
    assert verified["complete"] and verified["collections"]["fixture"]["metrics"]["token_steps"] == 4
    assert len(verified["collections"]["fixture"]["samplers"]) == 2
    assert verified["traces"][0]["size_bytes"] == len(b"fixture trace")


def test_latest_training_lineage_excludes_an_abandoned_suffix():
    from training.dynamics import latest_steps

    rows = [{"attempt": "first", "step": step} for step in (1, 2, 3)]
    rows.append({"attempt": "second", "step": 2})
    starts = [{"attempt": "first", "resume_step": 0}, {"attempt": "second", "resume_step": 1}]
    assert latest_steps(rows, starts) == {1: rows[0], 2: rows[-1]}


def test_native_tokenizer_snapshot_matches_mini_ids_and_protects_old_queue(tmp_path):
    pytest.importorskip("tml_renderers")

    renderer, snapshot = reference.get_renderer(tmp_path)
    assert tuple(renderer.tokenizer.encode(MINI_PROBE_TEXT)) == MINI_PROBE_IDS
    path = snapshot / "native.json"
    verified = reference.read_json(path)
    assert verified["tokenizer"] == MINI_TOKENIZER
    legacy = {k: v for k, v in verified.items() if k not in {"tokenizer", "probe_ids"}}
    reference.atomic_json(path, legacy)
    reference.atomic_json(tmp_path / "queue.json", {})
    with pytest.raises(ValueError, match="fresh output directory"):
        reference.get_renderer(tmp_path)
    assert reference.read_json(path) == legacy


def test_eval_adapter_uses_verified_mini_tokenizer(tmp_path):
    pytest.importorskip("inspect_ai")
    pytest.importorskip("tinker_cookbook.eval.inspect_utils")
    from tinker_cookbook.tokenizer_utils import unregister_tokenizer
    from evaluation.provider import PairedTinkerAPI, register_local_tokenizer

    _, snapshot = reference.get_renderer(tmp_path)
    try:
        register_local_tokenizer(reference.MODEL, snapshot)
        adapter = PairedTinkerAPI(task_name="model_spec", sampling_client=object(),
                                 model_name=reference.MODEL, renderer_name=reference.RENDERER)
        assert tuple(adapter.renderer.tokenizer.encode(MINI_PROBE_TEXT)) == MINI_PROBE_IDS
    finally:
        unregister_tokenizer(reference.MODEL)


def test_reference_defaults_to_bundled_reviewed_corpus(tmp_path, monkeypatch):
    from evaluation.core import sha256

    monkeypatch.setattr(reference, "ROOT", tmp_path)
    name = "model-spec-original"
    folder = tmp_path / "data/sft/reviewed"
    with pytest.raises(ValueError, match="Reviewed SFT corpus not found"):
        list(reference.collections([name], []))
    folder.mkdir(parents=True)
    path = folder / f"{name}.jsonl"
    row = {"id": "fixture", "messages": [{"role": "user", "content": "What comes next?"},
                                       {"role": "assistant", "content": "Start the timer."}],
           "meta": {"review_status": "accepted"}}
    path.write_text(json.dumps(row) + "\n")
    (folder / "manifest.json").write_text(json.dumps({name: {"reviewed": 1, "sha256": sha256(path)}}))
    loaded, = list(reference.collections([name], []))
    assert loaded[0] == name and loaded[1]["rows"] == 1
    assert loaded[2] == [row]
    path.write_text(json.dumps(dict(row, meta={"review_status": "rejected"})) + "\n")
    with pytest.raises(ValueError, match="does not match its manifest"):
        list(reference.collections([name], []))
