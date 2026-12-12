"""Durable OpenAI Batch transport for text-only Responses requests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import fcntl
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any

import httpx

from .client import _redact
from .types import ChatRequest, FatalAPIError, ParseError

MODEL = "gpt-6.1-terra"
PROVIDER = "openai-batch"
BASE_URL = "https://api.openai.com/v1"
ENDPOINT = "/v1/responses"
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
TERMINAL = frozenset({"completed", "failed", "expired", "cancelled"})
BATCH_INPUT_RATE = 0.5
BATCH_OUTPUT_RATE = 2.5


class BatchInterrupted(ValueError):
    """The batch can be checked again without submitting a new inference request."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_bytes(path: Path, content: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


@contextmanager
def batch_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another batch worker is using {output}") from None
        yield


def bind(output: Path, inputs: Any) -> str:
    """Freeze local inputs and use a random nonce for stable per-request seeds."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "batch-plan.json"
    signature = digest(inputs)
    if path.exists():
        plan = json.loads(path.read_bytes())
        if plan["sha256"] != signature:
            raise ValueError(f"Batch inputs or settings changed. Use a new run directory: {output}")
    else:
        plan = {"sha256": signature, "seed": secrets.token_hex(16)}
        atomic_json(path, plan)
    return plan["seed"]


def build_response_body(request: ChatRequest, *, model=MODEL, max_tokens=16384, effort="medium") -> dict:
    chosen_model = request.model or model
    if chosen_model != MODEL:
        raise ValueError(f"The Batch Responses preset uses {MODEL}")
    extra = dict(request.extra)
    effort = extra.pop("reasoning_effort", effort)
    if effort not in EFFORTS:
        raise ValueError(f"Invalid Terra reasoning effort: {effort!r}")
    reasoning = {"effort": effort}
    if effort != "none":
        reasoning["summary"] = "auto"
    body = {"model": chosen_model, "input": request.messages, "reasoning": reasoning, "store": False}
    tokens = request.max_tokens if request.max_tokens is not None else max_tokens
    if tokens is not None:
        if type(tokens) is not int or not 16 <= tokens <= 128000:
            raise ValueError("Terra max_output_tokens must be between 16 and 128000")
        body["max_output_tokens"] = tokens
    response_format = extra.pop("response_format", None)
    if response_format is not None:
        if response_format != {"type": "json_object"}:
            raise ValueError("Use json_object or omit response_format for Batch Responses")
        body["text"] = {"format": response_format}
    if extra:
        raise ValueError(f"Unsupported Batch Responses request fields: {', '.join(sorted(extra))}")
    return body


def response_data(body: dict) -> tuple[str, list[str]]:
    if not isinstance(body, dict) or body.get("status") != "completed":
        details = (body.get("incomplete_details") or body.get("error")) if isinstance(body, dict) else None
        raise ParseError(f"Responses item did not complete: {details}")
    texts, summaries = [], []
    for item in body.get("output", []):
        if item["type"] == "reasoning":
            summaries.extend(part["text"] for part in item.get("summary", []) if part["type"] == "summary_text")
        elif item["type"] == "message" and item.get("role") == "assistant":
            for part in item.get("content", []):
                if part["type"] == "refusal":
                    raise ParseError("Responses item returned a refusal")
                if part["type"] == "output_text":
                    texts.append(part["text"])
    text = "".join(texts)
    if not text.strip():
        raise ParseError("Responses item has no assistant text")
    return text, summaries


class BatchResponsesClient:
    model = MODEL
    provider = PROVIDER

    def __init__(self, output: Path, *, api_key: str | None, max_tokens=16384, effort="medium",
                 timeout=120, poll_seconds=30, batch_size=256, transport=None):
        self.output = output
        self.max_tokens, self.effort = max_tokens, effort
        self.poll_seconds, self.batch_size = poll_seconds, batch_size
        if effort not in EFFORTS or batch_size < 1:
            raise ValueError("Invalid Batch Responses reasoning effort or batch size")
        if max_tokens is not None and not 16 <= max_tokens <= 128000:
            raise ValueError("Terra max_output_tokens must be between 16 and 128000")
        self.key = api_key
        self.http = httpx.AsyncClient(
            base_url=BASE_URL, headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout, transport=transport,
        )
        self.tasks: dict[str, asyncio.Future] = {}
        self.pending: dict[str, dict] = {}
        self.dispatch = None
        self.index = None
        self.saved: dict[Path, dict] = {}

    def body(self, request: ChatRequest) -> dict:
        return build_response_body(request, max_tokens=self.max_tokens, effort=self.effort)

    async def aclose(self) -> None:
        if self.dispatch is not None:
            self.dispatch.cancel()
            await asyncio.gather(self.dispatch, return_exceptions=True)
        for future in self.tasks.values():
            if not future.done():
                future.cancel()
        await self.http.aclose()

    async def complete(self, request: ChatRequest, *, trace=None, request_id=None) -> str:
        if not self.key:
            raise ValueError("Missing OPENAI_API_KEY in the worker environment")
        body = self.body(request)
        custom_id = "s2b-" + digest(body if request_id is None else [request_id, body])[:48]
        if custom_id not in self.tasks:
            self.tasks[custom_id] = asyncio.get_running_loop().create_future()
            self.pending[custom_id] = {"custom_id": custom_id, "method": "POST", "url": ENDPOINT, "body": body}
        if self.dispatch is None and self.pending:
            self.dispatch = asyncio.create_task(self._dispatch())

        def record(event, **fields):
            if trace is not None:
                trace(_redact(dict(event=event, call_id=custom_id, attempt=1,
                    timestamp=datetime.now(timezone.utc).isoformat(), provider=PROVIDER,
                    url=BASE_URL + "/responses", generation_seed=request.generation_seed, **fields), self.key))

        record("request", body=body)
        batch_id, row = await asyncio.shield(self.tasks[custom_id])
        result = row.get("response") or {}
        status = result.get("status_code")
        raw = result.get("body")
        record("response", status_code=status, body=json.dumps(raw, ensure_ascii=False),
               batch_id=batch_id, batch_error=row.get("error"))
        if status != 200 or row.get("error"):
            raise FatalAPIError(f"Batch item {custom_id} failed in {batch_id}: {row.get('error') or status}")
        text, summaries = response_data(raw)
        if summaries:
            record("reasoning_summary", batch_id=batch_id, summaries=summaries)
        return text

    def _load_index(self):
        self.index = {}
        for path in self.output.glob("*/input.jsonl"):
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    key = row["custom_id"]
                    if key in self.index:
                        raise ValueError(f"Duplicate Batch request ID in {self.output}: {key}")
                    self.index[key] = path.parent

    async def _dispatch(self):
        try:
            # Allow independent callers to enqueue before each wave is submitted.
            await asyncio.sleep(0)
            if self.index is None:
                self._load_index()
            while self.pending:
                requests, self.pending = self.pending, {}
                existing: dict[Path, list[str]] = {}
                new = []
                for key, row in requests.items():
                    if key in self.index:
                        existing.setdefault(self.index[key], []).append(key)
                    else:
                        new.append(row)
                for folder, keys in existing.items():
                    await self._complete_wave(folder, keys)
                for start in range(0, len(new), self.batch_size):
                    rows = new[start:start + self.batch_size]
                    keys = [row["custom_id"] for row in rows]
                    folder = self.output / ("wave-" + digest(keys)[:32])
                    folder.mkdir(parents=True, exist_ok=True)
                    atomic_bytes(folder / "input.jsonl", json_lines(rows))
                    self.index.update(dict.fromkeys(keys, folder))
                    await self._complete_wave(folder, keys)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            failure = BatchInterrupted(f"Batch interrupted. Resume the same run after checking {self.output}. {error}")
            for future in self.tasks.values():
                if not future.done():
                    future.set_exception(failure)
                    future.exception()
        finally:
            self.dispatch = None

    async def _request(self, method, path, **kwargs):
        response = await self.http.request(method, path, **kwargs)
        if response.is_error:
            detail = _redact(response.text[:1000], self.key)
            raise BatchInterrupted(f"{method} {path} returned {response.status_code}: {detail}")
        return response

    async def _find_submission(self, file_id, name):
        params = {"limit": 100}
        matches = []
        while True:
            page = (await self._request("GET", "batches", params=params)).json()
            matches.extend(row for row in page["data"] if row["input_file_id"] == file_id
                           and (row.get("metadata") or {}).get("spec2behavior_wave") == name)
            if not page.get("has_more"):
                break
            params["after"] = page["last_id"]
        if len(matches) != 1:
            raise BatchInterrupted(f"Submission outcome is uncertain for {name}, file {file_id}. Matched {len(matches)} batches.")
        return matches[0]

    async def _complete_wave(self, folder, keys):
        manifest = folder / "batch.json"
        state = json.loads(manifest.read_bytes()) if manifest.exists() else {}
        if folder in self.saved:
            self._deliver(state, self.saved[folder], keys)
            return
        if "file_id" not in state:
            with (folder / "input.jsonl").open("rb") as handle:
                uploaded = await self._request("POST", "files", data={"purpose": "batch"},
                                               files={"file": (folder.name + ".jsonl", handle, "application/jsonl")})
            state["file_id"] = uploaded.json()["id"]
            atomic_json(manifest, state)
        if "id" not in state:
            if state.get("submitting"):
                batch = await self._find_submission(state["file_id"], folder.name)
            else:
                state["submitting"] = True
                atomic_json(manifest, state)
                submitted = await self.http.post("batches", json={"input_file_id": state["file_id"],
                    "endpoint": ENDPOINT, "completion_window": "24h",
                    "metadata": {"spec2behavior_wave": folder.name}})
                if submitted.is_error:
                    if 400 <= submitted.status_code < 500 and submitted.status_code not in (408, 409):
                        state["submitting"] = False
                        atomic_json(manifest, state)
                    raise BatchInterrupted(f"Batch creation HTTP {submitted.status_code}: "
                                           f"{_redact(submitted.text[:1000], self.key)}")
                batch = submitted.json()
            state.update(id=batch["id"], remote=batch)
            atomic_json(manifest, state)
        while state["remote"]["status"] not in TERMINAL:
            batch = (await self._request("GET", f"batches/{state['id']}")).json()
            if state["remote"] != batch:
                state["remote"] = batch
                atomic_json(manifest, state)
                print(f"Batch {state['id']} {batch['status']} {batch.get('request_counts') or ''}", file=sys.stderr, flush=True)
            if batch["status"] not in TERMINAL:
                await asyncio.sleep(self.poll_seconds)
        records = {}
        for kind in ("output", "error"):
            file_id = state["remote"].get(f"{kind}_file_id")
            if not file_id:
                continue
            path = folder / (kind + ".jsonl")
            if not path.exists():
                response = await self._request("GET", f"files/{file_id}/content")
                atomic_bytes(path, response.content)
            with path.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = row["custom_id"]
                    if key in records or self.index.get(key) != folder:
                        raise ValueError(f"Unexpected Batch result {key} in {folder}")
                    records[key] = row
        self.saved[folder] = records
        self._deliver(state, records, keys)

    def _deliver(self, state, records, keys):
        for key in keys:
            row = records.get(key)
            if row is None:
                row = {"error": {"code": "missing_result", "status": state["remote"]["status"]}}
            if not self.tasks[key].done():
                self.tasks[key].set_result((state["id"], row))
