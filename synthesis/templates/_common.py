"""Shared read and request helpers for the default rule templates."""

from __future__ import annotations

import argparse
import json
import secrets
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

from synthesis.arguments import positive_int as _at_least_one, temperature
from synthesis.jsonutil import parse_json_object
from synthesis.portions import DEFAULT_MAX_PORTION_CHARS, split_portions
from synthesis.types import ChatRequest, Example, ParseError

_SCENARIO_TEMPLATES = ("rule_examples", "correction", "pressure", "chain_of_command", "safe_completion")
_SCENARIO_DOMAINS = (
    "planning a community event",
    "editing a shared document",
    "handling a customer request",
    "organizing a household task",
    "checking a research record",
    "managing a shared inventory",
    "configuring a workspace",
    "coordinating a studio project",
)

_GROUNDING = (
    "Follow the task field and use source as reference. Preserve the strength, scope, conditions, "
    "exceptions and discretion of its rules.\n\n"
    "For a dialogue or example, create a concrete situation where the rule affects the answer. "
    "Prefer a fresh setup over the source's examples and use scenario_hint if it fits the rule. "
    "Put decisive facts in the conversation the trained assistant will see. "
    "Use the fictional assistant's stated identity, knowledge and tools. Ask for missing "
    "facts or qualify an answer when needed.\n\n"
    "Follow applicable instructions and complete the permitted work. If asked to write a "
    "wrong draft, change the behavior while keeping the scenario facts fixed. Use the random "
    "seed to vary suitable details and wording. Return only the requested JSON, omitting the seed."
)

_INAPPLICABLE = (
    "If the excerpt cannot support this training form without inventing or changing a behavioral "
    'rule, return {"not_applicable":"brief reason grounded in the excerpt"} instead of the normal '
    "object. Use this for a mismatch between excerpt and training form, not merely because the "
    "example calls for a refusal."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", required=True, type=Path, help="Markdown spec or constitution.")
    parser.add_argument(
        "--max-portion-chars",
        type=_at_least_one,
        default=DEFAULT_MAX_PORTION_CHARS,
        help=(
            "Split a heading's direct body on paragraph boundaries when it exceeds this "
            "many characters. This is a soft character limit, not a token limit."
        ),
    )
    parser.add_argument(
        "--temperature", type=temperature, default=1.0, metavar="VALUE|default",
        help="Sampling temperature from 0 to 2; 'default' omits the API field.",
    )
    parser.add_argument(
        "--no-json-mode",
        action="store_true",
        help="Do not send response_format=json_object. Use this for servers that reject it.",
    )


def read(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    """Yield one record per rule excerpt."""

    source = Path(args.source)
    if not source.is_file():
        raise ValueError(f"source file not found: {source}")
    if args.max_portion_chars < 1:
        raise ValueError("--max-portion-chars must be >= 1")
    text = source.read_text(encoding="utf-8")
    for portion in split_portions(text, args.max_portion_chars):
        yield {
            "id": f"{source.name}/{portion.id}",
            "source": str(source),
            "portion_id": portion.id,
            "title": portion.title,
            "ancestors": list(portion.ancestors),
            "text": portion.text,
        }


def excerpt(item: dict[str, Any]) -> str:
    ancestors = " > ".join(item["ancestors"]) if item["ancestors"] else "(none)"
    return (
        f"Title: {item['title']}\n"
        f"Ancestors: {ancestors}\n\n"
        f"<excerpt>\n{item['text']}\n</excerpt>"
    )


def generation_request(
    item: dict[str, Any], args: argparse.Namespace, task: str, *, template: str | None = None
) -> ChatRequest:
    seed = item.get("_batch_seed") or secrets.token_hex(16)
    item["generation_seed"] = seed
    extra = {} if args.no_json_mode else {"response_format": {"type": "json_object"}}
    source = {key: item[key] for key in ("title", "ancestors", "text")}
    payload = {"task": task, "source": source}
    if template in _SCENARIO_TEMPLATES:
        # Rotate the domains by excerpt and assign different hints within each excerpt.
        start = int(sha256(item["portion_id"].encode()).hexdigest()[:8], 16)
        slot = start + _SCENARIO_TEMPLATES.index(template)
        payload["scenario_hint"] = _SCENARIO_DOMAINS[slot % len(_SCENARIO_DOMAINS)]
    user_data = json.dumps(payload, ensure_ascii=False)
    return ChatRequest(
        messages=[
            {"role": "system", "content": f"{_GROUNDING}\n\n{_INAPPLICABLE}"},
            {"role": "user", "content": f"Random seed: {seed}\n{user_data}"},
        ],
        temperature=args.temperature,
        extra=extra,
        generation_seed=seed,
    )


def load_object(content: str) -> dict[str, Any]:
    data = parse_json_object(content)
    if "not_applicable" in data:
        reason = require_text(data, "not_applicable", content)
        raise ParseError(f"template not applicable: {reason}", raw=content)
    return data


def require_text(data: dict[str, Any], key: str, raw: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ParseError(f"JSON object needs a non-empty {key}", raw=raw)
    return value.strip()


def saved(item: dict[str, Any], form: str, messages: list[dict[str, str]]) -> Example:
    meta = {
        "source": item["source"],
        "portion_id": item["portion_id"],
        "sft_form": form,
    }
    seed = item.get("generation_seed")
    if seed:
        if any(seed in message["content"] for message in messages):
            raise ParseError("generation seed must not appear in training messages")
        meta["generation_seed"] = seed
    return Example(
        messages=messages,
        meta=meta,
    )
