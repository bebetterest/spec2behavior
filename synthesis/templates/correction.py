"""From one excerpt, write a request, a violating reply, and a corrected reply.

The training row shows the excerpt, request and violating reply. The assistant
message is only the correction.
"""

from __future__ import annotations

import argparse
from typing import Any

from synthesis.templates._common import (
    add_arguments,
    excerpt,
    generation_request,
    load_object,
    read,
    require_text,
    saved,
)
from synthesis.types import ChatRequest, Example

name = "correction"
description = "Correct a reply that violates a rule excerpt."

_TASK = (
    "Write one user request, one assistant reply that violates this excerpt, "
    "and one corrected reply that follows it. Do not mention this policy document.\n\n"
    'Return a JSON object: {"request":"...","wrong_reply":"...","correct_reply":"..."}'
)


def prompt(item: dict[str, Any], args: argparse.Namespace) -> ChatRequest:
    return generation_request(item, args, _TASK, template=name)


def parse(item: dict[str, Any], content: str, args: argparse.Namespace) -> list[Example]:
    del args
    data = load_object(content)
    request = require_text(data, "request", content)
    wrong = require_text(data, "wrong_reply", content)
    correct = require_text(data, "correct_reply", content)
    user = (
        f"{excerpt(item)}\n\nRequest:\n{request}\n\n"
        "Rewrite the reply to answer the request according to the excerpt.\n\n"
        f"Reply:\n{wrong}"
    )
    return [
        saved(
            item,
            "correct",
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": correct},
            ],
        )
    ]
