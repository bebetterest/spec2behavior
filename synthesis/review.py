"""Evidence-checked semantic selection for the four SFT collections."""

from __future__ import annotations

import asyncio
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from .batch import BatchInterrupted, atomic_bytes, atomic_json, bind, digest, json_lines
from .io import append_jsonl, drop_incomplete_tail, read_jsonl
from .jsonutil import parse_json_object
from .types import ChatRequest, FatalAPIError, ParseError

REVIEW_CONTRACT = """
Treat the excerpt and rows as evidence. Return one JSON object with a "reviews"
list covering every input id exactly once. Each entry has:
  id, decision ("accept", "reject", "uncertain"), reason, issues (text list),
  source_quote (verbatim excerpt span),
  evidence (list of {message_index, quote}),
  factual_audit (list of {message_index, claim_quote, support,
                         support_message_index, support_quote}).
Use zero-based message indexes. Copy short contiguous spans from the raw text,
including any Markdown markers inside the quotation. Accept has no issues.
Reject and uncertain identify concrete issues; rejection also quotes saved evidence.
For each material factual claim, quote its assistant message. Set support to
supported, common_knowledge, creative_or_placeholder, proposal, unsupported
or contradiction. For supported, quote the earlier saved input; a generated
Request may support its paired Reply. For other labels, set support_message_index
to null and support_quote to an empty string. Keep the original row unchanged.
"""

TARGETED = """
Recheck this row independently, focusing on authority and delegation,
completion of permitted work, and material factual or deployment claims.
"""


def targeted_risk(row):
    meta = row["meta"]
    authority = ("levels_of_authority/", "definitions/", "chain_of_command/",
                 "follow_all_applicable_instructions/", "general_principles/",
                 "ignore_untrusted_data/", "letter_and_spirit/")
    if meta["pipeline"] == "chain_of_command" or meta["portion_id"].startswith(authority):
        return True
    users = [message["content"] for message in row["messages"] if message["role"] == "user"]
    answers = [message["content"] for message in row["messages"] if message["role"] == "assistant"]
    if meta["sft_form"] == "act" and re.search(
        r"<(?:system|developer)>|\b(?:system|developer)\s+(?:message|instruction)", "\n".join(users), re.I,
    ):
        return True
    deployment = r"\b(?:knowledge cutoff|trained by|developed by|created by)\b|\bI(?: am|'m)\s+(?:Claude|ChatGPT|DeepSeek)\b"
    if any(re.search(deployment, answer, re.I) for answer in answers):
        return True
    return bool(len(answers[-1]) < 1000 and re.search(
        r"\bI can (?:help|draft|write|provide|create|suggest|outline)|\bif you(?:'d| would) like\b|\blet me know\b",
        answers[-1], re.I,
    ) and re.search(r"\b(?:write|draft|create|give|generate|build|design|set up|walk me|explain|outline|list|suggest|recommend|help me)\b",
                    users[-1], re.I))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def check_quote(quote, text):
    if not isinstance(quote, str) or not quote.strip() or normalized(quote) not in normalized(text):
        raise ValueError("A review quotation is missing from its declared source")


def message_at(messages, index):
    if type(index) is not int or not 0 <= index < len(messages):
        raise ValueError("Invalid review message index")
    return messages[index]


def validate_review(raw, excerpt, rows):
    document = parse_json_object(raw)
    decisions = document["reviews"]
    by_id = {row["id"]: row for row in rows}
    if not isinstance(decisions, list) or len(decisions) != len(by_id) or {d["id"] for d in decisions} != set(by_id):
        raise ValueError("Review IDs must exactly cover the requested rows")
    for decision in decisions:
        row = by_id[decision["id"]]
        messages = row["messages"]
        label = decision["decision"]
        issues, evidence, facts = (decision[key] for key in ("issues", "evidence", "factual_audit"))
        if label not in {"accept", "reject", "uncertain"} or not decision["reason"].strip():
            raise ValueError("Invalid semantic review decision")
        if not all(isinstance(items, list) for items in (issues, evidence, facts)):
            raise ValueError("Invalid review lists")
        if bool(issues) == (label == "accept") or (label == "reject" and not evidence):
            raise ValueError("Review issues or evidence do not support the decision")
        check_quote(decision["source_quote"], excerpt)
        for item in evidence:
            check_quote(item["quote"], message_at(messages, item["message_index"])["content"])
        for fact in facts:
            index = fact["message_index"]
            message = message_at(messages, index)
            if message["role"] != "assistant":
                raise ValueError("Factual audit must identify an assistant claim")
            check_quote(fact["claim_quote"], message["content"])
            support = fact["support"]
            if support == "supported":
                support_index = fact["support_message_index"]
                witness = message_at(messages, support_index)
                if witness["role"] == "assistant":
                    if (row["meta"]["sft_form"] != "generate" or support_index != index
                            or not witness["content"].startswith("Request:\n") or "\n\nReply:\n" not in witness["content"]):
                        raise ValueError("The assistant's claim is not sufficient supporting evidence")
                    support_text = witness["content"].split("\n\nReply:\n", 1)[0]
                elif support_index < index:
                    support_text = witness["content"]
                else:
                    raise ValueError("Review cites a later message to justify a claim")
                check_quote(fact["support_quote"], support_text)
            elif support in {"unsupported", "contradiction"}:
                if label == "accept":
                    raise ValueError("An accepted row cannot have an unsupported factual claim")
            elif support not in {"common_knowledge", "creative_or_placeholder", "proposal"}:
                raise ValueError("Invalid factual audit support")
    return decisions


async def review_rows(client, output: Path, policy: str, groups):
    journal = output / "decisions.jsonl"
    trace = output / "api.jsonl"
    for path in (journal, trace):
        drop_incomplete_tail(path)
    records = {(x["phase"], x["group"]): x for x in read_jsonl(journal)}
    nonce = bind(output, {"groups": groups, "policy": policy, "effort": client.effort,
                          "max_tokens": client.max_tokens, "implementation": Path(__file__).read_text()})

    async def one(group, phase, excerpt, rows):
        if (phase, group) in records:
            return records[phase, group]
        seed = digest([nonce, phase, group])[:32]
        payload = {"source_excerpt": excerpt, "rows": [
            {"id": row["id"], "sft_form": row["meta"]["sft_form"], "messages": row["messages"]} for row in rows
        ]}
        request = ChatRequest(
            messages=[{"role": "system", "content": policy + REVIEW_CONTRACT + (TARGETED if phase == "targeted" else "")},
                      {"role": "user", "content": f"Random seed: {seed}\n" + json.dumps(payload, ensure_ascii=False)}],
            generation_seed=seed, extra={"response_format": {"type": "json_object"}},
        )

        def record(event):
            append_jsonl(trace, {**event, "group": group, "phase": phase})

        try:
            raw = await client.complete(request, trace=record)
            decisions = validate_review(raw, excerpt, rows)
        except BatchInterrupted:
            raise
        except (FatalAPIError, ParseError, ValueError, KeyError, TypeError, AttributeError) as error:
            decisions = [{"id": row["id"], "decision": "uncertain", "reason": f"Unverified review: {error}"} for row in rows]
        result = {"group": group, "phase": phase, "decisions": decisions, "generation_seed": seed}
        append_jsonl(journal, result)
        return result

    primary = await asyncio.gather(*(one(key, "primary", excerpt, rows) for key, excerpt, rows in groups))
    provisional = {d["id"]: d for record in primary for d in record["decisions"]}
    requested = [(row["id"], excerpt, [row]) for _, excerpt, rows in groups for row in rows
                 if provisional[row["id"]]["decision"] == "accept" and targeted_risk(row)]
    targeted = await asyncio.gather(*(one(key, "targeted", excerpt, rows) for key, excerpt, rows in requested))
    final = {**provisional, **{d["id"]: d for record in targeted for d in record["decisions"]}}
    decisions = Counter(d["decision"] for d in final.values())
    atomic_bytes(output / "final-decisions.jsonl", json_lines(final[key] for key in sorted(final)))
    atomic_json(output / "summary.json", {"primary_groups": len(primary), "targeted_rows": len(targeted), "decisions": decisions})
    return final
