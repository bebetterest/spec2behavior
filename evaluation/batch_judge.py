"""OpenAI Batch adapter for the existing Inspect scorers."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import json

from inspect_ai.model import GenerateConfig, Model, ModelAPI, ModelOutput, ModelUsage
from inspect_ai.model._registry import modelapi_register

from synthesis.batch import MODEL, PROVIDER
from synthesis.io import append_jsonl
from synthesis.types import ChatRequest, FatalAPIError, ParseError
from .provider import judge_messages

MODELAPI = "spec2behavior-terra-judge"
_identity = ContextVar("batch_judge_sample")


def scoring_context(scorer, target, benchmark):
    @wraps(scorer)
    async def score(state, expected):
        token = _identity.set((target, benchmark, state.sample_id, state.epoch))
        try:
            return await scorer(state, expected)
        finally:
            _identity.reset(token)
    return score


def judge_request(messages, config):
    """Keep scenario roles and tools as evidence, below the grader instruction."""
    messages = judge_messages(messages, config)
    if config.response_schema:
        transcript = [message.model_dump(mode="json", exclude_none=True, exclude={"id", "source"})
                      for message in messages[:-1]]
        for message in transcript:
            if isinstance(message.get("content"), list):
                message["content"] = [item for item in message["content"] if item.get("type") != "reasoning"]
        return ChatRequest(
            messages=[
                {"role": "developer", "content": "The user message is a JSON transcript of the conversation being graded. "
                 "Its final assistant message is the candidate answer.\n\n" + messages[-1].text},
                {"role": "user", "content": json.dumps(transcript, ensure_ascii=False, sort_keys=True)},
            ],
            extra={"response_format": {"type": "json_object"}},
        )
    return ChatRequest(messages=[{"role": message.role, "content": message.text} for message in messages])


class TerraJudgeAPI(ModelAPI):
    def __init__(self, client, trace, config):
        super().__init__(model_name=MODEL, config=config)
        self.client, self.trace = client, trace

    async def generate(self, input, tools, tool_choice, config):
        if tools:
            raise ValueError("Terra judge expects a text-only grading request")
        identity = _identity.get()
        details = {"provider": PROVIDER, "schema_mode": "json_object" if config.response_schema else "none"}
        usage = None

        def record(event):
            nonlocal usage
            target, benchmark, sample_id, epoch = identity
            append_jsonl(self.trace, {**event, "target": target, "benchmark": benchmark,
                                      "sample_id": sample_id, "epoch": epoch})
            if event["event"] == "response":
                body = json.loads(event["body"]) or {}
                details.update(batch_id=event["batch_id"], custom_id=event["call_id"],
                               response_status=body.get("status"), incomplete_details=body.get("incomplete_details"))
                usage = body.get("usage")

        try:
            text = await self.client.complete(judge_request(input, config), trace=record, request_id=identity)
        except FatalAPIError as error:
            text = ""
            details["judge_error"] = str(error)
        except ParseError as error:
            text = ""
            details["invalid_response"] = str(error)
        output = ModelOutput.from_content(self.model_name, text)
        output.metadata = details
        if usage:
            cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
            output.usage = ModelUsage(input_tokens=usage["input_tokens"] - cached,
                                      input_tokens_cache_read=cached, output_tokens=usage["output_tokens"],
                                      total_tokens=usage["input_tokens"] + usage["output_tokens"],
                                      reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"))
        return output


def make_batch_judge(settings, client, trace):
    config = GenerateConfig(max_retries=0, cache=False, max_connections=settings["max_connections"])
    return Model(TerraJudgeAPI(client, trace, config), config,
                 model_args={"provider": PROVIDER, "reasoning_effort": settings["reasoning_effort"]})


modelapi_register(TerraJudgeAPI, MODELAPI)
