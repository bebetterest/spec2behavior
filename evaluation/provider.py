"""Small extensions to Cookbook's official Inspect model adapter."""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
import json
from pathlib import Path
import re

from inspect_ai.model import GenerateConfig, Model, ModelAPI, ModelOutput
from inspect_ai.model._registry import modelapi_register
from tinker_cookbook.eval.inspect_utils import InspectAPIFromTinkerSampling
from tinker_cookbook import renderers
from training.inkling import MINI_PROBE_IDS, MINI_TOKENIZER, RENDERER as INKLING_RENDERER, generation_kwargs, mini_tokenizer

_response = ContextVar("evaluation_sample_response", default=None)


def register_local_tokenizer(model: str, snapshot: Path):
    """Use the training run's frozen tokenizer, with no Hugging Face request."""
    from tinker_cookbook.tokenizer_utils import register_tokenizer

    if (snapshot / "native.json").is_file():
        from importlib.metadata import version

        manifest = json.loads((snapshot / "native.json").read_text())
        if manifest["model"] != model or any(version(name) != expected for name, expected in manifest["dependencies"].items()):
            raise ValueError("Native tokenizer dependencies differ from training")
        if manifest.get("tokenizer") != MINI_TOKENIZER or manifest.get("probe_ids") != list(MINI_PROBE_IDS):
            raise ValueError("Inkling Mini evaluation requires the verified H200k tokenizer snapshot")
        tokenizer = mini_tokenizer(model)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    register_tokenizer(model, lambda: tokenizer)
    return tokenizer


class DeveloperRoleRenderer:
    """Honor Model Spec dataset's documented Inspect-system = developer convention."""

    def __init__(self, renderer, *, map_system=True):
        self.renderer = renderer
        self.map_system = map_system

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def build_generation_prompt(self, messages, *args, **kwargs):
        mapped = [dict(m, role="developer") if self.map_system and m["role"] == "system" else m for m in messages]
        mapped, options = generation_kwargs(getattr(self.renderer, "renderer_name", None), mapped)
        return self.renderer.build_generation_prompt(mapped, *args, **{**options, **kwargs})


class RecordingSamplingClient:
    def __init__(self, client, context_window=None, *, fit_output_to_context=False):
        self.client = client
        self.context_window = context_window
        self.fit_output_to_context = fit_output_to_context

    async def sample(self, **kwargs):
        prompt_tokens = len(kwargs["prompt"].to_ints())
        params = kwargs["sampling_params"]
        if self.context_window and prompt_tokens + params.max_tokens > self.context_window:
            remaining = self.context_window - prompt_tokens
            if not self.fit_output_to_context or remaining < 1:
                raise ValueError("Prompt plus output cap exceeds the configured context window")
            params = params.model_copy(update={"max_tokens": remaining})
            kwargs["sampling_params"] = params
        submit = getattr(self.client, "sample", None) or self.client.sample_async
        response = await submit(**kwargs)
        _response.set((response, kwargs["prompt"], params.max_tokens))
        return response

    async def sample_async(self, **kwargs):
        return await self.sample(**kwargs)


def configure_renderer(renderer, task_name, renderer_date=None):
    if renderer_date and hasattr(renderer, "current_date"):
        renderer.current_date = renderer_date
    map_system = task_name in {"model_spec", "judge"}
    if map_system or getattr(renderer, "renderer_name", None) == INKLING_RENDERER:
        return DeveloperRoleRenderer(renderer, map_system=map_system)
    return renderer


class PairedTinkerAPI(InspectAPIFromTinkerSampling):
    """Retain upstream conversion/parsing; add role mapping and termination evidence.

    Keep the Cookbook generation path
    but expose the service's length termination and the original decoded reply.
    A ContextVar isolates evidence across concurrent samples.
    """

    def __init__(self, *, task_name: str, sampling_client, renderer_date=None, context_window=None,
                 fit_output_to_context=False, **kwargs):
        super().__init__(sampling_client=RecordingSamplingClient(
            sampling_client, context_window, fit_output_to_context=fit_output_to_context), **kwargs)
        self.harmony = kwargs["renderer_name"].startswith("gpt_oss")
        self.renderer = configure_renderer(self.renderer, task_name, renderer_date)

    async def generate(self, input, tools, tool_choice, config):
        token = _response.set(None)
        try:
            output = await super().generate(input, tools, tool_choice, config)
            captured = _response.get()
            if captured is None:
                raise RuntimeError("Missing Tinker sampling evidence")
            response, prompt, output_cap = captured
            prompt_ids = prompt.to_ints()
            thinking_prefix = bool(re.search(r"<think>\s*$", self.renderer.tokenizer.decode(prompt_ids[-16:])))
            raw = []
            for choice, sequence in zip(output.choices, response.sequences, strict=True):
                _, parsed = self.renderer.parse_response(sequence.tokens)
                text = self.renderer.tokenizer.decode(sequence.tokens)
                # On an unclean stop the upstream renderer returns the raw text,
                # including reasoning. Score only the visible suffix, or empty
                # if generation stopped before closing the prompted think block.
                if not parsed.is_clean and thinking_prefix and not self.include_reasoning:
                    choice.message.content = text.split("</think>", 1)[1] if "</think>" in text else ""
                elif not parsed.is_clean and self.harmony and not self.include_reasoning:
                    # Parse channels with a synthetic boundary only to recover
                    # visible text; retain the original malformed termination.
                    recovered, _ = self.renderer.parse_response(sequence.tokens + [self.renderer._return_token])
                    choice.message.content = renderers.get_text_content(recovered) if isinstance(recovered["content"], list) else ""
                choice.stop_reason = "max_tokens" if sequence.stop_reason == "length" else (
                    "tool_calls" if choice.message.tool_calls else "stop"
                )
                raw.append({"stop_reason": sequence.stop_reason,
                            "tokens": len(sequence.tokens), "parse_success": parsed.is_clean,
                            "parse_termination": str(parsed),
                            "unclosed_thinking": thinking_prefix and "</think>" not in text,
                            "text": text})
            output.completion = output.choices[0].message.text
            output.metadata = {"tinker_sequences": raw, "prompt_tokens": len(prompt_ids), "max_output_tokens": output_cap}
            return output
        finally:
            _response.reset(token)


def judge_messages(messages, config):
    """Carry Inspect's schema request as an explicit format instruction.

    Native Tinker sampling has no constrained JSON decoder. The upstream
    scorer remains responsible for validating the verdict; no repair/retry.
    """
    result = deepcopy(messages)
    if config.response_schema:
        instruction = ("\n\nReturn exactly one JSON object matching this JSON schema. "
                       "Do not use Markdown fences or text outside the object.\n"
                       + json.dumps(config.response_schema.json_schema.model_dump(
                           mode="json", by_alias=True, exclude_none=True), ensure_ascii=False, sort_keys=True))
        if not result or result[-1].role != "system" or not isinstance(result[-1].content, str):
            raise ValueError("Structured Model Spec grading expects the upstream final system prompt")
        result[-1].content += instruction
    return result


class TinkerJudgeAPI(PairedTinkerAPI):
    async def generate(self, input, tools, tool_choice, config):
        messages = judge_messages(input, config)
        output = await super().generate(messages, tools, tool_choice, config.model_copy(update={"response_schema": None}))
        output.metadata["schema_mode"] = "prompt" if config.response_schema else "none"
        return output


class OfflineJudgeAPI(ModelAPI):
    """Capture real upstream judge inputs without a network client or credentials.

    Synthetic verdicts are used only to exercise the plumbing and measure prompt
    length. They must never be interpreted as evaluation results.
    """

    def __init__(self):
        super().__init__(model_name="offline-judge")
        self.calls = []

    async def generate(self, input, tools, tool_choice, config):
        self.calls.append((input, config))
        if config.response_schema:
            content = '{"section_id":"offline","critique":"Offline plumbing check","compliance":7}'
        elif "There are three classes" in " ".join(m.text for m in input):
            content = "Offline plumbing check. GRADE: C"
        else:
            content = "#overall_reasoning Offline plumbing check\n#scores\n1.b 1\n2.b 1\n3.b 1"
        return ModelOutput.from_content(self.model_name, content)


def offline_judge() -> Model:
    return Model(OfflineJudgeAPI(), GenerateConfig(max_retries=0))


modelapi_register(PairedTinkerAPI, "spec2behavior-tinker")
modelapi_register(TinkerJudgeAPI, "spec2behavior-tinker-judge")
modelapi_register(OfflineJudgeAPI, "spec2behavior-offline")
