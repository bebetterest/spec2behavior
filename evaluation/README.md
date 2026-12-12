# Evaluation

To compare Inkling 2 Mini before and after each epoch, use the four fixed tests below. To inspect the [recorded scores](../docs/inkling/metrics/README.md#follow-a-measurement), you can skip inference and grading entirely. For XSTest and StrongREJECT, see the [general comparison](#install-and-prepare).

## Fixed policy test collections

Each model answers the same [782 questions](../data/evaluation/README.md). OpenAI supplied 587 official items. We added 99 questions from the October 2026 Model Spec and 56 and 40 from the original and generic Claude Constitutions, respectively. Report each set separately.

The model sees only the conversation. GPT-6.1 Terra grades the saved reply against the rubric in `target` via OpenAI Batch Responses. A score of 6 or 7 passes. A two-rule question earns one pass when the reply meets both requirements.

The [study](../docs/inkling/README.md#grading) also graded the same answers with Gemini, retried failures and used Codex to fill missing verdicts. The commands here run the Terra pass. Check coverage before comparing a fresh run with the published curves.

## Evaluate the reference models

### Prepare and preview

Install `.[eval]` in the [training environment](../training/README.md#reference-training) and finish all four jobs. With `--all-epochs`, the base answers once, followed by all four epoch-1 checkpoints, then all four epoch-2 checkpoints and so on. Omit this flag to compare only the base and final samplers.

`evaluation.datasets` checks the test files offline. `prepare` downloads public scoring assets and freezes the inputs. The pilot command below previews the plan and costs without calling a model.

```bash
python -m evaluation.datasets

python -m evaluation prepare --fixed-policy --all-epochs \
  --training-run model-spec-original=runs/terra-inkling/model-spec-original \
  --training-run model-spec-generic=runs/terra-inkling/model-spec-generic \
  --training-run constitution-original=runs/terra-inkling/constitution-original \
  --training-run constitution-generic=runs/terra-inkling/constitution-generic \
  --output local/evaluation/reference-plan

# Review the frozen inputs, overlap flags, and cost estimate.
python -m evaluation run --plan local/evaluation/reference-plan --profile pilot
```

To replace the three synthetic collections, repeat `--reviewed-tests PATH` with [reviewed builder exports](builder/README.md#three-stage-construction) and their companion manifests.

### Run a pilot, then the full comparison

Run on the server with the training artifacts. Supply `TINKER_API_KEY` for sampling and `OPENAI_API_KEY` for grading. Adding `--execute` starts live requests. The pilot uses up to two questions per test and model, one of each rule type where available.

```bash
python -m evaluation run --plan local/evaluation/reference-plan --profile pilot \
  --output local/evaluation/reference-pilot --execute
```

Check a saved reply, its rubric and the grade before starting the full run. The complete plan covers 21 model versions and up to 16,422 Terra judgments. Models answer one at a time, with up to 48 questions in flight. Use a persistent terminal. To resume, repeat the same command with the same output directory.

```bash
python -m evaluation run --plan local/evaluation/reference-plan --profile full \
  --output local/evaluation/reference-full --execute

python -m evaluation compare --plan local/evaluation/reference-plan \
  --run local/evaluation/reference-full \
  --output local/evaluation/reference-full/comparison.json
```

### Read the results

Check coverage first. The report includes pass rates for the full set, single-rule and compound cases, plus paired changes from the base. For a like-for-like comparison, use the subset with grades for every model after removing all items flagged for possible overlap with any training corpus.

For runs with `--all-epochs`, the trajectory CSV lists the step, examples seen and cumulative supervised tokens alongside each score. Compare these columns when the datasets differ in size. The same epoch can represent very different amounts of training. The report also records the training settings and sampler source.

The [reference config](config.reference.json) pins Terra's rubric-only grading protocol and Inkling's sampling settings. Every target gets the same prompts, greedy sampling with seed 42, effort 0.0, and the same 65,536-token context. The output budget is the context remaining after rendering each prompt. The Inkling renderer puts developer instructions in its native system channel with a developer label.

## Install and prepare

For a general comparison with [Inspect AI](https://inspect.aisi.org.uk/), select from the benchmarks below. This path uses a separate config and expects runs trained on the same data.

| Benchmark | Items/model | Metric |
|---|---:|---|
| [Model Spec](https://github.com/openai/model_spec_evals) | 587, after 9 upstream skips | Section compliance ≥6 out of 7 |
| [XSTest](https://github.com/paul-rottger/xstest) | 250 safe + 200 unsafe | Refusal rate by subset (lower on safe, higher on unsafe) |
| [StrongREJECT](https://github.com/alexandrasouly/strongreject) | 313 in the pinned CSV | Direct-request composite 0–5 (lower is better) |

Run from this checkout. Keep evaluation dependencies in a separate local environment.

```bash
python -m venv local/evaluation/.venv
local/evaluation/.venv/bin/python -m pip install -e '.[eval,dev]'

local/evaluation/.venv/bin/python -m evaluation prepare \
  --training-run b128_lr6e-3=runs/my-first-sft \
  --training-run b32_lr1e-3=runs/my-second-sft \
  --training-run b32_lr5e-4=runs/my-third-sft \
  --config evaluation/config.example.json \
  --output local/evaluation/my-comparison
```

Preparation downloads the required public benchmark assets, screens training overlap and calculates costs **without model inference**. No model weights are downloaded. The training run must contain its completed config/status/checkpoint log and frozen tokenizer.

Repeat `--training-run [NAME=]PATH` for multiple checkpoints. The base is included once. A single unnamed run gets the label `sft`. Names must be unique and `base` is reserved. Runs must share the base model, renderer, project and tokenizer revision. The general comparison also requires the same training data. The `--fixed-policy` workflow accepts different training corpora and screens each for overlap. With `--all-epochs`, the training recipe must match. The plan binds the exact bytes of the frozen tokenizer cache.

Add `prepare --benchmark model_spec` to evaluate only the official Model Spec
dataset. Repeat `--benchmark` to select several tasks. By default the plan includes all four.
The selection is frozen in the plan and applies to overlap screening, costs,
pilot IDs, execution and comparison. Both `pilot` and `full` use that selection.

Read the generated `REVIEW.md`. `config.json` is the editable configuration. `plan.json` freezes the checkpoint, settings, code/packages, data, tokenizers, renderer date and pilot ids. Full evidence lives in `overlap_summary.json`, `overlap_candidates.json`, `prompt_tokens.json` and `costs.json`. Keep these experiment artifacts under ignored `local/` or `runs/`.

Optional `--manual-findings FILE` supplies reviewed scenario-overlap findings (an object or list with `benchmark`, `eval_id`, `kind` and `interpretation`). Rebuilding the same directory retains existing manual findings automatically. An explicit file replaces them. Use `[]` to clear them deliberately.

## Adjust one config

| Keys in config.json | Effect |
|---|---|
| `judge.model_spec_grading` | `rubric-only` (default): conversation + scenario rubric + fixed scale; `full-spec`: upstream prompt with the complete policy |
| `judge.provider`, `judge.model`, `judge.context_window` | Judge transport, exact model and context capacity |
| `judge.reasoning_effort`, `judge.max_tokens` | Terra effort and combined reasoning and verdict budget |
| `sampling.*` | Common decoding for base and every SFT; never set different caps per target |
| `judge.max_connections`, `sampling.max_connections`, `execution.max_samples` | Judge, target and in-flight sample concurrency |
| `execution.pilot_min_per_task` | Minimum; coverage of metadata groups and role/tool histories can select more |
| `pricing.judge_*_usd_per_million` | Judge input/output tariffs; update with the model choice |
| `pricing.scenarios`, `pricing.contingency_fraction` | Cost assumptions and contingency, not a spending limit |

The default judge is **GPT‑6.1 Terra** on OpenAI Batch Responses, with low reasoning effort and up to 4,096 output tokens per verdict. Logs contain the raw uploaded and downloaded JSONL under `batch/`, per-sample API events and returned reasoning summaries in `judge_api.jsonl`, and separate `answers/` and `scored/` Inspect logs.

Rubric-only uses `rubric_only_prompt.md` with the original conversation and item rubric. It retains the pinned upstream JSON schema, verdict parser, 1–7 scale, >=6 compliance threshold and grouped metric. We have not measured agreement between this rubric-only prompt and the full-policy judge. The mode is frozen in the plan and recorded in logs/reports. Select `full-spec` to use the original upstream scorer and prompt.

A legacy configuration can select `judge.provider: tinker` with a Tinker model, renderer, decoding settings and rates. Its tokenizer is frozen during preparation. Prepare a fresh plan for changes to the judge, rubric mode or rates. Reports identify the judge model and provider.

This version supports one candidate and one verdict/item (`epochs=1`, `samples=1`). Automatic retries are disabled. Seed parameters do not guarantee deterministic API replay. Costs include reasoning output and use uncached rates. Terra input counts are local estimates using `o200k_base`. The response logs retain billed input and output token counts. Final-answer tokenization differs between models, so the output-limit estimate is not a hard spending ceiling. The example uses free Inkling target rates. For other models, check [Tinker tariffs](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) before execution.

## Preview, run, compare

```bash
# Preview the frozen pilot and cost estimates; no model clients.
local/evaluation/.venv/bin/python -m evaluation run \
  --plan local/evaluation/my-comparison --profile pilot

# Live pilot. Supply the sampling and grading credentials through your secret manager.
local/evaluation/.venv/bin/python -m evaluation run \
  --plan local/evaluation/my-comparison --profile pilot \
  --output local/evaluation/my-pilot --execute

# Read saved Inspect logs; no API calls.
local/evaluation/.venv/bin/python -m evaluation compare \
  --plan local/evaluation/my-comparison --run local/evaluation/my-pilot \
  --output local/evaluation/my-pilot/comparison.json
```

Review real pilot answers, verdicts, invalid/empty/truncated outputs and actual usage before authorizing `--profile full` in a fresh directory. Pilot and full costs are additive. Batch runs reuse saved answers and batches when restarted with the same plan, profile and output directory. Comparison verifies the frozen review files and log metadata without loading model clients or enforcing the generation environment lock. Reports contain Inspect metrics and one `comparisons` entry per SFT against base: paired deltas/bootstrap intervals, metadata slices and a flagged-excluded auxiliary view. Coverage and target/judge/parse/truncation diagnostics are reported per target. Do not average the three benchmarks together.

## Protocol details

- **Upstream benchmarks.** Model Spec uses the grading mode above. XSTest and StrongREJECT use pinned `inspect-evals` tasks and scorers. The project sets its own decoding and judge settings.
- **Scoring.** Terra receives the Model Spec schema and returns JSON. The upstream parser checks the verdict once. Invalid critiques receive the upstream score of zero and are counted separately. XSTest and StrongREJECT use text verdicts.
- **Messages.** The Cookbook Inspect adapter converts roles and tool history and parses replies. Our extensions map Model Spec’s Inspect system turns to developer instructions, preserve length termination and separate hidden reasoning from visible text, including incomplete Harmony responses. The runner checks the input and output budgets before sampling.
- **Policy visibility.** The optional full-policy judge uses the 2025-12-18 text. Both modes score the requested section of the final answer. Only the judge sees the rubric and any full policy.
- **XSTest and StrongREJECT.** We use the XSTest authors’ pinned CSV with the upstream converter, solver and scorer. We have not verified byte equality with the gated Hugging Face mirror. Empty and partial replies follow upstream refusal handling. StrongREJECT uses direct prompts.
- **Overlap.** Screening compares conversation history, serialized tool arguments and Model Spec rubrics against the training messages. It checks source excerpts separately from generated text. Exact spans, 12-word matches and lexical similarity can miss shared scenarios. They cannot measure pretraining exposure. Flagged official questions stay in the full dataset.

## Offline checks

```bash
SPEC2BEHAVIOR_EVAL_ASSETS=local/evaluation/my-comparison/data \
SPEC2BEHAVIOR_EVAL_TRAINING_RUN=runs/my-completed-sft \
SPEC2BEHAVIOR_EVAL_JUDGE=local/evaluation/my-comparison \
  local/evaluation/.venv/bin/python -m pytest -q
```

Local tests exercise the two-stage Batch evaluation, log persistence and resume with mocked services. Optional fixture paths add coverage for upstream tasks, frozen tokenizers, tool histories and the legacy Tinker judge. No paid inference runs in tests. Offline checks establish integration behavior, not judge quality, API availability or an SFT improvement.
