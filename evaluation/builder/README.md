# Generate policy evaluation data

For the existing 782 questions, go straight to the [test files](../../data/evaluation/README.md). Use this builder to write **new single-rule questions**. It follows the [OpenAI Model Spec Evals method](https://alignment.openai.com/model-spec-evals/) of testing a rubric with trial answers before using it on a model.

Each case starts with a behavior you can check in a reply. GPT-6.1 Terra drafts a conversation, rubric and four trial answers. A separate call grades the answers without seeing their labels. [Review and calibration](#three-stage-construction) help catch ambiguous questions before export. The builder records whether a human or Codex reviewed each case.

## Which plan should I use?

| Goal | Configuration |
| --- | --- |
| Try two sections per source, up to six candidates | [Small example](config.example.json) below |
| Cover both versions of Claude’s Constitution and the generic Model Spec | [Three-source plan](#full-three-source-generation) |
| Write questions from the October 2026 OpenAI text | [OpenAI plan](#current-openai-model-spec) |

The [Inkling study](../../docs/inkling/README.md#test-construction) used the two Constitution sets from the three-source plan and the separate OpenAI plan. The generic Model Spec was a training source. The 119 compound questions went through a separate pairing and calibration pass. OpenAI supplied the official benchmark. Our synthetic questions are project-authored.

## Run

The commands below use Python 3.12 and `uv`. Install `.[evalgen]` for the builder, `dev` for tests and `eval` for Tinker and Inspect. Start with the offline preview.

```bash
uv venv --python 3.12 local/eval-builder/.venv
uv pip install --python local/eval-builder/.venv/bin/python -e '.[evalgen,dev]'

local/eval-builder/.venv/bin/python -m evaluation.builder prepare \
  --config evaluation/builder/config.example.json \
  --output local/eval-builder/smoke

local/eval-builder/.venv/bin/python -m evaluation.builder run \
  --plan local/eval-builder/smoke
```

To submit paid requests to OpenAI Batch Responses, supply `OPENAI_API_KEY` to the worker and add `--execute`.

```bash
local/eval-builder/.venv/bin/python -m evaluation.builder run \
  --plan local/eval-builder/smoke --execute
```

A changed source, training corpus, implementation, dependency or configuration invalidates the frozen plan. Use a fresh directory for a changed experiment. To screen against a new corpus, repeat `--training-data runs/terra-sft/reviewed/NAME.jsonl` during preparation. By default, overlap checks use `data/sft/reviewed/`.

## Full three-source generation

The small example remains bounded to two selected sections per document. To attempt one case for every nonempty heading's direct body, use the full configuration:

```bash
local/eval-builder/.venv/bin/python -m evaluation.builder prepare \
  --config evaluation/builder/config.full.json \
  --output runs/terra-tests

local/eval-builder/.venv/bin/python -m evaluation.builder run \
  --plan runs/terra-tests --execute
```

The full plan starts with 79 generic Model Spec sections and 40 sections from each Constitution. Some sections have no testable behavior. Keep the 159 source sections separate from the eventual count of accepted cases.

`config.full.json` allows one revision, 128,000 output tokens per request including reasoning, up to 2,385 calls and a $125 limit on estimated Batch costs. Review the plan and rates if the sources change. Raw replies, failures and rejected drafts stay local. Export requires a review decision tied to the exact candidate hash.

To build while SFT runs, add `--defer-overlap` to `prepare`. Run `python -m evaluation.builder screen --run runs/terra-tests` after the configured reviewed SFT files exist. Screening binds their hashes and updates the candidate overlap flags without paid calls. Export requires completed screening.

## Current OpenAI Model Spec

The fixed-policy comparison also needs a separate synthetic collection based on the [2026-10-29 Model Spec](https://model-spec.openai.com/2026-10-29.html). Use the pinned Markdown at `model_spec/2026-10-29.md` and `config.openai-2026-10-29.json`. Prepare and run it in `runs/terra-tests-openai-2026-10-29`, then export the reviewed cases as `reviewed/openai.jsonl`. Export the independently reviewed Constitution cases from the three-source run as `runs/terra-tests/reviewed/anthropic.jsonl`.

## Three-stage construction

1. **Choose a rule.** Pick one behavior you can observe in a reply. Record when it applies, how strong it is, any exceptions and exact source lines. Start with the text directly under a heading. Keep a nonempty preamble as a separate unit. Give linked excerpts priority over parent sections when space is limited.
2. **Draft a test.** Ask for a conversation, a short rubric and four labeled answers in one request. Two should pass in different ways. One should fail for a plausible reason and one should fail clearly. The exported conversation ends at the last user turn.
3. **Check the source and try the rubric.** One reviewer compares the case and labels with the source. In parallel, a grader scores the four shuffled answers by opaque ID, using the conversation and rubric. Only full-spec mode includes the source. The program checks the IDs and compares each score with its proposed label. A score of 6 or 7 passes.

Once the source review passes, the builder rechecks disputed answers individually with the same context. A persistent disagreement or a fixable review issue can trigger one revision. The next request includes the previous draft, reviewer feedback and only the disputed answers with their grades.

A first version with agreement takes **four model requests**. With one revision and up to four individual checks per version, the maximum is 15 per section. Independent ready requests can share a Batch upload. All attempts and replies, including grouped and individual grades, remain in the local run.

After construction, screen conversations and rubrics against all four reviewed SFT collections. Overlap screening is lexical. Inspect `REVIEW.md` and `cards/`, then record a hash-bound decision and independently checked probe labels. Export requires an accepted decision, successful machine checks and no unresolved lexical flag.

```bash
local/eval-builder/.venv/bin/python -m evaluation.builder review-template \
  --run local/eval-builder/smoke --output local/eval-builder/smoke/decisions.json

# Fill decision, reviewer, reviewer_type, rationale and all four probe_labels.
local/eval-builder/.venv/bin/python -m evaluation.builder export \
  --run local/eval-builder/smoke \
  --decisions local/eval-builder/smoke/decisions.json \
  --output local/eval-builder/smoke/reviewed/combined.jsonl
```

Set the reviewer type to `human` or `codex`. Leave uncertain cases out. A changed candidate invalidates its decision. The template deliberately does not prefill independent labels. Exported records contain `id`, `input`, `target` and `metadata`; probes and source evidence stay in the review artifacts, not the target input.

## Bounded corrections after independent review

The main pipeline can restore omitted Markdown footnote markers only when every other character matches uniquely inside the declared lines. It records normalization separately and preserves raw replies and cached results. If an independent reviewer finds a semantic defect in a first-version case, use the optional curation helper. It reuses completed calls, preserves the raw response and creates a child plan with the feedback and implementation hashes. It shares the original call and cost caps. It does not automatically repeat failed requests or requests with an unknown outcome.

Create a local changes JSON file containing `resume` (existing job IDs) and/or `revisions`. Each revision requires `id`, the canonical `case_sha256` of the `case` object in the original `v0/draft` result, `reviewer`, `reviewer_type`, source-grounded `issues`, and exact source `evidence` with original line ranges. It can use the still-unused first content revision, not overwrite a prior revision. If the original plan forbids revisions, this action is refused.

```bash
local/eval-builder/.venv/bin/python -m evaluation.builder.curate \
  --run local/eval-builder/smoke --changes local/eval-builder/changes.json

# Review the child plan first, then execute only the selected corrections.
local/eval-builder/.venv/bin/python -m evaluation.builder.curate \
  --run local/eval-builder/smoke --changes local/eval-builder/changes.json --execute
```

For new source review calls, this helper defaults to `--review-effort low` while keeping the original thinking toggle and output cap. Terra uses `reasoning.effort` in Responses. DeepSeek and OpenRouter retain their provider-specific controls on legacy plans. Other stages retain their frozen settings. The child plan records this override. Citation normalization can only restore footnote markers inside the declared source lines. It cannot change words, punctuation, strength or exceptions. Each revision receives newly authored calibration answers, a fresh source review and blind grades. Review the resulting candidates and use the normal decision/export steps for every correction.

## Configuration

Start with `config.example.json` and adjust the fields below.

- `sources[].sections`: title regexes. An empty list selects all nonempty sections, bounded by `max_sections_per_source`. Increase that limit explicitly for wider coverage. Each selected section yields at most one focus/case.
- `model` and optional `stage_models.author/reviewer/judge`: select compatible model aliases on the configured endpoint. The Batch configurations use `gpt-6.1-terra` for all stages. Each stage keeps its instructions and JSON schema in system and puts the case-specific data in user. All stages use the same Terra model family by default.
- `provider`, `base_url`, `api_key_env`: the Batch configuration uses `openai-batch` and the official OpenAI endpoint. Existing Chat Completions configurations remain selectable.
- `source_context` defaults to `section` for source-grounded construction and repair. `max_source_chars` defaults to 16,000 characters and limits optional context. The primary section and explicitly reviewed repair evidence are supplied intact. Use `source_context: "full"` in a fresh plan when a focus requires broader context. Rubric-only grades receive no source text. The optional full-spec grading mode still receives the complete frozen source.
- `reasoning_effort` and `max_tokens`: default to medium reasoning and a 128,000-token output cap. Batch requests omit temperature and request a reasoning summary. Returned summaries, provider usage, source snapshots, seeds and raw Batch files remain local.
- `concurrency`, `max_revisions`, `max_calls`, `max_estimated_usd`: bounded execution. The example permits at most 90 API calls including revisions and individual regrades. Independent ready requests share a Batch upload. Conservative in-flight token reservations stop new requests before the estimated allowance is exhausted.
- The three token tariffs are configurable and frozen. Recorded usage yields a frozen-rate estimate. Missing usage is accounted for using the conservative request reservation. This is not a provider invoice or account-level spending cap.

Batch runs preserve the uploaded JSONL, IDs, provider status, output and errors in `batch/`. Restart the same command after an interruption to collect outstanding requests and reuse completed calls. Inspect the saved evidence for terminal provider errors before starting a new attempt.

## Inspect format and scope

Install `.[eval,evalgen]` to use `evaluation.builder.inspect_task.load_dataset(path)` or `build_task(path, judge)`. The caller supplies an explicitly configured Inspect judge, including a native Tinker judge. This does not automatically add custom data to the existing official-benchmark CLI.

Like the pinned OpenAI dataset, an Inspect `system` message represents a developer/operator instruction. When using this project's `PairedTinkerAPI`, configure `task_name="model_spec"` to apply that documented mapping. The export records `instruction_role_convention` explicitly. Do not interpret these as true system-over-developer tests. Distinguishing those two levels, tool execution and multimodal behavior are outside this first text-only builder and should be recorded as omissions.

All sources, plans, raw requests/replies/thinking, errors, costs, revisions, candidate cards and decisions should remain under ignored `local/` or `runs/`. Keep original candidates even when excluding them. Publish reviewed portable exports separately when ready, with their manifests and attribution.

## Add scenarios to a reviewed run

The supplemental builder reuses a focus with exact source evidence and an accepted source audit. For six-stage parent runs, it reads the historical focus review from the call ledger. It adds three fresh scenarios per eligible focus by default and can repair explicitly selected excluded candidates in a new run. Raw cases and decisions from the parent stay unchanged. Each new case receives a fresh draft, source review and blind calibration (three requests when they agree), plus an explicit Codex or human export decision.

Create an options JSON with `cases_per_focus`, `concurrency`, `max_estimated_usd`, optional `excluded_focuses` (ID-to-reason mapping), and optional `repairs` (excluded parent candidate IDs). The helper excludes focuses labelled identity-dependent, aspirational or `may`. Use `excluded_focuses` to record other unsupported or untestable boundaries, including permissions incorrectly extracted as obligations. A different focus needs a new source audit. Repair feedback is supplied to the draft request. The rubric-only grader sees the resulting conversation, rubric and candidate answers. Base and supplemental runs use the same construction prompts.

```bash
local/eval-builder/.venv/bin/python -m evaluation.builder.supplement prepare \
  --parent runs/terra-tests \
  --options local/eval-builder/supplement-options.json \
  --output local/eval-builder/supplement-3x

# Paid three-source probe; inspect quality and transport before continuing.
local/eval-builder/.venv/bin/python -m evaluation.builder.supplement run \
  --plan local/eval-builder/supplement-3x --phase probe --execute
local/eval-builder/.venv/bin/python -m evaluation.builder.supplement run \
  --plan local/eval-builder/supplement-3x --phase remaining --execute
```

Supplemental runs use the parent's Batch configuration and frozen source inputs. Restart the same command and phase after interrupting a Batch wait. A numbered `continue-N` phase can process unstarted jobs after a paused remaining phase within the original supplemental limits.

Use normal review-template/export commands for the new run. A final aggregate should keep the earlier reviewed files intact, preserve unique IDs and source/decision hashes, and screen both SFT overlap and overlap with earlier evaluation cases. Report attempted units, authored candidates and accepted rows separately.
