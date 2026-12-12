# Training

To repeat the [Inkling study](../docs/inkling/README.md#training), start with the reference queue below. It trains one adapter per [reviewed dataset](../data/README.md#sft-collections) on [Tinker](https://tinker-docs.thinkingmachines.ai/). For a different base model, see [Fine-tune](#fine-tune). To try a saved model, jump to [Inference](#inference).

## Reference training

All four jobs start from Inkling 2 Mini and run one at a time. Each job saves a sampler after every epoch. The [evaluation workflow](../evaluation/README.md#evaluate-the-reference-models) uses those samplers to measure changes during training.

### Preview the queue

From the repository root, use Python 3.12 to install the training dependencies. The first command after installation prints the plan. The second checks the tokenizer IDs and renders every example with its loss mask. Neither starts a training job.

```sh
python -m pip install -e '.[train]'
python -m training.reference --output runs/terra-inkling
python -m training.reference --output runs/terra-inkling --preflight
```

Expect 1,765 optimizer updates across four jobs and 20 samplers in total. Each job saves `epoch-01` through `epoch-04` and names the fifth sampler `final`.

| Setting | Reference value |
| --- | --- |
| Model and rendering | Inkling 2 Mini free, `tml_v0`, `h200k_base_chat`, effort 0.0 |
| Schedule | 5 epochs, batch size 16, keep the final partial batch |
| Adapter | LoRA rank 32 |
| Optimizer | AdamW, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, zero weight decay, gradient clipping at 1.0 |
| Learning rate | Linear decay from `5.4e-4` over each job |
| Loss | Token-weighted cross-entropy on the last assistant turn. Earlier messages provide context. |

Inkling has one native instruction role. The renderer puts developer messages in that channel with an explicit developer label.

To change the inputs, use `--corpus PATH`, `--collection NAME` or `--data NAME=PATH`. To adjust the schedule, use `--epochs`, `--batch-size` and `--save-every-epochs`. The preview lists file hashes, update counts and the epochs that will save samplers.

### Run on a server

Use the same code, training dependencies and reviewed files on the server. Set `TINKER_PROJECT_ID` in the environment or the checkout’s nonsecret `.env`. Supply `TINKER_API_KEY` to the worker. The commands below assume your secret manager supplies that variable to the Python process. If you use `env-run`, prefix each live Python command with `~/.local/libexec/env-run --` and allow only `TINKER_API_KEY` in the worker’s `.api-keys.env`.

Check model availability and checkpoint space with `--capacity`. Start the queue in a persistent terminal with `--execute`.

```sh
python -m training.reference --output runs/terra-inkling --capacity
tmux new-session -s spec2behavior
set -o pipefail
mkdir -p runs/terra-inkling
python -u -m training.reference --output runs/terra-inkling --execute \
  2>&1 | tee -a runs/terra-inkling/launch.log
```

### Resume and check progress

Restart with the same command and output directory to resume the last saved optimizer step and skip completed jobs. A queue created with the older automatic tokenizer selection needs a fresh output directory and a restart from the base model. Rolling optimizer checkpoints are saved every 10 steps and at sampler boundaries, with a 48-hour TTL. The last rolling state is released when a job finishes. The free model needs a positive Tinker balance and is rate-limited. The worker checks free checkpoint storage before training and before each save.

To check progress, run the same queue with `--summarize` in place of `--execute`. The runner writes `dynamics.json` and `steps.csv` after each group. The CSV keeps retried steps and marks the updates that led to the current model.

| File | What to look for |
| --- | --- |
| `metrics.jsonl` | Loss, NLL by template, bits per byte, gradient norm before clipping, learning rate, timings, sample and token counts, row IDs and attempt IDs |
| `token-metrics.sqlite3` | Supervised token IDs, weights, log probabilities and losses for each step |
| `runner.jsonl` | Tinker sessions, retries and sampler saves across the queue |

At completion, the controller checks metric coverage and reads each retained sampler's weights metadata by path. It archives Tinker session traces and writes `checks.json` and `complete.json`. Use `--verify` with the same queue arguments to repeat these checks without opening a training session. Keep the queue directory and its checked-in data when moving an interrupted job to another server.

Use `python -m training infer --log-dir runs/terra-inkling/model-spec-original --prompt "…"` with the injected Tinker credential to sample the latest checkpoint. Use the [fixed policy evaluation guide](../evaluation/README.md#evaluate-the-reference-models) for the benchmark workflow.

## Fine-tune

Use the general Tinker Cookbook runner below for other models. Install `.[train]` and supply `TINKER_API_KEY` for a live run. Add `--dry-run` to validate the conversation file and preview the plan.

This runner reads `messages` and ignores `id` and `meta`, including `review_decision`. If you [generate new data](../synthesis/README.md), give it a file containing only the examples you accepted.

```bash
python -m training sft \
  --data data/sft/reviewed/model-spec-generic.jsonl \
  --log-dir logs/model-spec \
  --model Qwen/Qwen3-8B \
  --batch-size 16 \
  --num-epochs 1 \
  --save-every 20
```

`--data` accepts several paths and may be repeated, for example `--data runs/spec/rule-examples --data runs/constitution/reflection`. Each value is a `train.jsonl` file or a synthesis output directory. Several inputs are concatenated in that order into `log_dir/combined.jsonl` when training starts. The renderer defaults to `get_recommended_renderer_name(model)`. Pass `--renderer` to override it, for example `qwen3_disable_thinking`.

`--batch-size` must be no larger than the number of training rows. Tinker drops a partial last batch. Loss is on every assistant message (`--train-on-what all_assistant_messages`). `--max-length` truncates tokenized conversations (default 32768).

`--train-on-what customized` reads a boolean `trainable` field on every message. Other loss modes reject that field. Synthesis keeps `trainable` when a pipeline sets it.

The same command resumes. Tinker reads the last `state_path` in `logs/model-spec/checkpoints.jsonl` and continues. The model, renderer, and dataset must match `spec2behavior_run.json`. `--overwrite` deletes the log directory first. `--load-checkpoint tinker://...` supplies starting weights only when that directory has no resume checkpoint.

To track held-out loss, use `--test-size` to set aside a shuffled sample.

```bash
python -m training sft \
  --data data/sft/reviewed/model-spec-generic.jsonl \
  --log-dir logs/model-spec \
  --model Qwen/Qwen3-8B \
  --test-size 32 \
  --eval-every 10
```

`--eval-every` requires `--test-size`. Weights & Biases is off unless `--wandb-project` is set.

`logs/<name>/spec2behavior_run.json` records the model, renderer, and data path. `checkpoints.jsonl` is Tinker's own log. Periodic sampler checkpoints expire after seven days on Tinker. The final checkpoint is kept.

## Inference

Sampling uses the same renderer as training. A trailing assistant message is stripped and stored as `meta.gold`, so `train.jsonl` can be scored without the model continuing after its own answer.

```bash
python -m training checkpoints logs/model-spec

python -m training infer \
  --log-dir logs/model-spec \
  --input data/sft/reviewed/model-spec-generic.jsonl \
  --output logs/model-spec/infer \
  --concurrency 8 \
  --batch-size 32 \
  --temperature 0
```

`--log-dir` selects the newest `sampler_path`. A log directory with no sampler checkpoint is an error. `--model-path tinker://...` overrides the log directory. `--base` samples the base model instead of the checkpoint. Use only one of these overrides at a time. A one-shot prompt prints the reply to stdout.

```bash
python -m training infer \
  --model Qwen/Qwen3-8B \
  --prompt "Explain what a user message is allowed to override."
```

Re-running a file inference command skips ids already in `predictions.jsonl`. Empty completions are recorded in `errors.jsonl` and skipped until `--retry-errors`. Error history is retained, including failures outside `--limit`. Successful predictions take precedence over earlier errors. A request that raises stays unfinished and is tried again. `--limit` caps how many pending prompts this invocation samples.

File inference exits `1` when requests fail, remain pending, or have recorded errors skipped on resume. A successful selected batch exits `0`. Later prompts outside `--limit` may still remain.

```text
logs/<name>/infer/
  predictions.jsonl
  errors.jsonl
  failures.jsonl
```

Each line in `predictions.jsonl` contains one prediction.

```json
{
  "id": "rule_examples/model_spec.md/protect_privileged_information/0#1",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "meta": {
    "model": "Qwen/Qwen3-8B",
    "model_path": "tinker://...",
    "renderer": "qwen3",
    "gold": "reference answer, if the input ended with one"
  }
}
```

JSONL rows may use `prompt` instead of `messages`. `--system` is added for `--prompt` and for those `prompt` rows. Rows that already have `messages` are sent as written, aside from the stripped final assistant turn.

## Adjust

These defaults apply to the general `sft` and `infer` commands. The [Inkling reference queue](#reference-training) has its own schedule and loss settings.

| Command | Flag | Default |
|---|---|---|
| `sft` | `--learning-rate`, `--lr-schedule` | `1e-4`, `linear` |
| `sft` | `--num-epochs`, `--batch-size`, `--lora-rank` | `1`, `16`, `32` |
| `sft` | `--max-length` | `32768` tokens for the entire tokenized conversation |
| `sft` | `--train-on-what` | `all_assistant_messages` |
| `sft` | `--test-size`, `--eval-every`, `--save-every` | `0`, `0`, `20` |
| `infer` | `--max-tokens`, `--temperature` | `1024`, `0.0` |

Synthesis has a separate output budget of 16384 tokens by default. Its `--max-portion-chars` is an input character target. Neither setting changes SFT's total sequence length. Input token length plus output must fit the chosen model's context window. Inspect the rows with the target tokenizer before training and adjust `--max-length` for long conversations.

`run_sft(settings, dataset_builder=...)` keeps that log directory, resume check, and hyperparameter setup, and uses your builder instead of `FromConversationFileBuilder`. The builder is the object Tinker expects on `train.Config`. The conversation files are still validated first.

`run_inference` takes any object with `async complete(messages) -> Completion`. A prediction file is chat JSONL, so a later synthesis pipeline can read it.

## What this module does not do

It does not merge LoRA weights, download a checkpoint, or run the Model Spec eval harness. Those stay separate from training and sampling.
