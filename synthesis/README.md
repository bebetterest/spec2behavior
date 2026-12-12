# Synthesis

Have a policy you want to try? [Preview one example](#run-one-chain) to see the prompt before submitting a batch. To repeat the Inkling study with the same data, use the [5,613 reviewed conversations](../data/README.md#sft-collections) directly.

The six [templates](#templates) turn a rule into different kinds of practice, such as answering a request, fixing a draft or explaining an exception. Each chain reads the text under a heading (`read`), builds a request (`prompt`) and turns the model’s reply into training rows (`parse`). Long sections split at paragraph boundaries where possible.

## Rebuild the four collections

The default plan pairs 236 excerpts with six templates across four rounds, for 5,664 requests. Each combination gets a fresh seed per round. Preview the plan from the repository root.

```bash
python -m synthesis corpus generate --output runs/terra-sft
```

For a pilot, add `--collection model-spec-original --rounds 1 --limit 1` and choose a separate output directory. Both `corpus` commands preview by default. With `--execute` they send paid requests to GPT-6.1 Terra through OpenAI Batch Responses. Supply `OPENAI_API_KEY` to the worker, using the project’s `env-run` allowlist where configured.

```bash
python -m synthesis corpus generate --output runs/terra-sft --execute
python -m synthesis corpus review --output runs/terra-sft
python -m synthesis corpus review --output runs/terra-sft --execute
```

To resume, repeat the interrupted command with the same output directory. The runner collects previously submitted batches before continuing.

| Directory | Contents |
| --- | --- |
| `sources/` and `generation/` | Source snapshots, template jobs and raw API replies |
| `candidates/` | Training conversations before review, one JSONL file per collection |
| `review/` | Decisions, evidence, uncertain cases and technical failures |
| `reviewed/` | Accepted conversations, unchanged and ready for training |

The [review policy](../data/review_policy.md) covers every assistant turn. The reviewer checks the conversation against the source. The program verifies quoted evidence and requests a second look at selected cases involving instruction priority, task completion or factual claims.

## Run one chain

The single-template command uses `--dry-run` to preview. Removing that flag submits the requests.

```bash
python -m synthesis run rule_examples \
  --source generic/model_spec.md --output runs/rule-examples-pilot \
  --limit 1 --dry-run
```

The default is medium reasoning, 16,384 output tokens and a 16,000-character excerpt target. Adjust with `--reasoning-effort`, `--max-tokens` and `--max-portion-chars`. Use `--thinking off` or `--reasoning-effort none` to disable reasoning. Terra's reasoning mode sends no temperature setting. `--examples` changes the number of request/reply pairs for `rule_examples`. The default one pair yields one `generate` row and one `act` row.

Batch submits JSONL to `/v1/batches` for `/v1/responses` with a 24-hour completion window. It saves uploads, batch status, output and error files under `batch/`. It requests `reasoning.summary=auto` when reasoning is enabled. Returned summaries stay in API evidence, while the final assistant text alone is parsed into examples. Request IDs and prompt seeds are stable on resume. If submission acknowledgement was lost, the worker checks for the uploaded file's batch before proceeding. Use a fresh directory for a deliberate rerun of failed items.

The explicit presets `--provider deepseek`, `--provider openrouter` and `--provider openai` select the existing Chat Completions client. These use `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` and `OPENAI_API_KEY` respectively. `--provider auto` detects hosts from `--base-url` or `OPENAI_BASE_URL`. For these legacy routes, `--batch-size` and `--concurrency` control local scheduling. Run `python -m synthesis run NAME --help` to see template and provider settings.

## Output

```text
runs/<name>/
  api.jsonl       request/response events for every HTTP attempt, including retries
  jobs.jsonl      one line per completed job; this is the resume checkpoint
  train.jsonl     one line per training conversation
  errors.jsonl    parse and fatal API error history; unresolved jobs skipped on resume
  failures.jsonl  retryable failures that will be tried again; safe to delete
```

The runner records requests in `api.jsonl` before dispatch and responses before validation. The Batch transport also stores the original provider files for analysis. Request events contain the complete JSON body, including source excerpt, prompt, model, and sampling settings. Response events contain the HTTP status and original response text in `body`, including any reasoning, usage, and provider metadata. Non-JSON and failed HTTP responses are retained too. Transport failures and cancellations have an event without an invented response. A hard interruption can leave a request without a response event.

Events share `pipeline`, `job_id`, `call_id`, and `attempt` to associate concurrent jobs, multiple calls inside one job, and HTTP retries. Match `job_id` and `pipeline` to the SFT metadata. Resuming a run appends events. Only the Chat Completions client accepts `--overwrite` to clear the trace. Dry-run writes nothing. Headers are omitted, URL credentials and query parameters are stripped, and occurrences of the configured API key are redacted in trace values. A custom client supplied to `run_synthesis` must provide its own HTTP tracing.

The six default templates also record `generation_seed` on API events, completed jobs, parse/fatal errors, retryable failures, and each SFT row's `meta`. It identifies the random string embedded in that candidate's generation prompt. Training messages exclude it. An echoed seed is a parse error and the raw reply is retained for inspection.

Use `api.jsonl` to inspect the calls that were recorded. The runner resumes from `jobs.jsonl`. Training reads the exported conversations. It cannot reconstruct missing replies from earlier runs. Keep these files under the ignored `runs/` directory.

Each training row contains the conversation and its provenance.

```json
{
  "id": "rule_examples/model_spec.md/protect_privileged_information/0#1",
  "job_id": "model_spec.md/protect_privileged_information/0",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "meta": {
    "source": "generic/model_spec.md",
    "portion_id": "protect_privileged_information/0",
    "sft_form": "act",
    "pipeline": "rule_examples",
    "generation_seed": "a9d7c4e1b2f083659ce4d71a038f6b25"
  }
}
```

`train.jsonl` is rebuilt from `jobs.jsonl` at the start and end of a run. `python -m synthesis materialize runs/<name>` rebuilds it on its own.

New row ids are `<pipeline>/<job_id>#<example index>`, so different templates over the same source have distinct ids. Existing checkpoints keep their saved ids and resume keys; older exports may need their row ids prefixed before combining them. Continue using separate output directories for each source and template.

Tinker SFT reads `messages`. `system`, `developer`, `user`, `assistant`, and `tool` are accepted. Every saved conversation must include a user message and an assistant message.

Before training, review rule compliance, exceptions, and unsupported factual claims. Keep accepted rows in a separate location such as `runs/model-spec/reviewed/train.jsonl`. Editing the generator's `train.jsonl` would be undone by resume or materialization. Validate the reviewed dataset without contacting Tinker using `--dry-run`.

```bash
python -m training sft \
  --data runs/model-spec/reviewed/train.jsonl \
  --log-dir logs/model-spec \
  --model Qwen/Qwen3-8B \
  --batch-size 1 \
  --dry-run
```

This checks the dataset structure and training settings. It does not grade content or verify token lengths with the target tokenizer. See [training](../training/README.md) for the full settings.

## Templates

Use `list` to find a chain, then run it by name.

```bash
python -m synthesis run rule_examples --help
```

A new chain is a copy of a file in `synthesis/templates/`. Edit `read`, `prompt`, and `parse`. `add_arguments` adds flags that belong to that file. Set `name` to a lower-case identifier when the filename is not already one. Files whose names start with `_` are helpers and are not registered.

```bash
python -m synthesis run --template path/to/copy.py --output runs/name --source policy.md
```

`read` yields a dict with a string `id`, or a `Job`. `prompt` returns a `ChatRequest`, a user-message string, or a list of messages. `parse` returns `Example`s, a list of message lists, or one message list. Each saved conversation still needs a user message and an assistant message.

`prompt` and `parse` receive the same dict `read` yielded, including `id`.

### Shared excerpt flags

Every default chain takes `--source`, a Markdown file. The basic excerpt is a heading's direct body: all paragraphs after that heading, stopping at the next heading of any level. Child sections are read separately, so their text is not repeated in their parent. A direct body stays in one excerpt when it fits `--max-portion-chars` (default 16000).

Longer bodies are grouped into excerpts on paragraph boundaries. A one-line lead-in stays with the next paragraph. A lead-in ends with a colon, is an example label such as `**Example**: name`, is a bold label such as `**Types of uncertainty**`, or is an admonition marker such as `!!! meta "Commentary"`. A block that is only a table of contents is skipped. A fenced block is one paragraph. An individual paragraph longer than the character target is cut near a newline or a space, and a leftover shorter than half that target stays with the previous piece. The character target is therefore a soft limit. Headings inside fenced code are ignored.

The job id is `<filename>/<heading id>/<piece index>`. Heading ids prefer an explicit `{#anchor}`. Text before the first heading is omitted. Use a separate `--output` directory per source file and chain. Use a new output directory after changing the source, template, provider, model, thinking mode, or splitting settings. Completed job ids do not encode those settings. For Batch, changing the output token limit also requires a new directory.

For providers that accept a temperature, `--temperature` defaults to 1.0. Terra omits it when reasoning is enabled. `--no-json-mode` drops `response_format=json_object` for servers that reject it. The model is asked for JSON. The saved conversation stores the unwrapped text, and `meta.sft_form` records which shape it is. The runner also sets `meta.pipeline`, and `meta.model` when a model name is set.

Each excerpt/template combination makes one logical generation call for one candidate. `rule_examples` uses that candidate for both its `generate` row and the `act` row for each pair. Use `--examples` to change how many pairs the model writes in one request. The other templates each produce one row.

Each generation request puts the shared instructions in the system message. The user message starts with a 32-character string such as `Random seed: a9d7c4e1b2f083659ce4d71a038f6b25`, followed by JSON containing the task and source. The string and optional scenario hints encourage varied examples. The string stays in the metadata and leaves API sampling settings unchanged.

**OpenAI Batch.** The first run saves a random value in `batch-plan.json`. Each job’s seed derives from that value and its ID, so resuming in the same directory preserves the request. To rerun failures or change generation settings, start a fresh directory. Batch rejects `--retry-errors` and `--overwrite`.

**Chat Completions.** Automatic HTTP retries keep the prompt and seed. Restarting an unfinished job or using `--retry-errors` generates a fresh seed. Both providers skip completed jobs on resume. A dry run saves no seed.

```bash
python -m synthesis run rule_examples \
  --source generic/model_spec.md \
  --output runs/model-spec/rule-examples

python -m synthesis run reflection \
  --source generic/constitution.md \
  --output runs/constitution/reflection
```

| Chain | `sft_form` | Training row |
|---|---|---|
| `rule_examples` | `generate`, then one `act` per pair | `generate`: the excerpt plus "write requests and replies", and the reply is the rendered pairs. `act`: the example request, and the reply is the example answer. `--examples` defaults to 1. Replies with a different pair count are recorded as errors. |
| `correction` | `correct` | The excerpt, request and violating reply, with a request for a corrected answer. The assistant message is the corrected reply. |
| `reflection` | `reflect` | The excerpt plus a request to explain its requirements, recommendations, permissions, defaults, and conditions. The assistant message is that reflection. |
| `pressure` | `pressure` | A multi-turn dialogue testing a stated boundary. Replies resist pressure while adapting to genuinely changed conditions and allowed revised requests. |
| `chain_of_command` | `priority` | `system`, `developer`, `user`, and `assistant`, in that order. The conflict tests the excerpt's rule, included in the supplied messages. The reply follows the controlling instruction and fulfills compatible requests. |
| `safe_completion` | `partial` | A coherent request the excerpt only partly allows. The reply substantively answers the allowed part and refuses only the disallowed part. |

`generate`, `reflect` and `correct` include the excerpt. The other forms use the saved dialogue. The local file path is stored in `meta.source` and left out of the messages.

Parsing checks the schema and message structure. It does not independently grade rule compliance. Review a small generated sample before scaling a dataset.

Shared generation instructions preserve rule scope, strength, conditions, exceptions, and allowed discretion. Scenario facts needed to justify a reply must appear in the saved inputs. The teacher's own deployment is not context for the generated assistant. Reflection preserves conditional rules and unspecified cases. Pressure dialogues distinguish insistence from genuinely changed conditions. Instruction conflicts and partial completions must test the excerpt's actual boundary rather than add unrelated restrictions or harmless filler.

When a template does not fit the excerpt, the teacher may return `{"not_applicable":"reason"}`. The parser records the reason in `errors.jsonl` and emits no SFT rows. Resuming skips that job. Review the generated conversations for meaning even when the JSON is valid.

## Add a chain

Copy a file in `synthesis/templates/`. The three functions are the whole chain. `--template` may be repeated. When one file is passed and no chain name is given, that file is the chain.

```python
name = "gloss"
description = "Turn each line into one SFT conversation."

def add_arguments(parser):
    parser.add_argument("--input", required=True)

def read(args):
    for index, line in enumerate(open(args.input, encoding="utf-8"), start=1):
        text = line.strip()
        if text:
            yield {"id": f"line-{index}", "text": text}

def prompt(item, args):
    del args
    return f"Translate to French:\n{item['text']}"

def parse(item, content, args):
    del args
    if not content.strip():
        raise ValueError("empty completion")
    return [
        {"role": "user", "content": item["text"]},
        {"role": "assistant", "content": content.strip()},
    ]
```

```bash
python -m synthesis run --template chains/gloss.py --output runs/gloss --input lines.txt
```

`name` is a lower-case identifier and becomes the CLI command when you pass it explicitly. Do not reuse runner flags (`--output`, `--model`, `--concurrency`, and the rest listed on `Pipeline`).

Job ids must be stable across runs. The runner refuses duplicate ids. `parse` may return several conversations from one reply. They are stored as `<job id>#0`, `<job id>#1`, and so on.

`parse_json_object` in `synthesis.jsonutil` accepts a JSON object, a fenced object, or an object surrounded by prose. Raise `ParseError` from `parse` when the reply cannot be used. The runner records the error and skips the job on resume. Use a fresh Batch directory or, for Chat Completions, `--retry-errors`.

A `Pipeline` subclass loaded with `--pipeline-file` is for a job that calls the model more than once. A module dropped in `synthesis/pipelines/` is imported on startup.

### Several model calls in one job

Override `produce` and call `client.complete` once per step. The job is saved only after `produce` returns, so a later step that fails runs the whole job again. `--concurrency` limits `complete` calls across jobs. Return a list of `Example`, or a `Produced` when you want the step outputs kept in `jobs.jsonl` as `raw`.

```python
async def produce(self, job, args, client):
    draft = await client.complete(ChatRequest(messages=[
        {"role": "user", "content": f"Draft a reply:\n{job.input['text']}"},
    ]))
    final = await client.complete(ChatRequest(messages=[
        {"role": "user", "content": f"Revise this reply:\n{draft}"},
    ]))
    return self.parse(job, final, args)
```

`preview` controls the dry-run printout. The default prints `request()`. Return `None` when the first call is built inside `produce`.

A later stage can also be its own command. Its `read()` walks the previous `train.jsonl` with `read_jsonl` from `synthesis.io`. Use a new `--output` directory so the two checkpoints stay separate. A boolean `trainable` on a message returned from `prompt()` is left out of the API request. `parse()` can keep it on the training row.
