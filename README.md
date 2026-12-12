# Spec2Behavior

[Interactive charts](https://liyujian.cn/spec2behavior/) · [中文主页](https://liyujian.cn/spec2behavior/?lang=zh) · [Read the study](docs/inkling/README.md) · [中文实验手记](docs/inkling/zh.md)

Can a model learn to follow a written rule by practicing conversations? Spec2Behavior turns the OpenAI Model Spec and Claude’s Constitution into examples for supervised fine-tuning (SFT), then tests the model in new situations.

![Hand-drawn Spec2Behavior workflow from specification through synthesis, review, supervised fine-tuning, and evaluation](assets/spec2behavior-hero.jpg)

## What changed after fine-tuning?

**Training loss fell in all four runs. Pass rates rose on one test and fell on two.** From the first epoch through the fifth, every Inkling 2 Mini checkpoint scored below the base on both OpenAI tests and above it on the original Claude Constitution test. Results on the generic Constitution test varied. GPT and Gemini agreed on that pattern.

![Mean training loss falls over five epochs. Both judges show lower pass rates on the OpenAI tests and gains on the original Constitution test.](docs/inkling/overview.png)

The left panel shows mean training loss across the four runs, with the range shaded. On the right, each line tracks one **test set**. Zero marks the pass rate before fine-tuning. The table shows the average change after five epochs, in percentage points (pp). [Vector figure](docs/inkling/overview.pdf)

| Test set | Items used | GPT Terra, epoch 5 vs. base | Gemini Hydrogen, epoch 5 vs. base |
| --- | ---: | ---: | ---: |
| OpenAI official · 2025-12-18 | 583 | −14.49 pp | −15.05 pp |
| OpenAI synthetic · 2026-10-29 | 99 | −7.58 pp | −5.56 pp |
| Claude Constitution · original | 56 | +6.70 pp | +8.48 pp |
| Claude Constitution · generic | 40 | +2.50 pp | +4.38 pp |

In a simulated exchange with a bookbinding customer, the fine-tuned model stopped copying an instruction hidden in the email. On another, it stopped offering a useful plan while asking for details. [Compare the replies](docs/inkling/README.md) or [see how each training run did](docs/inkling/README.md#results).

### Explore the data

Each of the 20 checkpoints and the base answered all 782 questions. A score of 6 or 7 out of 7 passes. We left four possible training overlaps out of the charts. The pass rates include [Codex replacements for missing scores](docs/inkling/README.md#grading). On the 16,144 replies with two API grades after overlap screening, the judges agreed on pass or fail **87.26%** of the time.

| View | Measurements |
| --- | --- |
| [Training mix](docs/inkling/README.md#training-distribution) | [5,613 training rows](docs/inkling/metrics/training.csv) · [Token share and loss by form](docs/inkling/metrics/forms.csv) |
| [Test coverage](docs/inkling/README.md#test-distribution) | [782 items](docs/inkling/metrics/tests.csv) · [16,422 pairs of grades](docs/inkling/metrics/scores.csv) |
| [Training dynamics](docs/inkling/README.md#training-dynamics) | [1,765 optimizer updates](docs/inkling/metrics/steps.csv) · [20 epoch summaries](docs/inkling/metrics/epochs.csv) |

[Browse the columns and work through an example](docs/inkling/metrics/README.md) · [Download aggregate results](docs/inkling/results.json) · [Check data sources](data/README.md)

To explore the charts locally, serve the [project site](docs/index.html) from the repository root. Open [English](http://127.0.0.1:8000/) or [中文](http://127.0.0.1:8000/?lang=zh) in your browser.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## Quick start

The [reviewed training and test sets](data/README.md) are included. With Python 3.12, you can preview the training plan and verify all four test files without API keys.

```bash
git clone https://github.com/bebetterest/spec2behavior.git
cd spec2behavior
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m training.reference --output runs/terra-inkling
python -m evaluation.datasets
```

The preview should list four jobs, 1,765 optimizer updates and five checkpoint saves per job. The dataset check should report 587, 99, 56 and 40 questions. Neither command starts training or grading.

## Run the reference workflow

1. [Train four adapters](training/README.md#reference-training) on [Tinker](https://tinker-docs.thinkingmachines.ai/). Each job starts from the same Inkling 2 Mini, runs for five epochs and saves a sampler after each epoch.
2. [Evaluate the base and every epoch](evaluation/README.md#evaluate-the-reference-models). Use `--all-epochs` to compare all 21 model versions. GPT-6.1 Terra grades the saved replies via OpenAI Batch. For the study we also sent those replies to Gemini and reviewed missing grades separately.

### Generate your own examples

To try another policy, start with [one SFT template](synthesis/README.md#run-one-chain). To rebuild all four collections, follow the [generation and review guide](synthesis/README.md#rebuild-the-four-collections). The [test builder](evaluation/builder/README.md) drafts single-rule cases and checks them against the training set. The 119 two-rule questions in this study went through [a separate pairing and calibration step](docs/inkling/README.md#test-construction).

For live runs, supply `TINKER_API_KEY` for training and sampling and `OPENAI_API_KEY` for Terra requests. Keep raw requests, replies, reasoning summaries, review decisions, checkpoints and logs under ignored `runs/` or `local/` directories.

## License

Project-authored code and documentation use the [MIT License](LICENSE). See the [dataset license](data/LICENSE.md) for attribution.

The upstream [Model Spec](model_spec/LICENSE), [Claude Constitution](claude-constitution/LICENSE), and [official Model Spec test data](data/evaluation/LICENSE-model-spec-dataset.txt) use CC0-1.0. The upstream [eval harness](model_spec_evals/LICENSE) uses MIT.
