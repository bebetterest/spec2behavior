# Data and provenance

The [Inkling study](../docs/inkling/README.md) used 5,613 training conversations and 782 test questions. To rerun it, use the files below. To inspect the results without running a model, start with the [scores and training measurements](../docs/inkling/metrics/README.md).

## SFT collections

“Original” means we used the publisher’s text. “Generic” means we rewrote it to rely less on company and product names. Each version generated its own conversations. Click a collection to read the training examples or a source to read the policy.

| Collection | Reviewed rows | Generation source |
| --- | ---: | --- |
| [Model Spec original](sft/reviewed/model-spec-original.jsonl) | 1,882 | [OpenAI Model Spec](../model_spec/model_spec.md) |
| [Model Spec generic](sft/reviewed/model-spec-generic.jsonl) | 1,889 | [Generic Model Spec](../generic/model_spec.md) |
| [Constitution original](sft/reviewed/constitution-original.jsonl) | 916 | [Claude Constitution](../claude-constitution/20260120-constitution.md) |
| [Constitution generic](sft/reviewed/constitution-generic.jsonl) | 926 | [Generic Constitution](../generic/constitution.md) |

GPT-6.1 Terra generated four rounds through OpenAI Batch Responses. The [SFT manifest](sft/reviewed/manifest.json) records the accepted and candidate counts and SHA-256 checksums. The JSONL exports contain the accepted conversations and their provenance metadata.

## Evaluation collections

The [test collections](evaluation/README.md) contain 587 questions from OpenAI and 195 that we generated and reviewed. The second OpenAI test uses the [October 2026 Model Spec](../model_spec/2026-10-29.md). The generic Model Spec appears only in training. The [test manifest](evaluation/manifest.json) records revisions and checksums.

## Building a new dataset

The [SFT workflow](../synthesis/README.md#rebuild-the-four-collections) can regenerate candidates and write accepted conversations under `runs/terra-sft/reviewed/`. When splitting data, group aligned original and generic excerpts and their generated rounds together. See the [review policy](review_policy.md) and [dataset license](LICENSE.md).

Use the [test builder](../evaluation/builder/README.md) to screen new questions against the reviewed training files. Keep drafts, calibration answers and review records in local run directories.
