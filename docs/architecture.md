# Form model architecture

The project is a structural poetry reader with two distinct paths:

1. a symbolic analyzer produces inspectable evidence;
2. a discriminative option classifier answers natural-language questions with
   probability distributions.

Neither path generates poems. The analyzer can create training supervision, but
neural inference does not invoke the analyzer implicitly.

## Operational pipeline

```text
licensed real poems + registered synthetic fixtures
                      │
                      ▼
              symbolic analysis
                      │
                      ▼
        canonical questions and targets
                      │
                      ▼
             frozen dataset directory
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
 optional LLM paraphrasing      human review
          └───────────┬────────────┘
                      ▼
              training.jsonl
                      │
                      ▼
          option-classifier training
                      │
                      ▼
          checkpoint + temperature.json
                      │
                      ▼
          natural-language `ask` inference
```

`form-analyzer pipeline run` performs dataset construction and training in one
invocation. `dataset build`, `dataset paraphrase`, `review serve`, and `train`
expose the same operations independently.

## Analyzer

`FormAnalyzer` parses English plain text with stable line numbers and stanza
breaks. It uses CMUdict and Prosodic for pronunciation and meter, detects rhyme
and repetition, and produces a serializable `FormRecord`.

Named structural specifications in `form_specs.py` evaluate villanelle,
pantoum, sestina, and Shakespearean sonnet. Every result includes expected and
observed evidence with `pass`, `fail`, or `unknown` constraints:

- `match`: all constraints pass;
- `not_match`: at least one constraint fails;
- `candidate`: no failure is known, but some evidence is unavailable.

A candidate is not a positive label.

## Form registry

`registry.py` is the capability index. Each registration explicitly separates:

- `structural_spec`: analyzer-backed named-form evaluation;
- `generative_spec`: synthetic realization and targeted near-misses.

A form can have either or both capabilities. `form-analyzer forms` displays the
registry. This prevents an analyzer-only form such as pantoum from being mistaken
for an available realizer fixture.

## Dataset generation

`QuestionGenerator` emits three option-based question types:

| Type | Options | Purpose |
| --- | --- | --- |
| `noul` | true/false | Structural assertions and named-form constraints |
| `choice` | unordered options | Rhyme schemes, named forms, and custom choices |
| `score` | ordered levels | Metrical regularity and other graded properties |

Each `QuestionTriple` contains poem text, a question, target distribution, and
provenance. Stable `poem_id` and `example_id` values make artifacts auditable.
Source metadata distinguishes `generator_spec`, `form_group`, and `source_kind`.

Synthetic near-misses change one intended constraint. Analyzer `candidate` and
`unknown` labels are skipped and recorded rather than converted into confident
negatives. Dataset manifests report positive coverage and empty split warnings.

## Frozen datasets

A dataset directory contains canonical examples, exact training examples, a
manifest, review samples, and skip diagnostics. Training loads `training.jsonl`
and has no generation code path.

Held-out-form and held-out-operator assignments are stored per example.
Paraphrase variants retain the canonical assignments, so variants cannot cross
partitions. See [the dataset guide](datasets.md).

## Optional paraphrasing

An OpenAI-compatible LLM can rewrite question text in an explicit
network-dependent operation. Options, criteria, poem text, targets, and split
assignments remain generator-owned. Responses are validated, batched, cached,
and supplied with parent example IDs.

Paraphrasing is never required for dataset construction or training. Semantic
review remains necessary because structural JSON validation cannot prove that a
rewrite preserved meaning.

## Option classifier

`OptionDebertaClassifier` starts from `microsoft/deberta-v3-small`. The input
contains the question, option markers and criteria, then the poem with an
optional inline phonetic side channel. One hidden state per option marker feeds
a scalar option head.

Training uses soft-target KL, Brier, and ordinal earth-mover losses. Evaluation
reports accuracy, Brier score, KL, expected calibration error, and reliability
bins. Per-question-type temperatures are fitted on held-out predictions.
Variable option counts are masked and padded correctly during evaluation.

## Inference

`form-analyzer ask` loads the saved backbone, option head, tokenizer, and any
available temperatures. Form-identification wording receives registry-backed
choices plus `none`; other questions require explicit options because the model
is not an open-ended generator.

The output includes the full distribution, top option, checkpoint, temperature,
and input settings. Probabilities apply only to the supplied choices and the
model's demonstrated training coverage.

## Review and evaluation

Human decisions are append-only and use stable review IDs. The local reviewer
reads the active dataset review file and never rewrites its source records.
Analyzer agreement reports for Haider and Chicago remain separate diagnostics;
they are not proof of named-form accuracy or poetic merit.

## Boundaries

Analyzer errors can become labels. Synthetic data can contain generator
artifacts, negative-class imbalance, and calibration shift. Real-poem coverage,
paraphrase quality, unseen-wording robustness, and user-defined criteria require
separate evaluation. Structural coherence is not poetic quality.
