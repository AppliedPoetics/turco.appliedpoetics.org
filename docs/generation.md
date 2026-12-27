# Question generation and baselines

The generator produces typed questions, soft target distributions, option-order
variation, and optional LLM paraphrases. Validation reports baseline metrics and
requires human review before labels are considered approved.

## Question contract

Every `QuestionTriple` contains poem text, one typed question, one target
probability distribution, and provenance. Questions are independent:
`depends_on` is always null. A dependent question requires another request.

### `noul`

Boolean statements about syllable counts, stress patterns, whole-line
repetition, named forms, or individual named-form constraints. The options are
`true` and `false`; their presentation order can be shuffled without changing
target IDs. Candidate/unknown form labels are not converted into confident
positives or negatives.

### `choice`

An unordered set of candidate rhyme schemes or named forms. Each option has a
stable ID, display text, and criteria text. Named-form choices include `none`
and are emitted only when every candidate has a definitive result and at most
one form matches. The correct option ID is preserved through option shuffling.

### `score`

Five ordered levels for metrical regularity, anchored from “no consistent
metrical pattern” through “exact or near-exact consistency.” For a matching-line
ratio `r`, the probability-weighted position is `1 + 4r`. The target mass is
split linearly between adjacent levels, giving a soft distribution rather than
an arbitrary hard score.

Canonical question text and option order are selected deterministically from
form, seed, and question key. LLM paraphrasing is off by default; use the
explicit `dataset paraphrase` workflow for new data or `--llm-paraphrases` when
reproducing legacy experiments. Only question text changes during paraphrasing.
Target probabilities must be finite, non-negative, reference valid option IDs,
and sum to one. See [Extended analyzer-backed questions](extended-questions.md)
for named-form label rules, validation, and caching.

## Generate questions

```bash
# Canonical, analyzer-only generation (default)
form-analyzer generate-questions rhymed_quatrain --seed 42
form-analyzer generate-questions iambic_quatrain --seed 42 --near-misses

# Explicit legacy LLM expansion after configuring the endpoint
form-analyzer generate-questions iambic_quatrain \
  --seed 42 --near-misses --llm-paraphrases
```

The output is JSON and can be loaded with `QuestionTriple.from_dict` for later
baseline runs. For training, prefer a frozen `dataset build` artifact rather
than passing this direct output. LLM paraphrasing is independent of
the optional answering baseline enabled by `--llm` on `validate-generation`.

## Baselines and metrics

The gate reports accuracy, Brier score, target-relative KL, expected calibration
error, and reliability bins for each question type and overall.

- `analyzer_self_consistency` returns the analyzer's own target. It is only a
  sanity check and **not independent evidence of generalization**.
- `uniform_options` assigns equal probability to every option.
- `openai_compatible_llm` queries an open-weights model when configured.

## Droplet LLM baseline

Run an OpenAI-compatible server such as vLLM on the droplet, selecting an
open-weights model only after checking its license and terms on using outputs
for training. Then set:

```bash
export FORM_MODEL_LLM_BASE_URL="http://your-droplet.example:8000/v1"
export FORM_MODEL_LLM_MODEL="your-open-weights-model-id"
export FORM_MODEL_LLM_API_KEY="optional-key"
```

Do not commit API keys or droplet credentials. The client validates the JSON
response, rejects unknown option IDs and invalid probabilities, and normalizes
the distribution. Request failures are recorded as reduced coverage rather than
silently converted into correct or uniform answers.

## Gate and required review

```bash
form-analyzer validate-generation --seeds 0 --output-dir reports/generation
# Add --llm after configuring the droplet
```

The machine gate requires every near-miss to change the target of the question
associated with its broken constraint. It writes `question_triples.jsonl`,
baseline summaries and outputs, `summary.json`, and `report.md`.

The human gate uses `data/reviews/generation/review_sample.jsonl`. The file is created
with `review.status: pending` and is preserved on later runs. A reviewer checks
that generated targets match the analyzer evidence, then sets each status to
`agree`, `disagree`, or leaves it pending with notes.

Possible overall states are:

- `machine_failed`: intended question-target changes are missing;
- `machine_passed_review_pending`: machine checks pass, but review is incomplete;
- `review_failed`: at least one reviewer disagrees with a generated label;
- `passed`: machine checks pass and every review record is `agree`.

No human approval is fabricated by the build process. Generation remains incomplete
until the actual review is finished.

## Pre-extension checkpoint

The versioned pre-extension machine gate is **PASS**: 89 generated questions
and all 7 intended near-miss target changes are present. The analyzer
self-consistency baseline is 1.0 by construction; the uniform baseline reaches
46.07% accuracy overall with a 0.5476 Brier score. No droplet LLM result is
claimed for that report. Its overall status is `passed`: all 12 latest
decisions are `agree`, with no pending or unclear records. The original
11-agree/1-disagree verdict is preserved in `data/reviews/archive-v0`.

Those approvals apply only to the old question set. The extended named-form,
constraint, and LLM-paraphrased questions require a fresh review bundle before
they can claim human approval or be treated as validated training data.
