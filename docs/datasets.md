# Frozen training datasets

Dataset schema 1.0.0 separates data construction, optional paraphrasing, review,
and training. Basic dataset construction is deterministic and offline. Training
reads `training.jsonl`; it never invokes the analyzer or paraphraser.

## Build

```bash
form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --output data/form-v1
```

With no `--fixtures`, all registered realizer fixtures run with seed 0 and near
misses enabled. A fixture file has this shape:

```json
{
  "forms": ["rhymed_quatrain", "iambic_quatrain", "refrain_octave"],
  "seeds": [0],
  "include_near_misses": true
}
```

Use `form-analyzer forms` to inspect realizer capabilities. Analyzer-only named
forms cannot be passed as realizer fixtures.

The destination must be new. This prevents an accidental build from overwriting
a reviewed or paraphrased dataset.

## Add real poems

`--poems PATH` reads one JSON object per nonblank line. Required and optional
fields are:

- `text` (required): plain-text poem with newlines and blank stanza breaks;
- `id`: stable external identifier used in provenance and poem hashing;
- `form_group`: group used for held-out-form assignment, defaulting to `form`
  and then `real_poem`;
- `seed`: controls deterministic option order, defaulting to the row index;
- `named_forms`: optional subset of analyzer specifications to evaluate;
- `source`: arbitrary provenance object retained in example metadata.

```json
{"id":"p-001","text":"Line one\nLine two","form_group":"pantoum","source":{"origin":"Collection","license":"CC0-1.0"}}
```

Real poems currently generate named-form and named-form-constraint questions.
Synthetic fixtures additionally generate syllable, stress, repetition, rhyme
scheme, and meter-regularity questions from their generative specifications.

`form_group` is split metadata, not a claim that the analyzer matched that form.
The actual labels come from `evaluate_named_forms` and are reported independently
in the manifest.

## Artifacts

### `canonical.jsonl`

One `QuestionTriple` JSON object per analyzer-derived question. Each source
contains stable `poem_id` and `example_id` hashes, `source_kind`,
`generator_spec`, `form_group`, and train/validation assignments. This file is
never changed by paraphrasing.

### `training.jsonl`

The exact frozen examples passed to `form-analyzer train`. Immediately after a
build it is identical to `canonical.jsonl`. After `dataset paraphrase`, it
contains the LLM variants.

### `skipped.jsonl`

Unavailable labels and failures are explicit rather than silently disappearing.
Reasons include `candidate_form`, `candidate_forms`, `analyzer_unknown`,
`multiple_matching_forms`, and `generation_error`.

### `manifest.json`

The manifest includes:

- schema and generator versions;
- canonical and training example/poem counts;
- question types and real/synthetic source counts;
- positive and negative labels for every named form;
- explicit zero-positive coverage warnings;
- skipped-label counts;
- train/validation example and poem counts for both holdout strategies;
- paraphrase state and current review file.

Inspect a readable summary with:

```bash
form-analyzer dataset show data/form-v1
# Full JSON instead:
form-analyzer dataset show data/form-v1 --json
```

### `review.jsonl`

A pending sample of the exact canonical records. Start the local reviewer with:

```bash
form-analyzer review serve --dataset data/form-v1
```

Review decisions are appended to `decisions.jsonl` next to the active review
file. Existing decisions are not rewritten by the reviewer.

## Splits

Defaults match the included Training training configs:

- held-out forms: `refrain_octave`;
- held-out operator combination: `repetition,rhyme`.

Override them at build time:

```bash
form-analyzer dataset build \
  --output data/custom-split \
  --holdout-forms pantoum,refrain_octave \
  --holdout-operators 'repetition,rhyme;stress,syllable_count'
```

Semicolons separate operator combinations; commas separate operators within a
combination. Every example records both assignments under `source.splits`.
Paraphrases retain the canonical assignment, preventing variants of a source
example from crossing partitions.

The manifest warns about empty partitions. `FormModelTrainer` still validates that its
configured evaluation splits are nonempty when training begins. Keep the build
and training holdout settings aligned.

Real-poem operator signatures come from analyzer evidence. Synthetic signatures
come from their generative specifications. Unknown external forms no longer get
mistaken for entries in the realizer registry.

## Explicit LLM paraphrasing

Configure an OpenAI-compatible endpoint, then run:

```bash
form-analyzer dataset paraphrase data/form-v1 --variants 2
```

This writes `paraphrased.jsonl`, replaces `training.jsonl` with those variants,
creates `paraphrase_review.jsonl`, and updates the manifest. It refuses to run a
second time on the same dataset. Create another dataset version if you need a
different model, prompt, or variant count.

Only question text comes from the LLM. Options, criteria, targets, poem text,
and split assignments remain generator-owned. Each variant has a new
`example_id` and points to `paraphrase.parent_example_id`.

Responses are batched and cached in `.cache/form_model/paraphrases.json`. Set
`FORM_MODEL_PARAPHRASE_CACHE` to another path or to an empty string to disable
disk caching. Cache keys include model, temperature, prompt version, variant
count, and canonical batch.

Semantic equivalence cannot be proven by JSON validation. Review paraphrases
before training, check the model's license and output-use terms, and never commit
API credentials.

## Train

```bash
form-analyzer train configs/train-small.json --data data/form-v1
```

`load_dataset` validates the schema and returns the contents of `training.jsonl`.
The training runner has no dataset-generation code path. `llm_baseline` is a
separate optional evaluation baseline and is false in the included configs; it
does not generate or alter training examples.
