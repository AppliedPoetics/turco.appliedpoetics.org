# Extended analyzer-backed questions

The question generator supports named-form, constraint-level, and optional
LLM-paraphrased questions. The model remains an option classifier; these
questions expand supervision rather than turning it into a generative chat model.

For the recommended workflow, build a [frozen dataset](datasets.md). Direct
question-generation and validation commands remain available independently.

## Named forms and constraint supervision

Poems can be checked against every analyzer specification in the form registry:
villanelle, pantoum, sestina, and Shakespearean sonnet. Generation adds:

- a true/false question for each definitively matched or rejected form;
- a true/false question for every constraint with a `pass` or `fail` result;
- a `choice` question asking which supplied form the poem follows.

Choice options contain stable IDs, display names, and complete structural
specifications as criteria. `none` means that no supplied specification fully
matches. A choice is omitted if any form is only a `candidate` or if multiple
forms match.

A `candidate` form does not produce a positive or negative form-level label.
Known constraints can still produce questions. Unknown constraints and omitted
choices are written to `skipped.jsonl` by `dataset build`.

Constraint criteria contain expected structure, never the analyzer's observed
value or result. Near misses therefore supply changed form labels and labels for
unaffected structural properties.

The full synthetic-fixture API remains:

```python
triples = QuestionGenerator().generate(
    poem,
    analyzer.analyze(poem.text),
    named_forms=("pantoum",),
)
```

For a real poem without a generative specification:

```python
record = analyzer.analyze(poem_text)
triples = QuestionGenerator().generate_named_forms(
    poem_text,
    record,
    source={
        "spec": "pantoum",
        "form_group": "pantoum",
        "seed": 0,
        "kind": "real_poem",
        "mutation": None,
    },
)
```

`dataset build --poems` handles this source metadata automatically. Omitting
`named_forms` checks all analyzer forms; passing an empty tuple to `generate`
disables only the named-form extension.

## Natural-language paraphrases

LLM paraphrasing is **off by default**. The preferred interface is:

```bash
form-analyzer dataset paraphrase data/form-v1 --variants 2
```

The legacy `generate-questions`, `validate-generation`, and `review refresh` commands also accept
`--llm-paraphrases` as an explicit opt-in. Without that flag they produce
canonical text offline.

Configure the endpoint with `FORM_MODEL_LLM_BASE_URL`,
`FORM_MODEL_LLM_MODEL`, and optionally `FORM_MODEL_LLM_API_KEY`. Check the
model's license and output-use terms and do not commit credentials.

Only `question.text` comes from the LLM. Poem text, option IDs and order,
criteria, targets, and split assignments remain generator-owned. Responses must
contain every requested example ID exactly once and the requested number of
distinct, nonempty, single-line variants. Invalid responses stop generation.

Requests are batched and cached in `.cache/form_model/paraphrases.json`. Set
`FORM_MODEL_PARAPHRASE_CACHE` to another path or an empty string to disable disk
caching. Prompted preservation of names, numbers, negation, and meaning is not
proof of semantic equivalence; review the variants.

## Training and evaluation boundaries

Paraphrases retain their canonical `source.spec`, `form_group`, operator
metadata, and split assignments. Existing form/operator holdouts therefore keep
variants together. This is not a held-out-paraphrase evaluation; a separate
wording holdout is needed to measure robustness to unseen question styles.

Fixture data can contain many negative named-form labels. Use
`form-analyzer dataset show` to inspect class coverage. Positive real poems or
additional realizers, real-poem domain evaluation, analyzer review, and dataset
balancing remain separate tasks.
