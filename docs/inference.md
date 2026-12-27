# Neural inference with `ask`

`form-analyzer ask` loads an Training `OptionDebertaClassifier` checkpoint and answers
one natural-language question about one plain-text poem. It does not invoke the
symbolic analyzer and does not generate poetry.

## Form identification

```bash
form-analyzer ask poem.txt "What form is this?" \
  --checkpoint checkpoints/form-small/best_model

form-analyzer ask poem.txt "Can you tell what kind of poem this is?" \
  --checkpoint checkpoints/form-small/best_model
```

Recognized form-identification wording automatically creates a `choice` question
using every analyzer named-form specification plus `none`. The user's original
question text is preserved; it is not rewritten into a canonical template.

Restrict the candidate forms explicitly:

```bash
form-analyzer ask poem.txt "Which form does this poem use?" \
  --checkpoint checkpoints/form-small/best_model \
  --forms pantoum,villanelle,shakespearean_sonnet
```

The complete structural specifications remain attached to the option criteria.
`none` is included to avoid forcing one of the supplied forms.

## Other questions

The neural architecture is an option classifier, not an open-ended text
generator. Non-form questions therefore require at least two choices:

```bash
form-analyzer ask poem.txt "Is this poem fourteen lines long?" \
  --checkpoint checkpoints/form-small/best_model \
  --options true,false

form-analyzer ask poem.txt "Which rhyme scheme is present?" \
  --checkpoint checkpoints/form-small/best_model \
  --options abab,aabb,abcb,abba
```

`true,false` creates a `noul` question; other option sets create `choice`.
Custom option criteria currently identify the user-supplied choice. Named-form
identification has richer criteria derived from the registry.

## Output and calibration

Human-readable output shows the top option and the full probability distribution.
Use `--json` for machine-readable output:

```bash
form-analyzer ask poem.txt "What form is this?" \
  --checkpoint checkpoints/form-small/best_model --json
```

If `temperature.json` exists beside the checkpoint's run-level `summary.json`,
the temperature for the question type is applied before softmax. The output
records the temperature, checkpoint, token limit, and phonetic setting.

The loader reads `max_length`, `max_options`, and `phonetic` from the training
summary when available. Override token length with `--max-length` or disable the
phonetic side channel with `--no-phonetic`. Use `--device cpu`, `--device cuda`,
or the default `auto`.

## Interpretation boundaries

A distribution is meaningful only for the supplied options and the model's
training coverage. `none` does not enumerate every possible unrecognized form,
and a high probability does not establish historical authorship, poetic quality,
or a variant outside a strict structural specification. Inference tests use a
small fake encoder; they do not claim accuracy for a real checkpoint.
