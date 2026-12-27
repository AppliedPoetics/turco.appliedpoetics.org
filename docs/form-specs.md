# Whole-poem form specifications

Version 0.2.0 adds explicit structural checks for `villanelle`, `pantoum`,
`sestina`, and `shakespearean_sonnet`. Run them during analysis:

```bash
form-analyzer analyze poem.txt --forms all
form-analyzer analyze poem.txt --forms villanelle,pantoum
```

The resulting `form_matches` list contains one record per requested form.
Each record includes a status and every constraint's expected value, observed
value, and `pass`/`fail`/`unknown` result.

## Status semantics

- `match`: every constraint passed.
- `not_match`: at least one constraint failed.
- `candidate`: no constraint failed, but at least one could not be evaluated
  because evidence such as global rhyme or meter was unavailable.

A candidate is not a positive classification. A match is a match to the
explicit specification, not proof of poetic quality, authorship, or every
historical variant of the form.

## Included constraints

### Villanelle

Checks 19 lines, five tercets plus a quatrain, two global rhyme groups, and the
two whole-line refrains: line 1 returns at 6, 12, and 18; line 3 returns at 9,
15, and 19.

### Pantoum

Checks 16 lines in four quatrains, local `abab` schemes, and the whole-line
permutation. Lines 2 and 4 of each stanza return as lines 1 and 3 of the next;
the final stanza also closes on lines 3 and 1 of the first stanza.

### Sestina

Checks 39 lines in six sestets plus a three-line envoi, six global end-word
groups, and the `6 1 5 2 4 3` end-word permutation across all six sestets. The
current specification does not attempt to validate words embedded inside the
envoi's lines.

### Shakespearean sonnet

Checks 14 lines in three quatrains plus a couplet, local `abab`, `cdcd`, `efef`,
`gg` schemes, dominant iambic meter, and ten syllables per line. It is a strict
structural specification; unmarked stanza breaks, feminine endings, and other
variants require a custom spec rather than being silently accepted.

## Programmatic use

`form_model.form_specs.FormSpec` can represent custom line counts, stanza
lengths, global rhyme-group counts, whole-line refrains, end-word repetitions,
local schemes, dominant foot type, and syllable counts. `evaluate_form_spec`
returns the same evidence-producing `FormMatch` used by the built-ins.

The analysis cap for global rhyme defaults to 80 lines so very long poems do
not incur unrestricted all-pairs comparison. Raising
`max_global_rhyme_lines` in the Python API increases that limit; the CLI
reports a `global_rhyme_skipped` warning when it applies.
