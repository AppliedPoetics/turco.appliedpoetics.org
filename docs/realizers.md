# Grammar and realizers

The realization layer provides a JSON form-spec language, a deterministic
CMUdict/Prosodic realizer, and mutations that break one constraint at a time. Generated lines are **diagnostic filler**, not finished
poems and not a poem-generation feature.

## Generative specification

Each stanza contains ordered line specifications:

```json
{
  "schema_version": "0.1.0",
  "name": "example_quatrain",
  "stanzas": [
    {
      "lines": [
        {"syllables": 10, "stress": "-+-+-+-+-+", "rhyme": "a"},
        {"syllables": 10, "stress": "-+-+-+-+-+", "rhyme": "b"},
        {"syllables": 10, "stress": "-+-+-+-+-+", "rhyme": "a"},
        {"syllables": 10, "stress": "-+-+-+-+-+", "rhyme": "b"}
      ]
    }
  ]
}
```

- `syllables` is required and must be positive.
- `stress` is optional, contains only `-` and `+`, and must match the syllable
  count. It is independent of the syllable constraint.
- `rhyme` is an optional global group label. Equal labels must rhyme; different
  labels must remain distinct.
- `repeat_of` is an optional one-based global source line. Sources must precede
  the repeated line. Whole-line repetition is independent of end-word rhyme.

`GenerativeFormSpec.from_dict` and `to_dict` provide validated JSON round trips.
Built-in fixtures are `rhymed_quatrain`, `iambic_quatrain`, and
`refrain_octave`.

## Realization

```bash
form-analyzer realize rhymed_quatrain --seed 42 --near-misses --analyze
form-analyzer realize path/to/spec.json --seed 42 --output instance.json
```

The realizer uses one-syllable CMUdict candidates. It requires:

1. CMUdict stress and syllable compatibility;
2. Prosodic lexical compatibility;
3. perfect rhyme inside each rhyme group;
4. no rhyme between different groups;
5. full-line Prosodic syllable and stress agreement, with deterministic retries.

These checks were added because a candidate that works in one pronunciation
system can fail in the other. Random seeds make fixtures reproducible but do
not bypass those checks.

## Near-misses

Each mutation changes exactly one independent constraint:

| Constraint | Mutation | What remains unchanged |
| --- | --- | --- |
| `rhyme` | Replace an end word with one non-rhyming with every other end word | Stress and syllable count |
| `syllable_count` | Drop one non-final word from a stress-unconstrained line | Rhyme and other constraints |
| `stress` | Flip one non-final stressed/unstressed syllable | Rhyme and syllable count |
| `repetition` | Change one non-final word in a repeated line | Rhyme, syllables, and the source line |

Syllable mutations are only offered for lines without a separate stress
constraint, preventing accidental double violations. Repeated sources and
repeated targets are protected from rhyme mutations for the same reason.

## Gate

```bash
form-analyzer validate-realizers --seeds 0,1,2 --output-dir reports/realizer
```

The gate requires:

- every positive instance to return `match`;
- every near-miss to return `not_match`;
- every near-miss to fail the exact constraint named by its mutation.

`summary.json` contains counts and `check_pass`; `report.md` is the readable
summary; `instances.jsonl` retains generated text and constraint-level evidence.
The JSONL instance file is generated locally and ignored by Git, while the
summary and report are versioned.

The gate is deliberately small and synthetic. It verifies the generator and
analyzer can work together, not that the analyzer handles all natural poetry or
all pronunciation variants. Future annotation bundles provide independent data
for the next iteration.

## Current checkpoint

The three-seed run is **PASS**: 9/9 positive instances match, all 21 near-misses
are rejected, and all 21 intended constraints are detected. See
`reports/realizer/summary.json` and `reports/realizer/report.md`.
