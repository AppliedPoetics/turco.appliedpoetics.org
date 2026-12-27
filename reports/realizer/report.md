# Realizer grammar and realizer gate

- Positive instances matched: 9/9
- Near-misses flagged: 21/21
- Intended constraints detected: 21/21
- Gate: PASS

| Kind | Spec | Seed | Result | Broken constraint |
| --- | --- | ---: | --- | --- |
| positive | rhymed_quatrain | 0 | match | — |
| near_miss | rhymed_quatrain | 0 | not_match | rhyme |
| near_miss | rhymed_quatrain | 0 | not_match | syllable_count |
| positive | iambic_quatrain | 0 | match | — |
| near_miss | iambic_quatrain | 0 | not_match | rhyme |
| near_miss | iambic_quatrain | 0 | not_match | stress |
| positive | refrain_octave | 0 | match | — |
| near_miss | refrain_octave | 0 | not_match | rhyme |
| near_miss | refrain_octave | 0 | not_match | syllable_count |
| near_miss | refrain_octave | 0 | not_match | repetition |
| positive | rhymed_quatrain | 1 | match | — |
| near_miss | rhymed_quatrain | 1 | not_match | rhyme |
| near_miss | rhymed_quatrain | 1 | not_match | syllable_count |
| positive | iambic_quatrain | 1 | match | — |
| near_miss | iambic_quatrain | 1 | not_match | rhyme |
| near_miss | iambic_quatrain | 1 | not_match | stress |
| positive | refrain_octave | 1 | match | — |
| near_miss | refrain_octave | 1 | not_match | rhyme |
| near_miss | refrain_octave | 1 | not_match | syllable_count |
| near_miss | refrain_octave | 1 | not_match | repetition |
| positive | rhymed_quatrain | 2 | match | — |
| near_miss | rhymed_quatrain | 2 | not_match | rhyme |
| near_miss | rhymed_quatrain | 2 | not_match | syllable_count |
| positive | iambic_quatrain | 2 | match | — |
| near_miss | iambic_quatrain | 2 | not_match | rhyme |
| near_miss | iambic_quatrain | 2 | not_match | stress |
| positive | refrain_octave | 2 | match | — |
| near_miss | refrain_octave | 2 | not_match | rhyme |
| near_miss | refrain_octave | 2 | not_match | syllable_count |
| near_miss | refrain_octave | 2 | not_match | repetition |

Positive instances must satisfy every generative constraint. Near-misses must
be rejected and must fail the single constraint named by their mutation record.
`instances.jsonl` contains all generated text and constraint-level evidence.
