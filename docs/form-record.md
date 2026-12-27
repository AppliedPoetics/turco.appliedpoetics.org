# Form record, schema version 0.2.0

`form-analyzer analyze` emits one JSON object per poem. It is an analyzer
record, not a probability estimate from the future discriminative model.
Version 0.1.0 records and reports remain preserved under `reports/analyzer/baseline/`.

## Top-level fields

- `schema_version`: record schema version, currently `0.2.0`.
- `analyzer`: implementation and Prosodic versions plus every relevant
  configuration choice: rhyme relations, repetition, slant cap, grouping,
  poem-meter selection, and poem-structure analysis.
- `source`: caller-supplied path or corpus identity; empty by default.
- `text`: original plain-text poem, including stanza breaks.
- `lines`: ordered line records with stable one-based poem line numbers.
- `stanzas`: stanza membership, rhyme groups, schemes, accepted links,
  conflicts, and label status.
- `summary`: counts, dominant meter/foot labels, pronunciation coverage,
  meter-consensus evidence, and label-status counts.
- `warnings`: non-fatal conditions such as missing parses, truncated
  alternatives, rhyme conflicts, skipped global rhyme, or narrowly documented
  input sanitation. Sanitation never changes the record's original `text`.
- `poem_structure`: optional poem-wide structure described below.
- `form_matches`: optional evidence-producing whole-form results described in
  [form-specs.md](form-specs.md).

## Line records

Each line includes its stanza, text, final lexical word, syllable count, and
word records. Word records contain IPA syllables, stress/heaviness, Prosodic's
pronunciation source (`dict`, `tts`, or another upstream value), and all direct
CMUdict ARPABET variants found for the normalized token.

`meter` contains the selected parse:

- `pattern`: weak/strong position string (`-`/`+`).
- `stress`: realized lexical stress string.
- `scansion`: derived `w`/`s` scansion used for foot grouping.
- `feet`: classical foot patterns.
- `foot_type`: dominant complete-foot classification, with Prosodic's label as
  fallback.
- `beat_count`: Prosodic's peak count, recorded separately from `len(feet)`.
- `score`: weighted metrical-constraint violation score.
- `weight`: set for alternatives; null for the selected parse itself.

`meter_selection` is `line` for an independent choice, `poem_consensus` when
poem-wide evidence changed the choice, or `not_analyzed`. Poem consensus is
used only with sufficient support and never overrides an independent parse by
more than `poem_meter_max_delta` score points (default 1.0).

`alternatives` retains up to 32 pattern-deduplicated parses by default. It
preserves the best parse, representatives of different foot families and
pattern lengths, then remaining candidates in score order. `weight` is
`softmax(-score)` over the retained set. **These are heuristic analyzer
ambiguity weights, not calibrated probabilities.** A warning records truncation
when additional distinct patterns exist.

`rhyme_group` is a one-based local stanza group. Groups are named in
first-occurrence order. Lines with no partner remain in distinct singleton
groups so predicted and gold schemes can be compared without special-casing
unrhymed lines. When rhyme analysis is disabled, the group is zero.

## Label status

Every line has a `label_status` for meter and rhyme:

- `hard`: sufficiently direct evidence for a hard training label;
- `soft`: ambiguity remains, so use alternatives/evidence rather than a single
  authoritative answer;
- `abstain`: conflicting or unavailable evidence means the line should not
  supply a hard label;
- `not_analyzed`: the corresponding analyzer stage was disabled.

Meter becomes soft when competing parses have equal scores or poem consensus
changes the independent choice. Rhyme becomes soft for slant/assonance
relations and singleton/no-direct-link cases. Rhyme grouping conflicts cause
abstention. These are deterministic policy labels, not learned confidence
scores. Stanza status is the most cautious status among its lines.

## Rhyme evidence

The analyzer compares every line pair within each stanza. Accepted relations
are configurable; the default is `perfect` plus `slant`, with repeated end words
represented separately as `repetition`. `rhyme_links` stores relation type,
scalar rime distance when finite, and nucleus/coda distances when available.
The default slant rule also requires nucleus distance at most 0.5; the cap is
configurable and can be disabled for baseline comparisons.

The default `hybrid` grouping gives perfect/repetition links ordinary
transitive grouping, then merges strong groups through slant/assonance links
only when cross-group evidence meets `rhyme_merge_min_support` (1.0, meaning
every pair, by default). Strict `complete`
grouping instead requires direct links for every within-group pair. Both avoid
inferring A–C merely from A–B and B–C. Incomplete or competing attachments are
preserved in `conflicts` and warnings. `transitive` grouping remains available
to reproduce the old union-find behavior.

Chicago `RHYME` labels are local stanza labels. Cross-stanza `RHYME-POEM`
labels are parsed and retained by the corpus reader but are not part of the Analyzer
local-scheme score.

## Poem-wide structure

When enabled, `poem_structure` contains:

- stanza lengths, syllable patterns, and selected meter patterns;
- global rhyme groups, scheme, and accepted cross-stanza as well as local links;
- exact repeated lines and repeated end words with line/stanza locations;
- near-repeated cross-stanza lines with sequence similarity;
- closing repetitions of earlier lines in the final stanza.

Global rhyme uses the same relation and grouping policy as local rhyme. It is
limited to 80 lines by default to avoid unrestricted all-pairs comparison on
very long poems. A `global_rhyme_skipped` warning is explicit when that limit
applies. Repetition records remain available even when global rhyme is skipped.

## Reproducibility and limitations

- Meter is English-only and inherits Prosodic's constraints and pronunciation
  behavior. eSpeak fallback pronunciations may differ from historical or
  dialectal readings in the gold corpora.
- Poem consensus is an analyzer heuristic, not a pronouncement that a poem
  cannot mix meters. Its support and coverage are recorded in the summary.
- Haider reports separate exact-line accuracy, length match rate, position
  accuracy on length-matched lines, retained-alternative coverage, foot count,
  and beat count. These metrics should not be silently interchanged.
- Rhyme-scheme accuracy and pairwise rhyme metrics answer different questions.
  Complete grouping can eliminate transitive false positives while splitting
  true groups; inspect both precision and recall.
- Whole-form matches are matches to explicit specs, not proof of poetic quality
  or of every historical variant.
