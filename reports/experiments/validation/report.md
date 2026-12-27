# Analyzer agreement report

Analyzer evaluation requires agreement to be measured and reported; the project outline
does not define a minimum passing percentage. These results therefore report
coverage, errors, and disagreements without inventing a pass/fail threshold.
Machine-readable summaries and complete JSONL logs accompany this report.

## Haider EPG64 meter

- Source: `data/sources/haider`
- Split: validation.
- Generated: 2026-12-26T15:52:48.099947+00:00
- Corpus coverage: 302 evaluated lines out of
  302 seen, across 15 evaluated
  poems out of 15 seen.
- Analyzer errors: 0; invalid gold records:
  0.

| Metric | Value |
| --- | ---: |
| Exact best-parse line accuracy | 47.35% |
| Gold found in retained alternatives | 57.62% |
| Predicted/gold pattern length match | 81.46% |
| Position accuracy on length-matched lines | 89.68% |
| Derived foot-type accuracy | 68.44% |
| Foot-count accuracy | 69.54% |
| Beat-count accuracy | 67.55% |
| Hard-label exact line accuracy | 66.42% |
| Hard-label line coverage | 45.36% |
| Line evaluation coverage | 100.00% |

Logs: [disagreements](haider-independent/disagreements.jsonl) ·
[data issues](haider-independent/data_issues.jsonl) ·
[summary](haider-independent/summary.json)

## Chicago English rhyme

- Source: `data/sources/chicago`
- Split: validation.
- Generated: 2026-12-26T16:00:01.336691+00:00
- Accepted rhyme relations: perfect, slant.
- Corpus coverage: 2708 evaluated stanzas out of
  2715 seen, across 255 poems.
- Analyzer errors: 0; analyzer warnings:
  0; invalid gold records:
  7.
- Pair counts: 12937 true positive,
  3625 false positive, and
  3708 false negative.

| Metric | Value |
| --- | ---: |
| Exact stanza-scheme accuracy | 41.14% |
| Pairwise rhyme precision | 78.11% |
| Pairwise rhyme recall | 77.72% |
| Pairwise rhyme F1 | 77.92% |
| Hard-label exact scheme accuracy | 95.56% |
| Hard-label pair precision | 97.35% |
| Hard-label pair recall | 97.69% |
| Hard-label pair F1 | 97.52% |
| Hard-label stanza coverage | 18.28% |
| Stanza evaluation coverage | 99.74% |

Logs: [disagreements](chicago-hybrid/disagreements.jsonl) ·
[data issues](chicago-hybrid/data_issues.jsonl) ·
[summary](chicago-hybrid/summary.json)

## Reading the results

Haider's alternative coverage is an ambiguity diagnostic, not best-parse
accuracy. Position accuracy is conditional on equal pattern lengths and is
reported alongside the length match rate to avoid hiding length failures.
Chicago's pairwise scores can remain high when exact schemes fail, because one
missed or spurious link changes the partition of an entire stanza. Use the
JSONL records to inspect those cases individually.
