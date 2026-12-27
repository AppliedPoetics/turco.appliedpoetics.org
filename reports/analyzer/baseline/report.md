# Analyzer agreement report

Analyzer evaluation requires agreement to be measured and reported; the project outline
does not define a minimum passing percentage. These results therefore report
coverage, errors, and disagreements without inventing a pass/fail threshold.
Machine-readable summaries and complete JSONL logs accompany this report.

## Haider EPG64 meter

- Source: `data/sources/haider`
- Generated: 2026-12-26T15:14:14.929999+00:00
- Corpus coverage: 1212 evaluated lines out of
  1218 seen, across 62 evaluated
  poems out of 62 seen.
- Analyzer errors: 0; invalid gold records:
  6.

| Metric | Value |
| --- | ---: |
| Exact best-parse line accuracy | 56.93% |
| Gold found in retained alternatives | 66.17% |
| Predicted/gold pattern length match | 84.57% |
| Position accuracy on length-matched lines | 92.00% |
| Derived foot-type accuracy | 75.34% |
| Foot-count accuracy | 74.57% |
| Line evaluation coverage | 99.51% |

Logs: [disagreements](haider/disagreements.jsonl) ·
[data issues](haider/data_issues.jsonl) ·
[summary](haider/summary.json)

## Chicago English rhyme

- Source: `data/sources/chicago`
- Generated: 2026-12-26T15:20:06.994308+00:00
- Accepted rhyme relations: perfect, slant.
- Corpus coverage: 11597 evaluated stanzas out of
  11618 seen, across 1322 poems.
- Analyzer errors: 0; analyzer warnings:
  1; invalid gold records:
  21.
- Pair counts: 50076 true positive,
  31192 false positive, and
  8730 false negative.

| Metric | Value |
| --- | ---: |
| Exact stanza-scheme accuracy | 47.27% |
| Pairwise rhyme precision | 61.62% |
| Pairwise rhyme recall | 85.15% |
| Pairwise rhyme F1 | 71.50% |
| Stanza evaluation coverage | 99.82% |

Logs: [disagreements](chicago/disagreements.jsonl) ·
[data issues](chicago/data_issues.jsonl) ·
[summary](chicago/summary.json)

## Reading the results

Haider's alternative coverage is an ambiguity diagnostic, not best-parse
accuracy. Position accuracy is conditional on equal pattern lengths and is
reported alongside the length match rate to avoid hiding length failures.
Chicago's pairwise scores can remain high when exact schemes fail, because one
missed or spurious link changes the partition of an entire stanza. Use the
JSONL records to inspect those cases individually.
