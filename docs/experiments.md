# Analyzer improvement experiments

## Protocol

Version 0.1.0 reports are preserved under `reports/analyzer/baseline/`. Version 0.2.0
experiments use `form_model.splits` to assign poems deterministically: 80% to
development and 20% to validation. The split is based on salted SHA-256 poem
IDs, not input order or Python's randomized hash.

Development results guide configuration. Validation results are confirmation,
not another threshold-search pass. All configurations remain available through
the CLI; no gold records are edited and no new human annotations are used.

Development contains 47 Haider poems/910 valid lines and 1,067 Chicago
poems/8,889 valid stanzas. Validation contains the remaining 15 Haider poems
and 255 Chicago poems.

## Chicago development results

The baseline configuration is
`--no-repetition --no-slant-nucleus-cap --rhyme-grouping transitive`.
The complete-link experiment uses repetition, a 0.5 slant-nucleus cap, and
strict complete grouping. The hybrid experiment keeps perfect/repetition groups
strong and constrains weak group merges.

| Configuration | Exact schemes | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline transitive | 47.14% | 60.07% | 85.05% | 70.41% |
| Repetition + cap + complete | 43.54% | 73.80% | 78.74% | 76.19% |
| Repetition + cap + hybrid, support 0.5 | 43.46% | 70.85% | 79.49% | 74.92% |
| Repetition + cap + hybrid, support 0.75 | 43.55% | 73.38% | 78.73% | 75.96% |
| Repetition + cap + hybrid, support 1.0 | 43.55% | 73.95% | 78.70% | 76.25% |

Complete grouping improves precision and F1 but splits enough true groups to
lower exact-scheme accuracy. Hybrid grouping preserves strong groups but has
almost the same overall behavior. It produces a much safer selective subset:
hard labels cover 15.93% of stanzas, reach 95.55% exact-scheme accuracy, and
have 93.48% pair precision and 99.21% pair recall. The baseline-to-hybrid
regression records 395 fixed and 714 introduced disagreements, so these gains
must not be described as a uniform improvement. Relaxing weak-merge support to
0.5 or 0.75 does not improve exact accuracy, precision, or F1 over support 1.0,
so 1.0 is the selected configuration for validation.

## Chicago validation results

| Configuration | Exact schemes | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline transitive | 47.71% | 65.91% | 85.42% | 74.41% |
| Selected hybrid | 41.14% | 78.11% | 77.72% | 77.92% |

The hybrid configuration improves precision and F1 but lowers recall and exact
schemes. Its regression against the transitive baseline contains 111 fixed,
289 introduced, and 584 changed disagreements. The full-poem exact-scheme use
case must therefore keep the baseline option visible rather than treating the
hybrid as universally better.

| Hard-label configuration | Coverage | Exact schemes | Pair precision | Pair recall |
| --- | ---: | ---: | ---: | ---: |
| Baseline transitive | 16.29% | 97.28% | 97.53% | 99.18% |
| Selected hybrid | 18.28% | 95.56% | 97.35% | 97.69% |

Hybrid increases hard-label coverage but the baseline's smaller hard subset is
slightly more accurate. Hybrid remains the default for precision-sensitive
label generation because of its full-output precision/F1 and expanded hard
subset, not because it wins every metric. No support thresholds were changed
after seeing validation. See `reports/experiments/validation/chicago-regression/`.

## Haider development results

The independent configuration uses `--no-poem-meter --max-alternatives 16`.
The selected consensus configuration opts into poem consensus with
`--poem-meter`, a maximum score penalty of 0.5, and 32 diverse alternatives.

| Configuration | Exact lines | Alternative coverage | Position accuracy | Foot type | Foot count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 60.11% | 69.01% | 92.73% | 79.46% | 76.24% |
| Consensus, delta 1.0 | 59.89% | 69.01% | 92.92% | 82.60% | 77.02% |
| Consensus, delta 0.5 | 60.33% | 69.01% | 93.01% | 81.37% | 77.24% |

The 0.5 guard keeps the foot-type benefit without the exact-line loss seen at
1.0. It also improves position accuracy over independent selection. Beat count
is reported separately and is not substituted for the more successful foot-
count convention.

For the selected configuration, hard labels cover 50.66% of valid lines and
reach 73.54% exact line accuracy. The regression comparison against independent
selection records 5 fixed disagreements, 4 introduced disagreements, and 25
changed predictions. See `reports/experiments/development/haider-regression/`.

## Haider validation and default decision

| Configuration | Exact lines | Position accuracy | Foot type | Foot count | Beat count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 47.35% | 89.68% | 68.44% | 69.54% | 67.55% |
| Consensus, delta 0.5 | 45.70% | 89.58% | 67.44% | 72.85% | 71.85% |

The development-wide exact/foot-type gain did not generalize to validation.
Consensus still improves foot and beat counts, but those are secondary metrics.
Independent line selection therefore remains the default. Poem consensus is
available explicitly through `--poem-meter`; its evidence and soft-label status
remain in the record for later work rather than being promoted as a confirmed
improvement. No further meter thresholds were tried on validation.

## Reproduction

```bash
form-analyzer evaluate-chicago data/sources/chicago \
  --split development \
  --no-repetition --no-slant-nucleus-cap --rhyme-grouping transitive \
  --output-dir reports/experiments/development/chicago-baseline

form-analyzer evaluate-chicago data/sources/chicago \
  --split development \
  --output-dir reports/experiments/development/chicago-hybrid

form-analyzer evaluate-haider data/sources/haider \
  --split development --poem-meter --poem-meter-max-delta 0.5 \
  --output-dir reports/experiments/development/haider-final

python scripts/compare_analyzer_reports.py \
  --dataset haider \
  --baseline reports/experiments/development/haider-independent \
  --candidate reports/experiments/development/haider-final \
  --output-dir reports/experiments/development/haider-regression
```

The selected validation commands are:

```bash
form-analyzer evaluate-chicago data/sources/chicago \
  --split validation \
  --output-dir reports/experiments/validation/chicago-hybrid

form-analyzer evaluate-chicago data/sources/chicago \
  --split validation \
  --no-repetition --no-slant-nucleus-cap --rhyme-grouping transitive \
  --output-dir reports/experiments/validation/chicago-baseline

form-analyzer evaluate-haider data/sources/haider \
  --split validation --no-poem-meter --max-alternatives 16 \
  --output-dir reports/experiments/validation/haider-independent

python scripts/render_analyzer_report.py \
  --report-dir reports/experiments/validation \
  --haider-dir reports/experiments/validation/haider-independent \
  --chicago-dir reports/experiments/validation/chicago-hybrid
```
