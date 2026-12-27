# Generation question generator and baselines

- Questions: 89
- Intended near-miss target changes: 7/7
- Machine gate: PASS
- Human review: FAILED
- Overall status: review_failed

| Baseline | Coverage | Accuracy | Brier | KL | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| analyzer_self_consistency | 100.00% | 100.00% | 0.0000 | 0.0000 | 0.0000 |
| uniform_options | 100.00% | 46.07% | 0.5476 | 0.8475 | 0.0592 |

The analyzer self-consistency baseline is not independent evidence of
generalization. Generation cannot pass until the human-review sample is approved.
Review file: `data/reviews/generation/review_sample.jsonl`.
