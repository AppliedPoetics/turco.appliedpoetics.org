# M5 model-backed proposer report

## Outcome

- Status: **shortlist_ready**
- Feasible candidates scored: **33**
- Shortlisted specifications: **6**
- Rejected before scoring: **0**
- M4 model scoring: **available**
- Poem realization and skeleton instantiation: **disabled**

## Shortlist

| Rank | Candidate | Detectability ↑ | Brier ↓ | Accuracy | Coverage | Diversity |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `iambic_quatrain+refrain_octave~crossover+iambic_quatrain+refrain_octave~crossover+iambic_quatrain~stanza_split~crossover~crossover` | 0.595 | 0.405 | 76.39% | 100.00% | 0.496 |
| 2 | `iambic_quatrain+refrain_octave~crossover+iambic_quatrain~stanza_split~crossover~syllable_shift` | 0.583 | 0.417 | 72.37% | 100.00% | 0.293 |
| 3 | `iambic_quatrain+refrain_octave~crossover~stanza_merge` | 0.506 | 0.494 | 66.67% | 100.00% | 0.248 |
| 4 | `iambic_quatrain~stanza_split~rhyme_swap` | 0.559 | 0.441 | 68.75% | 100.00% | 0.179 |
| 5 | `iambic_quatrain~stanza_split~stanza_split` | 0.560 | 0.440 | 69.32% | 100.00% | 0.127 |
| 6 | `iambic_quatrain+rhymed_quatrain~crossover~repeat_add+iambic_quatrain~stanza_split~rhyme_swap~crossover` | 0.454 | 0.546 | 66.56% | 100.00% | 0.210 |

The top candidate reaches 76.39% self-test accuracy with Brier 0.4054 and full analyzer evidence coverage.

## Parent mix and scoring evidence

- **Rank 1:** iambic_quatrain=0.21, refrain_octave=0.29, rhymed_quatrain=0.15, other=0.35
- **Rank 2:** iambic_quatrain=0.27, refrain_octave=0.33, rhymed_quatrain=0.18, other=0.22
- **Rank 3:** iambic_quatrain=0.29, refrain_octave=0.39, rhymed_quatrain=0.20, other=0.12
- **Rank 4:** iambic_quatrain=0.40, refrain_octave=0.27, rhymed_quatrain=0.27, other=0.07
- **Rank 5:** iambic_quatrain=0.39, refrain_octave=0.26, rhymed_quatrain=0.26, other=0.10
- **Rank 6:** iambic_quatrain=0.25, refrain_octave=0.35, rhymed_quatrain=0.17, other=0.23

Parent mix is normalized structural constraint inheritance, not ground-truth ancestry. Model detectability is `max(0, 1 - Brier) × evidence_coverage`. Feasibility is symbolic/structural evidence, not a proof of full lexical satisfiability.

## Evaluation provenance and limitations

- M4 checkpoint: `checkpoints/m4-full/20261227T001807Z-448e9a050397/best_model`
- Real temperatures: `{'choice': 1.100000023841858, 'noul': 1.350000023841858, 'score': 1.25}`
- Held-out real evaluation poems: **16**
- Analysis errors: **0**
- Targets are analyzer labels on held-out real poems, **not independent gold**.
- Scores measure constraint detectability, not poetic quality or human preference.
- Candidate metrics are not directly comparable to the M4 test-set metrics.

## Artifacts

- Complete shortlist and evidence: `reports/m5-full/shortlist.json`
- Human-readable report: `reports/m5-full/report.md`
