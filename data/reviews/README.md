# Human review records

This directory stores small, deliberately reviewable samples rather than
training-label annotations. Files begin with `pending` statuses and are preserved
on subsequent validation runs.

For the generation bundle, inspect `generation/review_sample.jsonl` and compare
each generated target with its analyzer evidence:

- `agree`: the generated target matches the evidence;
- `disagree`: the target is wrong and fails validation;
- `pending`: review remains incomplete.

Include a reviewer identifier and notes for ambiguous cases. Do not approve
records merely to complete validation. Completed reviews and reusable annotation
bundles serve different purposes: this directory contains review audit data,
while `data/annotations/` contains form-evaluation data.

## Browser interface

For a frozen dataset, use:

```bash
form-analyzer review serve --dataset DATASET
```

For the standalone generation bundle, run `form-analyzer review serve`. Open
`http://127.0.0.1:8765`. The interface provides filtering, evidence display,
blind review, and decision history. It appends decisions without changing the
source sample. Backup, lock, and temporary files are ignored by Git. See
`docs/reviewing.md` for SSH tunneling and validation.

Record IDs use the `review-` prefix. Existing bundles and decision logs use the
same migrated IDs so historical decisions remain connected to their records.

When analyzer changes affect question content, use `form-analyzer review refresh`
to archive the old verdict and create a new bundle. Only identical approved
records carry forward; changed records return to pending.
