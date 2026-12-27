# Human review records

This directory stores small, deliberately reviewable samples rather than
training-label annotations. Files are created with `pending` statuses and are
preserved on subsequent gate runs.

For M2, edit `m2/review_sample.jsonl` after checking each generated target
against its analyzer evidence:

- `agree`: generated target matches the evidence;
- `disagree`: generated target is wrong and blocks the M2 gate;
- `pending`: review remains incomplete.

Include a reviewer identifier and notes for ambiguous cases. Do not mark records
approved merely to advance the gate. Completed reviews and future annotation
bundles serve different purposes: this directory is for milestone acceptance,
while `data/annotations/` is for reusable form-evaluation data.

## M2.5 browser interface

Run `form-analyzer review serve` and open `http://127.0.0.1:8765`. The interface
provides filtering, evidence display, blind review, and decision history. It
stores decisions in `m2/decisions.jsonl` without changing the source sample.
`decisions.bak`, lock, and temporary files are ignored by Git. See
`docs/m2.5.md` for SSH tunneling and the gate workflow.

When analyzer changes affect question content, use `form-analyzer review refresh`
to archive the old verdict and create a new bundle. Only identical approved
records carry forward; changed records return to pending.
