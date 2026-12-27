# Future annotation bundles

This directory is intentionally versioned in Git. `data/sources/` remains the
place for large external corpus checkouts and is ignored.

Each annotation bundle contains:

- `metadata.json`: bundle version, name, description, creation date, and source
  summary;
- `records.jsonl`: one poem record per line using `SCHEMA.md` (to be added with
  the first real bundle).

`records.jsonl` is currently empty deliberately. It is not fake validation data.
The repository test discovers and validates every bundle below this directory,
then evaluates all expected whole-form statuses. New records therefore exercise
the analyzer automatically without adding a new test function.

Run the current bundle manually with:

```bash
form-analyzer evaluate-annotations data/annotations \
  --output-dir reports/annotations/v0
```

For a new data release, create a sibling directory such as
`data/annotations-v1/` with the same two files. Do not silently edit a reviewed
bundle: make a new version so metric changes can be attributed to data changes.

After evaluating two analyzer or data versions, compare their form outcomes:

```bash
python scripts/compare_annotation_reports.py \
  --baseline reports/annotations/v0/results.jsonl \
  --candidate reports/annotations/v1/results.jsonl \
  --output-dir reports/annotations/regression-v0-v1
```

The comparator reports fixed, introduced, and changed outcomes and separately
counts changes to the expected annotation, so data edits cannot masquerade as
analyzer improvements.
