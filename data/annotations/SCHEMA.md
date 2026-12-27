# Annotation record schema 0.1.0

Each nonblank line of `records.jsonl` is a JSON object:

```json
{
  "schema_version": "0.1.0",
  "id": "unique-stable-poem-id",
  "language": "en",
  "split": "future",
  "text": "First line of the poem\nSecond line",
  "source": {
    "origin": "Book, archive, or collection",
    "title": "Poem title",
    "author": "Poet name",
    "license": "CC0-1.0",
    "url": "https://example.org/source"
  },
  "review": {
    "status": "reviewed",
    "reviewers": ["initials-or-stable-id"],
    "notes": "Variant, ambiguity, or adjudication notes"
  },
  "annotations": {
    "named_forms": [
      {"name": "villanelle", "status": "match"},
      {"name": "pantoum", "status": "not_match"}
    ]
  }
}
```

## Required fields

- `schema_version`, `id`, `text`, `source.origin`, `source.license`, and
  `review.status` are required.
- `language` currently must be `en`.
- `split` may be `development`, `validation`, `future`, or null. `future` is for
  new records that must not influence current configuration choices.
- `review.status` may be `unreviewed`, `reviewed`, `adjudicated`, or
  `synthetic-test-fixture`. Synthetic fixtures must never be described as
  independent human validation.
- Every expected form has a `name` and `status`: `match`, `candidate`, or
  `not_match`. `candidate` means no failed constraint but unavailable evidence,
  not a positive match.

Additional structural annotations may be added under `annotations` in future
schema versions without changing the required provenance fields. Stable IDs and
versioned bundles let regression reports distinguish analyzer changes from data
changes.
