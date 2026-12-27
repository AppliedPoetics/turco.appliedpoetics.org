# Local human reviewer

The reviewer is a local-only, server-rendered FastAPI application for generated
question targets and form annotations. It supports audit and validation without
turning review into a public annotation platform.

## Start

For the current frozen-dataset workflow:

```bash
form-analyzer dataset build --output data/form-v1
form-analyzer review serve --dataset data/form-v1
```

The dataset manifest selects `review.jsonl`, or `paraphrase_review.jsonl` after
explicit LLM expansion. Decisions are written next to that active review file.

To reproduce the older Generation bundle instead:

```bash
form-analyzer validate-generation --seeds 0
form-analyzer review serve
```

Open **http://127.0.0.1:8765**. The server accepts only loopback connections;
non-loopback hosts are rejected. To review on a droplet, use an SSH tunnel from
your workstation instead of exposing the app:

```bash
ssh -L 8765:localhost:8765 user@your-droplet
# On the droplet:
form-analyzer review serve
# On your workstation, open http://127.0.0.1:8765
```

`--open-browser` opens the local browser automatically. `--port` changes the
port. No account system or public deployment is included.

## Review workflow

The queue provides progress totals and filters by status, question type, form,
reviewer, and text search. A record page contains:

- the poem with line numbers and stanza breaks;
- the question and option criteria;
- target probabilities;
- expected and observed constraint evidence;
- source metadata and previous decisions;
- reviewer, status, and notes fields.

Choose `agree`, `disagree`, `unclear`, or `pending`. Notes are required for
`disagree` and `unclear`. Save advances to the next record when available.

The reviewer field is a dropdown that defaults to **Doug**, so no name entry is
needed. Select **Other…** only for a different reviewer and enter that name.
Customize the default with `--reviewer NAME` or supply a comma-separated
dropdown list with `--reviewer-options "Doug,Reviewer Two"`.

### Blind review

Start with:

```bash
form-analyzer review serve --blind
```

Targets, analyzer evidence, mutation metadata, and previous decisions are hidden
initially. Review the poem and question first, then select **Reveal analyzer
evidence** to compare your judgment with the analyzer. This reduces anchoring;
it does not make review infallible.

## Decision storage and gate

The source sample is never rewritten. Decisions are appended to
`data/reviews/generation/decisions.jsonl` with:

- stable record ID;
- reviewer and UTC timestamp;
- previous and new status;
- notes;
- analyzer version and bundle name.

Writes use a process/thread lock, a filesystem lock, a temporary file, and an
atomic replace. The previous decision log is backed up as `decisions.bak`.
Temporary, lock, and backup files are ignored by Git.

The latest decision per record wins. `validate-generation` reads the same decision log, so
UI decisions affect the validation state without manual JSONL editing:

```bash
form-analyzer validate-generation --seeds 0 \
  --decisions data/reviews/generation/decisions.jsonl
```

The gate is `passed` only when every record's latest status is `agree`. Any
`disagree` fails it; `unclear` and `pending` leave it incomplete. Older review
files without a decision log remain supported.

## Refreshing a reviewed bundle

When an analyzer fix changes question content or targets, do not overwrite the
reviewed sample or its verdict. Create an archive and a fresh version:

```bash
form-analyzer review refresh \
  --review-file data/reviews/generation/review_sample.jsonl \
  --decisions data/reviews/generation/decisions.jsonl \
  --output-dir data/reviews/generation-v1 \
  --archive-name archive-v0 \
  --reason "Fix near-miss poem text/target alignment"
```

The refresh:

1. copies the original sample and decisions into `archive-v0`;
2. regenerates questions with the current analyzer;
3. carries forward `agree` decisions only when normalized question identity,
   text, target, and provenance all match;
4. leaves changed, missing, or non-approved records `pending`;
5. writes `metadata.json` with counts and the refresh reason.

Start the refreshed reviewer with:

```bash
form-analyzer review serve \
  --review-file data/reviews/generation-v1/review_sample.jsonl \
  --decisions data/reviews/generation-v1/decisions.jsonl
```

The refresh does not treat old disagreements as approvals and never silently
advances the gate. Later refreshes must use a new output directory and archive
name.

## Security and boundaries

- Loopback only; use SSH tunneling for remote work.
- Each app process issues a per-session token required for POST decisions.
- No LLM can approve records or advance the gate.
- No “approve all” route is provided.
- Review decisions are audit data, not automatic proof of correctness.
- Completed reviews still need versioned reporting and, where appropriate,
  independent confirmation.

## Tests

`tests/test_reviews.py` verifies source immutability, atomic decisions, backups,
latest-decision resolution, queue/detail rendering, POST token rejection, blind
mode, and gate advancement. The actual Generation sample is also loaded and its evidence
view checked.
