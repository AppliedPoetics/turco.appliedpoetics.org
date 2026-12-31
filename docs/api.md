# Turco inference API

Turco answers typed structural questions about poems and proposes poetic **form
specifications**, not generated poems. Every prediction includes the selected
option ID, a probability distribution, and an `answer_source` identifying the
model or analyzer. Model provenance and calibration are available through
dedicated endpoints.

## Swagger and OpenAPI

The running service provides these documentation routes:

- Swagger UI: [`/docs`](https://turco-applied-poetics-dqzu3.ondigitalocean.app/docs)
- ReDoc: [`/redoc`](https://turco-applied-poetics-dqzu3.ondigitalocean.app/redoc)
- OpenAPI 3.1 JSON: [`/openapi.json`](https://turco-applied-poetics-dqzu3.ondigitalocean.app/openapi.json)

These links use the verified App Platform ingress. The configured custom hostname
`turco.appliedpoetics.org` can replace the default host after its external DNS
CNAME is created and certificate provisioning completes.

The checked-in [`openapi.json`](openapi.json) is the same schema exported without
loading model weights. Import it into Swagger Editor, Postman, Insomnia, or an
OpenAPI client generator. Regenerate it after changing the API:

```bash
uv run --no-sync python scripts/export_openapi.py
```

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Model readiness, run ID, device, and calibration temperatures |
| GET | `/version` | Architecture, runtime limits, and per-artifact SHA-256 hashes for both model routes |
| POST | `/v1/predict` | Answer structural `noul`, `choice`, or `score` questions with M6 |
| POST | `/v1/tags` | Classify a poem with canonical source-form tags using M7/V3 |
| POST | `/v1/propose` | Rank form specifications with feasibility and novelty evidence |

Requests and responses use `application/json`. The API does not require training
or evaluation targets and callers must not include them.

## Browser access

The writing lab at `https://appliedpoetics.org` (and its `www` variant) can call
the inference and proposal endpoints directly. Local development origins on port
4321 are also allowed. Set `FORM_MODEL_CORS_ORIGINS` to a comma-separated origin
list to change this allowlist; do not include paths or trailing slashes. Browser
preflights accept `GET` and `POST` with `Accept` and `Content-Type` headers.

## Prediction

```bash
curl -X POST https://turco-applied-poetics-dqzu3.ondigitalocean.app/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "poem": "The wind moves through the trees",
    "questions": [{
      "key": "line_1_syllables",
      "type": "noul",
      "text": "Does line 1 contain exactly 6 syllables?",
      "options": [
        {"id": "true", "text": "True", "criteria": "The statement is correct."},
        {"id": "false", "text": "False", "criteria": "The statement is not correct."}
      ]
    }]
  }'
```

Question types:

- **`noul`**: binary true/false questions.
- **`choice`**: unordered alternatives.
- **`score`**: ordered scores represented by option IDs and criteria.

Option IDs must be unique within a question. A request may contain up to 128
questions; a question may contain up to 16 options. Inference uses at most 384
tokens per question triple.

The OpenAPI response schema and examples describe the `run_id` and `predictions`
envelope. Probabilities for each question sum to 1 subject to floating-point
rounding. Canonical true/false line-syllable questions and open syllable-count
questions with numeric choices are checked by the symbolic analyzer when the
observed count is available among the options. These responses have
`answer_source: "analyzer"`, hard 0/1 distributions, and observed-count evidence.
Other responses use the calibrated model and have `answer_source: "model"`. The
illustrative values in documentation are not evaluation claims.

## Canonical form tagging

`POST /v1/tags` uses the separate M7/V3 form-tag model. The optional `request`
selects mentioned candidate tags; the model input always uses the versioned
canonical question template, so request wording is not passed through unchanged.
For explicit control, supply `tags` instead. Omitting both evaluates every tag in
the bundle and is substantially more expensive than supplying a candidate set.

```bash
curl -X POST https://turco.appliedpoetics.org/v1/tags \
  -H 'Content-Type: application/json' \
  -d '{
    "poem": "Shall I compare thee to a summer’s day?\n...",
    "request": "Is this poem a sonnet or a villanelle?",
    "tags": ["sonnet", "villanelle"]
  }'
```

The response includes each raw `true` probability, its calibrated per-tag
threshold, and an independent acceptance decision. Tags are multi-label rather
than mutually exclusive classes. Deterministic line-count vetoes reject
impossible Villanelle and Sestina classifications (19 and 39 nonempty lines,
respectively), with veto metadata attached to the affected prediction. The
`prompt_version`, `veto_version`, `route`, and model `run_id` are included for
provenance. Directory labels remain weak provenance labels, not guaranteed
literary ground truth.

## Form proposals

```bash
curl -X POST https://turco-applied-poetics-dqzu3.ondigitalocean.app/v1/propose \
  -H 'Content-Type: application/json' \
  -d '{
    "poems": [{"id": "example", "text": "same line\nsame line"}],
    "proposer": {
      "seed": 5,
      "generations": 2,
      "population_size": 8,
      "shortlist_size": 3
    },
    "max_questions_per_candidate": 128
  }'
```

Omit `parents` to use built-in generative specifications, or provide up to 32
versioned `GenerativeFormSpec` JSON objects. Limits are 32 poems, 10 generations,
64 candidates per generation, and 4,096 scored questions per candidate. Responses
include complete specs, feasibility evidence, structural parent mix, lineage,
model detectability, novelty, and diversity values.

## Errors

- **400**: invalid inference/proposal configuration, duplicate option IDs, or too
  many options. The response contains a human-readable `detail` string.
- **422**: JSON body or schema validation failed. FastAPI returns field-level
  validation details.
- **503**: the M5 proposal service is unavailable.

`/health` returning HTTP 200 confirms both the API and model are loaded. App
Platform does not route traffic to a new container until this check succeeds.
