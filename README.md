# Form model

Tools for symbolic poetry-form analysis and a discriminative DeBERTa model that
answers typed questions with probability distributions. The neural model does
not generate poems.

## Setup

Python 3.12 is recommended:

```bash
uv python install 3.12
uv sync --python 3.12 --extra dev
```

Prosodic uses eSpeak for words missing from its dictionary. On Debian/Ubuntu:

```bash
sudo apt-get install espeak-ng libespeak-ng1 libespeak-ng-dev
```

## Quickstart

### 1. Analyze a poem symbolically

Blank lines delimit stanzas. Analysis is local and does not call an LLM.

```bash
uv run form-analyzer analyze poem.txt --forms all --output poem.form.json
cat poem.txt | uv run form-analyzer analyze - --forms all
```

The resulting form record contains meter, rhyme, repetition, and named-form
constraint evidence. `match` means every constraint in the explicit structural
specification passed; `candidate` means evidence is incomplete, not that the
form is a positive match.

To see which forms have analyzer and realizer specifications:

```bash
uv run form-analyzer forms
```

See [the form-record guide](docs/form-record.md) and
[whole-form specifications](docs/form-specs.md) for fields and limitations.

### 2. Build a frozen training dataset

```bash
uv run form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --output data/form-v1

uv run form-analyzer dataset show data/form-v1
```

This command is offline. It runs the analyzer and writes inspectable artifacts:

```text
data/form-v1/
  canonical.jsonl   # Analyzer-derived questions and labels
  training.jsonl    # Frozen examples consumed by training
  manifest.json     # Coverage, sources, versions, and split assignments
  review.jsonl      # Pending human-review sample
  skipped.jsonl     # Unknown labels and generation failures
```

The manifest reports positive and negative examples for every named form and
warns when a form has no positive coverage. The supplied fixtures are only
quatrains/octaves, so they primarily provide negative named-form supervision.
Add real poems or realizers before expecting useful named-form classification.

Real poems can be included as JSONL with one object per line:

```json
{"id":"poem-001","text":"First line\nSecond line","form_group":"pantoum","source":{"origin":"My licensed collection","license":"CC0-1.0"}}
```

```bash
uv run form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --poems licensed-poems.jsonl \
  --output data/form-v2
```

`form_group` controls held-out-form assignment and is metadata, not an analyzer
label. Only include poems you have permission to use.

#### Optional LLM paraphrases

Paraphrasing is a separate, explicit network-dependent step:

```bash
export FORM_MODEL_LLM_BASE_URL="http://localhost:8000/v1"
export FORM_MODEL_LLM_MODEL="your-open-weights-model-id"
export FORM_MODEL_LLM_API_KEY="optional-key"

uv run form-analyzer dataset paraphrase data/form-v2 --variants 2
```

The LLM rewrites question text only. Canonical labels and options remain intact,
and responses are validated and cached. See [the dataset guide](docs/datasets.md)
for artifact schemas, cache configuration, and review requirements.

Review the exact data being used:

```bash
uv run form-analyzer review serve --dataset data/form-v2
# Open http://127.0.0.1:8765
```

The reviewer is local-only; use SSH tunneling for a remote machine. New datasets
require new review decisions. Approvals from the old review bundles do not
carry over implicitly.

### 3. Run the pipeline and ask a model

Run dataset construction and fine-tuning together. The dataset destination must
be new, and training reads the exact artifact just created:

```bash
uv run form-analyzer pipeline run configs/train-small.json \
  --fixtures configs/fixtures.json \
  --poems licensed-poems.jsonl \
  --data data/form-run-v1 \
  --output-dir checkpoints/form-small
```

The command writes `pipeline-summary.json` beside the checkpoint and prints
coverage warnings. Add `--paraphrase` only after configuring the paraphrase LLM,
or `--smoke` for two optimizer steps.

You can also perform the steps independently. Training from an existing frozen
file does **not** regenerate data, invoke the analyzer, or request paraphrases:

```bash
uv run form-analyzer train configs/train-small.json --data data/form-v2

# Two optimizer steps with explicit output settings:
uv run form-analyzer train configs/train-smoke.json \
  --data data/form-v2 \
  --smoke --device cuda --output-dir checkpoints/form-smoke
```

Ask the saved neural checkpoint a natural-language question:

```bash
uv run form-analyzer ask poem.txt "Can you tell what kind of poem this is?" \
  --checkpoint checkpoints/form-small/best_model
```

Form-identification questions receive the registered form choices and `none`
automatically. Other questions require explicit choices because the model is an
option classifier:

```bash
uv run form-analyzer ask poem.txt "Is this poem fourteen lines long?" \
  --checkpoint checkpoints/form-small/best_model \
  --options true,false
```

`analyze` is the symbolic analyzer; `ask` is neural inference. Neither command
calls the other implicitly. See [the inference guide](docs/inference.md).

## Everyday commands

| Task | Command |
| --- | --- |
| Inspect analyzer/realizer capabilities | `form-analyzer forms` |
| Analyze structure | `form-analyzer analyze poem.txt --forms all` |
| Build canonical data offline | `form-analyzer dataset build --output DATASET` |
| Inspect coverage and warnings | `form-analyzer dataset show DATASET` |
| Explicitly add LLM paraphrases | `form-analyzer dataset paraphrase DATASET` |
| Review a dataset | `form-analyzer review serve --dataset DATASET` |
| Train without regenerating data | `form-analyzer train CONFIG --data DATASET` |
| Build data and train together | `form-analyzer pipeline run CONFIG --data DATASET` |
| Neural question answering | `form-analyzer ask POEM QUESTION --checkpoint MODEL` |

Direct generation and validation commands are also available:
`generate-questions`, `validate-generation`, and `validate-realizers`.

## Contributor and design documentation

- [Current architecture](docs/architecture.md)
- [Analyzer evaluation](docs/experiments.md)
- [Grammar and realizers](docs/realizers.md)
- [Question generation and baselines](docs/generation.md)
- [Human review](docs/reviewing.md)
- [Training](docs/training.md)
- [Dataset artifacts](docs/datasets.md)
- [Extended question generation](docs/extended-questions.md)
- [Neural inference](docs/inference.md)

The earlier generation report contains 89 questions, all 7 intended near-miss
changes, and 12 approved review records. It does not approve newly generated
datasets.

## Reproduce the pinned analyzer baseline

Fetch the pinned sparse corpus checkouts, then run the evaluators:

```bash
uv run python scripts/fetch_corpora.py
uv run form-analyzer evaluate-haider data/sources/haider
uv run form-analyzer evaluate-chicago data/sources/chicago
```

The preserved baseline reports 56.93% exact best-parse accuracy on Haider and
47.27% exact scheme accuracy on Chicago. These are diagnostics for improving the
analyzer, not quality thresholds or evidence of poetic merit. See
[the baseline report](reports/analyzer/baseline/report.md).

## Tests

```bash
uv run python -m pytest
```

## Important boundaries

Analyzer errors can become training labels. Synthetic-to-real calibration shift,
class imbalance, generator artifacts, and LLM paraphrase errors require separate
evaluation. Alternative-parse weights are not calibrated probabilities. The
model scores structural criteria; it does not judge poetic quality.
