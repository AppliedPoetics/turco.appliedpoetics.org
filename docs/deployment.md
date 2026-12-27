# M4 deployment

Deployment uses two artifacts: a versioned model bundle and a runtime image.
The Python wheel does not contain model weights.

## Build the model bundle

```bash
uv run --no-sync python scripts/package_m4.py \
  --checkpoint checkpoints/m4-full/20261227T001807Z-448e9a050397/best_model \
  --temperature checkpoints/m4-full/20261227T001807Z-448e9a050397/temperature.json \
  --output-dir dist/form-model-m4-v1 \
  --max-length 384 --max-options 16
```

The script copies the required Safetensors, custom option head, tokenizer,
configuration, and calibration files, records their SHA-256 hashes, and writes
`model-manifest.json`. The archive is written beside the bundle directory.
The command refuses to overwrite existing artifacts unless `--force` is supplied.

## Build and run the image

```bash
docker build -f deploy/Dockerfile -t form-model-m4:latest .
MODEL_BUNDLE="$PWD/dist/form-model-m4-v1" docker compose \
  -f deploy/docker-compose.yml up
```

The compose file mounts the bundle read-only at `/opt/form-model`. The service
listens on port 8000. The supplied image is CPU-based; for NVIDIA or ROCm, use
a target-specific base image and matching PyTorch wheel.

## Query the service

Health and version metadata:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/version
```

A true/false prediction:

```bash
curl -X POST http://localhost:8000/v1/predict \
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

The response contains the predicted option and its probability distribution.
Targets are not accepted by the API; they are evaluation labels, not inference
inputs. Choice and ordered-score questions use the same envelope with their
option IDs and criteria. Up to 128 questions and 16 options per question are
accepted per request.

## Propose forms with M5

`POST /v1/propose` runs the complete feasibility, M4 detectability, and
diversity-ranking loop against caller-supplied real poems. It does not generate
poems or skeletons.

```bash
curl -X POST http://localhost:8000/v1/propose \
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

Omit `parents` to use the built-in generative specs, or supply a list of
versioned `GenerativeFormSpec` JSON objects under `parents`. The response
contains complete shortlist entries, feasibility evidence, structural parent
mix, model scores, lineage, novelty, and diversity values. Targets are analyzer
labels on the supplied poems, not independent gold. API limits are 32 poems,
10 generations, 64 candidates per generation, and 4,096 scored questions per
candidate.

## Artifact and environment contract

- Checkpoint: `best_model/model.safetensors` plus `best_model/option_head.pt`.
- Tokenizer: `best_model/tokenizer.json` and `tokenizer_config.json`.
- Calibration: `temperature.json` beside `best_model/`.
- Runtime: Python 3.12, PyTorch, Transformers, Prosodic, CMUdict resources, and
  eSpeak for uncovered pronunciations.
- Inference envelope: maximum 384 tokens and 16 options.
- Planning: approximately 548 MiB for the bundle, several GB for dependencies,
  and 16 GB RAM recommended for CPU inference. GPU requirements depend on batch
  size; the full training job used approximately 35 GB VRAM.

M5 `reports/m5-full/shortlist.json` is separate and is not required for M4
inference.
