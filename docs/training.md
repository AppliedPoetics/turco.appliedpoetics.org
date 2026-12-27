# Training

The trainer fine-tunes `microsoft/deberta-v3-small` (approximately 22M
parameters) as a discriminative option classifier. It runs directly through
PyTorch/Transformers on CPU or ROCm/CUDA and does not use vLLM.

## What the trainer does

- Loads one frozen `training.jsonl` dataset; it never regenerates examples.
- Serializes question, option criteria, and poem text with `<option_N>` markers.
- Adds inline word/CMUdict phoneme-stress features when configured.
- Reads one hidden state per option marker and produces one logit per option.
- Uses a masked softmax and pads variable option counts during evaluation.
- Optimizes soft-target KL + Brier + ordinal earth-mover loss.
- Holds out entire forms and operator combinations for evaluation.
- Selects the best checkpoint on held-out Brier score.
- Fits one temperature per question type on held-out data.
- Reports accuracy, Brier score, KL, ECE, and reliability bins before and after
  temperature scaling, plus analyzer and uniform baselines.

The optional `llm_baseline` is an answering baseline, not a paraphrase generator.
It is false in the included configurations.

## Complete pipeline

Build a new dataset and train from that exact artifact:

```bash
form-analyzer pipeline run configs/train-small.json \
  --fixtures configs/fixtures.json \
  --data data/form-v1 \
  --output-dir checkpoints/form-small
```

The run writes `pipeline-summary.json` beside the checkpoint. Add `--poems`,
`--paraphrase`, `--smoke`, or `--device` as needed. Dataset construction is
offline unless paraphrasing is explicitly requested.

## Independent dataset and training operations

```bash
form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --output data/form-v1
form-analyzer dataset show data/form-v1
form-analyzer train configs/train-small.json --data data/form-v1
```

Run two optimizer steps against an existing dataset:

```bash
uv sync --extra dev
rocm-smi  # when applicable

form-analyzer train configs/train-smoke.json \
  --data data/form-v1 \
  --smoke --device cuda --output-dir checkpoints/form-smoke
```

Use `--device cpu` for a CPU-only environment. `auto` selects CUDA when
available. BF16 autocast is enabled only when the device reports support. The
first run downloads the backbone into the shared Hugging Face cache.

## Configuration

Main fields are:

- `backbone`, `max_length`, `max_options`, and `phonetic`;
- `batch_size`, `epochs`, `max_steps`, and `learning_rate`;
- `eval_every`, `log_every`, `warmup_ratio`, and `weight_decay`;
- `device`, `bf16`, and `num_workers`;
- `holdout_forms` and `holdout_operator_combinations`;
- optional `llm_baseline`.

Operator combinations use subset matching: holding out `repetition + rhyme`
also holds out forms with other primitives present. Keep these settings aligned
with the dataset manifest's recorded assignments.

Legacy `seeds` and `llm` config keys are ignored or mapped for compatibility;
they no longer control data generation. Use a fixture config for generation and
`llm_baseline` for the answering baseline.

## Artifacts

```text
checkpoints/form-small/
  best_model/
    config.json
    model.safetensors
    option_head.pt
    tokenizer files
  summary.json
  temperature.json
  training_log.jsonl
  pipeline-summary.json  # when run through `pipeline run`
```

`option_head.pt` is required as well as the backbone. The training summary
includes configuration, split metadata, checkpoint step, temperatures, baseline
metrics, and validation results. Use `form-analyzer ask` with `best_model` for
inference.

## Validation and limitations

`training_validation.status` is `metrics_reported` when held-out form/operator
evaluation and per-type temperature scaling are present. This confirms that
metrics were produced, not that the model is accurate or calibrated on natural
poetry.

The included fixtures are small and cover only built-in generative forms.
Villanelle, ghazal, pantoum, and broader real-poem generalization still require
positive data and real-poem evaluation. A successful smoke run proves
tokenization, training, checkpointing, and metric generation—not model quality.

## Tests

`tests/test_training.py` uses small fake encoders for collation, loss/backprop,
operator holdouts, variable-option evaluation, checkpoints, and calibration.
`tests/test_dataset.py` verifies frozen-data loading, and `test_pipeline.py`
checks end-to-end operation ordering. The explicit `--smoke` option tests the
real backbone when run with a configured environment.
