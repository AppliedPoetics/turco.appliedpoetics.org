"""Configuration-driven training from frozen datasets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from form_model.dataset import load_dataset
from form_model.trainer import FormModelTrainer, TrainingConfig


def run_training(
    path: str | Path,
    *,
    data: str | Path,
    smoke: bool = False,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train from an existing dataset without any data-generation side effects."""
    config = TrainingConfig.from_json(path)
    if smoke:
        config = replace(config, epochs=1, max_steps=2, eval_every=2, log_every=1)
    if device is not None:
        config = replace(config, device=device)
    if output_dir is not None:
        config = replace(config, output_dir=str(output_dir))
    triples, _ = load_dataset(data)
    return FormModelTrainer(config).train(triples)
