"""M3 smoke and configuration-driven training commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from form_model.m2 import generate_questions
from form_model.m3_train import M3Trainer, TrainingConfig


def run_m3_smoke(
    *, output_dir: str = "checkpoints/m3-smoke", device: str = "auto"
) -> dict[str, Any]:
    triples = generate_questions(seeds=(0,))
    config = TrainingConfig(output_dir=output_dir, device=device)
    return M3Trainer(config).train(triples)


def run_m3_config(path: str | Path) -> dict[str, Any]:
    config = TrainingConfig.from_json(path)
    triples = generate_questions(seeds=config.seeds)
    return M3Trainer(config).train(triples)
