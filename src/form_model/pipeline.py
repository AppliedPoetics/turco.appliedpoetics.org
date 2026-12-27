"""End-to-end dataset construction and fine-tuning pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from form_model.dataset import (
    DEFAULT_HOLDOUT_FORMS,
    DEFAULT_HOLDOUT_OPERATORS,
    build_dataset,
    paraphrase_dataset,
)
from form_model.training import run_training


def run_pipeline(
    *,
    config: str | Path,
    data: str | Path,
    fixtures: dict[str, Any] | None = None,
    poems_path: str | Path | None = None,
    holdout_forms: Iterable[str] = DEFAULT_HOLDOUT_FORMS,
    holdout_operators: Iterable[Iterable[str]] = DEFAULT_HOLDOUT_OPERATORS,
    paraphrase: bool = False,
    paraphrase_variants: int = 2,
    smoke: bool = False,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build one dataset and fine-tune from that exact frozen artifact."""
    manifest = build_dataset(
        data,
        fixtures=fixtures,
        poems_path=poems_path,
        holdout_forms=holdout_forms,
        holdout_operators=holdout_operators,
    )
    if paraphrase:
        manifest = paraphrase_dataset(data, variants=paraphrase_variants)
    training = run_training(
        config,
        data=data,
        smoke=smoke,
        device=device,
        output_dir=output_dir,
    )
    result = {
        "pipeline": "dataset_build_and_train",
        "dataset": str(data),
        "dataset_manifest": manifest,
        "training": training,
    }
    run_root = Path(training["best_model"]).parent
    result["summary_path"] = str(run_root / "pipeline-summary.json")
    write_pipeline_summary(result, run_root)
    return result


def write_pipeline_summary(result: dict[str, Any], output_dir: str | Path) -> None:
    """Persist the complete run summary beside the training checkpoint."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "pipeline-summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def format_pipeline_result(result: dict[str, Any]) -> str:
    manifest = result["dataset_manifest"]
    training = result["training"]
    lines = [
        "Pipeline complete",
        f"Dataset: {result['dataset']}",
        f"Training examples: {manifest['training']['examples']}",
        f"Checkpoint: {training['best_model']}",
        f"Training steps: {training['steps']}",
    ]
    if manifest["warnings"]:
        lines.append("Dataset warnings:")
        lines.extend(f"  WARNING: {item}" for item in manifest["warnings"])
    return "\n".join(lines)
