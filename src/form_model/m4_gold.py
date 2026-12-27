"""Run M4's existing gold meter/rhyme evaluations with explicit data gaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from form_model.analyzer import FormAnalyzer
from form_model.evaluation import evaluate_chicago, evaluate_haider


def run_gold_evaluations(
    output_dir: str | Path,
    *,
    haider_path: str | Path | None = None,
    chicago_path: str | Path | None = None,
    analyzer: FormAnalyzer | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    analyzer = analyzer or FormAnalyzer()
    results: dict[str, Any] = {}
    for name, path, evaluator in (
        ("haider_meter", haider_path, evaluate_haider),
        ("chicago_rhyme", chicago_path, evaluate_chicago),
    ):
        destination = output / name
        if path is None:
            results[name] = {
                "status": "data_unavailable",
                "gap": f"No local {name} source was configured",
            }
            continue
        try:
            summary = evaluator(
                path,
                analyzer=analyzer,
                output_dir=destination,
                limit=limit,
            )
        except Exception as error:
            results[name] = {
                "status": "evaluation_failed",
                "source": str(path),
                "error": str(error),
                "gap": f"{name} could not be evaluated; see the recorded error",
            }
            continue
        results[name] = {
            "status": "complete",
            "source": str(path),
            "summary": summary,
            "artifacts": {
                "summary": str(destination / "summary.json"),
                "disagreements": str(destination / "disagreements.jsonl"),
                "data_issues": str(destination / "data_issues.jsonl"),
            },
        }
    return results
