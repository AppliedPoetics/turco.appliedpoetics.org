"""M4 distribution evaluation and complete prediction/disagreement artifacts."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from form_model.baselines import _metrics, _top_option
from form_model.questions import QuestionTriple


def evaluate_distributions(
    triples: list[QuestionTriple],
    predictions: list[dict[str, Any]],
    *,
    name: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(triples) != len(predictions):
        raise ValueError("Predictions must align one-to-one with questions")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    outputs = []
    for triple, prediction in zip(triples, predictions, strict=True):
        distribution = {
            key: float(value) for key, value in prediction["probabilities"].items()
        }
        predicted_top = _top_option(distribution, triple)
        target_top = _top_option(triple.target, triple)
        identifiers = [option.identifier for option in triple.question.options]
        brier = sum(
            (distribution.get(identifier, 0.0) - triple.target.get(identifier, 0.0))
            ** 2
            for identifier in identifiers
        )
        kl = sum(
            probability
            * (
                math.log(max(probability, 1e-9))
                - math.log(max(distribution.get(identifier, 1e-9), 1e-9))
            )
            for identifier, probability in triple.target.items()
            if probability > 0
        )
        record = {
            "question_key": triple.question.key,
            "question_type": triple.question.type,
            "question": triple.question.to_dict(),
            "source": triple.source,
            "predicted": distribution,
            "target": triple.target,
            "predicted_top": predicted_top,
            "target_top": target_top,
            "correct": predicted_top == target_top,
            "confidence": max(distribution.values()) if distribution else 0.0,
            "brier": brier,
            "kl": kl,
        }
        grouped[triple.question.type].append(record)
        outputs.append(record)
    metrics = {
        question_type: _metrics(records) for question_type, records in grouped.items()
    }
    metrics["all"] = _metrics(outputs)
    return {
        "baseline": name,
        "metadata": metadata or {},
        "questions": len(triples),
        "answered": len(outputs),
        "coverage": len(outputs) / len(triples) if triples else 0.0,
        "errors": [],
        "metrics": metrics,
        "outputs": outputs,
    }


def write_evaluation(
    report: dict[str, Any], directory: str | Path, stem: str
) -> dict[str, Any]:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    outputs = report.pop("outputs")
    errors = report.pop("errors")
    disagreements = [record for record in outputs if not record["correct"]]
    paths = {
        "metrics": output / f"{stem}.json",
        "predictions": output / f"{stem}.predictions.jsonl",
        "disagreements": output / f"{stem}.disagreements.jsonl",
        "errors": output / f"{stem}.errors.jsonl",
    }
    paths["metrics"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for key, records in (
        ("predictions", outputs),
        ("disagreements", disagreements),
        ("errors", errors),
    ):
        paths[key].write_text(
            "".join(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
    return {
        **report,
        "artifacts": {key: str(path) for key, path in paths.items()},
        "prediction_count": len(outputs),
        "disagreement_count": len(disagreements),
        "error_count": len(errors),
    }


def calibration_shift(
    reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize metric deltas between raw, synthetic, and real calibration."""
    required = {"uncalibrated", "synthetic_temperature", "real_temperature"}
    missing = required - set(reports)
    if missing:
        raise ValueError(f"Missing calibration reports: {', '.join(sorted(missing))}")
    summary: dict[str, Any] = {}
    for question_type in ("noul", "choice", "score", "all"):
        values = {}
        for name in sorted(required):
            metrics = reports[name]["metrics"].get(question_type)
            if metrics is not None:
                values[name] = {
                    key: metrics[key] for key in ("accuracy", "brier", "ece", "kl")
                }
        if values:
            summary[question_type] = values
    deltas = {}
    for metric in ("accuracy", "brier", "ece", "kl"):
        before = reports["synthetic_temperature"]["metrics"]["all"].get(metric)
        after = reports["real_temperature"]["metrics"]["all"].get(metric)
        if before is not None and after is not None:
            deltas[f"real_minus_synthetic_{metric}"] = after - before
    return {"by_question_type": summary, "deltas": deltas}
