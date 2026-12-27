import json
from pathlib import Path

import pytest

from form_model.m4_eval import (
    calibration_shift,
    evaluate_distributions,
    write_evaluation,
)
from form_model.questions import Question, QuestionOption, QuestionTriple


def question(question_type="choice"):
    return QuestionTriple(
        "real source text",
        Question(
            "objective_question",
            question_type,
            "Which objective value is supported by the analyzer?",
            (
                QuestionOption("a", "A", "First objective value"),
                QuestionOption("b", "B", "Second objective value"),
            ),
        ),
        {"a": 0.75, "b": 0.25},
        {"corpus": "fixture", "poem_id": "poem-1"},
    )


def test_distribution_evaluation_writes_complete_logs(tmp_path):
    triples = [question(), question("score")]
    predictions = [
        {"probabilities": {"a": 0.8, "b": 0.2}},
        {"probabilities": {"a": 0.1, "b": 0.9}},
    ]
    report = evaluate_distributions(triples, predictions, name="fixture_model")
    assert report["metrics"]["all"]["count"] == 2
    assert report["metrics"]["all"]["accuracy"] == 0.5
    assert report["metrics"]["choice"]["reliability"]

    summary = write_evaluation(report, tmp_path, "real_temperature")
    assert summary["prediction_count"] == 2
    assert summary["disagreement_count"] == 1
    assert summary["error_count"] == 0
    for artifact in summary["artifacts"].values():
        assert Path(artifact).is_file()
    disagreement_path = tmp_path / "real_temperature.disagreements.jsonl"
    records = [json.loads(line) for line in disagreement_path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["question_type"] == "score"
    assert records[0]["question"]["options"]


def test_calibration_shift_reports_real_minus_synthetic_deltas():
    reports = {}
    for name, brier, ece in (
        ("uncalibrated", 0.8, 0.4),
        ("synthetic_temperature", 0.7, 0.3),
        ("real_temperature", 0.5, 0.1),
    ):
        reports[name] = {
            "metrics": {
                "all": {"accuracy": 0.5, "brier": brier, "ece": ece, "kl": 1.0}
            }
        }
    shift = calibration_shift(reports)
    assert shift["deltas"]["real_minus_synthetic_brier"] == pytest.approx(-0.2)
    assert shift["deltas"]["real_minus_synthetic_ece"] == pytest.approx(-0.2)
    assert shift["by_question_type"]["all"]["real_temperature"]["brier"] == 0.5
