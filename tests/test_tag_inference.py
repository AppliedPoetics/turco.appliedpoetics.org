import pytest
import torch

from form_model.tag_inference import (
    PROMPT_VERSION,
    VETO_VERSION,
    TagInferenceEngine,
    canonical_tag_question,
    structural_veto,
)


class FakePredictor:
    scores = {"sonnet": 4.0, "villanelle": -4.0}

    def predict_logits(self, triples):
        logits = torch.tensor(
            [[self.scores[triple.question.criteria["tag"]], 0.0] for triple in triples]
        )
        targets = torch.zeros_like(logits)
        masks = torch.ones_like(logits, dtype=torch.bool)
        types = [triple.question.type for triple in triples]
        return logits, targets, masks, types


def engine():
    return TagInferenceEngine(
        "/fake/bundle",
        predictor=FakePredictor(),
        tags=("sonnet", "villanelle"),
        thresholds={
            "sonnet": {"threshold": 0.5, "calibrated": True},
            "villanelle": {"threshold": 0.5, "calibrated": True},
        },
    )


def test_canonical_question_uses_trained_template():
    triple = canonical_tag_question("line", "italian-sonnet")
    assert triple.question.text == (
        'Does this poem have the source form or style tag "italian sonnet"?'
    )
    assert triple.question.criteria == {
        "rule": "source_directory_tag",
        "tag": "italian-sonnet",
    }
    assert [option.identifier for option in triple.question.options] == ["true", "false"]


def test_classification_uses_probabilities_and_thresholds():
    result = engine().classify("fourteen lines")
    assert result["prompt_version"] == PROMPT_VERSION
    assert result["accepted"] == ["sonnet"]
    predictions = {item["tag"]: item for item in result["predictions"]}
    assert predictions["sonnet"]["accepted"] is True
    assert predictions["sonnet"]["probability"] > 0.98
    assert predictions["villanelle"]["accepted"] is False
    assert predictions["villanelle"]["probability"] < 0.02


def test_request_wording_does_not_change_model_questions_or_predictions():
    first = engine().classify("poem", request="sonnet or villanelle?")
    second = engine().classify("poem", request="villanelle or sonnet?")
    assert first["request_tags"] == ["sonnet", "villanelle"]
    assert second["request_tags"] == ["sonnet", "villanelle"]
    assert first["predictions"] == second["predictions"]
    assert all(
        item["question"].startswith("Does this poem have the source form or style tag")
        for item in first["predictions"]
    )


def test_open_requests_use_the_same_full_candidate_set():
    first = engine().classify("poem", request="What form is this?")
    second = engine().classify("poem", request="Classify this text.")
    assert first["request_tags"] == ["sonnet", "villanelle"]
    assert second["request_tags"] == ["sonnet", "villanelle"]
    assert first["predictions"] == second["predictions"]


def test_explicit_unknown_tag_is_rejected():
    with pytest.raises(ValueError, match="Unknown source tags"):
        engine().classify("poem", tags=("not-a-form",))


def test_empty_poem_is_rejected():
    with pytest.raises(ValueError, match="nonempty poem"):
        engine().classify("  ")


def test_structural_veto_rejects_impossible_villanelle_despite_high_probability():
    FakePredictor.scores["villanelle"] = 4.0
    result = engine().classify("\n".join(["line"] * 14), tags=("villanelle",))
    prediction = result["predictions"][0]
    assert prediction["probability"] > 0.98
    assert prediction["accepted"] is False
    assert prediction["veto"] == {
        "rule": "line_count",
        "expected": 19,
        "actual": 14,
        "reason": "villanelle requires exactly 19 nonempty lines",
    }
    assert result["veto_version"] == VETO_VERSION
    assert result["poem_line_count"] == 14
    assert result["accepted"] == []


def test_structural_veto_allows_expected_line_count():
    FakePredictor.scores["villanelle"] = 4.0
    result = engine().classify("\n".join(["line"] * 19), tags=("villanelle",))
    assert result["predictions"][0]["accepted"] is True
    assert result["predictions"][0]["veto"] is None


def test_sestina_line_count_rule():
    assert structural_veto("sestina", 38)["expected"] == 39
    assert structural_veto("sestina", 39) is None
