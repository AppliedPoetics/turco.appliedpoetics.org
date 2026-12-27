import pytest
from test_training import FakeTokenizer, TinyBackbone

from form_model.encoding import OptionMarkerCollator
from form_model.inference import inference_triple, predict_question
from form_model.option_model import OptionDebertaClassifier


def test_form_identification_preserves_natural_question_and_builds_options():
    text = "Can you tell what kind of poem this is?"
    triple = inference_triple("A poem", text)
    assert triple.question.text == text
    assert triple.question.type == "choice"
    ids = {option.identifier for option in triple.question.options}
    assert "form_pantoum" in ids
    assert "form_villanelle" in ids
    assert "none" in ids
    assert all(option.criteria for option in triple.question.options)


def test_custom_questions_use_explicit_choices():
    triple = inference_triple(
        "A poem",
        "Is this poem fourteen lines long?",
        options=["true", "false"],
    )
    assert triple.question.type == "noul"
    assert [option.identifier for option in triple.question.options] == [
        "true",
        "false",
    ]
    with pytest.raises(ValueError, match="--options"):
        inference_triple("A poem", "How regular is the meter?")


def test_neural_prediction_returns_masked_probability_distribution():
    triple = inference_triple("A poem", "What form is this?")
    result = predict_question(
        triple,
        model=OptionDebertaClassifier(TinyBackbone()),
        collator=OptionMarkerCollator(FakeTokenizer(), phonetic=False),
        max_length=256,
        device="cpu",
        temperature=1.5,
    )
    assert result["prediction"]["id"] in result["distribution"]
    assert sum(result["distribution"].values()) == pytest.approx(1.0)
    assert len(result["options"]) == len(triple.question.options)
    assert result["temperature"] == 1.5
    assert result["question"] == "What form is this?"
