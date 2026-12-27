import json

import pytest

from form_model.paraphrases import OpenAICompatibleParaphraser, ParaphraseError
from form_model.questions import Question, QuestionOption, QuestionTriple


def triple(key="named_form"):
    return QuestionTriple(
        "A poem",
        Question(
            key,
            "choice",
            "What form does this poem follow?",
            (
                QuestionOption("form_pantoum", "pantoum", "A pantoum specification."),
                QuestionOption("none", "None", "No supplied form matches."),
            ),
            {"rule": "named_form_choice"},
        ),
        {"form_pantoum": 1.0},
        {"spec": "rhymed_quatrain", "seed": 0, "kind": "positive"},
    )


class FakeParaphraser(OpenAICompatibleParaphraser):
    def __init__(self, *args, response=None, **kwargs):
        self.calls = 0
        self.response = response
        super().__init__(*args, **kwargs)

    def _request(self, prompt):
        self.calls += 1
        if self.response is not None:
            return self.response
        return json.dumps(
            {
                "paraphrases": [
                    {
                        "key": "named_form",
                        "variants": [
                            "Can you tell which form this poem uses?",
                            "Which poetic form is used here?",
                        ],
                    }
                ]
            }
        )


def make_paraphraser(**kwargs):
    kwargs.setdefault("cache_path", None)
    return FakeParaphraser(
        base_url="http://localhost:8000/v1",
        model="fixture",
        **kwargs,
    )


def test_paraphrases_change_only_question_text_and_provenance():
    original = triple()
    paraphraser = make_paraphraser()
    output = paraphraser.paraphrase([original])
    assert paraphraser.calls == 1
    assert len(output) == 2
    assert output[0].question.text == "Can you tell which form this poem uses?"
    assert original.question.text == "What form does this poem follow?"
    for index, variant in enumerate(output, 1):
        assert variant.poem_text == original.poem_text
        assert variant.question.key == original.question.key
        assert variant.question.options == original.question.options
        assert variant.question.criteria == original.question.criteria
        assert variant.target == original.target
        assert variant.source["paraphrase"] == {
            "model": "fixture",
            "variant": index,
        }


def test_paraphrase_cache_avoids_repeat_requests(tmp_path):
    cache = tmp_path / "paraphrases.json"
    first = make_paraphraser(cache_path=cache)
    first.paraphrase([triple()])
    second = make_paraphraser(cache_path=cache)
    output = second.paraphrase([triple()])
    assert first.calls == 1
    assert second.calls == 0
    assert len(output) == 2
    assert cache.exists()


def test_invalid_paraphrase_response_is_rejected():
    paraphraser = make_paraphraser(
        response=json.dumps(
            {"paraphrases": [{"key": "named_form", "variants": ["Only one variant"]}]}
        )
    )
    with pytest.raises(ParaphraseError, match="exactly 2 variants"):
        paraphraser.paraphrase([triple()])


def test_paraphraser_requires_question_keys_to_match():
    paraphraser = make_paraphraser(
        response=json.dumps(
            {
                "paraphrases": [
                    {
                        "key": "unknown",
                        "variants": ["First question?", "Second question?"],
                    }
                ]
            }
        )
    )
    with pytest.raises(ParaphraseError, match="keys do not match"):
        paraphraser.paraphrase([triple()])


def test_environment_configuration_is_explicit(monkeypatch):
    monkeypatch.delenv("FORM_MODEL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("FORM_MODEL_LLM_MODEL", raising=False)
    with pytest.raises(ParaphraseError, match="FORM_MODEL_LLM_BASE_URL"):
        OpenAICompatibleParaphraser.from_environment()
