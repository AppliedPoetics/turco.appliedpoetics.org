import json

import pytest

from form_model import FormAnalyzer
from form_model.baselines import (
    AnalyzerSelfBaseline,
    BaselineError,
    OpenAICompatibleBaseline,
    UniformBaseline,
    evaluate_baseline,
)
from form_model.generation import _review_status, run_generation_checks
from form_model.grammar import GENERATIVE_SPECS
from form_model.questions import QuestionGenerator, QuestionTriple
from form_model.realizer import TemplatedRealizer


def test_question_generation_types_targets_and_roundtrip():
    realizer = TemplatedRealizer()
    analyzer = FormAnalyzer()
    poem = realizer.realize(GENERATIVE_SPECS["iambic_quatrain"], seed=42)
    triples = QuestionGenerator().generate(poem, analyzer.analyze(poem.text))
    assert len(triples) == 69
    assert len({triple.question.key for triple in triples}) == len(triples)
    assert {triple.question.type for triple in triples} == {"noul", "choice", "score"}
    named = next(triple for triple in triples if triple.question.key == "named_form")
    assert named.target == {"none": 1.0}
    score = next(triple for triple in triples if triple.question.type == "score")
    assert score.target == {"level_5": 1.0}
    for triple in triples:
        assert triple.question.depends_on is None
        assert sum(triple.target.values()) == pytest.approx(1.0)
        restored = QuestionTriple.from_dict(triple.to_dict())
        assert restored.to_dict() == triple.to_dict()


def test_near_miss_questions_use_mutated_text_not_positive_text():
    realizer = TemplatedRealizer()
    analyzer = FormAnalyzer()
    poem = realizer.realize(GENERATIVE_SPECS["rhymed_quatrain"], seed=0)
    miss = realizer.mutate(poem, "rhyme")
    assert miss.text != poem.text
    triples = QuestionGenerator().generate(
        poem,
        analyzer.analyze(miss.text),
        kind="near_miss",
        mutation=miss.mutation,
    )
    assert triples
    assert all(triple.poem_text == miss.text for triple in triples)
    assert all(triple.poem_text != poem.text for triple in triples)


def test_baseline_metrics_and_llm_response_validation():
    realizer = TemplatedRealizer()
    analyzer = FormAnalyzer()
    poem = realizer.realize(GENERATIVE_SPECS["rhymed_quatrain"], seed=42)
    triples = QuestionGenerator().generate(poem, analyzer.analyze(poem.text))
    perfect = evaluate_baseline(AnalyzerSelfBaseline(), triples)
    assert perfect["metrics"]["all"]["accuracy"] == 1.0
    assert perfect["metrics"]["all"]["brier"] == 0.0
    assert perfect["metrics"]["all"]["ece"] == 0.0
    uniform = evaluate_baseline(UniformBaseline(), triples)
    assert uniform["answered"] == len(triples)
    assert uniform["metrics"]["all"]["brier"] > 0

    llm = OpenAICompatibleBaseline(base_url="http://localhost:8000/v1", model="fixture")
    llm._request = lambda prompt: json.dumps({"probabilities": {"true": 2, "false": 1}})
    prediction = llm.predict(triples[0])
    assert prediction["true"] == pytest.approx(2 / 3)
    assert prediction["false"] == pytest.approx(1 / 3)
    llm._request = lambda prompt: json.dumps({"probabilities": {"unknown": 1}})
    with pytest.raises(BaselineError, match="unknown option"):
        llm.predict(triples[0])


def test_generation_machine_check_passes_but_human_review_is_required(tmp_path):
    summary = run_generation_checks(
        seeds=(42,),
        output_dir=tmp_path / "report",
        review_path=tmp_path / "review.jsonl",
        llm_paraphrases=False,
    )
    assert summary["machine_check_pass"]
    assert summary["near_misses"] == 7
    assert summary["intended_target_changes"] == 7
    assert summary["status"] == "machine_passed_review_pending"
    assert not summary["check_pass"]
    assert (
        summary["baselines"]["analyzer_self_consistency"]["metrics"]["all"]["accuracy"]
        == 1.0
    )


def test_review_status_transitions(tmp_path):
    path = tmp_path / "review.jsonl"
    rows = [{"review": {"status": "agree"}}, {"review": {"status": "agree"}}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _review_status(path, 2)["status"] == "passed"
    rows[0]["review"]["status"] = "disagree"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _review_status(path, 2)["status"] == "failed"
    rows[0]["review"]["status"] = "pending"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _review_status(path, 2)["status"] == "pending"
