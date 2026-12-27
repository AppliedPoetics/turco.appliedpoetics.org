from form_model.m5_service import M5ProposalService
from test_m5_questions import manual_record


class PerfectPredictor:
    def predict(self, triples):
        return [{"probabilities": dict(triple.target)} for triple in triples]


class FakeAnalyzer:
    def analyze(self, text, **kwargs):
        return manual_record(poem_id=kwargs["source"]["poem_id"])


def test_proposal_service_scores_caller_supplied_poems():
    service = M5ProposalService(PerfectPredictor(), FakeAnalyzer())
    result = service.propose(
        poems=[{"id": "poem-a", "text": "same line\nsame line"}],
        proposer={
            "seed": 3,
            "generations": 1,
            "population_size": 2,
            "shortlist_size": 1,
        },
        max_questions_per_candidate=16,
    )
    assert result["m5"]["status"] == "shortlist_ready"
    assert result["m5"]["m4_model_scoring"] == "available"
    assert result["m5"]["poem_realization"] is False
    assert result["model_evaluation"]["evaluation_poem_ids"] == ["poem-a"]
    assert result["model_evaluation"]["independent_gold"] is False
    assert result["model_evaluation"]["evaluation_errors"] == []
    assert result["model_evaluation"]["candidate_scores"]
    assert result["shortlist"][0]["parent_mix"]
