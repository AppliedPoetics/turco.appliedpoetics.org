from types import SimpleNamespace

from fastapi.testclient import TestClient

from form_model.inference_app import create_app


class FakePredictor:
    device = "cpu"
    temperatures = {"noul": 1.25}
    collator = SimpleNamespace(max_options=2)

    def predict(self, triples):
        return [
            {
                "question_key": triple.question.key,
                "question_type": triple.question.type,
                "predicted": triple.question.options[0].identifier,
                "probabilities": {
                    option.identifier: 0.65 if index == 0 else 0.35
                    for index, option in enumerate(triple.question.options)
                },
            }
            for triple in triples
        ]


def client():
    return TestClient(create_app(FakePredictor(), {"run_id": "test-run"}))


def test_health_and_version():
    app = client()
    health = app.get("/health")
    assert health.status_code == 200
    assert health.json()["run_id"] == "test-run"
    assert health.json()["device"] == "cpu"
    assert app.get("/version").json() == {"run_id": "test-run"}


def test_prediction_envelope_uses_question_options_and_omits_targets():
    app = client()
    response = app.post(
        "/v1/predict",
        json={
            "poem": "The wind moves through the trees",
            "questions": [
                {
                    "key": "line_1_syllables",
                    "type": "noul",
                    "text": "Does line 1 contain exactly 6 syllables?",
                    "options": [
                        {"id": "true", "text": "True"},
                        {"id": "false", "text": "False"},
                    ],
                }
            ],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "test-run"
    assert payload["predictions"][0]["predicted"] == "true"
    assert payload["predictions"][0]["probabilities"] == {
        "true": 0.65,
        "false": 0.35,
    }
    assert "target" not in response.text


class FakeProposalService:
    def propose(self, **kwargs):
        return {
            "m5": {"status": "shortlist_ready", "m4_model_scoring": "available"},
            "shortlist": [],
            "model_evaluation": {"request": kwargs},
        }


def test_m5_proposal_endpoint():
    app = TestClient(
        create_app(
            FakePredictor(),
            {"run_id": "test-run"},
            proposal_service=FakeProposalService(),
        )
    )
    response = app.post(
        "/v1/propose",
        json={
            "poems": [{"id": "poem-a", "text": "same line\nsame line"}],
            "proposer": {"seed": 3, "generations": 1, "population_size": 2},
            "max_questions_per_candidate": 32,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["m5"]["m4_model_scoring"] == "available"
    request = payload["model_evaluation"]["request"]
    assert request["poems"][0]["id"] == "poem-a"
    assert request["parents"] is None
    assert request["max_questions_per_candidate"] == 32


def test_duplicate_option_ids_are_rejected():
    app = client()
    response = app.post(
        "/v1/predict",
        json={
            "poem": "A line",
            "questions": [
                {
                    "key": "choice",
                    "type": "choice",
                    "text": "Which pattern?",
                    "options": [
                        {"id": "same", "text": "A"},
                        {"id": "same", "text": "B"},
                    ],
                }
            ],
        },
    )
    assert response.status_code == 400
