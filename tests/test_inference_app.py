from types import SimpleNamespace
from typing import ClassVar

from fastapi.testclient import TestClient

from form_model.inference_app import create_app


class FakePredictor:
    device = "cpu"
    temperatures: ClassVar[dict[str, float]] = {"noul": 1.25}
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


def test_explainer_is_served_at_root_with_local_assets():
    app = client()
    response = app.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "A poem has a" in response.text
    assert "shape." in response.text
    assert 'src="assets/applied-poetics-logo.png"' in response.text
    assert 'href="/docs">Read the docs' in response.text
    assert "Enter the lab" not in response.text
    assert app.get("/docs/explainer.html").status_code == 404
    logo = app.get("/assets/applied-poetics-logo.png")
    assert logo.status_code == 200
    assert logo.headers["content-type"] == "image/png"
    assert logo.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_openapi_documents_request_and_response_contracts():
    app = client()
    response = app.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Turco Formalism Inference API"
    assert set(schema["paths"]) == {
        "/health",
        "/version",
        "/v1/predict",
        "/v1/propose",
    }
    predict = schema["paths"]["/v1/predict"]["post"]
    assert predict["tags"] == ["Inference"]
    assert predict["requestBody"]["content"]["application/json"]["examples"]["noul"]
    assert predict["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/PredictResponse"
    }
    assert schema["paths"]["/v1/propose"]["post"]["requestBody"]["content"][
        "application/json"
    ]["examples"]["basic"]
    assert app.get("/docs").status_code == 200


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


def test_writing_lab_origin_can_make_browser_requests():
    app = client()
    origin = "https://appliedpoetics.org"
    preflight = app.options(
        "/v1/predict",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "POST" in preflight.headers["access-control-allow-methods"]

    response = app.post(
        "/v1/predict",
        headers={"Origin": origin},
        json={
            "poem": "A line",
            "questions": [
                {
                    "key": "structure",
                    "type": "noul",
                    "text": "Is this one line?",
                    "options": [{"id": "true", "text": "True"}],
                }
            ],
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_unconfigured_cross_origin_browser_request_is_rejected():
    response = client().options(
        "/v1/predict",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers
