import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from fastapi.testclient import TestClient

from form_model.analyzer import FormAnalyzer
from form_model.inference_app import create_app, create_app_from_env
from form_model.m3_predict import OptionDebertaPredictor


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


class FakeTagEngine:
    predictor = SimpleNamespace(device="cpu")

    def __init__(self):
        self.calls = []

    def classify(self, poem, *, request=None, tags=None):
        self.calls.append((poem, request, tags))
        return {
            "accepted": ["sonnet"],
            "predictions": [
                {
                    "tag": "sonnet",
                    "probability": 0.9,
                    "threshold": 0.5,
                    "accepted": True,
                    "veto": None,
                }
            ],
        }


def test_health_and_version():
    app = client()
    health = app.get("/health")
    assert health.status_code == 200
    assert health.json()["run_id"] == "test-run"
    assert health.json()["device"] == "cpu"
    assert app.get("/version").json() == {"run_id": "test-run"}


def test_two_route_health_version_and_tag_prediction():
    tag_engine = FakeTagEngine()
    app = TestClient(
        create_app(
            FakePredictor(),
            {"run_id": "structural-run"},
            tag_engine=tag_engine,
            tag_manifest={"run_id": "tag-run"},
        )
    )

    health = app.get("/health").json()
    assert health["run_id"] == "structural-run"
    assert health["routes"] == {
        "structural": {"run_id": "structural-run", "device": "cpu"},
        "tags": {"run_id": "tag-run", "device": "cpu"},
    }
    version = app.get("/version").json()
    assert version["routes"]["structural"] == {"run_id": "structural-run"}
    assert version["routes"]["tags"] == {"run_id": "tag-run"}

    response = app.post(
        "/v1/tags",
        json={
            "poem": "A fourteen-line poem",
            "request": "Is this a sonnet?",
            "tags": ["sonnet"],
        },
    )
    assert response.status_code == 200
    assert response.json()["run_id"] == "tag-run"
    assert response.json()["route"] == "m7-form-tags-v3"
    assert response.json()["accepted"] == ["sonnet"]
    assert tag_engine.calls == [("A fourteen-line poem", "Is this a sonnet?", ["sonnet"])]


def test_tag_prediction_reports_unavailable_model():
    response = client().post("/v1/tags", json={"poem": "A poem"})
    assert response.status_code == 503


def test_environment_app_uses_manifest_runtime_defaults(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    (tmp_path / "temperature.json").write_text('{"noul": 1.2}')
    (tmp_path / "model-manifest.json").write_text(
        json.dumps(
            {
                "run_id": "manifest-run",
                "runtime": {
                    "max_length": 1024,
                    "max_options": 12,
                    "phonetic": False,
                },
            }
        )
    )
    monkeypatch.setenv("FORM_MODEL_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("FORM_MODEL_DEVICE", "cpu")
    for name in (
        "FORM_MODEL_MAX_LENGTH",
        "FORM_MODEL_MAX_OPTIONS",
        "FORM_MODEL_PHONETIC",
    ):
        monkeypatch.delenv(name, raising=False)
    captured = {}

    def fake_from_pretrained(cls, directory, **kwargs):
        captured.update(kwargs)
        return FakePredictor()

    monkeypatch.setattr(
        OptionDebertaPredictor,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )

    app = create_app_from_env()

    assert captured["max_length"] == 1024
    assert captured["max_options"] == 12
    assert captured["phonetic"] is False
    assert app.version == "manifest-run"


def test_environment_app_supports_flat_tag_bundle_manifest(tmp_path, monkeypatch):
    run_id = "20261230T140554Z-3a20b9148ba3"
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "temperature.json").write_text('{"choice": 0.25, "noul": 1.25}')
    (tmp_path / "model-manifest.json").write_text(
        json.dumps(
            {
                "format": "turco-multi-label-tag-model-1.0.0",
                "checkpoint": f"/training/checkpoints/m6-form-tags-v2/{run_id}/best_model",
                "max_length": 1024,
                "max_options": 16,
                "threshold_file": "tag-thresholds.json",
            }
        )
    )
    monkeypatch.setenv("FORM_MODEL_HOME", str(tmp_path))
    monkeypatch.setenv("FORM_MODEL_DEVICE", "cpu")
    for name in (
        "FORM_MODEL_CHECKPOINT",
        "FORM_MODEL_TEMPERATURE",
        "FORM_MODEL_MANIFEST",
        "FORM_MODEL_MAX_LENGTH",
        "FORM_MODEL_MAX_OPTIONS",
        "FORM_MODEL_PHONETIC",
    ):
        monkeypatch.delenv(name, raising=False)
    captured = {}

    def fake_from_pretrained(cls, directory, **kwargs):
        captured["directory"] = Path(directory)
        captured.update(kwargs)
        return FakePredictor()

    monkeypatch.setattr(
        OptionDebertaPredictor,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )

    app = create_app_from_env()

    assert captured["directory"] == tmp_path
    assert captured["temperature_path"] == tmp_path / "temperature.json"
    assert captured["max_length"] == 1024
    assert captured["max_options"] == 16
    assert captured["phonetic"] is True
    assert app.version == run_id
    assert app.state.manifest["runtime"]["max_length"] == 1024


def test_environment_app_loads_structural_and_tag_bundles(tmp_path, monkeypatch):
    structural = tmp_path / "structural"
    tags = tmp_path / "tags"
    structural.mkdir()
    tags.mkdir()
    for home, model, run_id in (
        (structural, "m6-form-tags-v2", "structural-run"),
        (tags, "m7-form-tags-v3", "tag-run"),
    ):
        (home / "model.safetensors").write_bytes(b"weights")
        (home / "temperature.json").write_text('{"choice": 1.0, "noul": 1.0}')
        (home / "model-manifest.json").write_text(
            json.dumps(
                {
                    "checkpoint": f"/training/checkpoints/{model}/{run_id}/best_model",
                    "max_length": 1024,
                    "max_options": 16,
                    "tags": ["sonnet"],
                }
            )
        )
    (tags / "tag-thresholds.json").write_text(
        '{"sonnet": {"threshold": 0.5, "calibrated": true}}'
    )
    monkeypatch.setenv("FORM_MODEL_HOME", str(structural))
    monkeypatch.setenv("FORM_TAG_MODEL_HOME", str(tags))
    monkeypatch.setenv("FORM_MODEL_DEVICE", "cpu")
    for prefix in ("FORM_MODEL", "FORM_TAG_MODEL"):
        for name in ("CHECKPOINT", "TEMPERATURE", "MANIFEST", "MAX_LENGTH", "MAX_OPTIONS", "PHONETIC"):
            monkeypatch.delenv(f"{prefix}_{name}", raising=False)
    loaded = []

    def fake_from_pretrained(cls, directory, **kwargs):
        loaded.append(Path(directory))
        return FakePredictor()

    monkeypatch.setattr(
        OptionDebertaPredictor,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )

    app = create_app_from_env()

    assert loaded == [structural, tags]
    assert app.state.tag_engine is not None
    version = TestClient(app).get("/version").json()
    assert version["routes"]["tags"]["run_id"] == "tag-run"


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
    assert payload["predictions"][0]["answer_source"] == "model"
    assert payload["predictions"][0]["evidence"] is None
    assert "target" not in response.text


def test_syllable_questions_use_analyzer_evidence_for_true_and_false_answers():
    predictor = FakePredictor()
    predictor.collator = SimpleNamespace(max_options=16)
    app = TestClient(
        create_app(
            predictor,
            {"run_id": "test-run"},
            analyzer=FormAnalyzer(),
        )
    )
    poem = """Like a wind going in the tops of the sessile oak, the holm oak,
the living harp, the dead harp. Debt’s fingers
sparkle as they play, as if they wore rings. They wear nothing.
I’m watching, I’m listening for the curse they remove from the air.
The air that spoke to us kindly, or allowed kind words
to move, from mouth to ear, from ear to the amen of tarrying."""
    response = app.post(
        "/v1/predict",
        json={
            "poem": poem,
            "questions": [
                *[
                    {
                        "key": f"line_1_syllables_{count}",
                        "type": "noul",
                        "text": f"Does line 1 contain exactly {count} syllables?",
                        "options": [
                            {"id": "true", "text": "True"},
                            {"id": "false", "text": "False"},
                        ],
                    }
                    for count in (10, 16)
                ],
                {
                    "key": "line_1_syllable_count_open",
                    "type": "choice",
                    "text": "How many syllables are in line 1?",
                    "options": [
                        {"id": str(count), "text": str(count)}
                        for count in (9, 10, 16, 17)
                    ],
                },
            ],
        },
    )

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [item["predicted"] for item in predictions] == ["false", "true", "16"]
    assert [item["probabilities"] for item in predictions] == [
        {"true": 0.0, "false": 1.0},
        {"true": 1.0, "false": 0.0},
        {"9": 0.0, "10": 0.0, "16": 1.0, "17": 0.0},
    ]
    for item, stated in zip(predictions[:2], (10, 16), strict=True):
        assert item["answer_source"] == "analyzer"
        assert item["evidence"] == {
            "rule": "syllable_count",
            "line": 1,
            "observed_syllables": 16,
            "stated_syllables": stated,
        }
    assert predictions[2]["answer_source"] == "analyzer"
    assert predictions[2]["evidence"] == {
        "rule": "syllable_count",
        "line": 1,
        "observed_syllables": 16,
    }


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
    assert 'id="live-reading"' in response.text
    assert 'id="question-form"' in response.text
    assert 'class="turco-live__form turco-live__composer"' in response.text
    assert 'aria-label="Send question"' in response.text
    assert 'id="compare-button"' not in response.text
    assert 'id="choice-builder"' not in response.text
    assert "data-question" not in response.text
    assert 'class="turco-live__guide"' in response.text
    assert 'src="assets/applied-poetics-logo.png"' in response.text
    assert 'src="assets/homepage.js"' in response.text
    assert 'href="assets/homepage.css"' in response.text
    assert 'href="/docs">Read the docs' in response.text
    assert "Enter the lab" not in response.text
    assert app.get("/docs/explainer.html").status_code == 404
    logo = app.get("/assets/applied-poetics-logo.png")
    assert logo.status_code == 200
    assert logo.headers["content-type"] == "image/png"
    assert logo.content.startswith(b"\x89PNG\r\n\x1a\n")

    script = app.get("/assets/homepage.js")
    assert script.status_code == 200
    assert '"/v1/predict"' in script.text
    assert "OPEN_COUNT_PATTERNS" in script.text
    assert "RHYME_SCHEME_OPTIONS" in script.text
    assert "FORM_TAGS" in script.text
    assert 'fetch(tagRoute ? "/v1/tags" : "/v1/predict"' in script.text
    assert "bracketedChoice" in script.text
    assert "comparisonMode" not in script.text
    assert "choiceBuilder" not in script.text
    assert "starterButtons" not in script.text
    assert "Math.random" in script.text
    assert "The Red Wheelbarrow" in script.text
    stylesheet = app.get("/assets/homepage.css")
    assert stylesheet.status_code == 200
    assert ".turco-live__composer" in stylesheet.text
    assert ".turco-live__choice-builder" not in stylesheet.text
    assert (
        ".turco-principles,\n.turco-principles__statement h2,\n"
        ".turco-principles__rules p {\n  color: var(--ap-ink);\n}"
        in stylesheet.text
    )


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
        "/v1/tags",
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
