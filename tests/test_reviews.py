import json

import pytest
from fastapi.testclient import TestClient

from form_model.generation import _review_status
from form_model.questions import QuestionTriple
from form_model.review_app import create_app
from form_model.reviews import ReviewStore, refresh_review_sample


def payload(identifier="a"):
    return {
        "fixture_id": identifier,
        "poem": "A test line of verse\nAnother test line",
        "question": {
            "key": "rhyme_scheme",
            "type": "choice",
            "text": "Which rhyme scheme is present?",
            "options": [
                {"id": "true", "text": "True", "criteria": "Correct"},
                {"id": "false", "text": "False", "criteria": "Incorrect"},
            ],
            "criteria": {},
            "depends_on": None,
        },
        "target": {"true": 1.0},
        "source": {"spec": "rhymed_quatrain", "seed": 0, "kind": "positive"},
        "review": {"status": "pending", "reviewer": None, "notes": ""},
    }


def write_source(path, records=None):
    records = records or [payload("a"), payload("b")]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_decisions_are_atomic_and_source_is_unchanged(tmp_path):
    source = tmp_path / "review.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    write_source(source)
    original = source.read_bytes()
    store = ReviewStore(source, decisions)
    identifiers = [record.identifier for record in store.records]
    assert len(identifiers) == len(set(identifiers))

    store.decide(identifiers[0], reviewer="poet", status="agree")
    assert source.read_bytes() == original
    assert store.progress()["approved"] == 1
    assert decisions.exists()

    store.decide(
        identifiers[0],
        reviewer="poet",
        status="disagree",
        notes="Evidence does not support this target.",
    )
    assert store.progress()["status"] == "failed"
    assert decisions.with_suffix(".bak").exists()
    reloaded = ReviewStore(source, decisions)
    assert reloaded.get(identifiers[0]).status == "disagree"
    assert len(reloaded.history(identifiers[0])) == 2

    with pytest.raises(ValueError, match="Notes are required"):
        reloaded.decide(identifiers[1], reviewer="poet", status="unclear")


def test_app_queue_review_post_and_blind_mode(tmp_path):
    source = tmp_path / "review.jsonl"
    write_source(source)
    store = ReviewStore(source, tmp_path / "decisions.jsonl")
    app = create_app(store)
    client = TestClient(app)
    record_id = store.records[0].identifier

    response = client.get("/")
    assert response.status_code == 200
    assert "Form Reviewer" in response.text
    assert record_id in response.text

    response = client.get(f"/review/{record_id}")
    assert response.status_code == 200
    assert "A test line of verse" in response.text
    assert 'id="reviewer-select"' in response.text
    assert 'value="Doug" selected>Doug</option>' in response.text
    assert "Other…" in response.text

    response = client.post(
        f"/review/{record_id}",
        data={"reviewer": "poet", "status": "agree", "token": "wrong"},
    )
    assert response.status_code == 403
    assert store.get(record_id).status == "pending"

    response = client.post(
        f"/review/{record_id}",
        data={
            "status": "agree",
            "token": app.state.review_token,
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert store.get(record_id).status == "agree"
    assert store.get(record_id).reviewer == "Doug"

    second_id = store.records[1].identifier
    response = client.post(
        f"/review/{second_id}",
        data={
            "reviewer": "__other__",
            "other_reviewer": "poet",
            "status": "agree",
            "token": app.state.review_token,
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert store.get(second_id).reviewer == "poet"

    blind_store = ReviewStore(source, tmp_path / "blind-decisions.jsonl")
    blind_app = create_app(blind_store, blind=True)
    blind_client = TestClient(blind_app)
    blind_id = blind_store.records[0].identifier
    hidden = blind_client.get(f"/review/{blind_id}")
    assert "Hidden for blind review" in hidden.text
    revealed = blind_client.get(f"/review/{blind_id}?reveal=1")
    assert "Analyzer evidence" in revealed.text


def test_refresh_archives_verdict_and_carries_only_identical_records(tmp_path):
    source = tmp_path / "review.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    second_payload = payload("b")
    second_payload["source"]["seed"] = 1
    write_source(source, [payload("a"), second_payload])
    store = ReviewStore(source, decisions)
    first, second = store.records
    store.decide(first.identifier, reviewer="Doug", status="agree")
    store.decide(
        second.identifier,
        reviewer="Doug",
        status="disagree",
        notes="Original review verdict.",
    )
    changed = second_payload
    changed["poem"] = "The mutated text replaces the original"
    triples = [
        QuestionTriple.from_dict(first.payload),
        QuestionTriple.from_dict(changed),
    ]
    summary = refresh_review_sample(
        source,
        decisions,
        tmp_path / "v1",
        reason="Test refresh",
        triples=triples,
    )
    assert summary["carried_agreements"] == 1
    assert summary["pending_reviews"] == 1
    assert (tmp_path / "archive-v0" / "decisions.jsonl").exists()
    refreshed = ReviewStore(
        tmp_path / "v1" / "review_sample.jsonl", tmp_path / "v1" / "decisions.jsonl"
    )
    statuses = {record.status for record in refreshed.records}
    assert statuses == {"agree", "pending"}
    assert store.get(first.identifier).status == "agree"
    assert store.get(second.identifier).status == "disagree"


def test_gate_resolves_decision_log(tmp_path):
    source = tmp_path / "review.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    write_source(source)
    store = ReviewStore(source, decisions)
    for record in store.records:
        store.decide(record.identifier, reviewer="poet", status="agree")
    assert _review_status(source, 2, decisions)["status"] == "passed"
    store.decide(
        store.records[0].identifier,
        reviewer="poet",
        status="disagree",
        notes="Incorrect target.",
    )
    assert _review_status(source, 2, decisions)["status"] == "failed"
