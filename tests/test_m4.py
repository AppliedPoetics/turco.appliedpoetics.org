import json

import pytest

from form_model.m4 import M4Config, _load_and_validate, _rights_review, _training_partitions
from form_model.m4_data import write_question_jsonl
from form_model.m4_stream import partition_question_jsonl
from form_model.questions import Question, QuestionOption, QuestionTriple


def real_triple(poem_id="en/1"):
    return QuestionTriple(
        "A real archived line",
        Question(
            "line_1_syllables",
            "noul",
            "Does line 1 contain exactly 5 syllables?",
            (
                QuestionOption("true", "True", "Supported by the analyzer"),
                QuestionOption("false", "False", "Not supported by the analyzer"),
            ),
            {"rule": "syllable_count"},
        ),
        {"true": 1.0},
        {
            "corpus": "poetree.en",
            "poem_id": poem_id,
            "structural_form": "lines=1;stanza_lengths=1",
            "operators": ["syllable_count"],
            "provenance": {
                "dataset": "PoeTree",
                "dataset_version": "1.0.0",
                "archive_md5": "19912a9e048744f6eea150a15d829c2f",
                "license": "CC BY-SA 4.0",
                "rights_review": {
                    "status": "cleared",
                    "jurisdictions": ["US"],
                    "reviewer": "rights-reviewer",
                    "reviewed_at": "2026-12-26",
                    "gutenberg_ebook_id": 123,
                    "gutenberg_url": "https://www.gutenberg.org/ebooks/123",
                    "rights_statement": "Public domain in the USA",
                },
            },
        },
    )


def test_m4_requires_complete_rights_provenance():
    assert _rights_review(real_triple())["jurisdictions"] == ["US"]
    value = real_triple().to_dict()
    del value["source"]["provenance"]["rights_review"]["gutenberg_ebook_id"]
    with pytest.raises(ValueError, match="gutenberg_ebook_id"):
        _rights_review(QuestionTriple.from_dict(value))
    value = real_triple().to_dict()
    value["source"]["provenance"]["license"] = "CC BY-NC-SA 4.0"
    with pytest.raises(ValueError, match="license"):
        _rights_review(QuestionTriple.from_dict(value))


def test_m4_accepts_verified_pre1900_clearance_without_ebook():
    value = real_triple().to_dict()
    rights = value["source"]["provenance"]["rights_review"]
    rights.update(
        gutenberg_ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_pre_1900_publication",
        publication_year=1899,
    )
    value["source"]["provenance"]["source_book"] = {"year_published": 1899}
    assert _rights_review(QuestionTriple.from_dict(value))["publication_year"] == 1899

    value["source"]["provenance"]["source_book"]["year_published"] = 1900
    with pytest.raises(ValueError, match="does not match"):
        _rights_review(QuestionTriple.from_dict(value))


def test_m4_accepts_1931_clearance_for_2027_release():
    value = real_triple().to_dict()
    rights = value["source"]["provenance"]["rights_review"]
    rights.update(
        gutenberg_ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_pre_1932_publication",
        publication_year=1931,
    )
    value["source"]["provenance"]["source_book"] = {"year_published": 1931}
    assert _rights_review(QuestionTriple.from_dict(value))["clearance_basis"] == (
        "us_pre_1932_publication"
    )


def test_m4_accepts_direct_scholarly_clearance_without_ebook():
    value = real_triple().to_dict()
    rights = value["source"]["provenance"]["rights_review"]
    rights.update(
        gutenberg_ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_scholarly_attestation",
        publication_year=1932,
    )
    value["source"]["provenance"]["source_book"] = {"year_published": 1932}
    assert _rights_review(QuestionTriple.from_dict(value))["reviewer"] == (
        "rights-reviewer"
    )


def test_m4_config_builds_checkpoint_initialization(tmp_path):
    path = tmp_path / "m4.json"
    path.write_text(
        json.dumps(
            {
                "questions_path": "questions.jsonl",
                "initial_checkpoint": "m3/best_model",
                "output_dir": "m4-runs",
                "holdout_operator_combinations": [["stress", "rhyme"]],
                "training": {"device": "cpu", "max_steps": 1},
            }
        )
    )
    config = M4Config.from_json(path)
    training = config.training_config()
    assert training.initial_checkpoint == "m3/best_model"
    assert training.output_dir == "m4-runs"
    assert training.max_steps == 1
    assert config.holdout_operator_combinations == (("stress", "rhyme"),)


def test_m4_input_limit_keeps_whole_poems(tmp_path):
    path = tmp_path / "questions.jsonl"
    write_question_jsonl(path, [real_triple("en/2"), real_triple("en/1")])
    config = M4Config(
        questions_path=str(path),
        initial_checkpoint="unused",
        max_poems=1,
    )
    triples = _load_and_validate(config)
    assert len(triples) == 1
    assert triples[0].source["poem_id"] == "en/1"


def test_m4_cli_returns_summary(monkeypatch, capsys):
    from form_model.cli import main

    expected = {"status": "partial"}
    monkeypatch.setattr("form_model.m4.run_m4_config", lambda _: expected)
    assert main(["m4-train", "configs/m4-real.json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected


def test_partitioned_bundle_streams_with_rights_validation(tmp_path):
    triples = []
    for poem_id, form in (("en/1", "train"), ("en/2", "calibration"), ("en/3", "holdout")):
        value = real_triple(poem_id).to_dict()
        value["source"]["structural_form"] = form
        triples.append(QuestionTriple.from_dict(value))
    source = tmp_path / "questions.jsonl"
    write_question_jsonl(source, triples)
    partition_question_jsonl(
        source,
        tmp_path / "bundle",
        holdout_forms=["holdout"],
        shard_count=2,
    )
    config = M4Config(
        questions_path=str(tmp_path / "bundle"),
        initial_checkpoint="unused",
    )
    train, calibration, test, metadata = _training_partitions(config)
    assert len(train) == len(calibration) == len(test) == 1
    assert metadata["poem_counts"] == {
        "total": 3,
        "train": 1,
        "calibration": 1,
        "test": 1,
    }
    assert next(iter(train)).source["poem_id"] in {"en/1", "en/2"}
