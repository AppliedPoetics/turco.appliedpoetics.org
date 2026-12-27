import json
from types import SimpleNamespace

from form_model.datasets.poetree import (
    ARCHIVE_URL,
    DATASET_DOI,
    MODIFICATION_NOTICE,
    RightsReview,
)
from form_model.m4_prepare import prepare_m4_questions
from form_model.questions import Question, QuestionOption, QuestionTriple


def archived_poem():
    rights = RightsReview(
        review_key="source-1",
        jurisdictions=("US",),
        reviewer="fixture-reviewer",
        reviewed_at="2026-12-26T00:00:00Z",
        gutenberg_ebook_id=12345,
        gutenberg_url="https://www.gutenberg.org/ebooks/12345",
        rights_statement="Public domain in the USA.",
    ).as_dict()
    return {
        "id": "poem-1",
        "title": "Archived fixture",
        "author": {"name": "Fixture Author", "died": 1900},
        "source": {"id": "source-1", "corpus": "gutenberg"},
        "text": "An archived English line",
        "language": {"code": "en", "probability": 0.99},
        "rights": rights,
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "modification_notice": MODIFICATION_NOTICE,
        "provenance": {
            "dataset_version": "1.0.0",
            "dataset_doi": DATASET_DOI,
            "archive_url": ARCHIVE_URL,
            "archive_md5": "19912a9e048744f6eea150a15d829c2f",
            "archive_member": "en/poem-1.json",
        },
    }


def test_preparation_embeds_rights_and_source_book(monkeypatch, tmp_path):
    poem = archived_poem()
    monkeypatch.setattr(
        "form_model.m4_prepare.iter_accepted_poems", lambda _: iter([poem])
    )

    class FakeAnalyzer:
        def analyze(self, text, **kwargs):
            assert text == poem["text"]
            return SimpleNamespace(text=text, source=kwargs["source"])

    def generate(self, record, poem_id=None):
        triple = QuestionTriple(
            record.text,
            Question(
                "objective",
                "noul",
                "Is the archived evidence available?",
                (QuestionOption("true", "True", "Evidence is available"),),
            ),
            {"true": 1.0},
            {
                "poem_id": poem_id,
                "structural_form": "lines=1;stanza_lengths=1",
                "operators": ["syllable_count"],
                "provenance": record.source,
            },
        )
        return [triple]

    monkeypatch.setattr(
        "form_model.m4_prepare.RealPoemQuestionGenerator.generate", generate
    )
    output = tmp_path / "out"
    summary = prepare_m4_questions(
        tmp_path / "accepted.jsonl", output, analyzer=FakeAnalyzer()
    )
    assert summary["status"] == "partial"
    assert summary["questions"] == 1
    value = json.loads((output / "questions.jsonl").read_text())
    provenance = value["source"]["provenance"]
    assert provenance["dataset"] == "PoeTree"
    assert provenance["dataset_version"] == "1.0.0"
    assert provenance["license"] == "CC BY-SA 4.0"
    assert provenance["rights_review"]["status"] == "cleared"
    assert provenance["source_book"]["id"] == "source-1"
    assert provenance["authors"]["name"] == "Fixture Author"
