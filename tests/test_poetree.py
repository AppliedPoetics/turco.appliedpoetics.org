import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from form_model.datasets.poetree import (
    ARCHIVE_URL,
    DATASET_DOI,
    LICENSE_NAME,
    LICENSE_URL,
    ArchiveChecksumError,
    ArchiveMemberCountError,
    compute_archive_md5,
    english_language_probability,
    ingest_poetree_archive,
    iter_accepted_poems,
    load_poetree_config,
    read_accepted_poems,
    verify_archive_checksum,
)


def cleared_review(ebook_id=12345, **changes):
    review = {
        "status": "cleared",
        "jurisdictions": ["US"],
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-12-26T00:00:00Z",
        "gutenberg_ebook_id": ebook_id,
        "gutenberg_url": f"https://www.gutenberg.org/ebooks/{ebook_id}",
        "rights_statement": "Public domain in the USA.",
    }
    review.update(changes)
    return review


def poem(identifier="poem-1", text="An English line of poetry", **changes):
    record = {
        "id": identifier,
        "title": f"Title for {identifier}",
        "author": {
            "name": "Fixture Author",
            "viaf": None,
            "wiki": None,
            "country": None,
            "born": None,
            "died": None,
        },
        "source": {"corpus": "gutenberg", "id": f"source-{identifier}"},
        "body": [{"text": text, "stanza_id": 0}],
        "duplicate": False,
    }
    record.update(changes)
    return record


def archive_fixture(tmp_path, records, *, members=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, record in enumerate(records):
            if members is not None:
                member = members[index]
            elif isinstance(record, dict) and isinstance(record.get("id"), str):
                member = f"en/{record['id']}.json"
            else:
                member = f"en/{index:03d}.json"
            if isinstance(record, bytes):
                payload = record
            else:
                payload = json.dumps(record).encode("utf-8")
            archive.writestr(member, payload)
        archive.writestr("README.txt", "not an input record")
    archive_bytes = buffer.getvalue()
    path = tmp_path / "en.zip"
    path.write_bytes(archive_bytes)
    config = {
        "dataset": "PoeTree.en",
        "source_corpus": "gutenberg",
        "archive": {
            "url": ARCHIVE_URL,
            "version": "1.0.0",
            "doi": DATASET_DOI,
            "md5": hashlib.md5(archive_bytes).hexdigest(),
            "json_files": len(records),
        },
        "license": {"name": LICENSE_NAME, "url": LICENSE_URL},
        "language": {"code": "en", "detector": "langdetect", "threshold": 0.8},
        "intended_jurisdictions": ["US"],
        "required_gutenberg_rights_statement": "Public domain in the USA.",
    }
    return path, config


def english_detector(text):
    if "Bonjour" in text or "français" in text:
        return [("fr", 0.99), ("en", 0.01)]
    return [("en", 0.99), ("de", 0.01)]


def ingest_fixture(tmp_path, records, reviews, *, limit=None, members=None):
    archive, config = archive_fixture(tmp_path, records, members=members)
    summary = ingest_poetree_archive(
        archive,
        config,
        {"entries": reviews},
        tmp_path / "out",
        limit=limit,
        language_detector=english_detector,
    )
    return summary, tmp_path / "out"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_checksum_is_computed_and_mismatch_stops_before_ingestion(tmp_path):
    archive, config = archive_fixture(tmp_path, [poem()])
    assert compute_archive_md5(archive) == hashlib.md5(archive.read_bytes()).hexdigest()
    assert verify_archive_checksum(archive, config) == config["archive"]["md5"]

    config["archive"]["md5"] = "0" * 32
    output = tmp_path / "must-not-exist"
    with pytest.raises(ArchiveChecksumError, match="MD5 mismatch"):
        ingest_poetree_archive(
            archive,
            config,
            {"entries": {"poem-1": cleared_review()}},
            output,
            language_detector=english_detector,
        )
    assert not output.exists()


def test_expected_archive_member_count_mismatch_fails_before_output(tmp_path):
    archive, config = archive_fixture(tmp_path, [poem()])
    config["archive"]["json_files"] = 2
    output = tmp_path / "count-mismatch"
    with pytest.raises(ArchiveMemberCountError, match="expects 2, got 1"):
        ingest_poetree_archive(
            archive,
            config,
            {"entries": {"poem-1": cleared_review()}},
            output,
            language_detector=english_detector,
        )
    assert not output.exists()


def test_pre1900_clearance_permits_missing_ebook_and_checks_source_year(tmp_path):
    old = poem(
        "old-poem",
        source={
            "corpus": "gutenberg",
            "id": "old-source",
            "year_published": 1899,
        },
    )
    review = cleared_review(
        ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_pre_1900_publication",
        publication_year=1899,
    )
    summary, output = ingest_fixture(tmp_path, [old], {"old-poem": review})
    assert summary["accepted"] == 1
    accepted = read_accepted_poems(output / "accepted.jsonl")
    assert accepted[0]["rights"]["gutenberg_ebook_id"] is None
    assert accepted[0]["rights"]["clearance_basis"] == "us_pre_1900_publication"

    mismatched = dict(review, publication_year=1898)
    summary, _ = ingest_fixture(tmp_path, [old], {"old-poem": mismatched})
    assert summary["accepted"] == 0
    assert summary["rejection_reasons"] == {"rights_mismatch": 1}


def test_2027_clearance_accepts_1931_but_not_1932(tmp_path):
    old = poem(
        "1931-poem",
        source={"corpus": "gutenberg", "id": "1931-source", "year_published": 1931},
    )
    review = cleared_review(
        ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_pre_1932_publication",
        publication_year=1931,
    )
    summary, _ = ingest_fixture(tmp_path, [old], {"1931-poem": review})
    assert summary["accepted"] == 1

    later = poem(
        "1932-poem",
        source={"corpus": "gutenberg", "id": "1932-source", "year_published": 1932},
    )
    later_review = dict(review, publication_year=1932)
    summary, _ = ingest_fixture(tmp_path, [later], {"1932-poem": later_review})
    assert summary["accepted"] == 0
    assert summary["rejection_reasons"] == {"rights_invalid": 1}


def test_scholarly_attestations_cover_unknown_and_later_years(tmp_path):
    unknown = poem(
        "unknown-year",
        source={"corpus": "gutenberg", "id": "unknown-source", "year_published": None},
    )
    unknown_review = cleared_review(
        ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_pre_1932_scholarly_attestation",
    )
    later = poem(
        "reviewed-1932",
        source={"corpus": "gutenberg", "id": "later-source", "year_published": 1932},
    )
    later_review = cleared_review(
        ebook_id=None,
        gutenberg_url=None,
        clearance_basis="us_scholarly_attestation",
        publication_year=1932,
    )
    summary, output = ingest_fixture(
        tmp_path,
        [unknown, later],
        {"unknown-year": unknown_review, "reviewed-1932": later_review},
    )
    assert summary["accepted"] == 2
    accepted = read_accepted_poems(output / "accepted.jsonl")
    by_id = {poem["id"]: poem for poem in accepted}
    assert by_id["unknown-year"]["rights"]["clearance_basis"] == (
        "us_pre_1932_scholarly_attestation"
    )
    assert by_id["reviewed-1932"]["rights"]["clearance_basis"] == (
        "us_scholarly_attestation"
    )


def test_default_language_detector_is_deterministic():
    text = (
        "The morning light moves quietly across the garden while birds sing "
        "beside the old stone wall and the river flows beyond the trees. "
    ) * 4
    first = english_language_probability(text, threshold=0.8)
    second = english_language_probability(text, threshold=0.8)
    assert first == second
    assert first >= 0.8


def test_canonical_config_pins_archive_and_license():
    config = load_poetree_config(Path("configs/poetree-en.json"))
    assert config.archive_url == ARCHIVE_URL
    assert config.archive_md5 == "19912a9e048744f6eea150a15d829c2f"
    assert config.version == "1.0.0"
    assert config.doi == DATASET_DOI
    assert config.expected_json_files == 40735
    assert config.license == {"name": LICENSE_NAME, "url": LICENSE_URL}


@pytest.mark.parametrize(
    "author",
    [
        {
            "name": "Emily Dickinson",
            "viaf": "https://viaf.org/viaf/64155623",
            "wiki": "Q4441",
            "country": "US",
            "born": 1830,
            "died": 1886,
        },
        [
            {
                "name": "First Author",
                "viaf": None,
                "wiki": "Q1",
                "country": "GB",
                "born": 1800,
                "died": 1880,
            },
            {
                "name": "Second Author",
                "viaf": "12345678",
                "wiki": None,
                "country": None,
                "born": None,
                "died": None,
                "source_specific_note": "preserved verbatim",
            },
        ],
    ],
    ids=["official-object", "official-list"],
)
def test_v1_author_object_and_list_are_preserved_and_read_back(tmp_path, author):
    summary, output = ingest_fixture(
        tmp_path,
        [poem(author=author)],
        {"poem-1": cleared_review()},
    )
    assert summary["accepted"] == 1
    accepted = read_accepted_poems(output / "accepted.jsonl")
    assert accepted[0]["author"] == author
    streamed = list(iter_accepted_poems(output / "accepted.jsonl"))
    assert streamed[0]["author"] == author


def test_invalid_v1_author_metadata_is_rejected_without_leaking_it(tmp_path):
    secret_name = "UNCLEARED_AUTHOR_NAME"
    invalid_author = {"name": secret_name, "born": "not-a-year"}
    summary, output = ingest_fixture(
        tmp_path,
        [poem(author=invalid_author)],
        {"poem-1": cleared_review()},
    )
    assert summary["accepted"] == 0
    rejected_payload = (output / "rejected.jsonl").read_text(encoding="utf-8")
    assert read_jsonl(output / "rejected.jsonl") == [
        {"archive_member": "en/poem-1.json", "reason": "invalid_author"}
    ]
    assert secret_name not in rejected_payload
    assert "not-a-year" not in rejected_payload


def test_raw_id_must_match_archive_filename_stem_without_metadata_leaks(tmp_path):
    secret_id = "UNCLEARED_RECORD_ID"
    secret_title = "UNCLEARED_MISMATCH_TITLE"
    record = poem(secret_id, title=secret_title)
    summary, output = ingest_fixture(
        tmp_path,
        [record],
        {secret_id: cleared_review()},
        members=["en/expected-file-id.json"],
    )
    assert summary["accepted"] == 0
    rejected_payload = (output / "rejected.jsonl").read_text(encoding="utf-8")
    assert read_jsonl(output / "rejected.jsonl") == [
        {
            "archive_member": "en/expected-file-id.json",
            "reason": "id_filename_mismatch",
        }
    ]
    assert secret_id not in rejected_payload
    assert secret_title not in rejected_payload
    assert "Fixture Author" not in rejected_payload


@pytest.mark.parametrize("duplicate", [None, 0, "", "false", True])
def test_duplicate_requires_literal_json_false(tmp_path, duplicate):
    invalid = poem("invalid", duplicate=duplicate)
    valid = poem("valid")
    records = [invalid, valid]
    reviews = {record["id"]: cleared_review() for record in records}
    summary, output = ingest_fixture(tmp_path, records, reviews)

    assert summary["accepted"] == 1
    assert summary["rejection_reasons"] == {"duplicate_not_false": 1}
    assert [item["id"] for item in read_accepted_poems(output / "accepted.jsonl")] == [
        "valid"
    ]


def test_missing_duplicate_field_is_not_falsy_acceptance(tmp_path):
    invalid = poem()
    del invalid["duplicate"]
    summary, output = ingest_fixture(
        tmp_path, [invalid], {"poem-1": cleared_review()}
    )
    assert summary["accepted"] == 0
    assert read_jsonl(output / "rejected.jsonl")[0]["reason"] == "duplicate_not_false"


def test_language_rights_corpus_and_malformed_filtering_without_text_leaks(tmp_path):
    uncleared_text = "UNCLEARED_SECRET_POEM_BODY"
    uncleared_title = "UNCLEARED_SECRET_TITLE"
    records = [
        poem("accepted"),
        poem("french", text="Bonjour, ceci est un poème français"),
        poem("missing-rights", text=uncleared_text, title=uncleared_title),
        poem("other-corpus", source={"corpus": "other", "id": "x"}),
        poem("bad-body", body=[{"text": 42, "stanza_id": 0}]),
        poem("numbers", text="12345 !!!"),
        b'{"id": "broken", "body": "not valid JSON"',
    ]
    reviews = {
        "accepted": cleared_review(),
        "french": cleared_review(23456),
        "other-corpus": cleared_review(34567),
        "bad-body": cleared_review(45678),
        "numbers": cleared_review(56789),
    }
    summary, output = ingest_fixture(tmp_path, records, reviews)

    assert summary["accepted"] == 1
    assert summary["rejected"] == 6
    assert summary["rejection_reasons"] == {
        "language_not_english": 1,
        "malformed_json": 1,
        "no_alphabetic_text": 1,
        "invalid_body": 1,
        "rights_missing": 1,
        "unsupported_corpus": 1,
    }
    rejected_payload = (output / "rejected.jsonl").read_text(encoding="utf-8")
    assert uncleared_text not in rejected_payload
    assert uncleared_title not in rejected_payload
    assert "Bonjour" not in rejected_payload
    assert "Fixture Author" not in rejected_payload
    assert all(set(item) == {"archive_member", "reason"} for item in read_jsonl(output / "rejected.jsonl"))


def test_stanzas_order_provenance_notice_and_accepted_reader(tmp_path):
    body = [
        {"text": "First stanza first line", "stanza_id": 2},
        {"text": "First stanza second line", "stanza_id": 2},
        {"text": "Second stanza only line", "stanza_id": 1},
        {"text": "Third stanza reuses two", "stanza_id": 2},
    ]
    record = poem("ordered", body=body)
    # Deliberately key the review by source.id rather than poem id.
    summary, output = ingest_fixture(
        tmp_path, [record], {"source-ordered": cleared_review()}
    )
    archive, config = archive_fixture(tmp_path, [record])

    assert summary["archive_complete"] is True
    accepted = read_accepted_poems(output / "accepted.jsonl")
    assert accepted == list(iter_accepted_poems(output / "accepted.jsonl"))
    assert len(accepted) == 1
    result = accepted[0]
    assert [line["text"] for line in result["body"]] == [line["text"] for line in body]
    assert result["text"] == (
        "First stanza first line\nFirst stanza second line\n\n"
        "Second stanza only line\n\nThird stanza reuses two"
    )
    assert [stanza["stanza_id"] for stanza in result["stanzas"]] == [2, 1, 2]
    assert result["provenance"]["dataset"] == "PoeTree.en"
    assert result["provenance"]["dataset_doi"] == DATASET_DOI
    assert result["provenance"]["archive_md5"] == config["archive"]["md5"]
    assert result["provenance"]["rights_review_key"] == "source-ordered"
    assert result["provenance"]["partial_archive"] is False
    assert result["rights"]["gutenberg_ebook_id"] == 12345
    assert result["license"] == LICENSE_NAME
    assert result["license_url"] == LICENSE_URL
    assert "Modified from PoeTree.en" in result["modification_notice"]

    notice = (output / "NOTICE").read_text(encoding="utf-8")
    assert "PoeTree attribution" in notice
    assert DATASET_DOI in notice
    assert LICENSE_URL in notice
    assert "Changes made by this ingestion" in notice
    assert archive.read_bytes()  # The fixture remains a local, unmodified ZIP.


def test_duplicate_ids_are_rejected_even_with_cleared_rights(tmp_path):
    first = poem("same", text="First version remains in place")
    second = poem("same", text="Second version must not replace it")
    review = cleared_review()
    summary, output = ingest_fixture(
        tmp_path,
        [first, second],
        {"same": review},
        members=["en/first/same.json", "en/second/same.json"],
    )
    accepted = read_accepted_poems(output / "accepted.jsonl")
    assert summary["rejection_reasons"] == {"duplicate_id": 1}
    assert len(accepted) == 1
    assert accepted[0]["text"] == "First version remains in place"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"status": "pending"}, "rights_not_cleared"),
        ({"reviewer": ""}, "rights_invalid"),
        ({"reviewed_at": "not-a-date"}, "rights_invalid"),
        ({"gutenberg_ebook_id": "12345"}, "rights_invalid"),
        (
            {"gutenberg_url": "https://www.gutenberg.org/ebooks/99999"},
            "rights_mismatch",
        ),
        ({"rights_statement": "public domain in the usa."}, "rights_mismatch"),
        ({"jurisdictions": ["CA"]}, "rights_mismatch"),
    ],
)
def test_invalid_or_mismatched_rights_default_to_rejection(tmp_path, changes, reason):
    review = cleared_review(**changes)
    summary, output = ingest_fixture(tmp_path, [poem()], {"poem-1": review})
    assert summary["accepted"] == 0
    assert read_jsonl(output / "rejected.jsonl") == [
        {"archive_member": "en/poem-1.json", "reason": reason}
    ]


def test_conflicting_poem_and_source_id_reviews_are_rejected(tmp_path):
    reviews = {
        "poem-1": cleared_review(),
        "source-poem-1": cleared_review(99999),
    }
    summary, output = ingest_fixture(tmp_path, [poem()], reviews)
    assert summary["accepted"] == 0
    assert read_jsonl(output / "rejected.jsonl")[0]["reason"] == "rights_mismatch"


def test_accepted_limit_streams_prefix_and_marks_partial_archive(tmp_path):
    records = [poem(f"poem-{index}") for index in range(3)]
    reviews = {record["id"]: cleared_review(10000 + index) for index, record in enumerate(records)}
    summary, output = ingest_fixture(tmp_path, records, reviews, limit=1)

    assert summary["accepted"] == 1
    assert summary["processed_records"] == 1
    assert summary["archive_records"] == 3
    assert summary["partial_archive"] is True
    assert summary["archive_complete"] is False
    accepted = read_accepted_poems(output / "accepted.jsonl")
    assert len(accepted) == 1
    assert accepted[0]["provenance"]["partial_archive"] is True
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["partial_archive"] is True
