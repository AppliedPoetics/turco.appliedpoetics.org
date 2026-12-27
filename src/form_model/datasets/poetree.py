"""Strict, offline ingestion for rights-reviewed PoeTree.en Gutenberg poems.

The canonical PoeTree archive is never downloaded by this module.  Callers must
supply a local ZIP and a rights-review file; absence of a matching cleared
review is always a rejection, never an assumption that a poem is public domain.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

DATASET_NAME = "PoeTree.en"
DATASET_VERSION = "1.0.0"
DATASET_DOI = "10.5281/zenodo.17414036"
ARCHIVE_URL = "https://zenodo.org/records/17414036/files/en.zip?download=1"
ARCHIVE_MD5 = "19912a9e048744f6eea150a15d829c2f"
SOURCE_CORPUS = "gutenberg"
PUBLICATION_CLEARANCE_MAX_YEARS = {
    "us_pre_1900_publication": 1899,
    "us_pre_1932_publication": 1931,
    "us_pre_1932_scholarly_attestation": 1931,
}
PUBLICATION_YEAR_ATTESTATION_BASES = {"us_pre_1932_scholarly_attestation"}
SCHOLARLY_CLEARANCE_BASES = {
    "us_pre_1932_scholarly_attestation",
    "us_scholarly_attestation",
}
LICENSE_NAME = "CC BY-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
ACCEPTED_SCHEMA = "poetree-en-accepted-v1"
MODIFICATION_NOTICE = (
    "Modified from PoeTree.en 1.0.0: records were filtered to primary, "
    "non-duplicate Gutenberg records with cleared rights reviews and "
    "predominantly English text; malformed and duplicate-ID records were "
    "excluded; body line order was retained; reconstructed text and stanza "
    "breaks were derived from stanza_id; language and provenance metadata "
    "were added. Underlying poem rights are separate from the dataset license."
)

_MD5_RE = re.compile(r"^[0-9a-f]{32}$")
_GUTENBERG_URL_PREFIX = "https://www.gutenberg.org/ebooks/"


class PoeTreeError(ValueError):
    """Base class for configuration and archive validation failures."""


class ArchiveChecksumError(PoeTreeError):
    """Raised before ingestion when a local archive does not match its pin."""


class AcceptedPoemError(PoeTreeError):
    """Raised when an accepted-poem JSONL file fails validation."""


class ArchiveMemberCountError(PoeTreeError):
    """Raised when the configured and actual JSON member counts differ."""


class _RecordRejected(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class PoeTreeConfig:
    """Validated archive, language, and rights policy."""

    archive_url: str
    archive_md5: str
    version: str
    doi: str
    source_corpus: str
    language_threshold: float
    intended_jurisdictions: tuple[str, ...]
    required_rights_statement: str
    expected_json_files: int | None = None

    @property
    def license(self) -> dict[str, str]:
        return {"name": LICENSE_NAME, "url": LICENSE_URL}


@dataclass(frozen=True, slots=True)
class RightsReview:
    """A cleared review attached to one PoeTree ID or source ID."""

    review_key: str
    jurisdictions: tuple[str, ...]
    reviewer: str
    reviewed_at: str
    gutenberg_ebook_id: int | None
    gutenberg_url: str | None
    rights_statement: str
    clearance_basis: str | None = None
    publication_year: int | None = None

    def as_dict(self) -> dict[str, Any]:
        result = {
            "status": "cleared",
            "review_key": self.review_key,
            "jurisdictions": list(self.jurisdictions),
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "gutenberg_ebook_id": self.gutenberg_ebook_id,
            "gutenberg_url": self.gutenberg_url,
            "rights_statement": self.rights_statement,
        }
        if self.clearance_basis is not None:
            result["clearance_basis"] = self.clearance_basis
        if self.publication_year is not None:
            result["publication_year"] = self.publication_year
        return result


def _read_json(value: str | Path | Mapping[str, Any], *, label: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    path = Path(value)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PoeTreeError(f"Cannot read {label} JSON: {path}") from exc
    if not isinstance(loaded, dict):
        raise PoeTreeError(f"{label} JSON must be an object")
    return loaded


def load_poetree_config(
    value: str | Path | Mapping[str, Any] | PoeTreeConfig,
) -> PoeTreeConfig:
    """Load and strictly validate a PoeTree ingestion configuration.

    Test and mirror archives may have a different MD5 pin, but the canonical
    archive URL, dataset version/DOI, corpus, and CC BY-SA license cannot be
    silently changed by a config file.
    """

    if isinstance(value, PoeTreeConfig):
        return value
    raw = _read_json(value, label="PoeTree config")
    archive = raw.get("archive")
    license_info = raw.get("license")
    language = raw.get("language")
    if not isinstance(archive, dict):
        raise PoeTreeError("PoeTree config requires an archive object")
    if not isinstance(license_info, dict):
        raise PoeTreeError("PoeTree config requires a license object")
    if not isinstance(language, dict):
        raise PoeTreeError("PoeTree config requires a language object")

    pinned_values = (
        (raw.get("dataset"), DATASET_NAME, "dataset"),
        (archive.get("url"), ARCHIVE_URL, "archive.url"),
        (archive.get("version"), DATASET_VERSION, "archive.version"),
        (archive.get("doi"), DATASET_DOI, "archive.doi"),
        (license_info.get("name"), LICENSE_NAME, "license.name"),
        (license_info.get("url"), LICENSE_URL, "license.url"),
        (raw.get("source_corpus"), SOURCE_CORPUS, "source_corpus"),
        (language.get("code"), "en", "language.code"),
    )
    for actual, expected, field in pinned_values:
        if actual != expected:
            raise PoeTreeError(f"PoeTree config {field} must be {expected!r}")

    md5 = archive.get("md5")
    if not isinstance(md5, str) or not _MD5_RE.fullmatch(md5.lower()):
        raise PoeTreeError("PoeTree config archive.md5 must be a 32-digit MD5")

    threshold = language.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise PoeTreeError("PoeTree config language.threshold must be in [0, 1]")

    jurisdictions = raw.get("intended_jurisdictions")
    if (
        not isinstance(jurisdictions, list)
        or not jurisdictions
        or any(
            not isinstance(item, str) or not item.strip() or item != item.strip()
            for item in jurisdictions
        )
        or len(set(jurisdictions)) != len(jurisdictions)
    ):
        raise PoeTreeError(
            "PoeTree config intended_jurisdictions must be a non-empty string list"
        )

    statement = raw.get("required_gutenberg_rights_statement")
    if not isinstance(statement, str) or not statement.strip():
        raise PoeTreeError(
            "PoeTree config requires required_gutenberg_rights_statement"
        )

    expected_files = archive.get("json_files")
    if expected_files is not None and (
        isinstance(expected_files, bool)
        or not isinstance(expected_files, int)
        or expected_files < 0
    ):
        raise PoeTreeError("PoeTree config archive.json_files must be non-negative")

    return PoeTreeConfig(
        archive_url=ARCHIVE_URL,
        archive_md5=md5.lower(),
        version=DATASET_VERSION,
        doi=DATASET_DOI,
        source_corpus=SOURCE_CORPUS,
        language_threshold=float(threshold),
        intended_jurisdictions=tuple(jurisdictions),
        required_rights_statement=statement,
        expected_json_files=expected_files,
    )


def load_rights_reviews(
    value: str | Path | Mapping[str, Any] | None,
) -> dict[str, Mapping[str, Any]]:
    """Load rights entries without treating unreviewed entries as cleared.

    The preferred shape is ``{"entries": {poem_or_source_id: review}}``.
    ``None`` produces an empty, default-deny review set.  Individual entries
    are validated only when matched, so unrelated placeholder entries cannot
    prevent processing of the archive.
    """

    if value is None:
        return {}
    raw = _read_json(value, label="PoeTree rights")
    entries = raw.get("entries", raw.get("rights"))
    if entries is None:
        # A bare {identifier: review} mapping is also accepted for small,
        # offline review files.  Metadata keys are not valid bare mappings.
        if "schema_version" in raw or "entry_template" in raw:
            entries = {}
        else:
            entries = raw
    if not isinstance(entries, dict):
        raise PoeTreeError("PoeTree rights entries must be an object")
    result: dict[str, Mapping[str, Any]] = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise PoeTreeError("Each PoeTree rights entry needs an ID and an object")
        result[key] = entry
    return result


def compute_archive_md5(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the MD5 of the actual local archive bytes, in bounded chunks."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.md5()  # noqa: S324 - MD5 is the upstream integrity pin.
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive_checksum(
    path: str | Path,
    config: str | Path | Mapping[str, Any] | PoeTreeConfig,
) -> str:
    """Return the verified MD5 or raise before any ZIP member is ingested."""

    cfg = load_poetree_config(config)
    actual = compute_archive_md5(path)
    if actual != cfg.archive_md5:
        raise ArchiveChecksumError(
            f"PoeTree archive MD5 mismatch: expected {cfg.archive_md5}, got {actual}"
        )
    return actual


def _identifier(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise _RecordRejected("invalid_id")
    result = str(value)
    if not result or not result.strip():
        raise _RecordRejected("invalid_id")
    return result


def _stanza_id(value: Any) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise _RecordRejected("invalid_body")
    if isinstance(value, str) and not value.strip():
        raise _RecordRejected("invalid_body")
    return value


def _validate_body(body: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not isinstance(body, list) or not body:
        raise _RecordRejected("invalid_body")

    lines: list[dict[str, Any]] = []
    stanzas: list[dict[str, Any]] = []
    current_id: str | int | None = None
    current_lines: list[str] = []
    for line in body:
        if not isinstance(line, dict) or "text" not in line or "stanza_id" not in line:
            raise _RecordRejected("invalid_body")
        text = line["text"]
        if not isinstance(text, str):
            raise _RecordRejected("invalid_body")
        stanza_id = _stanza_id(line["stanza_id"])
        copied_line = dict(line)
        lines.append(copied_line)
        if current_lines and stanza_id != current_id:
            stanzas.append({"stanza_id": current_id, "lines": current_lines})
            current_lines = []
        if not current_lines:
            current_id = stanza_id
        current_lines.append(text)
    if current_lines:
        stanzas.append({"stanza_id": current_id, "lines": current_lines})

    reconstructed = "\n\n".join("\n".join(stanza["lines"]) for stanza in stanzas)
    if not any(character.isalpha() for character in reconstructed):
        raise _RecordRejected("no_alphabetic_text")
    return lines, stanzas, reconstructed


def _validate_author_metadata(author: Any) -> Any:
    """Validate and return PoeTree v1 author metadata without normalizing it.

    V1 stores one author as an object and multiple authors as a non-empty list
    of objects.  Known fields follow the official schema; additional metadata
    is retained.  Non-empty strings are accepted only for legacy fixtures.
    """

    if isinstance(author, str):
        if not author.strip():
            raise _RecordRejected("invalid_author")
        return author
    authors = [author] if isinstance(author, dict) else author
    if not isinstance(authors, list) or not authors:
        raise _RecordRejected("invalid_author")
    for item in authors:
        if not isinstance(item, dict):
            raise _RecordRejected("invalid_author")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _RecordRejected("invalid_author")
        for field in ("viaf", "wiki", "country"):
            if item.get(field) is not None and not isinstance(item[field], str):
                raise _RecordRejected("invalid_author")
        for field in ("born", "died"):
            value = item.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise _RecordRejected("invalid_author")
    return author


def _prepare_record(
    record: Any,
    seen_ids: set[str],
    *,
    expected_id: str,
) -> tuple[
    str,
    Any,
    dict[str, Any],
    str | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    str,
]:
    if not isinstance(record, dict):
        raise _RecordRejected("invalid_record")
    identifier = _identifier(record.get("id"))
    if record.get("id") != expected_id:
        raise _RecordRejected("id_filename_mismatch")
    # JSON false is required, not merely a falsy value: 0, null, and "" fail.
    if record.get("duplicate") is not False:
        raise _RecordRejected("duplicate_not_false")
    source = record.get("source")
    if not isinstance(source, dict) or source.get("corpus") != SOURCE_CORPUS:
        raise _RecordRejected("unsupported_corpus")
    if not isinstance(record.get("title"), str):
        raise _RecordRejected("invalid_record")
    author = _validate_author_metadata(record.get("author"))
    if identifier in seen_ids:
        raise _RecordRejected("duplicate_id")
    # Reserve an ID once its primary-record fields have passed.  A later copy
    # cannot replace an earlier malformed poem after the first was rejected.
    seen_ids.add(identifier)

    source_id = None
    if "id" in source:
        source_id = _identifier(source["id"])
    body, stanzas, text = _validate_body(record.get("body"))
    return identifier, author, source, source_id, body, stanzas, text


def _rights_entry(
    entries: Mapping[str, Mapping[str, Any]],
    identifier: str,
    source_id: str | None,
) -> tuple[str, Mapping[str, Any]]:
    poem_entry = entries.get(identifier)
    source_entry = entries.get(source_id) if source_id is not None else None
    if poem_entry is None and source_entry is None:
        raise _RecordRejected("rights_missing")
    if poem_entry is not None and source_entry is not None and poem_entry != source_entry:
        raise _RecordRejected("rights_mismatch")
    if poem_entry is not None:
        return identifier, poem_entry
    # source_entry cannot be None here because of the missing-entry check.
    return source_id or identifier, source_entry  # type: ignore[return-value]


def _validate_rights(
    key: str,
    entry: Mapping[str, Any],
    config: PoeTreeConfig | None,
) -> RightsReview:
    if entry.get("status") != "cleared":
        raise _RecordRejected("rights_not_cleared")

    jurisdictions = entry.get("jurisdictions")
    if (
        not isinstance(jurisdictions, list)
        or not jurisdictions
        or any(not isinstance(item, str) or not item.strip() for item in jurisdictions)
        or len(set(jurisdictions)) != len(jurisdictions)
    ):
        raise _RecordRejected("rights_invalid")
    if config is not None and set(jurisdictions) != set(config.intended_jurisdictions):
        raise _RecordRejected("rights_mismatch")

    reviewer = entry.get("reviewer")
    reviewed_at = entry.get("reviewed_at")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise _RecordRejected("rights_invalid")
    if not isinstance(reviewed_at, str) or not reviewed_at.strip():
        raise _RecordRejected("rights_invalid")
    try:
        datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _RecordRejected("rights_invalid") from exc

    ebook_id = entry.get("gutenberg_ebook_id", entry.get("gutenberg_id"))
    basis = entry.get("clearance_basis")
    publication_year = entry.get("publication_year")
    maximum_year = PUBLICATION_CLEARANCE_MAX_YEARS.get(basis)
    if (
        basis is not None
        and maximum_year is None
        and basis not in SCHOLARLY_CLEARANCE_BASES
    ):
        raise _RecordRejected("rights_invalid")
    if maximum_year is not None:
        attested_unknown = (
            publication_year is None and basis in PUBLICATION_YEAR_ATTESTATION_BASES
        )
        if not attested_unknown and (
            type(publication_year) is not int or publication_year > maximum_year
        ):
            raise _RecordRejected("rights_invalid")

    expected_url = None
    if ebook_id is None and (
        maximum_year is not None or basis in SCHOLARLY_CLEARANCE_BASES
    ):
        if entry.get("gutenberg_url") is not None:
            raise _RecordRejected("rights_mismatch")
    else:
        if isinstance(ebook_id, bool) or not isinstance(ebook_id, int) or ebook_id <= 0:
            raise _RecordRejected("rights_invalid")
        expected_url = f"{_GUTENBERG_URL_PREFIX}{ebook_id}"
        if entry.get("gutenberg_url") != expected_url:
            raise _RecordRejected("rights_mismatch")

    statement = entry.get("rights_statement")
    if not isinstance(statement, str) or not statement.strip():
        raise _RecordRejected("rights_invalid")
    if config is not None and statement != config.required_rights_statement:
        raise _RecordRejected("rights_mismatch")

    return RightsReview(
        review_key=key,
        jurisdictions=tuple(jurisdictions),
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        gutenberg_ebook_id=ebook_id,
        gutenberg_url=expected_url,
        rights_statement=statement,
        clearance_basis=basis,
        publication_year=publication_year,
    )


def _validate_publication_basis(
    source: Mapping[str, Any], review: RightsReview
) -> None:
    if review.clearance_basis in PUBLICATION_CLEARANCE_MAX_YEARS and source.get(
        "year_published"
    ) != review.publication_year:
        raise _RecordRejected("rights_mismatch")


def _default_language_detector(text: str) -> Any:
    # Lazy import keeps fixture-based/offline readers usable without running a
    # detector.  langdetect uses a global PRNG, so reset its seed on every run.
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    return detect_langs(text)


def _language_scores(result: Any) -> dict[str, float]:
    if isinstance(result, str):
        return {result: 1.0}
    if isinstance(result, bool):
        raise ValueError("Boolean language scores are invalid")
    if isinstance(result, (int, float)):
        return {"en": float(result)}
    if isinstance(result, Mapping):
        if "lang" in result:
            return {str(result["lang"]): float(result.get("prob", 1.0))}
        return {str(lang): float(prob) for lang, prob in result.items()}
    if hasattr(result, "lang"):
        return {str(result.lang): float(result.prob)}

    scores: dict[str, float] = {}
    for item in result:
        if hasattr(item, "lang"):
            lang, prob = item.lang, item.prob
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            lang, prob = item
        else:
            raise ValueError("Unsupported language detector result")
        scores[str(lang)] = float(prob)
    if not scores:
        raise ValueError("Language detector returned no scores")
    return scores


def english_language_probability(
    text: str,
    *,
    threshold: float,
    detector: Callable[[str], Any] | Any | None = None,
) -> float:
    """Return English confidence, rejecting low-confidence/non-predominant text.

    An injected detector may return an English float, a language string, a
    ``{language: probability}`` mapping, or langdetect-style result objects.
    This small adapter makes tests deterministic without importing langdetect.
    """

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    selected = detector if detector is not None else _default_language_detector
    try:
        if callable(selected):
            result = selected(text)
        elif hasattr(selected, "detect_langs"):
            result = selected.detect_langs(text)
        else:
            raise TypeError("language_detector must be callable or provide detect_langs")
        scores = _language_scores(result)
        if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores.values()):
            raise ValueError("Language probabilities must be in [0, 1]")
    except Exception as exc:
        raise _RecordRejected("language_detection_failed") from exc

    english = scores.get("en", 0.0)
    if english < threshold or any(
        lang != "en" and score > english for lang, score in scores.items()
    ):
        raise _RecordRejected("language_not_english")
    return english


def _archive_members(archive: zipfile.ZipFile) -> list[str]:
    members: set[str] = set()
    for info in archive.infolist():
        name = info.filename
        path = PurePosixPath(name)
        if (
            info.is_dir()
            or path.suffix != ".json"
            or not path.parts
            or path.parts[0] != "en"
            or len(path.parts) < 2
            or ".." in path.parts
            or path.is_absolute()
            or "\\" in name
        ):
            continue
        if name in members:
            raise PoeTreeError(f"Duplicate ZIP member: {name}")
        members.add(name)
    return sorted(members)


def _write_jsonl(handle: Any, value: Mapping[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()


def _notice_text(config: PoeTreeConfig, actual_md5: str) -> str:
    return f"""PoeTree attribution — PoeTree.en, version {config.version}
Dataset DOI: {config.doi}
Canonical archive: {config.archive_url}
Verified local archive MD5: {actual_md5}
PoeTree.en English subset license: Creative Commons Attribution-ShareAlike 4.0 International ({LICENSE_NAME})
License link: {LICENSE_URL}

The source records are from the Gutenberg corpus. PoeTree attribution and CC BY-SA 4.0 apply to the dataset material; underlying poem rights are recorded separately and are not changed by this notice.

Changes made by this ingestion: {MODIFICATION_NOTICE}
Rejection records intentionally omit poem text.

No archive is downloaded by the ingestion software.
"""


def ingest_poetree_archive(
    archive_path: str | Path,
    config: str | Path | Mapping[str, Any] | PoeTreeConfig,
    rights: str | Path | Mapping[str, Any] | None,
    output_dir: str | Path,
    *,
    limit: int | None = None,
    language_detector: Callable[[str], Any] | Any | None = None,
) -> dict[str, Any]:
    """Stream rights-cleared poems from a local PoeTree ZIP into JSONL files.

    Outputs are ``accepted.jsonl``, ``rejected.jsonl``, ``summary.json``,
    ``report.json``, and ``NOTICE``.  Rejections contain only a member name and
    fixed reason code, never title, author, line text, or reconstructed text.
    ``limit`` counts accepted poems; stopping early marks the run partial.
    """

    cfg = load_poetree_config(config)
    reviews = load_rights_reviews(rights)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a non-negative integer or None")

    # These checks must remain before output creation and before reading JSON.
    actual_md5 = verify_archive_checksum(archive_path, cfg)
    with zipfile.ZipFile(archive_path, "r") as archive:
        members = _archive_members(archive)
    if cfg.expected_json_files is not None and len(members) != cfg.expected_json_files:
        raise ArchiveMemberCountError(
            "PoeTree archive JSON member count mismatch: "
            f"config expects {cfg.expected_json_files}, got {len(members)}"
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejected = 0
    processed = 0
    rejection_reasons: dict[str, int] = {}
    seen_ids: set[str] = set()
    detector_name = "langdetect" if language_detector is None else "injected"

    accepted_path = destination / "accepted.jsonl"
    rejected_path = destination / "rejected.jsonl"
    with (
        zipfile.ZipFile(archive_path, "r") as archive,
        accepted_path.open("w", encoding="utf-8") as accepted_handle,
        rejected_path.open("w", encoding="utf-8") as rejected_handle,
    ):
        planned_partial = limit is not None and limit < len(members)
        for member in members:
            if limit is not None and accepted >= limit:
                break
            processed += 1
            try:
                try:
                    raw_bytes = archive.read(member)
                    record = json.loads(raw_bytes.decode("utf-8"))
                except (OSError, RuntimeError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
                    raise _RecordRejected("malformed_json") from exc

                (
                    identifier,
                    author,
                    source,
                    source_id,
                    body,
                    stanzas,
                    text,
                ) = _prepare_record(
                    record,
                    seen_ids,
                    expected_id=PurePosixPath(member).stem,
                )
                review_key, rights_entry = _rights_entry(reviews, identifier, source_id)
                review = _validate_rights(review_key, rights_entry, cfg)
                _validate_publication_basis(source, review)
                probability = english_language_probability(
                    text,
                    threshold=cfg.language_threshold,
                    detector=language_detector,
                )
            except _RecordRejected as rejection:
                rejected += 1
                rejection_reasons[rejection.reason] = (
                    rejection_reasons.get(rejection.reason, 0) + 1
                )
                _write_jsonl(
                    rejected_handle,
                    {"archive_member": member, "reason": rejection.reason},
                )
                continue

            license_info = cfg.license
            accepted_poem = {
                "schema": ACCEPTED_SCHEMA,
                "id": identifier,
                "title": record["title"],
                "author": author,
                "source": source,
                "body": body,
                "stanzas": stanzas,
                "text": text,
                "language": {
                    "code": "en",
                    "probability": probability,
                    "threshold": cfg.language_threshold,
                    "detector": detector_name,
                },
                "rights": review.as_dict(),
                "license": LICENSE_NAME,
                "license_url": LICENSE_URL,
                "modification_notice": MODIFICATION_NOTICE,
                "provenance": {
                    "dataset": DATASET_NAME,
                    "dataset_version": cfg.version,
                    "dataset_doi": cfg.doi,
                    "archive_url": cfg.archive_url,
                    "archive_md5": actual_md5,
                    "archive_member": member,
                    "source_corpus": cfg.source_corpus,
                    "source_id": source_id,
                    "rights_review_key": review.review_key,
                    "license": license_info,
                    "modification_notice": MODIFICATION_NOTICE,
                    "partial_archive": planned_partial,
                },
            }
            _write_jsonl(accepted_handle, accepted_poem)
            accepted += 1

    partial = processed < len(members)
    summary: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "version": cfg.version,
        "doi": cfg.doi,
        "archive_md5": actual_md5,
        "archive_records": len(members),
        "processed_records": processed,
        "accepted": accepted,
        "rejected": rejected,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "limit": limit,
        "partial_archive": partial,
        "archive_complete": not partial,
        "outputs": {
            "accepted": accepted_path.name,
            "rejected": rejected_path.name,
            "summary": "summary.json",
            "report": "report.json",
            "notice": "NOTICE",
        },
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = {
        "dataset": DATASET_NAME,
        "archive": {
            "url": cfg.archive_url,
            "version": cfg.version,
            "doi": cfg.doi,
            "md5": actual_md5,
            "expected_json_files": cfg.expected_json_files,
        },
        "license": cfg.license,
        "summary": summary,
    }
    (destination / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (destination / "NOTICE").write_text(
        _notice_text(cfg, actual_md5), encoding="utf-8"
    )
    return summary


def iter_accepted_poems(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream and validate accepted JSONL, including stanza reconstruction."""

    seen_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            try:
                poem = json.loads(raw_line)
                if not isinstance(poem, dict) or poem.get("schema") != ACCEPTED_SCHEMA:
                    raise AcceptedPoemError("Invalid accepted-poem schema")
                identifier = _identifier(poem.get("id"))
                if identifier in seen_ids:
                    raise AcceptedPoemError("Duplicate accepted-poem ID")
                seen_ids.add(identifier)
                if not isinstance(poem.get("title"), str):
                    raise AcceptedPoemError("Invalid accepted-poem metadata")
                _validate_author_metadata(poem.get("author"))
                source = poem.get("source")
                if not isinstance(source, dict) or source.get("corpus") != SOURCE_CORPUS:
                    raise AcceptedPoemError("Invalid accepted-poem source")
                body, stanzas, text = _validate_body(poem.get("body"))
                if poem.get("text") != text or poem.get("stanzas") != stanzas:
                    raise AcceptedPoemError("Accepted-poem text or stanzas do not match body")
                if poem.get("license") != LICENSE_NAME or poem.get("license_url") != LICENSE_URL:
                    raise AcceptedPoemError("Accepted-poem dataset license is missing")
                provenance = poem.get("provenance")
                if not isinstance(provenance, dict):
                    raise AcceptedPoemError("Accepted-poem provenance is missing")
                expected_provenance = {
                    "dataset": DATASET_NAME,
                    "dataset_version": DATASET_VERSION,
                    "dataset_doi": DATASET_DOI,
                    "archive_url": ARCHIVE_URL,
                    "source_corpus": SOURCE_CORPUS,
                    "license": {"name": LICENSE_NAME, "url": LICENSE_URL},
                    "modification_notice": MODIFICATION_NOTICE,
                }
                if any(provenance.get(key) != value for key, value in expected_provenance.items()):
                    raise AcceptedPoemError("Accepted-poem provenance is incomplete")
                md5 = provenance.get("archive_md5")
                if not isinstance(md5, str) or not _MD5_RE.fullmatch(md5):
                    raise AcceptedPoemError("Accepted-poem archive MD5 is invalid")
                archive_member = provenance.get("archive_member")
                if not isinstance(archive_member, str):
                    raise AcceptedPoemError("Accepted-poem archive member is missing")
                if PurePosixPath(archive_member).stem != identifier:
                    raise AcceptedPoemError("Accepted-poem ID and archive member mismatch")
                review_key = provenance.get("rights_review_key")
                rights_info = poem.get("rights")
                if not isinstance(review_key, str) or not isinstance(rights_info, dict):
                    raise AcceptedPoemError("Accepted-poem rights review is missing")
                review = _validate_rights(review_key, rights_info, None)
                _validate_publication_basis(source, review)
                if rights_info != review.as_dict():
                    raise AcceptedPoemError("Accepted-poem rights review is not normalized")
                if poem.get("modification_notice") != MODIFICATION_NOTICE:
                    raise AcceptedPoemError("Accepted-poem modification notice is missing")
                language = poem.get("language")
                if (
                    not isinstance(language, dict)
                    or language.get("code") != "en"
                    or isinstance(language.get("probability"), bool)
                    or not isinstance(language.get("probability"), (int, float))
                    or not math.isfinite(language["probability"])
                    or not 0.0 <= language["probability"] <= 1.0
                    or not isinstance(language.get("threshold"), (int, float))
                    or language["probability"] < language["threshold"]
                ):
                    raise AcceptedPoemError("Accepted-poem language metadata is invalid")
            except (
                json.JSONDecodeError,
                UnicodeError,
                _RecordRejected,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                if isinstance(exc, AcceptedPoemError):
                    detail = str(exc)
                else:
                    detail = "Malformed accepted poem"
                raise AcceptedPoemError(
                    f"Invalid accepted JSONL at line {line_number}: {detail}"
                ) from exc
            yield poem


def read_accepted_poems(path: str | Path) -> list[dict[str, Any]]:
    """Read all accepted poems; use :func:`iter_accepted_poems` to stream."""

    return list(iter_accepted_poems(path))


# A concise alias for callers that do not need the archive-specific name.
ingest_poetree = ingest_poetree_archive


__all__ = [
    "ACCEPTED_SCHEMA",
    "ARCHIVE_MD5",
    "ARCHIVE_URL",
    "DATASET_DOI",
    "DATASET_NAME",
    "DATASET_VERSION",
    "LICENSE_NAME",
    "LICENSE_URL",
    "MODIFICATION_NOTICE",
    "PUBLICATION_CLEARANCE_MAX_YEARS",
    "PUBLICATION_YEAR_ATTESTATION_BASES",
    "SCHOLARLY_CLEARANCE_BASES",
    "AcceptedPoemError",
    "ArchiveChecksumError",
    "ArchiveMemberCountError",
    "PoeTreeConfig",
    "PoeTreeError",
    "RightsReview",
    "compute_archive_md5",
    "english_language_probability",
    "ingest_poetree",
    "ingest_poetree_archive",
    "iter_accepted_poems",
    "load_poetree_config",
    "load_rights_reviews",
    "read_accepted_poems",
    "verify_archive_checksum",
]
