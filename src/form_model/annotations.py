"""Versioned, machine-readable annotation bundles for future data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from form_model.analyzer import FormAnalyzer

ANNOTATION_SCHEMA_VERSION = "0.1.0"
_REVIEW_STATUSES = {"unreviewed", "reviewed", "adjudicated", "synthetic-test-fixture"}
_FORM_STATUSES = {"match", "candidate", "not_match"}


class AnnotationError(ValueError):
    """Raised when an annotation bundle violates its public schema."""


@dataclass(frozen=True, slots=True)
class AnnotationRecord:
    identifier: str
    text: str
    language: str
    source: dict[str, Any]
    review: dict[str, Any]
    annotations: dict[str, Any]
    split: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any], *, location: str) -> "AnnotationRecord":
        if not isinstance(value, dict):
            raise AnnotationError(f"{location}: expected a JSON object")
        if value.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
            raise AnnotationError(
                f"{location}: schema_version must be {ANNOTATION_SCHEMA_VERSION}"
            )
        identifier = value.get("id")
        text = value.get("text")
        if not isinstance(identifier, str) or not identifier.strip():
            raise AnnotationError(f"{location}: id must be a non-empty string")
        if not isinstance(text, str) or not text.strip():
            raise AnnotationError(f"{location}: text must contain a poem")
        language = value.get("language", "en")
        if language != "en":
            raise AnnotationError(
                f"{location}: only language=en is currently supported"
            )
        source = value.get("source")
        if (
            not isinstance(source, dict)
            or not source.get("origin")
            or not source.get("license")
        ):
            raise AnnotationError(
                f"{location}: source.origin and source.license are required"
            )
        review = value.get("review", {"status": "unreviewed"})
        if not isinstance(review, dict) or review.get("status") not in _REVIEW_STATUSES:
            raise AnnotationError(
                f"{location}: review.status must be one of {sorted(_REVIEW_STATUSES)}"
            )
        annotations = value.get("annotations", {})
        if not isinstance(annotations, dict):
            raise AnnotationError(f"{location}: annotations must be an object")
        forms = annotations.get("named_forms", [])
        if not isinstance(forms, list):
            raise AnnotationError(f"{location}: annotations.named_forms must be a list")
        for index, form in enumerate(forms):
            if not isinstance(form, dict):
                raise AnnotationError(
                    f"{location}: named_forms[{index}] must be an object"
                )
            if not isinstance(form.get("name"), str) or not form["name"]:
                raise AnnotationError(
                    f"{location}: named_forms[{index}].name is required"
                )
            if form.get("status") not in _FORM_STATUSES:
                raise AnnotationError(
                    f"{location}: named_forms[{index}].status must be one of "
                    f"{sorted(_FORM_STATUSES)}"
                )
        split = value.get("split")
        if split is not None and split not in {"development", "validation", "future"}:
            raise AnnotationError(
                f"{location}: split must be development, validation, future, or null"
            )
        return cls(
            identifier=identifier,
            text=text,
            language=language,
            source=source,
            review=review,
            annotations=annotations,
            split=split,
        )

    @property
    def named_form_expectations(self) -> list[tuple[str, str]]:
        return [
            (form["name"], form["status"])
            for form in self.annotations.get("named_forms", [])
        ]


@dataclass(frozen=True, slots=True)
class AnnotationBundle:
    name: str
    metadata: dict[str, Any]
    records: tuple[AnnotationRecord, ...] = field(default_factory=tuple)

    @classmethod
    def load(cls, path: str | Path) -> "AnnotationBundle":
        root = Path(path)
        metadata_path = root / "metadata.json"
        records_path = root / "records.jsonl"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise AnnotationError(
                f"Missing annotation metadata: {metadata_path}"
            ) from error
        except json.JSONDecodeError as error:
            raise AnnotationError(f"Invalid metadata JSON: {error}") from error
        if metadata.get("annotation_version") != ANNOTATION_SCHEMA_VERSION:
            raise AnnotationError(
                f"metadata.annotation_version must be {ANNOTATION_SCHEMA_VERSION}"
            )
        name = metadata.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AnnotationError("metadata.name must be a non-empty string")
        if not records_path.exists():
            raise AnnotationError(f"Missing annotation records: {records_path}")
        records: list[AnnotationRecord] = []
        identifiers = set()
        for line_number, line in enumerate(
            records_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            location = f"{records_path}:{line_number}"
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise AnnotationError(f"{location}: invalid JSON: {error}") from error
            record = AnnotationRecord.from_dict(value, location=location)
            if record.identifier in identifiers:
                raise AnnotationError(f"{location}: duplicate id {record.identifier!r}")
            identifiers.add(record.identifier)
            records.append(record)
        return cls(name=name, metadata=metadata, records=tuple(records))


def evaluate_annotation_bundle(
    bundle: AnnotationBundle,
    *,
    analyzer: FormAnalyzer | None = None,
) -> dict[str, Any]:
    """Evaluate expected whole-form statuses and return per-record results."""
    analyzer = analyzer or FormAnalyzer()
    results = []
    errors = 0
    agreements = 0
    for record in bundle.records:
        expectations = record.named_form_expectations
        if not expectations:
            results.append(
                {
                    "id": record.identifier,
                    "status": "no_expectations",
                    "review_status": record.review["status"],
                }
            )
            continue
        names = [name for name, _ in expectations]
        configured = FormAnalyzer(
            rhyme_types=analyzer.rhyme_types,
            max_alternatives=analyzer.max_alternatives,
            include_repetition=analyzer.include_repetition,
            slant_nucleus_max=analyzer.slant_nucleus_max,
            rhyme_grouping=analyzer.rhyme_grouping,
            rhyme_merge_min_support=analyzer.rhyme_merge_min_support,
            poem_meter=analyzer.poem_meter,
            poem_meter_max_delta=analyzer.poem_meter_max_delta,
            poem_structure=True,
            max_global_rhyme_lines=max(
                analyzer.max_global_rhyme_lines,
                len(record.text.splitlines()),
            ),
            near_repetition_threshold=analyzer.near_repetition_threshold,
            named_forms=tuple(names),
        )
        try:
            analyzed = configured.analyze(
                record.text,
                source={"annotation_id": record.identifier, **record.source},
            )
            actual = {match["name"]: match["status"] for match in analyzed.form_matches}
            checks = [
                {
                    "name": name,
                    "expected": expected,
                    "actual": actual.get(name),
                    "agreement": actual.get(name) == expected,
                }
                for name, expected in expectations
            ]
            agreement = all(check["agreement"] for check in checks)
            agreements += int(agreement)
            results.append(
                {
                    "id": record.identifier,
                    "status": "evaluated",
                    "review_status": record.review["status"],
                    "agreement": agreement,
                    "checks": checks,
                    "form_matches": analyzed.form_matches,
                    "warnings": analyzed.warnings,
                }
            )
        except Exception as error:
            errors += 1
            results.append(
                {
                    "id": record.identifier,
                    "status": "analyzer_error",
                    "review_status": record.review["status"],
                    "error": str(error),
                }
            )
    evaluated = sum(result["status"] == "evaluated" for result in results)
    return {
        "annotation_version": ANNOTATION_SCHEMA_VERSION,
        "bundle": bundle.name,
        "records": len(bundle.records),
        "evaluated": evaluated,
        "agreements": agreements,
        "agreement_rate": agreements / evaluated if evaluated else 0.0,
        "analyzer_errors": errors,
        "results": results,
    }
