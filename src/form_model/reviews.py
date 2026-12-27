"""Review records, append-only decisions, and analyzer evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from form_model import __version__
from form_model.analyzer import FormAnalyzer
from form_model.grammar import GENERATIVE_SPECS, evaluate_generative_form
from form_model.questions import QuestionTriple

REVIEW_STATUSES = {"agree", "disagree", "unclear", "pending"}


@dataclass(slots=True)
class ReviewRecord:
    identifier: str
    payload: dict[str, Any]
    index: int
    status: str = "pending"
    reviewer: str | None = None
    notes: str = ""

    @property
    def text(self) -> str:
        return self.payload.get("poem", self.payload.get("text", ""))

    @property
    def question(self) -> dict[str, Any]:
        return self.payload.get("question", {})

    @property
    def target(self) -> dict[str, float]:
        return self.payload.get("target", {})

    @property
    def spec(self) -> str:
        source = self.payload.get("source", {})
        if "spec" in source:
            return str(source["spec"])
        forms = self.payload.get("annotations", {}).get("named_forms", [])
        return ", ".join(form["name"] for form in forms) or "unclassified"

    @property
    def question_type(self) -> str:
        return self.question.get("type", "form")


@dataclass(slots=True)
class ReviewDecision:
    record_id: str
    status: str
    reviewer: str
    notes: str
    previous_status: str
    timestamp: str
    analyzer_version: str
    bundle: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "status": self.status,
            "reviewer": self.reviewer,
            "notes": self.notes,
            "previous_status": self.previous_status,
            "timestamp": self.timestamp,
            "analyzer_version": self.analyzer_version,
            "bundle": self.bundle,
        }


@dataclass(slots=True)
class ReviewStore:
    review_path: Path
    decision_path: Path | None = None
    _records: list[ReviewRecord] = field(default_factory=list, init=False)
    _decisions: list[ReviewDecision] = field(default_factory=list, init=False)
    _write_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _analyzer: FormAnalyzer | None = field(default=None, init=False)
    _evidence_cache: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.review_path = Path(self.review_path)
        self.decision_path = self.decision_path or self.review_path.with_name(
            "decisions.jsonl"
        )
        if not self.review_path.exists():
            raise FileNotFoundError(
                f"Review source not found: {self.review_path}. "
                "Run validate-generation first."
            )
        self._records = [
            ReviewRecord(
                identifier=self._identifier(payload),
                payload=payload,
                index=index,
                status=payload.get("review", {}).get("status", "pending"),
                reviewer=payload.get("review", {}).get("reviewer"),
                notes=payload.get("review", {}).get("notes", ""),
            )
            for index, payload in enumerate(self._read_jsonl(self.review_path))
        ]
        identifiers = [record.identifier for record in self._records]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate review record IDs in the source file")
        self._decisions = self._read_decisions()
        latest = {decision.record_id: decision for decision in self._decisions}
        for record in self._records:
            decision = latest.get(record.identifier)
            if decision:
                record.status = decision.status
                record.reviewer = decision.reviewer
                record.notes = decision.notes

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        values = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            values.append(value)
        return values

    @staticmethod
    def _identifier(payload: dict[str, Any]) -> str:
        canonical = dict(payload)
        canonical.pop("review", None)
        serialized = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return "review-" + hashlib.sha256(serialized.encode()).hexdigest()[:16]

    def _read_decisions(self) -> list[ReviewDecision]:
        decisions = []
        for value in self._read_jsonl(self.decision_path):
            decisions.append(
                ReviewDecision(
                    record_id=value["record_id"],
                    status=value["status"],
                    reviewer=value["reviewer"],
                    notes=value.get("notes", ""),
                    previous_status=value.get("previous_status", "pending"),
                    timestamp=value["timestamp"],
                    analyzer_version=value.get("analyzer_version", "unknown"),
                    bundle=value.get("bundle", self.review_path.stem),
                )
            )
        return decisions

    @property
    def records(self) -> list[ReviewRecord]:
        return list(self._records)

    def get(self, identifier: str) -> ReviewRecord:
        for record in self._records:
            if record.identifier == identifier:
                return record
        raise KeyError(identifier)

    def history(self, identifier: str | None = None) -> list[ReviewDecision]:
        if identifier is None:
            return list(self._decisions)
        return [
            decision for decision in self._decisions if decision.record_id == identifier
        ]

    def progress(self) -> dict[str, Any]:
        counts = {status: 0 for status in REVIEW_STATUSES}
        for record in self._records:
            counts[record.status] += 1
        status = (
            "failed"
            if counts["disagree"]
            else "passed"
            if counts["agree"] == len(self._records) and self._records
            else "pending"
        )
        return {
            "status": status,
            "approved": counts["agree"],
            "disagreements": counts["disagree"],
            "unclear": counts["unclear"],
            "pending": counts["pending"] + counts["unclear"],
            "records": len(self._records),
            "counts": counts,
        }

    def decide(
        self,
        identifier: str,
        *,
        reviewer: str,
        status: str,
        notes: str = "",
    ) -> ReviewDecision:
        reviewer = reviewer.strip()
        notes = notes.strip()
        if not reviewer or len(reviewer) > 80:
            raise ValueError("Reviewer is required and must be at most 80 characters")
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unsupported review status: {status}")
        if status in {"disagree", "unclear"} and not notes:
            raise ValueError(f"Notes are required for {status}")
        if len(notes) > 4000:
            raise ValueError("Review notes must be at most 4000 characters")
        record = self.get(identifier)
        decision = ReviewDecision(
            record_id=identifier,
            status=status,
            reviewer=reviewer,
            notes=notes,
            previous_status=record.status,
            timestamp=datetime.now(timezone.utc).isoformat(),
            analyzer_version=__version__,
            bundle=self.review_path.stem,
        )
        lock_path = self.decision_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock:
            import fcntl

            with lock_path.open("a+") as lock_handle:
                fcntl.flock(lock_handle, fcntl.LOCK_EX)
                self.decision_path.parent.mkdir(parents=True, exist_ok=True)
                decisions = self._read_jsonl(self.decision_path)
                decisions.append(decision.to_dict())
                temporary = self.decision_path.with_suffix(".tmp")
                temporary.write_text(
                    "".join(
                        json.dumps(value, ensure_ascii=False) + "\n"
                        for value in decisions
                    ),
                    encoding="utf-8",
                )
                if self.decision_path.exists():
                    shutil.copy2(
                        self.decision_path,
                        self.decision_path.with_suffix(".bak"),
                    )
                os.replace(temporary, self.decision_path)
                fcntl.flock(lock_handle, fcntl.LOCK_UN)
        self._decisions.append(decision)
        record.status = status
        record.reviewer = reviewer
        record.notes = notes
        return decision

    def evidence(self, identifier: str) -> dict[str, Any]:
        if identifier in self._evidence_cache:
            return self._evidence_cache[identifier]
        record = self.get(identifier)
        if self._analyzer is None:
            self._analyzer = FormAnalyzer()
        spec_name = record.spec
        if spec_name in GENERATIVE_SPECS:
            analyzed = self._analyzer.analyze(record.text)
            evidence = evaluate_generative_form(
                analyzed,
                GENERATIVE_SPECS[spec_name],
            ).to_dict()
            evidence["warnings"] = analyzed.warnings
        else:
            analyzed = self._analyzer.analyze(record.text)
            evidence = {
                "summary": analyzed.summary,
                "warnings": analyzed.warnings,
            }
        if len(self._evidence_cache) >= 128:
            self._evidence_cache.pop(next(iter(self._evidence_cache)))
        self._evidence_cache[identifier] = evidence
        return evidence


def refresh_review_sample(
    review_path: str | Path,
    decision_path: str | Path,
    output_dir: str | Path,
    *,
    seeds: tuple[int, ...] = (0,),
    reason: str,
    archive_name: str = "archive-v0",
    triples: list[Any] | None = None,
    llm_paraphrases: bool = False,
    paraphrase_variants: int = 2,
) -> dict[str, Any]:
    """Archive a reviewed bundle and refresh it without losing its verdict."""
    from form_model import __version__
    from form_model.generation import _select_review_sample, generate_questions

    review_path = Path(review_path)
    decision_path = Path(decision_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refresh destination already exists: {output_dir}")
    store = ReviewStore(review_path, decision_path)
    archive = output_dir.parent / archive_name
    if archive.exists():
        raise FileExistsError(f"Review archive already exists: {archive}")
    archive.mkdir(parents=True)
    shutil.copy2(review_path, archive / "review_sample.jsonl")
    if decision_path.exists():
        shutil.copy2(decision_path, archive / "decisions.jsonl")

    if triples is None:
        triples = generate_questions(
            seeds=seeds,
            llm_paraphrases=llm_paraphrases,
            paraphrase_variants=paraphrase_variants,
        )
    selected = _select_review_sample(triples)

    def review_key(payload: dict[str, Any]) -> tuple[Any, ...]:
        source = payload.get("source", {})
        mutation = source.get("mutation") or {}
        return (
            payload.get("question", {}).get("key"),
            source.get("spec"),
            source.get("seed"),
            source.get("kind"),
            mutation.get("constraint"),
            mutation.get("line"),
        )

    old_by_key = {}
    for record in store.records:
        key = review_key(record.payload)
        if key in old_by_key:
            raise ValueError(f"Duplicate review identity in source: {key}")
        old_by_key[key] = record
    output_dir.mkdir(parents=True)
    carried = 0
    pending = 0
    refreshed_payloads = []
    refreshed_decisions = []
    for triple in selected:
        payload = triple.to_dict()
        identifier = ReviewStore._identifier(payload)
        old = old_by_key.get(review_key(payload))
        previous = (
            {
                key: value
                for key, value in QuestionTriple.from_dict(old.payload)
                .to_dict()
                .items()
                if key != "review"
            }
            if old
            else None
        )
        current = {key: value for key, value in payload.items() if key != "review"}
        if old and old.status == "agree" and previous == current:
            payload["review"] = {
                "status": "agree",
                "reviewer": old.reviewer,
                "notes": old.notes,
            }
            carried += 1
            decision = ReviewDecision(
                record_id=identifier,
                status="agree",
                reviewer=old.reviewer or "unknown",
                notes=f"Carried forward unchanged from {archive_name}. {reason}",
                previous_status="agree",
                timestamp=datetime.now(timezone.utc).isoformat(),
                analyzer_version=__version__,
                bundle=review_path.stem,
            ).to_dict()
            decision["carried_from"] = old.identifier
            refreshed_decisions.append(decision)
        else:
            payload["review"] = {
                "status": "pending",
                "reviewer": None,
                "notes": f"Requires review after bundle refresh: {reason}",
            }
            pending += 1
        refreshed_payloads.append(payload)

    refreshed_path = output_dir / "review_sample.jsonl"
    refreshed_path.write_text(
        "".join(
            json.dumps(payload, ensure_ascii=False) + "\n"
            for payload in refreshed_payloads
        ),
        encoding="utf-8",
    )
    (output_dir / "decisions.jsonl").write_text(
        "".join(
            json.dumps(decision, ensure_ascii=False) + "\n"
            for decision in refreshed_decisions
        ),
        encoding="utf-8",
    )
    summary = {
        "reason": reason,
        "archive": str(archive),
        "review_file": str(refreshed_path),
        "decision_file": str(output_dir / "decisions.jsonl"),
        "records": len(refreshed_payloads),
        "carried_agreements": carried,
        "pending_reviews": pending,
        "analyzer_version": __version__,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
