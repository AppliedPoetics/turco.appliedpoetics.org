"""Prepare objective M4 questions from strictly ingested PoeTree poems."""

from __future__ import annotations

import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

from form_model.analyzer import FormAnalyzer
from form_model.datasets.poetree import ingest_poetree_archive, iter_accepted_poems
from form_model.m4_data import RealPoemQuestionGenerator


def _analyzer_source(poem: dict[str, Any]) -> dict[str, Any]:
    provenance = poem["provenance"]
    return {
        "corpus": "poetree.en",
        "dataset": "PoeTree",
        "poem_id": str(poem["id"]),
        "title": poem["title"],
        "authors": poem["author"],
        "source_book": poem["source"],
        "dataset_version": provenance["dataset_version"],
        "dataset_doi": provenance["dataset_doi"],
        "archive_url": provenance["archive_url"],
        "archive_md5": provenance["archive_md5"],
        "archive_member": provenance["archive_member"],
        "license": "CC BY-SA 4.0",
        "license_url": poem["license_url"],
        "rights_review": poem["rights"],
        "language": poem["language"],
        "modification_notice": poem["modification_notice"],
    }


def prepare_m4_questions(
    accepted_path: str | Path,
    output_dir: str | Path,
    *,
    analyzer: FormAnalyzer | None = None,
    max_poems: int | None = None,
) -> dict[str, Any]:
    if max_poems is not None and max_poems < 1:
        raise ValueError("max_poems must be positive")
    accepted_path = Path(accepted_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    analyzer = analyzer or FormAnalyzer()
    generator = RealPoemQuestionGenerator()
    question_path = output / "questions.jsonl"
    issue_path = output / "data_issues.jsonl"
    type_counts: Counter[str] = Counter()
    processed = succeeded = skipped = failed = questions = 0
    with question_path.open("w", encoding="utf-8") as question_handle, issue_path.open(
        "w", encoding="utf-8"
    ) as issue_handle:
        for poem in iter_accepted_poems(accepted_path):
            if max_poems is not None and processed >= max_poems:
                break
            processed += 1
            try:
                record = analyzer.analyze(
                    poem["text"],
                    source=_analyzer_source(poem),
                    meter=True,
                    rhyme=True,
                    poem_structure=True,
                )
                triples = generator.generate(record, poem_id=str(poem["id"]))
            except Exception as error:
                failed += 1
                issue_handle.write(
                    json.dumps(
                        {
                            "poem_id": str(poem["id"]),
                            "reason": "analysis_or_question_generation_failed",
                            "error": str(error),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            if not triples:
                skipped += 1
                issue_handle.write(
                    json.dumps(
                        {
                            "poem_id": str(poem["id"]),
                            "reason": "no_usable_objective_analyzer_evidence",
                        },
                        ensure_ascii=False
                    )
                    + "\n"
                )
                continue
            succeeded += 1
            for triple in triples:
                question_handle.write(
                    json.dumps(
                        triple.to_dict(), ensure_ascii=False, allow_nan=False
                    )
                    + "\n"
                )
                questions += 1
                type_counts[triple.question.type] += 1
            question_handle.flush()
        issue_handle.flush()

    status = (
        "ready"
        if questions and set(type_counts) == {"noul", "choice", "score"}
        else "partial"
        if questions
        else "empty"
    )
    data_gaps = []
    if max_poems is not None:
        data_gaps.append("Question preparation used a limited accepted-poem subset")
    if skipped:
        data_gaps.append("Some accepted poems produced no usable objective evidence")
    if failed:
        data_gaps.append("Some accepted poems failed analysis; see data_issues.jsonl")
    missing_types = {"noul", "choice", "score"} - set(type_counts)
    if missing_types:
        data_gaps.append(
            "Missing question types: " + ", ".join(sorted(missing_types))
        )
    summary = {
        "status": status,
        "source": str(accepted_path),
        "processed_poems": processed,
        "successful_poems": succeeded,
        "skipped_poems": skipped,
        "failed_poems": failed,
        "questions": questions,
        "question_types": dict(sorted(type_counts.items())),
        "max_poems": max_poems,
        "input_limited": max_poems is not None,
        "analyzer": {
            "form_model": version("form-model"),
            "prosodic": version("prosodic"),
            "cmudict": "vendored upstream dictionary",
            "alternative_weights": "heuristic analyzer weights, not gold probabilities",
        },
        "license": "CC BY-SA 4.0",
        "outputs": {
            "questions": str(question_path),
            "data_issues": str(issue_path),
        },
        "data_gaps": data_gaps,
    }
    (output / "question_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    notice = accepted_path.parent / "NOTICE"
    if notice.is_file() and notice.parent != output:
        (output / "NOTICE").write_text(notice.read_text(encoding="utf-8"), encoding="utf-8")
    return summary


def run_m4_ingestion(
    archive_path: str | Path,
    *,
    config_path: str | Path,
    rights_path: str | Path,
    output_dir: str | Path,
    limit: int | None = None,
    language_detector: Callable[[str], Any] | Any | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    ingestion = ingest_poetree_archive(
        archive_path,
        config_path,
        rights_path,
        output,
        limit=limit,
        language_detector=language_detector,
    )
    if not ingestion["accepted"]:
        return {
            "status": "blocked",
            "ingestion": ingestion,
            "data_gaps": ["No poems passed archive, language, and rights checks"],
        }
    questions = prepare_m4_questions(
        output / "accepted.jsonl",
        output,
        max_poems=limit,
    )
    return {"status": questions["status"], "ingestion": ingestion, "questions": questions}
