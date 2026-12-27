"""Question generation, baseline evaluation, and review validation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from form_model.analyzer import FormAnalyzer
from form_model.baselines import (
    AnalyzerSelfBaseline,
    OpenAICompatibleBaseline,
    UniformBaseline,
    evaluate_baseline,
)
from form_model.grammar import GENERATIVE_SPECS
from form_model.paraphrases import OpenAICompatibleParaphraser, QuestionParaphraser
from form_model.questions import QuestionGenerator, QuestionTriple
from form_model.realizer import TemplatedRealizer

DEFAULT_REVIEW_PATH = Path("data/reviews/generation/review_sample.jsonl")


def _resolve_paraphraser(
    paraphraser: QuestionParaphraser | None,
    llm_paraphrases: bool,
    variants: int,
) -> QuestionParaphraser | None:
    if paraphraser is not None:
        return paraphraser
    if llm_paraphrases:
        return OpenAICompatibleParaphraser.from_environment(variants=variants)
    return None


def _generate_and_paraphrase(
    generator: QuestionGenerator,
    paraphraser: QuestionParaphraser | None,
    poem: Any,
    record: Any,
    **kwargs: Any,
) -> list[QuestionTriple]:
    triples = generator.generate(poem, record, **kwargs)
    return paraphraser.paraphrase(triples) if paraphraser else triples


def generate_questions(
    *,
    seeds: Iterable[int] = (0,),
    include_near_misses: bool = True,
    paraphraser: QuestionParaphraser | None = None,
    llm_paraphrases: bool = False,
    paraphrase_variants: int = 2,
) -> list[QuestionTriple]:
    analyzer = FormAnalyzer()
    realizer = TemplatedRealizer()
    generator = QuestionGenerator()
    paraphraser = _resolve_paraphraser(
        paraphraser, llm_paraphrases, paraphrase_variants
    )
    triples = []
    for seed in seeds:
        for spec in GENERATIVE_SPECS.values():
            poem = realizer.realize(spec, seed=seed)
            triples.extend(
                _generate_and_paraphrase(
                    generator, paraphraser, poem, analyzer.analyze(poem.text)
                )
            )
            if include_near_misses:
                for miss in realizer.near_misses(poem):
                    triples.extend(
                        _generate_and_paraphrase(
                            generator,
                            paraphraser,
                            poem,
                            analyzer.analyze(miss.text),
                            kind="near_miss",
                            mutation=miss.mutation,
                        )
                    )
    return triples


def write_questions(
    form: str,
    *,
    seed: int,
    include_near_misses: bool,
    paraphraser: QuestionParaphraser | None = None,
    llm_paraphrases: bool = False,
    paraphrase_variants: int = 2,
) -> dict[str, Any]:
    if form not in GENERATIVE_SPECS:
        raise ValueError(f"Unknown generative form: {form}")
    spec = GENERATIVE_SPECS[form]
    analyzer = FormAnalyzer()
    realizer = TemplatedRealizer()
    generator = QuestionGenerator()
    paraphraser = _resolve_paraphraser(
        paraphraser, llm_paraphrases, paraphrase_variants
    )
    poem = realizer.realize(spec, seed=seed)
    triples = _generate_and_paraphrase(
        generator, paraphraser, poem, analyzer.analyze(poem.text)
    )
    if include_near_misses:
        for miss in realizer.near_misses(poem):
            triples.extend(
                _generate_and_paraphrase(
                    generator,
                    paraphraser,
                    poem,
                    analyzer.analyze(miss.text),
                    kind="near_miss",
                    mutation=miss.mutation,
                )
            )
    return {
        "spec": form,
        "seed": seed,
        "questions": [triple.to_dict() for triple in triples],
    }


def _select_review_sample(
    triples: list[QuestionTriple], limit: int = 12
) -> list[QuestionTriple]:
    grouped: dict[tuple[str, str], list[QuestionTriple]] = {}
    for triple in triples:
        key = (triple.source["spec"], triple.question.type)
        grouped.setdefault(key, []).append(triple)
    selected = []
    for key in sorted(grouped):
        seen_questions = set()
        unique = []
        for triple in grouped[key]:
            source = triple.source
            mutation = source.get("mutation") or {}
            identity = (
                triple.question.key,
                source.get("seed"),
                source.get("kind"),
                mutation.get("constraint"),
                mutation.get("line"),
            )
            if identity not in seen_questions:
                unique.append(triple)
                seen_questions.add(identity)
        selected.extend(unique[:2])
    return selected[:limit]


def _write_review_sample(path: Path, triples: list[QuestionTriple]) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(
                {
                    **triple.to_dict(),
                    "review": {
                        "status": "pending",
                        "reviewer": None,
                        "notes": (
                            "Check that the generated target matches the "
                            "analyzer evidence."
                        ),
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
            for triple in triples
        ),
        encoding="utf-8",
    )


def _review_status(
    path: Path,
    expected_records: int,
    decision_path: str | Path | None = None,
) -> dict[str, Any]:
    decision_path = (
        Path(decision_path)
        if decision_path is not None
        else path.with_name("decisions.jsonl")
    )
    if decision_path.exists():
        from form_model.reviews import ReviewStore

        return ReviewStore(path, decision_path).progress()
    if not path.exists():
        return {
            "status": "pending",
            "approved": 0,
            "disagreements": 0,
            "records": expected_records,
        }
    approved = disagreements = pending = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        status = value.get("review", {}).get("status")
        if status == "agree":
            approved += 1
        elif status == "disagree":
            disagreements += 1
        else:
            pending += 1
    status = (
        "passed"
        if approved == expected_records and disagreements == 0 and pending == 0
        else "pending"
    )
    if disagreements:
        status = "failed"
    return {
        "status": status,
        "approved": approved,
        "disagreements": disagreements,
        "pending": pending,
        "records": expected_records,
    }


def _intended_question_changes(
    triples: list[QuestionTriple],
) -> tuple[int, int, list[dict[str, Any]]]:
    by_source: dict[tuple[str, int, str], list[QuestionTriple]] = {}
    for triple in triples:
        mutation = triple.source.get("mutation") or {}
        key = (
            triple.source["spec"],
            triple.source["seed"],
            triple.source["kind"],
            mutation.get("constraint"),
            mutation.get("line"),
        )
        by_source.setdefault(key, []).append(triple)
    intended = 0
    total = 0
    failures = []
    for (spec, seed, kind, constraint, line), near_triples in by_source.items():
        if kind != "near_miss":
            continue
        positives = by_source[(spec, seed, "positive", None, None)]
        near = near_triples[0]
        mutation = near.source["mutation"]
        allowed = {
            "rhyme": {"rhyme_scheme"},
            "syllable_count": {f"line_{line}_syllables"},
            "stress": {f"line_{line}_stress", "meter_regularity"},
            "repetition": {f"line_{line}_repeats"},
        }[constraint]
        near_targets = {
            triple.question.key: triple.target
            for triple in near_triples
            if triple.question.key in allowed
        }
        positive_targets = {
            triple.question.key: triple.target
            for triple in positives
            if triple.question.key in allowed
        }
        changed = any(
            key in positive_targets and positive_targets[key] != target
            for key, target in near_targets.items()
        )
        total += 1
        intended += int(changed)
        if not changed:
            failures.append(
                {
                    "spec": spec,
                    "seed": seed,
                    "mutation": mutation,
                    "expected_changed_questions": sorted(allowed),
                }
            )
    return intended, total, failures


def run_generation_checks(
    *,
    seeds: Iterable[int] = (0,),
    output_dir: str | Path = "reports/generation",
    review_path: str | Path = DEFAULT_REVIEW_PATH,
    decision_path: str | Path | None = None,
    use_llm: bool = False,
    paraphraser: QuestionParaphraser | None = None,
    llm_paraphrases: bool = False,
    paraphrase_variants: int = 2,
) -> dict[str, Any]:
    seeds = tuple(seeds)
    triples = generate_questions(
        seeds=seeds,
        paraphraser=paraphraser,
        llm_paraphrases=llm_paraphrases,
        paraphrase_variants=paraphrase_variants,
    )
    intended, near_count, change_failures = _intended_question_changes(triples)
    machine_pass = intended == near_count and near_count > 0 and not change_failures
    review_path = Path(review_path)
    sample = _select_review_sample(triples)
    _write_review_sample(review_path, sample)
    review = _review_status(review_path, len(sample), decision_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "question_triples.jsonl").write_text(
        "".join(
            json.dumps(triple.to_dict(), ensure_ascii=False) + "\n"
            for triple in triples
        )
    )

    baseline_reports = {}
    for baseline in [AnalyzerSelfBaseline(), UniformBaseline()]:
        report = evaluate_baseline(baseline, triples)
        outputs = report.pop("outputs")
        baseline_dir = output / "baselines" / baseline.name
        baseline_dir.mkdir(parents=True, exist_ok=True)
        (baseline_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (baseline_dir / "outputs.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in outputs)
        )
        baseline_reports[baseline.name] = report
    if use_llm:
        baseline = OpenAICompatibleBaseline.from_environment()
        report = evaluate_baseline(baseline, triples)
        outputs = report.pop("outputs")
        baseline_dir = output / "baselines" / baseline.name
        baseline_dir.mkdir(parents=True, exist_ok=True)
        (baseline_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (baseline_dir / "outputs.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in outputs)
        )
        baseline_reports[baseline.name] = report

    status = (
        "machine_failed"
        if not machine_pass
        else "passed"
        if review["status"] == "passed"
        else "review_failed"
        if review["status"] == "failed"
        else "machine_passed_review_pending"
    )
    summary = {
        "report_type": "generation_validation",
        "seeds": list(seeds),
        "questions": len(triples),
        "llm_paraphrased": sum("paraphrase" in triple.source for triple in triples),
        "question_types": {
            question_type: sum(
                triple.question.type == question_type for triple in triples
            )
            for question_type in ("noul", "choice", "score")
        },
        "near_misses": near_count,
        "intended_target_changes": intended,
        "target_change_failures": change_failures,
        "machine_check_pass": machine_pass,
        "review": review,
        "review_path": str(review_path),
        "status": status,
        "check_pass": status == "passed",
        "baselines": baseline_reports,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Question generation validation",
        "",
        f"- Questions: {len(triples)}",
        f"- Intended near-miss target changes: {intended}/{near_count}",
        f"- Automated checks: {'PASS' if machine_pass else 'FAIL'}",
        f"- Human review: {review['status'].upper()}",
        f"- Overall status: {status}",
        "",
        "| Baseline | Coverage | Accuracy | Brier | KL | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, report in baseline_reports.items():
        metrics = report["metrics"]["all"]
        lines.append(
            f"| {name} | {report['coverage']:.2%} | {metrics['accuracy']:.2%} | "
            f"{metrics['brier']:.4f} | {metrics['kl']:.4f} | {metrics['ece']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The analyzer self-consistency baseline is not independent evidence of",
            "generalization. Validation is incomplete until human review is approved.",
            f"Review file: `{review_path}`.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    return summary
