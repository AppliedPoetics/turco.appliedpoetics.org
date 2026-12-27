"""Build, inspect, paraphrase, and load frozen training datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from form_model import __version__
from form_model.analyzer import FormAnalyzer
from form_model.encoding import operator_signature
from form_model.questions import QuestionGenerator, QuestionTriple
from form_model.realizer import TemplatedRealizer
from form_model.registry import (
    generative_form_spec,
    named_form_names,
    realizer_form_names,
)

DATASET_SCHEMA_VERSION = "1.0.0"
DEFAULT_HOLDOUT_FORMS = ("refrain_octave",)
DEFAULT_HOLDOUT_OPERATORS = (("repetition", "rhyme"),)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        rows.append(value)
    return rows


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _digest(*parts: Any) -> str:
    serialized = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()[:20]


def _poem_id(text: str, source: dict[str, Any]) -> str:
    identity = {
        key: source.get(key)
        for key in ("spec", "seed", "kind", "mutation", "external_id")
    }
    return f"p_{_digest(text, identity)}"


def _identify(
    triples: list[QuestionTriple],
    poem_id: str,
    extra_source: dict[str, Any],
) -> list[QuestionTriple]:
    identified = []
    for triple in triples:
        example_id = f"q_{_digest(poem_id, triple.question.key)}"
        source = {
            **triple.source,
            **extra_source,
            "poem_id": poem_id,
            "example_id": example_id,
        }
        identified.append(replace(triple, source=source))
    return identified


def _real_operators(record: Any) -> tuple[str, ...]:
    operators = {"syllable_count"}
    structure = record.poem_structure
    if structure:
        if structure.global_rhyme_links or any(record.stanzas):
            operators.add("rhyme")
        if structure.repeated_lines or structure.repeated_end_words:
            operators.add("repetition")
    if any(line.meter for line in record.lines):
        operators.add("stress")
    return tuple(sorted(operators))


def _assign_splits(
    triples: list[QuestionTriple],
    holdout_forms: tuple[str, ...],
    holdout_operators: tuple[tuple[str, ...], ...],
) -> list[QuestionTriple]:
    forms = set(holdout_forms)
    combinations = [frozenset(combo) for combo in holdout_operators if combo]
    assigned = []
    for triple in triples:
        form_group = triple.source.get("form_group", triple.source["spec"])
        form_split = "validation" if form_group in forms else "train"
        operators = operator_signature(triple)
        operator_split = (
            "validation"
            if any(combo <= operators for combo in combinations)
            else "train"
        )
        assigned.append(
            replace(
                triple,
                source={
                    **triple.source,
                    "splits": {
                        "held_out_forms": form_split,
                        "held_out_operator_combinations": operator_split,
                    },
                },
            )
        )
    return assigned


def _split_summary(
    triples: list[QuestionTriple], key: str, holdouts: Any
) -> dict[str, Any]:
    validation = [
        triple for triple in triples if triple.source["splits"][key] == "validation"
    ]
    train = [triple for triple in triples if triple.source["splits"][key] == "train"]
    return {
        "holdouts": holdouts,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_poems": len({triple.source["poem_id"] for triple in train}),
        "validation_poems": len({triple.source["poem_id"] for triple in validation}),
    }


def _named_form_counts(triples: list[QuestionTriple]) -> dict[str, Any]:
    output = {}
    for name in named_form_names():
        matching = [
            triple for triple in triples if triple.question.key == f"named_form_{name}"
        ]
        positive = sum(triple.target.get("true", 0) > 0 for triple in matching)
        negative = sum(triple.target.get("false", 0) > 0 for triple in matching)
        output[name] = {
            "positive": positive,
            "negative": negative,
            "coverage_warning": positive == 0,
        }
    return output


def _summary_counts(triples: list[QuestionTriple]) -> dict[str, Any]:
    return {
        "examples": len(triples),
        "poems": len({triple.source["poem_id"] for triple in triples}),
        "question_types": dict(Counter(triple.question.type for triple in triples)),
        "source_kinds": dict(
            Counter(triple.source.get("source_kind", "unknown") for triple in triples)
        ),
        "named_forms": _named_form_counts(triples),
    }


def _review_rows(
    triples: list[QuestionTriple], limit: int = 12
) -> list[dict[str, Any]]:
    from form_model.generation import _select_review_sample

    return [
        {
            **triple.to_dict(),
            "review": {
                "status": "pending",
                "reviewer": None,
                "notes": "Check the analyzer label and question meaning.",
            },
        }
        for triple in _select_review_sample(triples, limit=limit)
    ]


def _warnings(manifest: dict[str, Any]) -> list[str]:
    warnings = [
        f"No positive named-form examples for {name}."
        for name, counts in manifest["training"]["named_forms"].items()
        if counts["coverage_warning"]
    ]
    for name, split in manifest["splits"].items():
        if not split["train_examples"] or not split["validation_examples"]:
            warnings.append(f"Split {name} has an empty train or validation partition.")
    if manifest["paraphrase"]["enabled"]:
        warnings.append("LLM paraphrases require semantic review before training.")
    return warnings


def build_dataset(
    output_dir: str | Path,
    *,
    fixtures: dict[str, Any] | None = None,
    poems_path: str | Path | None = None,
    holdout_forms: Iterable[str] = DEFAULT_HOLDOUT_FORMS,
    holdout_operators: Iterable[Iterable[str]] = DEFAULT_HOLDOUT_OPERATORS,
) -> dict[str, Any]:
    """Create canonical and frozen training data without network access."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Dataset destination already exists: {output}")
    output.mkdir(parents=True)
    fixtures = fixtures or {}
    forms = fixtures.get("forms", list(realizer_form_names()))
    unknown = sorted(set(forms) - set(realizer_form_names()))
    if unknown:
        raise ValueError(f"Unknown generative fixtures: {', '.join(unknown)}")
    seeds = tuple(int(seed) for seed in fixtures.get("seeds", [0]))
    include_near_misses = bool(fixtures.get("include_near_misses", True))

    analyzer = FormAnalyzer()
    realizer = TemplatedRealizer()
    generator = QuestionGenerator()
    canonical: list[QuestionTriple] = []
    skipped: list[dict[str, Any]] = []

    def add_poem(
        text: str,
        source: dict[str, Any],
        generated: list[QuestionTriple],
        extra: dict[str, Any],
        poem_skipped: list[dict[str, Any]],
    ) -> None:
        poem_id = _poem_id(text, source)
        canonical.extend(_identify(generated, poem_id, extra))
        for row in poem_skipped:
            row["source"] = {**row["source"], **extra, "poem_id": poem_id}
            skipped.append(row)

    for seed in seeds:
        for form in forms:
            poem = realizer.realize(generative_form_spec(form), seed=seed)
            instances = [(poem.text, "positive", None)]
            if include_near_misses:
                instances.extend(
                    (miss.text, "near_miss", miss.mutation)
                    for miss in realizer.near_misses(poem)
                )
            for text, kind, mutation in instances:
                source = {
                    "spec": form,
                    "seed": seed,
                    "kind": kind,
                    "mutation": mutation,
                }
                extra = {
                    "source_kind": "synthetic_fixture",
                    "generator_spec": form,
                    "form_group": form,
                }
                poem_skipped: list[dict[str, Any]] = []
                try:
                    record = analyzer.analyze(text)
                    generated = generator.generate(
                        poem,
                        record,
                        kind=kind,
                        mutation=mutation,
                        skipped=poem_skipped,
                    )
                except Exception as error:
                    skipped.append(
                        {
                            "question_key": None,
                            "reason": "generation_error",
                            "error": f"{type(error).__name__}: {error}",
                            "source": {**source, **extra},
                        }
                    )
                    continue
                add_poem(text, source, generated, extra, poem_skipped)

    if poems_path is not None:
        for index, row in enumerate(_read_jsonl(Path(poems_path))):
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Real poem record {index + 1} requires nonempty text")
            form_group = row.get("form_group") or row.get("form") or "real_poem"
            source = {
                "spec": form_group,
                "form_group": form_group,
                "seed": int(row.get("seed", index)),
                "kind": "real_poem",
                "mutation": None,
                "external_id": row.get("id"),
            }
            poem_skipped = []
            try:
                record = analyzer.analyze(text)
                extra = {
                    "source_kind": "real_poem",
                    "generator_spec": None,
                    "form_group": form_group,
                    "operators": _real_operators(record),
                    "provenance": row.get("source", {}),
                }
                generated = generator.generate_named_forms(
                    text,
                    record,
                    seed=source["seed"],
                    source=source,
                    named_forms=row.get("named_forms"),
                    skipped=poem_skipped,
                )
            except Exception as error:
                skipped.append(
                    {
                        "question_key": None,
                        "reason": "generation_error",
                        "error": f"{type(error).__name__}: {error}",
                        "source": source,
                    }
                )
                continue
            add_poem(text, source, generated, extra, poem_skipped)

    if not canonical:
        raise ValueError("Dataset generation produced no labeled questions")
    holdout_forms = tuple(holdout_forms)
    holdout_operators = tuple(tuple(combo) for combo in holdout_operators)
    canonical = _assign_splits(canonical, holdout_forms, holdout_operators)
    _write_jsonl(output / "canonical.jsonl", [triple.to_dict() for triple in canonical])
    _write_jsonl(output / "training.jsonl", [triple.to_dict() for triple in canonical])
    _write_jsonl(output / "skipped.jsonl", skipped)
    _write_jsonl(output / "review.jsonl", _review_rows(canonical))
    manifest: dict[str, Any] = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "generator_version": __version__,
        "canonical": _summary_counts(canonical),
        "training": _summary_counts(canonical),
        "paraphrase": {"enabled": False, "variants": 0},
        "review_file": "review.jsonl",
        "skipped": dict(Counter(row["reason"] for row in skipped)),
        "splits": {
            "held_out_forms": _split_summary(
                canonical, "held_out_forms", list(holdout_forms)
            ),
            "held_out_operator_combinations": _split_summary(
                canonical,
                "held_out_operator_combinations",
                [list(combo) for combo in holdout_operators],
            ),
        },
        "files": {
            "canonical": "canonical.jsonl",
            "training": "training.jsonl",
            "skipped": "skipped.jsonl",
        },
    }
    manifest["warnings"] = _warnings(manifest)
    _write_manifest(output / "manifest.json", manifest)
    return manifest


def load_dataset(
    directory: str | Path,
) -> tuple[list[QuestionTriple], dict[str, Any]]:
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(f"Unsupported dataset schema in {root}")
    rows = _read_jsonl(root / manifest["files"]["training"])
    triples = [QuestionTriple.from_dict(row) for row in rows]
    if not triples:
        raise ValueError(f"Dataset has no training examples: {root}")
    return triples, manifest


def paraphrase_dataset(
    directory: str | Path,
    *,
    variants: int = 2,
    paraphraser: Any | None = None,
) -> dict[str, Any]:
    """Replace frozen training examples with auditable LLM variants."""
    root = Path(directory)
    _, manifest = load_dataset(root)
    if manifest["paraphrase"]["enabled"]:
        raise ValueError("Dataset already contains LLM paraphrases")
    canonical_rows = _read_jsonl(root / manifest["files"]["canonical"])
    canonical = [QuestionTriple.from_dict(row) for row in canonical_rows]
    if paraphraser is None:
        from form_model.paraphrases import OpenAICompatibleParaphraser

        paraphraser = OpenAICompatibleParaphraser.from_environment(variants=variants)
    paraphrased = paraphraser.paraphrase(canonical)
    _write_jsonl(
        root / "paraphrased.jsonl", [triple.to_dict() for triple in paraphrased]
    )
    _write_jsonl(root / "training.jsonl", [triple.to_dict() for triple in paraphrased])
    _write_jsonl(root / "paraphrase_review.jsonl", _review_rows(paraphrased))
    manifest["training"] = _summary_counts(paraphrased)
    manifest["paraphrase"] = {
        "enabled": True,
        "variants": variants,
        "model": getattr(paraphraser, "model", "custom"),
        "file": "paraphrased.jsonl",
    }
    manifest["review_file"] = "paraphrase_review.jsonl"
    manifest["files"]["training"] = "training.jsonl"
    manifest["files"]["paraphrased"] = "paraphrased.jsonl"
    for key, split in manifest["splits"].items():
        manifest["splits"][key] = _split_summary(paraphrased, key, split["holdouts"])
    manifest["warnings"] = _warnings(manifest)
    _write_manifest(root / "manifest.json", manifest)
    return manifest


def format_manifest(manifest: dict[str, Any]) -> str:
    lines = [
        f"Dataset schema: {manifest['schema_version']}",
        f"Generator version: {manifest['generator_version']}",
        f"Canonical examples: {manifest['canonical']['examples']}",
        f"Frozen training examples: {manifest['training']['examples']}",
        f"Poems: {manifest['training']['poems']}",
        f"LLM paraphrases: {'yes' if manifest['paraphrase']['enabled'] else 'no'}",
        "",
        "Named-form coverage (training):",
    ]
    for name, counts in manifest["training"]["named_forms"].items():
        lines.append(
            f"  {name}: {counts['positive']} positive / {counts['negative']} negative"
        )
    lines.extend(["", "Splits:"])
    for name, split in manifest["splits"].items():
        lines.append(
            f"  {name}: {split['train_examples']} train / "
            f"{split['validation_examples']} validation"
        )
    if manifest["warnings"]:
        lines.extend(["", "Warnings:"])
        lines.extend(f"  WARNING: {warning}" for warning in manifest["warnings"])
    return "\n".join(lines)
