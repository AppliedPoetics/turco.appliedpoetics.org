"""M4-backed M5 candidate scoring on held-out real-poem evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from form_model.analyzer import FormAnalyzer
from form_model.datasets.poetree import iter_accepted_poems
from form_model.grammar import GenerativeFormSpec
from form_model.m3_predict import OptionDebertaPredictor
from form_model.m4_eval import evaluate_distributions
from form_model.m5_proposer import (
    ProposerConfig,
    candidate_hash,
    propose_shortlist,
    write_shortlist,
)
from form_model.m5_questions import build_spec_questions, constraint_parent_mix


@dataclass(slots=True)
class M5ModelConfig:
    checkpoint: str
    accepted_poems: str
    split_metadata: str
    temperature_path: str | None = None
    evaluation_poems: int = 16
    max_questions_per_candidate: int = 512
    batch_size: int = 64
    max_length: int = 384
    max_options: int = 16
    phonetic: bool = True
    device: str = "cuda"
    proposer: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "M5ModelConfig":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = cls.__dataclass_fields__
        config = cls(**{key: value[key] for key in fields if key in value})
        if config.evaluation_poems < 1 or config.max_questions_per_candidate < 1:
            raise ValueError("M5 evaluation and question limits must be positive")
        return config

    def proposer_config(self) -> ProposerConfig:
        return ProposerConfig.from_dict(self.proposer)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_evaluation_records(
    config: M5ModelConfig, *, analyzer: FormAnalyzer | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metadata = json.loads(Path(config.split_metadata).read_text(encoding="utf-8"))
    identifiers = list(metadata["test_poem_ids"])[: config.evaluation_poems]
    if not identifiers:
        raise ValueError("M5 requires held-out real poem IDs")
    remaining = set(identifiers)
    analyzer = analyzer or FormAnalyzer()
    records = []
    errors = []
    for poem in iter_accepted_poems(config.accepted_poems):
        identifier = str(poem["id"])
        if identifier not in remaining:
            continue
        try:
            record = analyzer.analyze(
                poem["text"],
                source={
                    "corpus": "poetree.en",
                    "dataset": "PoeTree",
                    "poem_id": identifier,
                    "provenance": poem["provenance"],
                    "rights_review": poem["rights"],
                },
                meter=True,
                rhyme=True,
                poem_structure=True,
            )
            records.append({"poem_id": identifier, "record": record})
        except Exception as error:
            errors.append({"poem_id": identifier, "error": str(error)})
        remaining.remove(identifier)
        if not remaining:
            break
    if remaining:
        errors.extend({"poem_id": identifier, "error": "not_found"} for identifier in sorted(remaining))
    if not records:
        raise ValueError(f"No M5 evaluation records could be analyzed: {errors}")
    return records, errors


class M4ModelScorer:
    """Score feasible specs by M4 detectability and analyzer evidence coverage."""

    def __init__(
        self,
        predictor: OptionDebertaPredictor,
        records: list[dict[str, Any]],
        *,
        max_questions: int = 512,
    ):
        if not records:
            raise ValueError("M4ModelScorer requires real-poem records")
        if max_questions < 1:
            raise ValueError("max_questions must be positive")
        self.predictor = predictor
        self.records = records
        self.max_questions = max_questions
        self.history = []

    def score(self, spec: GenerativeFormSpec, feasibility) -> dict[str, float]:
        questions = []
        total = known = positive = 0
        for item in self.records:
            generated, evidence = build_spec_questions(item["record"], spec)
            questions.extend(generated)
            total += evidence["total_constraints"]
            known += evidence["known_constraints"]
            positive += evidence["positive_constraints"]
        if len(questions) > self.max_questions:
            questions = sorted(
                questions,
                key=lambda triple: hashlib.sha256(
                    (
                        str(triple.source["poem_id"])
                        + ":"
                        + triple.question.key
                    ).encode()
                ).hexdigest(),
            )[: self.max_questions]
        evidence_coverage = known / total if total else 0.0
        positive_fraction = positive / known if known else 0.0
        if not questions:
            components = {
                "total": 0.0,
                "detectability": 0.0,
                "brier": 0.0,
                "accuracy": 0.0,
                "evidence_coverage": evidence_coverage,
                "positive_fraction": positive_fraction,
                "question_count": 0,
                "total_constraint_count": float(total),
            }
        else:
            predictions = self.predictor.predict(questions)
            report = evaluate_distributions(
                questions, predictions, name="m4_m5_detectability"
            )
            metrics = report["metrics"]["all"]
            detectability = max(0.0, 1.0 - metrics["brier"])
            components = {
                "total": detectability * evidence_coverage,
                "detectability": detectability,
                "brier": metrics["brier"],
                "accuracy": metrics["accuracy"],
                "evidence_coverage": evidence_coverage,
                "positive_fraction": positive_fraction,
                "question_count": float(len(questions)),
                "total_constraint_count": float(total),
            }
        self.history.append(
            {"candidate_hash": candidate_hash(spec), **components}
        )
        return components


def run_m5_model_config(path: str | Path) -> dict[str, Any]:
    config = M5ModelConfig.from_json(path)
    records, errors = _load_evaluation_records(config)
    predictor = OptionDebertaPredictor.from_pretrained(
        config.checkpoint,
        device=config.device,
        max_length=config.max_length,
        max_options=config.max_options,
        batch_size=config.batch_size,
        num_workers=0,
        phonetic=config.phonetic,
        temperature_path=config.temperature_path,
    )
    scorer = M4ModelScorer(
        predictor,
        records,
        max_questions=config.max_questions_per_candidate,
    )
    proposer_config = config.proposer_config()
    result = propose_shortlist(
        config=proposer_config,
        objective_scorer=scorer,
    )
    parents = [
        GenerativeFormSpec.from_dict(item["spec"])
        for item in result["known_parents"]
    ]
    for item in result["shortlist"]:
        spec = GenerativeFormSpec.from_dict(item["spec"])
        item["parent_mix"] = constraint_parent_mix(spec, parents)
    result["m5"].update(
        m4_model_scoring="available",
        structural_score_is_trained_model_score=False,
    )
    result["model_evaluation"] = {
        "checkpoint": config.checkpoint,
        "temperatures": predictor.temperatures,
        "target_source": "analyzer_labels_on_held_out_real_poems",
        "independent_gold": False,
        "evaluation_poem_ids": [item["poem_id"] for item in records],
        "evaluation_errors": errors,
        "score_formula": "max(0, 1 - Brier) * evidence_coverage",
        "max_questions_per_candidate": config.max_questions_per_candidate,
        "candidate_scores": scorer.history,
        "config": config.to_dict(),
    }
    if proposer_config.output_path:
        write_shortlist(result, proposer_config.output_path)
    return result
