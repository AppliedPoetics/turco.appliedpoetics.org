"""Request-scoped M5 proposal service for inference deployments."""

from __future__ import annotations

from typing import Any

from form_model.grammar import GenerativeFormSpec
from form_model.m5_model import M4ModelScorer
from form_model.m5_proposer import ProposerConfig, propose_shortlist
from form_model.m5_questions import constraint_parent_mix


class M5ProposalService:
    def __init__(self, predictor, analyzer):
        self.predictor = predictor
        self.analyzer = analyzer

    def analyze_poems(
        self, poems: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        identifiers = [str(poem["id"]) for poem in poems]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Poem IDs must be unique")
        records = []
        errors = []
        for identifier, poem in zip(identifiers, poems, strict=True):
            try:
                record = self.analyzer.analyze(
                    poem["text"],
                    source={"corpus": "inference_api", "poem_id": identifier},
                    meter=True,
                    rhyme=True,
                    poem_structure=True,
                )
                records.append({"poem_id": identifier, "record": record})
            except Exception as error:
                errors.append({"poem_id": identifier, "error": str(error)})
        if not records:
            raise ValueError(f"No supplied poems could be analyzed: {errors}")
        return records, errors

    def propose(
        self,
        *,
        poems: list[dict[str, Any]],
        parents: list[dict[str, Any]] | None = None,
        proposer: dict[str, Any] | None = None,
        max_questions_per_candidate: int = 512,
    ) -> dict[str, Any]:
        if max_questions_per_candidate < 1:
            raise ValueError("max_questions_per_candidate must be positive")
        known_specs = (
            None
            if parents is None
            else [GenerativeFormSpec.from_dict(value) for value in parents]
        )
        config = ProposerConfig.from_dict(proposer or {})
        if config.generations > 10 or config.population_size > 64:
            raise ValueError("API proposals are limited to 10 generations and 64 candidates per generation")
        if config.shortlist_size > 32:
            raise ValueError("API shortlists are limited to 32 candidates")
        records, errors = self.analyze_poems(poems)
        scorer = M4ModelScorer(
            self.predictor,
            records,
            max_questions=max_questions_per_candidate,
        )
        result = propose_shortlist(
            known_specs,
            config=config,
            objective_scorer=scorer,
        )
        parent_specs = (
            list(result_parent for result_parent in known_specs)
            if known_specs is not None
            else [
                GenerativeFormSpec.from_dict(item["spec"])
                for item in result["known_parents"]
            ]
        )
        for item in result["shortlist"]:
            spec = GenerativeFormSpec.from_dict(item["spec"])
            item["parent_mix"] = constraint_parent_mix(spec, parent_specs)
        result["m5"].update(
            m4_model_scoring="available",
            structural_score_is_trained_model_score=False,
        )
        result["model_evaluation"] = {
            "target_source": "analyzer_labels_on_caller_supplied_real_poems",
            "independent_gold": False,
            "evaluation_poem_ids": [item["poem_id"] for item in records],
            "evaluation_errors": errors,
            "score_formula": "max(0, 1 - Brier) * evidence_coverage",
            "max_questions_per_candidate": max_questions_per_candidate,
            "candidate_scores": scorer.history,
        }
        return result
