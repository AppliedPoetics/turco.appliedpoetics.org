"""Objective M5 self-test questions and structural parent attribution.

This module consumes existing :class:`FormRecord` objects and generative form
specifications.  It does not realize poems or create skeletons.  Question
answers come only from ``evaluate_generative_form``; constraints whose evidence
is unknown remain visible in the evidence report but do not become questions.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable
from typing import Any

from form_model.form_specs import ConstraintResult
from form_model.grammar import GenerativeFormSpec, evaluate_generative_form
from form_model.m5_proposer import candidate_hash
from form_model.models import FormRecord
from form_model.questions import Question, QuestionOption, QuestionTriple

__all__ = ["build_spec_questions", "constraint_parent_mix"]

_OPTION_SHUFFLE_SALT = "form-model-m5-spec-question-options-v1"
_NOUL_OPTIONS = (
    QuestionOption("true", "True", "The objective statement is correct."),
    QuestionOption("false", "False", "The objective statement is not correct."),
)


def _snapshot(value: Any) -> Any:
    """Return a strict-JSON copy with deterministic mapping order."""

    return json.loads(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


def _shuffled_noul_options(
    *, poem_id: str, digest: str, constraint: str
) -> tuple[QuestionOption, ...]:
    seed_material = json.dumps(
        [_OPTION_SHUFFLE_SALT, poem_id, digest, constraint],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    options = list(_NOUL_OPTIONS)
    random.Random(seed).shuffle(options)
    return tuple(options)


def _question_text(constraint: ConstraintResult, expected: Any) -> str:
    name = constraint.name
    if name == "line_count":
        return f"Does the poem contain exactly {expected} lines?"
    if name == "stanza_lengths":
        return f"Does the poem have stanza lengths {expected} in that order?"
    if name == "rhyme_groups":
        return (
            "Do the listed lines share one rhyme group per label, with different "
            f"labels kept in distinct groups, as specified by {expected}?"
        )
    if name.startswith("line_") and name.endswith("_syllables"):
        number = name.split("_")[1]
        return f"Does line {number} contain exactly {expected} syllables?"
    if name.startswith("line_") and name.endswith("_stress"):
        number = name.split("_")[1]
        return f"Does line {number} have the stress pattern {expected}?"
    if name.startswith("line_") and name.endswith("_repeats"):
        number = name.split("_")[1]
        return f"Does line {number} exactly repeat line {expected}?"
    return f"Does the poem satisfy {name} with expected value {expected}?"


def build_spec_questions(
    record: FormRecord, spec: GenerativeFormSpec
) -> tuple[list[QuestionTriple], dict[str, Any]]:
    """Build one objective noul question per known generative constraint.

    A passing constraint has a hard ``true`` target and a failing constraint has
    a hard ``false`` target.  Unknown constraints are skipped, never relabeled
    as failures or assigned invented probabilities.  Option order is a stable
    function of poem ID, candidate hash, and constraint name.

    The evidence report includes every evaluated constraint and raw count-based
    coverage fractions.  These fractions describe analyzer evidence only; they
    are not model confidence or ground-truth probabilities.
    """

    if not isinstance(record, FormRecord):
        raise TypeError("record must be a FormRecord")
    if not isinstance(spec, GenerativeFormSpec):
        raise TypeError("spec must be a GenerativeFormSpec")

    raw_poem_id = record.source.get("poem_id")
    if raw_poem_id is None or not str(raw_poem_id):
        raise ValueError("A nonempty record.source['poem_id'] is required")
    poem_id = str(raw_poem_id)
    digest = candidate_hash(spec)
    evaluated = evaluate_generative_form(record, spec)

    triples: list[QuestionTriple] = []
    constraint_evidence = []
    for constraint in evaluated.constraints:
        expected = _snapshot(constraint.expected)
        observed = _snapshot(constraint.observed)
        constraint_evidence.append(
            {
                "constraint": constraint.name,
                "status": constraint.status,
                "expected": expected,
                "observed": observed,
            }
        )
        if constraint.status == "unknown":
            continue
        if constraint.status not in {"pass", "fail"}:
            raise ValueError(
                f"Unsupported status for {constraint.name}: {constraint.status}"
            )

        target_id = "true" if constraint.status == "pass" else "false"
        source = {
            "poem_id": poem_id,
            "candidate_hash": digest,
            "spec": spec.name,
            "constraint": constraint.name,
            "status": constraint.status,
            "expected": expected,
            "observed": observed,
            "form_status": evaluated.status,
        }
        criteria = {
            "rule": "evaluate_generative_form",
            "spec": spec.to_dict(),
            "poem_id": poem_id,
            "candidate_hash": digest,
            "constraint": constraint.name,
            "status": constraint.status,
            "expected": expected,
            "observed": observed,
        }
        triples.append(
            QuestionTriple(
                poem_text=record.text,
                question=Question(
                    key=constraint.name,
                    type="noul",
                    text=_question_text(constraint, expected),
                    options=_shuffled_noul_options(
                        poem_id=poem_id, digest=digest, constraint=constraint.name
                    ),
                    criteria=criteria,
                ),
                target={target_id: 1.0},
                source=source,
            )
        )

    total = len(evaluated.constraints)
    known = sum(
        constraint.status in {"pass", "fail"}
        for constraint in evaluated.constraints
    )
    positive = sum(
        constraint.status == "pass" for constraint in evaluated.constraints
    )
    unknown = total - known
    evidence = {
        "poem_id": poem_id,
        "candidate_hash": digest,
        "spec": spec.name,
        "form_status": evaluated.status,
        "question_count": len(triples),
        "total_constraints": total,
        "known_constraints": known,
        "positive_constraints": positive,
        "negative_constraints": known - positive,
        "unknown_constraints": unknown,
        "evidence_coverage": known / total if total else 0.0,
        "positive_fraction": positive / known if known else 0.0,
        "positive_of_total": positive / total if total else 0.0,
        "unknown_fraction": unknown / total if total else 0.0,
        "coverage_fractions": {
            "known_of_total": known / total if total else 0.0,
            "positive_of_known": positive / known if known else 0.0,
            "positive_of_total": positive / total if total else 0.0,
            "unknown_of_total": unknown / total if total else 0.0,
        },
        "constraints": constraint_evidence,
    }
    return triples, evidence


def _constraint_multiset(spec: GenerativeFormSpec) -> Counter[tuple[str, Any]]:
    """Tokenize structure without treating names or descriptions as constraints."""

    tokens: Counter[tuple[str, Any]] = Counter()
    for stanza in spec.stanzas:
        tokens[("stanza_length", len(stanza.lines))] += 1

    # Rhyme labels are arbitrary identifiers.  Canonical first-appearance names
    # make differently named but structurally identical groups comparable.
    rhyme_names: dict[str, str] = {}
    for _, line in spec.numbered_lines:
        tokens[("line_syllables", line.syllables)] += 1
        if line.stress is not None:
            tokens[("line_stress", line.stress)] += 1
        if line.rhyme is not None:
            canonical = rhyme_names.setdefault(
                line.rhyme, f"rhyme_{len(rhyme_names)}"
            )
            tokens[("line_rhyme", canonical)] += 1
        if line.repeat_of is not None:
            tokens[("line_repeat_source", line.repeat_of)] += 1
    return tokens


def constraint_parent_mix(
    spec: GenerativeFormSpec, parents: Iterable[GenerativeFormSpec]
) -> dict[str, float]:
    """Return normalized structural lineage shares, not ground-truth ancestry.

    Candidate and parent structures are multisets of stanza lengths plus
    per-line syllable, stress, canonical rhyme-label, and repeat-source
    constraints.  A parent's raw share is its multiset intersection with the
    candidate.  ``other`` is the candidate mass unexplained by the best single
    parent.  These raw values are normalized together, so constraints shared by
    several parents can contribute to each parent before normalization.

    This deliberately coarse structural definition ignores names, descriptions,
    stanza order, and lexical content.  It is reviewable structural lineage, not
    proof of how a candidate was produced and not a probabilistic ground truth.
    """

    if not isinstance(spec, GenerativeFormSpec):
        raise TypeError("spec must be a GenerativeFormSpec")
    parent_list = list(parents)
    if any(not isinstance(parent, GenerativeFormSpec) for parent in parent_list):
        raise TypeError("parents must contain only GenerativeFormSpec values")

    ordered = sorted(
        parent_list, key=lambda parent: (parent.name, candidate_hash(parent))
    )
    names = [parent.name for parent in ordered]
    if len(names) != len(set(names)):
        raise ValueError("Parent names must be unique for a named parent mix")
    if "other" in names:
        raise ValueError("The parent name 'other' is reserved")

    candidate_tokens = _constraint_multiset(spec)
    candidate_total = sum(candidate_tokens.values())
    raw = {
        parent.name: sum((candidate_tokens & _constraint_multiset(parent)).values())
        for parent in ordered
    }
    best_coverage = max(raw.values(), default=0)
    raw["other"] = candidate_total - best_coverage
    denominator = sum(raw.values())
    if denominator == 0:
        return {"other": 1.0}
    return {name: count / denominator for name, count in raw.items()}
