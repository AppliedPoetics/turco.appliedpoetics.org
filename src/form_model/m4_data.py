"""Objective questions and poem-disjoint splits for analyzed real poems."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from form_model.models import FormRecord, LineRecord
from form_model.questions import Question, QuestionOption, QuestionTriple
from form_model.rhyme import groups_to_scheme

__all__ = [
    "RealPoemQuestionGenerator",
    "operator_signature",
    "read_question_jsonl",
    "split_real_poems",
    "structural_form_key",
    "write_question_jsonl",
]

_UNAVAILABLE_METER = {"abstain", "not_analyzed", "unknown"}
_CALIBRATION_SALT = "form-model-m4-calibration-v1"
_OPTION_SHUFFLE_SALT = "form-model-m4-option-order-v1"
_NOUL_OPTIONS = (
    QuestionOption("true", "True", "The objective statement is correct."),
    QuestionOption("false", "False", "The objective statement is not correct."),
)


def _json_safe_provenance(value: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy source provenance while enforcing strict JSON compatibility."""

    try:
        copied = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("record.source must contain JSON-safe provenance") from error
    if not isinstance(copied, dict):
        raise ValueError("record.source provenance must be a JSON object")
    return copied


@dataclass(frozen=True, slots=True)
class _AlternativeSet:
    """Validated raw evidence and normalized mass for one line."""

    evidence: tuple[dict[str, Any], ...]
    pattern_weights: dict[str, float]

    def evidence_list(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self.evidence]


def _stanza_lengths(record: FormRecord) -> list[int]:
    if record.stanzas:
        return [
            len(stanza.lines)
            for stanza in sorted(record.stanzas, key=lambda item: item.number)
        ]
    if record.poem_structure is not None:
        return list(record.poem_structure.stanza_lengths)
    counts: dict[int, int] = {}
    for line in record.lines:
        counts[line.stanza] = counts.get(line.stanza, 0) + 1
    return [counts[number] for number in sorted(counts)]


def structural_form_key(record: FormRecord) -> str:
    """Return a structural key containing only line count and stanza lengths."""

    lengths = _stanza_lengths(record)
    joined = ",".join(str(length) for length in lengths)
    return f"lines={len(record.lines)};stanza_lengths={joined}"


def _alternatives(line: LineRecord) -> _AlternativeSet | None:
    """Validate analyzer alternatives without reconstructing missing weights."""

    if line.label_status.get("meter") in _UNAVAILABLE_METER:
        return None
    if not line.alternatives:
        return None

    raw_weights: list[float] = []
    for parse in line.alternatives:
        if (
            not parse.pattern
            or parse.weight is None
            or not math.isfinite(parse.weight)
            or parse.weight < 0
            or not math.isfinite(parse.score)
        ):
            return None
        raw_weights.append(float(parse.weight))
    total = math.fsum(raw_weights)
    if not math.isfinite(total) or total <= 0:
        return None

    evidence = []
    pattern_weights: dict[str, float] = {}
    for parse, raw_weight in zip(line.alternatives, raw_weights, strict=True):
        normalized = raw_weight / total
        evidence.append(
            {
                "pattern": parse.pattern,
                "weight": raw_weight,
                "normalized_weight": normalized,
                "score": float(parse.score),
            }
        )
        pattern_weights[parse.pattern] = (
            pattern_weights.get(parse.pattern, 0.0) + normalized
        )
    return _AlternativeSet(tuple(evidence), pattern_weights)


def _exact_repetition_pairs(lines: Iterable[LineRecord]) -> list[tuple[int, int]]:
    """Return each pair whose analyzer line records contain identical text."""

    ordered = sorted(lines, key=lambda line: line.number)
    groups: dict[str, list[int]] = {}
    for line in ordered:
        groups.setdefault(line.text, []).append(line.number)
    pairs = {
        (first, second)
        for numbers in groups.values()
        if len(numbers) > 1
        for index, first in enumerate(numbers)
        for second in numbers[index + 1 :]
    }
    return sorted(pairs)


def _adjacent_non_repetition_pairs(
    lines: Iterable[LineRecord],
) -> list[tuple[int, int]]:
    """Return adjacent line pairs with objectively different exact text."""

    ordered = sorted(lines, key=lambda line: line.number)
    return [
        (first.number, second.number)
        for first, second in zip(ordered, ordered[1:])
        if first.text != second.text
    ]


def operator_signature(record: FormRecord) -> set[str]:
    """Return the objective operators supported by a record's available evidence."""

    operators: set[str] = set()
    if any(
        line.label_status.get("meter") == "hard"
        and type(line.syllable_count) is int
        and line.syllable_count >= 0
        for line in record.lines
    ):
        operators.add("syllable_count")
    if _exact_repetition_pairs(record.lines) or _adjacent_non_repetition_pairs(
        record.lines
    ):
        operators.add("repetition")
    if any(
        stanza.label_status in {"hard", "soft"} and bool(stanza.rhyme_scheme)
        for stanza in record.stanzas
    ):
        operators.add("rhyme")
    if any(_alternatives(line) is not None for line in record.lines):
        operators.add("stress")
    return operators


def _rhyme_schemes(actual: str, line_count: int) -> list[str]:
    """Build deterministic, same-length objective rhyme-scheme choices."""

    group_patterns = [
        [1] * line_count,
        [1 + index % 2 for index in range(line_count)],
        [1 + index // 2 for index in range(line_count)],
        list(range(1, line_count + 1)),
        [
            1 + min(index, line_count - index - 1)
            for index in range(line_count)
        ],
    ]
    schemes = [actual]
    schemes.extend(groups_to_scheme(groups) for groups in group_patterns)
    return list(dict.fromkeys(schemes))[:6]


def _ordinal_target(position: float) -> dict[str, float]:
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return {f"level_{lower}": 1.0}
    upper_weight = position - lower
    return {
        f"level_{lower}": 1.0 - upper_weight,
        f"level_{upper}": upper_weight,
    }


def _shuffled_options(
    options: tuple[QuestionOption, ...],
    target: dict[str, float],
    *,
    poem_id: str,
    question_key: str,
    identifier_prefix: str | None = None,
) -> tuple[tuple[QuestionOption, ...], dict[str, float]]:
    """Shuffle presentation order and, for choices, renumber/remap option IDs."""

    seed_material = json.dumps(
        [_OPTION_SHUFFLE_SALT, poem_id, question_key],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    shuffled = list(options)
    random.Random(seed).shuffle(shuffled)
    if identifier_prefix is None:
        return tuple(shuffled), dict(target)

    remapped_ids = {
        option.identifier: f"{identifier_prefix}_{index}"
        for index, option in enumerate(shuffled, 1)
    }
    remapped_options = tuple(
        QuestionOption(
            remapped_ids[option.identifier], option.text, option.criteria
        )
        for option in shuffled
    )
    remapped_target = {
        remapped_ids[identifier]: probability
        for identifier, probability in target.items()
    }
    return remapped_options, remapped_target


def _stress_option_distribution(
    pattern_weights: dict[str, float], *, poem_id: str, question_key: str
) -> tuple[tuple[QuestionOption, ...], dict[str, float], dict[str, Any] | None]:
    """Bound option length while retaining full alternative evidence separately."""
    ordered = sorted(pattern_weights, key=lambda key: (-pattern_weights[key], key))
    individual = ordered[:15]
    remaining = ordered[15:]
    patterns = [*individual, *(["__other__"] if remaining else [])]
    options = tuple(
        QuestionOption(
            f"pattern_{index}",
            "Other stress patterns" if pattern == "__other__" else pattern,
            (
                "Combined analyzer weight for unlisted alternatives."
                if pattern == "__other__"
                else ""
            ),
        )
        for index, pattern in enumerate(patterns, 1)
    )
    target = {
        f"pattern_{index}": (
            math.fsum(pattern_weights[pattern] for pattern in remaining)
            if pattern == "__other__"
            else pattern_weights[pattern]
        )
        for index, pattern in enumerate(patterns, 1)
    }
    aggregation = None
    if remaining:
        aggregation = {
            "individual_alternative_count": len(individual),
            "aggregated_alternative_count": len(remaining),
            "aggregated_patterns": remaining,
            "aggregated_weight": math.fsum(
                pattern_weights[pattern] for pattern in remaining
            ),
            "full_evidence_preserved": True,
        }
    options, target = _shuffled_options(
        options,
        target,
        poem_id=poem_id,
        question_key=question_key,
        identifier_prefix="pattern",
    )
    return options, target, aggregation


def _rhyme_question_components(
    stanza: Any, *, poem_id: str
) -> list[dict[str, Any]]:
    groups = list(stanza.rhyme_groups)
    line_count = len(groups)
    chunks = (
        [(1, line_count)]
        if line_count <= 16
        else [
            (start, min(start + 15, line_count))
            for start in range(1, line_count + 1, 16)
        ]
    )
    components = []
    for start, end in chunks:
        chunked = start != 1 or end != line_count
        scheme = groups_to_scheme(groups[start - 1 : end])
        key = f"stanza_{stanza.number}_rhyme_scheme"
        text = f"Which rhyme scheme describes stanza {stanza.number}?"
        evidence = {}
        if chunked:
            key += f"_lines_{start}_{end}"
            text = (
                f"Which rhyme scheme describes lines {start}-{end} "
                f"of stanza {stanza.number}?"
            )
            evidence = {
                "line_start": start,
                "line_end": end,
                "chunk_observed_scheme": scheme,
            }
        schemes = _rhyme_schemes(scheme, end - start + 1)
        options = tuple(
            QuestionOption(
                f"scheme_{index}",
                candidate,
                "Letters identify rhyme groups within this stanza chunk.",
            )
            for index, candidate in enumerate(schemes, 1)
        )
        options, target = _shuffled_options(
            options,
            {"scheme_1": 1.0},
            poem_id=poem_id,
            question_key=key,
            identifier_prefix="scheme",
        )
        components.append(
            {
                "key": key,
                "text": text,
                "options": options,
                "target": target,
                "evidence": evidence,
            }
        )
    return components


class RealPoemQuestionGenerator:
    """Create typed questions solely from an existing ``FormRecord``.

    The generator has no form specification or realization input. Missing,
    abstained, or invalid evidence is omitted rather than converted into a
    probability distribution.
    """

    def generate(
        self, record: FormRecord, poem_id: str | None = None
    ) -> list[QuestionTriple]:
        identifier = poem_id if poem_id is not None else record.source.get("poem_id")
        if identifier is None or not str(identifier):
            raise ValueError("A nonempty poem_id is required for real-poem questions")
        identifier = str(identifier)
        provenance = _json_safe_provenance(record.source)
        operators = sorted(operator_signature(record))
        form = structural_form_key(record)
        triples: list[QuestionTriple] = []

        def source(operator: str, **evidence: Any) -> dict[str, Any]:
            copied_provenance = deepcopy(provenance)
            return {
                "poem_id": identifier,
                "structural_form": form,
                "operators": list(operators),
                "operator": operator,
                "corpus": copied_provenance.get("corpus")
                or copied_provenance.get("dataset"),
                "dataset": copied_provenance.get("dataset"),
                "provenance": copied_provenance,
                **evidence,
            }

        def add_syllable_question(
            line: LineRecord, stated_count: int, statement_kind: str
        ) -> None:
            observed_count = line.syllable_count
            is_observed = stated_count == observed_count
            suffix = "" if statement_kind == "observed" else "_decoy"
            key = f"line_{line.number}_syllables{suffix}"
            options, target = _shuffled_options(
                _NOUL_OPTIONS,
                {"true" if is_observed else "false": 1.0},
                poem_id=identifier,
                question_key=key,
            )
            criteria = {
                "rule": "syllable_count",
                "line": line.number,
                "observed_syllables": observed_count,
                "stated_syllables": stated_count,
                "statement_kind": statement_kind,
                "evidence_status": "hard",
            }
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        key,
                        "noul",
                        f"Does line {line.number} contain exactly "
                        f"{stated_count} syllables?",
                        options,
                        criteria,
                    ),
                    target,
                    source(
                        "syllable_count",
                        line=line.number,
                        label_status="hard",
                        syllable_count=observed_count,
                        observed_syllables=observed_count,
                        stated_syllables=stated_count,
                        statement_kind=statement_kind,
                    ),
                )
            )

        for line in sorted(record.lines, key=lambda item: item.number):
            if (
                line.label_status.get("meter") == "hard"
                and type(line.syllable_count) is int
                and line.syllable_count >= 0
            ):
                add_syllable_question(line, line.syllable_count, "observed")
                add_syllable_question(line, line.syllable_count + 1, "decoy")

        by_number = {line.number: line for line in record.lines}

        def add_repetition_question(first: int, second: int) -> None:
            first_text = by_number[first].text
            second_text = by_number[second].text
            observed_repetition = first_text == second_text
            statement_kind = "repetition" if observed_repetition else "non_repetition"
            key = (
                f"line_{second}_repeats_line_{first}"
                if observed_repetition
                else f"line_{second}_does_not_repeat_line_{first}"
            )
            options, target = _shuffled_options(
                _NOUL_OPTIONS,
                {"true" if observed_repetition else "false": 1.0},
                poem_id=identifier,
                question_key=key,
            )
            criteria = {
                "rule": "whole_line_repetition",
                "line": second,
                "source_line": first,
                "comparison": "exact string equality of LineRecord.text",
                "first_text": first_text,
                "second_text": second_text,
                "observed_repetition": observed_repetition,
                "statement_kind": statement_kind,
            }
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        key,
                        "noul",
                        f"Does line {second} repeat line {first} exactly?",
                        options,
                        criteria,
                    ),
                    target,
                    source(
                        "repetition",
                        line=second,
                        source_line=first,
                        label_status="hard",
                        first_text=first_text,
                        second_text=second_text,
                        comparison="exact string equality of LineRecord.text",
                        observed_repetition=observed_repetition,
                        statement_kind=statement_kind,
                    ),
                )
            )

        repetition_pairs = [
            *_exact_repetition_pairs(record.lines),
            *_adjacent_non_repetition_pairs(record.lines),
        ]
        for first, second in repetition_pairs:
            add_repetition_question(first, second)

        for stanza in sorted(record.stanzas, key=lambda item: item.number):
            if stanza.label_status not in {"hard", "soft"}:
                continue
            if not stanza.rhyme_scheme or not stanza.lines:
                continue
            for component in _rhyme_question_components(
                stanza, poem_id=identifier
            ):
                criteria = {
                    "rule": "stanza_rhyme_scheme",
                    "stanza": stanza.number,
                    "observed_scheme": stanza.rhyme_scheme,
                    "rhyme_groups": list(stanza.rhyme_groups),
                    "evidence_status": stanza.label_status,
                    **component["evidence"],
                }
                triples.append(
                    QuestionTriple(
                        record.text,
                        Question(
                            component["key"],
                            "choice",
                            component["text"],
                            component["options"],
                            criteria,
                        ),
                        component["target"],
                        source(
                            "rhyme",
                            stanza=stanza.number,
                            label_status=stanza.label_status,
                            rhyme_scheme=stanza.rhyme_scheme,
                            rhyme_groups=list(stanza.rhyme_groups),
                            **component["evidence"],
                        ),
                    )
                )

        alternative_sets: dict[int, _AlternativeSet] = {}
        for line in sorted(record.lines, key=lambda item: item.number):
            alternatives = _alternatives(line)
            if alternatives is None:
                continue
            alternative_sets[line.number] = alternatives
            key = f"line_{line.number}_stress"
            options, target, aggregation = _stress_option_distribution(
                alternatives.pattern_weights,
                poem_id=identifier,
                question_key=key,
            )
            evidence = alternatives.evidence_list()
            criteria = {
                "rule": "stress_pattern",
                "line": line.number,
                "evidence_status": line.label_status.get("meter"),
                "alternatives": evidence,
                "pattern_weights": dict(alternatives.pattern_weights),
                "weighting": "raw analyzer weights normalized over retained alternatives",
                **(
                    {"option_aggregation": aggregation}
                    if aggregation is not None
                    else {}
                ),
            }
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        key,
                        "choice",
                        f"Which stress pattern is supported for line {line.number}?",
                        options,
                        criteria,
                    ),
                    target,
                    source(
                        "stress",
                        line=line.number,
                        label_status=line.label_status.get("meter"),
                        alternatives=alternatives.evidence_list(),
                        option_aggregation=aggregation,
                    ),
                )
            )

        if alternative_sets:
            totals: dict[str, list[float]] = {}
            for alternatives in alternative_sets.values():
                for pattern, weight in alternatives.pattern_weights.items():
                    totals.setdefault(pattern, []).append(weight)
            line_count = len(alternative_sets)
            pattern_masses = {
                pattern: math.fsum(weights) / line_count
                for pattern, weights in totals.items()
            }
            dominant = min(pattern_masses, key=lambda key: (-pattern_masses[key], key))
            dominant_mass = min(1.0, max(0.0, pattern_masses[dominant]))
            position = 1.0 + 4.0 * dominant_mass
            line_evidence = {
                str(number): alternatives.evidence_list()
                for number, alternatives in sorted(alternative_sets.items())
            }
            skipped = [
                line.number
                for line in sorted(record.lines, key=lambda item: item.number)
                if line.number not in alternative_sets
            ]
            criteria = {
                "rule": "dominant_stress_pattern_mass",
                "formula": "ordinal position = 1 + 4 * dominant_pattern_mass",
                "dominant_pattern": dominant,
                "dominant_mass": dominant_mass,
                "ordinal_position": position,
                "pattern_masses": pattern_masses,
                "eligible_lines": sorted(alternative_sets),
                "eligible_line_count": line_count,
                "skipped_lines": skipped,
                "line_alternatives": line_evidence,
                "interpolation": (
                    "For a noninteger position, mass is split linearly between "
                    "the floor and ceiling levels."
                ),
            }
            options = tuple(
                QuestionOption(
                    f"level_{level}",
                    str(level),
                    f"Exact anchor: dominant mass {(level - 1) / 4:.2f}, "
                    f"ordinal position {level}; adjacent anchors interpolate linearly.",
                )
                for level in range(1, 6)
            )
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        "dominant_stress_pattern_mass",
                        "score",
                        "Which ordinal value follows from the poem's dominant "
                        "stress-pattern mass and position = 1 + 4 * mass?",
                        options,
                        criteria,
                    ),
                    _ordinal_target(position),
                    source(
                        "stress",
                        dominant_pattern=dominant,
                        dominant_mass=dominant_mass,
                        ordinal_position=position,
                        eligible_lines=sorted(alternative_sets),
                        skipped_lines=skipped,
                        line_alternatives={
                            str(number): alternatives.evidence_list()
                            for number, alternatives in sorted(
                                alternative_sets.items()
                            )
                        },
                    ),
                )
            )
        return triples


def _calibration_rank(poem_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{_CALIBRATION_SALT}:{poem_id}".encode()).hexdigest()
    return digest, poem_id


def _collect_real_poem_metadata(
    sources: Iterable[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Collect only whole-poem signatures and question counts from sources."""

    poems: dict[str, dict[str, Any]] = {}
    total_count = 0
    for source in sources:
        total_count += 1
        poem_id = str(source.get("poem_id", ""))
        if not poem_id:
            raise ValueError("Every triple requires a nonempty source poem_id")
        form = source.get("structural_form")
        if not isinstance(form, str) or not form:
            raise ValueError("Every triple requires a source structural_form")
        raw_operators = source.get("operators")
        if not isinstance(raw_operators, (list, tuple, set, frozenset)):
            raise ValueError("Every triple requires a source operators collection")
        operators = frozenset(str(operator) for operator in raw_operators)
        signature = (form, operators)
        if poem_id in poems and poems[poem_id]["signature"] != signature:
            raise ValueError(f"Inconsistent form/operator metadata for poem {poem_id}")
        if poem_id not in poems:
            poems[poem_id] = {"signature": signature, "question_count": 0}
        poems[poem_id]["question_count"] += 1
    if not total_count:
        raise ValueError("Cannot split an empty question collection")
    return poems, total_count


def _split_real_poem_metadata(
    poems: dict[str, dict[str, Any]],
    total_count: int,
    *,
    holdout_forms: Iterable[str] = (),
    holdout_operator_combinations: Iterable[Iterable[str]] = (),
    calibration_fraction: float = 0.2,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Assign collected poem metadata without retaining any question triples."""

    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between zero and one")
    forms = set(holdout_forms)
    combinations = {
        frozenset((combo,) if isinstance(combo, str) else combo)
        for combo in holdout_operator_combinations
    }
    if any(not combo for combo in combinations):
        raise ValueError("Operator holdout combinations cannot be empty")

    form_holdouts = {
        poem_id
        for poem_id, value in poems.items()
        if value["signature"][0] in forms
    }
    operator_holdouts = {
        poem_id
        for poem_id, value in poems.items()
        if any(combo <= value["signature"][1] for combo in combinations)
    }
    test_ids = form_holdouts | operator_holdouts
    remaining = sorted(set(poems) - test_ids)
    if not test_ids:
        raise ValueError("Holdouts must leave a nonempty test partition")
    if len(remaining) < 2:
        raise ValueError(
            "At least two non-test poems are required for train and calibration"
        )

    calibration_count = min(
        len(remaining) - 1,
        max(1, math.ceil(len(remaining) * calibration_fraction)),
    )
    ranked = sorted(remaining, key=_calibration_rank)
    calibration_ids = set(ranked[:calibration_count])
    train_ids = set(remaining) - calibration_ids
    assignments = {
        "train": train_ids,
        "calibration": calibration_ids,
        "test": test_ids,
    }

    def partition_ids(subset: set[str]) -> list[str]:
        return sorted(subset)

    def partition_forms(subset: set[str]) -> list[str]:
        return sorted({poems[poem_id]["signature"][0] for poem_id in subset})

    def partition_operators(subset: set[str]) -> list[str]:
        return sorted(
            set().union(
                *(poems[poem_id]["signature"][1] for poem_id in sorted(subset))
            )
        )

    def question_count(subset: set[str]) -> int:
        return sum(poems[poem_id]["question_count"] for poem_id in subset)

    counts = {name: question_count(identifiers) for name, identifiers in assignments.items()}
    metadata = {
        "strategy": "whole_poem_structural_and_operator_holdouts",
        "total_count": total_count,
        "train_count": counts["train"],
        "calibration_count": counts["calibration"],
        "test_count": counts["test"],
        "counts": counts,
        "poem_counts": {
            "total": len(poems),
            "train": len(train_ids),
            "calibration": len(calibration_ids),
            "test": len(test_ids),
        },
        "train_poem_ids": partition_ids(train_ids),
        "calibration_poem_ids": partition_ids(calibration_ids),
        "test_poem_ids": partition_ids(test_ids),
        "holdout_forms": sorted(forms),
        "holdout_operator_combinations": [
            sorted(combo) for combo in sorted(combinations, key=lambda c: sorted(c))
        ],
        "form_holdout_poem_ids": partition_ids(form_holdouts),
        "operator_holdout_poem_ids": partition_ids(operator_holdouts),
        "train_forms": partition_forms(train_ids),
        "calibration_forms": partition_forms(calibration_ids),
        "test_forms": partition_forms(test_ids),
        "train_operators": partition_operators(train_ids),
        "calibration_operators": partition_operators(calibration_ids),
        "test_operators": partition_operators(test_ids),
        "calibration_selection": {
            "method": "sha256_rank",
            "salt": _CALIBRATION_SALT,
            "requested_fraction": calibration_fraction,
            "selected_poem_count": calibration_count,
        },
    }
    return assignments, metadata


def split_real_poems(
    triples: Iterable[QuestionTriple],
    *,
    holdout_forms: Iterable[str] = (),
    holdout_operator_combinations: Iterable[Iterable[str]] = (),
    calibration_fraction: float = 0.2,
) -> tuple[
    list[QuestionTriple],
    list[QuestionTriple],
    list[QuestionTriple],
    dict[str, Any],
]:
    """Split whole poems into train, calibration, and held-out test partitions.

    Structural-form and operator-combination holdouts determine only the test
    partition. Calibration poems are selected by stable SHA-256 rank from all
    remaining poems; training receives the rest. Operator combinations use
    subset matching, so a held-out combination also matches its supersets.
    """

    values = list(triples)
    poems, total_count = _collect_real_poem_metadata(
        triple.source for triple in values
    )
    assignments, metadata = _split_real_poem_metadata(
        poems,
        total_count,
        holdout_forms=holdout_forms,
        holdout_operator_combinations=holdout_operator_combinations,
        calibration_fraction=calibration_fraction,
    )
    partitions = tuple(
        [
            triple
            for triple in values
            if str(triple.source["poem_id"]) in assignments[name]
        ]
        for name in ("train", "calibration", "test")
    )
    if not all(partitions):
        raise ValueError("Train, calibration, and test partitions must be nonempty")
    return (*partitions, metadata)


def write_question_jsonl(
    path: str | Path, triples: Iterable[QuestionTriple]
) -> int:
    """Write question triples as deterministic UTF-8 JSONL and return the count."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for triple in triples:
            handle.write(
                json.dumps(
                    triple.to_dict(),
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                )
                + "\n"
            )
            count += 1
    return count


def read_question_jsonl(path: str | Path) -> list[QuestionTriple]:
    """Read UTF-8 JSONL question triples, ignoring blank lines."""

    triples = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}") from error
            triples.append(QuestionTriple.from_dict(value))
    return triples
