"""Explicit, evidence-producing specifications for whole-poem forms."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from form_model.models import FormRecord


@dataclass(frozen=True, slots=True)
class FormSpec:
    name: str
    line_count: int | None = None
    stanza_lengths: tuple[int, ...] | None = None
    global_rhyme_group_count: int | None = None
    refrain_lines: tuple[tuple[int, tuple[int, ...]], ...] = ()
    repeated_end_lines: tuple[tuple[int, tuple[int, ...]], ...] = ()
    local_rhyme_schemes: tuple[str, ...] | None = None
    dominant_foot_type: str | None = None
    syllable_count: int | None = None


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    name: str
    expected: Any
    observed: Any
    status: str


@dataclass(frozen=True, slots=True)
class FormMatch:
    name: str
    status: str
    constraints: list[ConstraintResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _repetition_map(items: Iterable[dict[str, Any]]) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = {}
    for item in items:
        lines = set(item["lines"])
        for line in lines:
            mapping.setdefault(line, set()).update(lines - {line})
    return mapping


def evaluate_form_spec(record: FormRecord, spec: FormSpec) -> FormMatch:
    """Evaluate a spec without hiding missing analyzer evidence.

    ``match`` requires every constraint to pass. ``not_match`` means at least
    one failed. ``candidate`` means no failure but some evidence is unavailable.
    """
    structure = record.poem_structure
    constraints: list[ConstraintResult] = []

    def add(name: str, expected: Any, observed: Any, passed: bool | None) -> None:
        constraints.append(
            ConstraintResult(
                name=name,
                expected=expected,
                observed=observed,
                status="unknown" if passed is None else "pass" if passed else "fail",
            )
        )

    if spec.line_count is not None:
        add(
            "line_count",
            spec.line_count,
            len(record.lines),
            len(record.lines) == spec.line_count,
        )
    if structure is None:
        for name in (
            "stanza_lengths",
            "global_rhyme_group_count",
            "refrain_lines",
            "repeated_end_lines",
            "local_rhyme_schemes",
        ):
            if getattr(spec, name) is not None and getattr(spec, name) != ():
                add(name, getattr(spec, name), None, None)
    else:
        if spec.stanza_lengths is not None:
            observed = structure.stanza_lengths
            add(
                "stanza_lengths",
                spec.stanza_lengths,
                observed,
                tuple(observed) == spec.stanza_lengths,
            )
        if spec.global_rhyme_group_count is not None:
            groups = structure.global_rhyme_groups
            add(
                "global_rhyme_group_count",
                spec.global_rhyme_group_count,
                len(set(groups)) if groups else None,
                len(set(groups)) == spec.global_rhyme_group_count if groups else None,
            )
        if spec.refrain_lines:
            repetitions = _repetition_map(structure.repeated_lines)
            for source, destinations in spec.refrain_lines:
                observed = sorted(repetitions.get(source, set()))
                add(
                    f"refrain_line_{source}",
                    list(destinations),
                    observed,
                    set(destinations) <= repetitions.get(source, set()),
                )
        if spec.repeated_end_lines:
            repetitions = _repetition_map(structure.repeated_end_words)
            for source, destinations in spec.repeated_end_lines:
                observed = sorted(repetitions.get(source, set()))
                add(
                    f"repeated_end_line_{source}",
                    list(destinations),
                    observed,
                    set(destinations) <= repetitions.get(source, set()),
                )
        if spec.local_rhyme_schemes is not None:
            observed = [stanza.rhyme_scheme for stanza in record.stanzas]
            add(
                "local_rhyme_schemes",
                spec.local_rhyme_schemes,
                observed,
                tuple(observed) == spec.local_rhyme_schemes,
            )
    if spec.dominant_foot_type is not None:
        observed = record.summary.get("dominant_foot_type")
        add(
            "dominant_foot_type",
            spec.dominant_foot_type,
            observed,
            observed == spec.dominant_foot_type if observed else None,
        )
    if spec.syllable_count is not None:
        observed = [line.syllable_count for line in record.lines]
        add(
            "syllable_count",
            spec.syllable_count,
            observed,
            all(count == spec.syllable_count for count in observed)
            if structure
            else None,
        )

    statuses = {constraint.status for constraint in constraints}
    status = (
        "not_match"
        if "fail" in statuses
        else "match"
        if "unknown" not in statuses
        else "candidate"
    )
    return FormMatch(spec.name, status, constraints)


VILLANELLE = FormSpec(
    name="villanelle",
    line_count=19,
    stanza_lengths=(3, 3, 3, 3, 3, 4),
    global_rhyme_group_count=2,
    refrain_lines=((1, (6, 12, 18)), (3, (9, 15, 19))),
)

PANTOUM = FormSpec(
    name="pantoum",
    line_count=16,
    stanza_lengths=(4, 4, 4, 4),
    refrain_lines=(
        (2, (5,)),
        (4, (7,)),
        (6, (9,)),
        (8, (11,)),
        (10, (13,)),
        (12, (15,)),
        (3, (14,)),
        (1, (16,)),
    ),
    local_rhyme_schemes=("abab", "abab", "abab", "abab"),
)


def _sestina_end_line_rules() -> tuple[tuple[int, tuple[int, ...]], ...]:
    permutation = (6, 1, 5, 2, 4, 3)
    previous = list(range(1, 7))
    rules: list[tuple[int, tuple[int, ...]]] = []
    for start in (7, 13, 19, 25, 31):
        following = [0] * 6
        for new_position, old_position in enumerate(permutation, 1):
            following[old_position - 1] = start + new_position - 1
        rules.extend(
            (source, (target,))
            for source, target in zip(previous, following, strict=True)
        )
        previous = list(range(start, start + 6))
    return tuple(rules)


SESTINA = FormSpec(
    name="sestina",
    line_count=39,
    stanza_lengths=(6, 6, 6, 6, 6, 6, 3),
    global_rhyme_group_count=6,
    repeated_end_lines=_sestina_end_line_rules(),
)

SHAKESPEAREAN_SONNET = FormSpec(
    name="shakespearean_sonnet",
    line_count=14,
    stanza_lengths=(4, 4, 4, 2),
    local_rhyme_schemes=("abab", "cdcd", "efef", "gg"),
    dominant_foot_type="iambic",
    syllable_count=10,
)

NAMED_SPECS = {
    spec.name: spec for spec in (VILLANELLE, PANTOUM, SESTINA, SHAKESPEAREAN_SONNET)
}


def evaluate_named_forms(record: FormRecord, names: Iterable[str]) -> list[FormMatch]:
    unknown = sorted(set(names) - set(NAMED_SPECS))
    if unknown:
        raise ValueError(f"Unknown form specifications: {', '.join(unknown)}")
    return [evaluate_form_spec(record, NAMED_SPECS[name]) for name in names]
