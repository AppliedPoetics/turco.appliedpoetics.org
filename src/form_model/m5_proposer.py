"""Deterministic, specification-only form proposal and diversity selection.

This module operates exclusively on :class:`GenerativeFormSpec` values.  It does
not instantiate poem skeletons or realize text.  Feasibility reports are
symbolic/structural evidence, not proofs that a lexically satisfying poem
exists.  The built-in score is a deterministic structural preference, not an
M4 trained-model score.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from form_model.grammar import GENERATIVE_SPECS, GenerativeFormSpec, LineSpec, StanzaSpec

__all__ = [
    "Candidate",
    "FeasibilityCheck",
    "FeasibilityReport",
    "InfeasibleCandidateError",
    "ObjectiveScorer",
    "ProposerConfig",
    "assess_feasibility",
    "candidate_hash",
    "canonical_spec_json",
    "crossover_specs",
    "evaluate_candidate",
    "mutate_spec",
    "propose_shortlist",
    "rank_diverse",
    "run_m5_config",
    "structural_distance",
    "structural_score",
    "write_shortlist",
]

_EVIDENCE_SCOPE = "symbolic_structural_not_full_lexical_satisfiability"


@dataclass(frozen=True, slots=True)
class ProposerConfig:
    """Hard bounds and deterministic search/ranking parameters."""

    seed: int = 5
    generations: int = 3
    population_size: int = 12
    shortlist_size: int = 5
    max_lines: int = 24
    max_stanzas: int = 6
    max_syllables: int = 16
    crossover_probability: float = 0.35
    diversity_weight: float = 0.45
    structural_weight: float = 1.0
    objective_weight: float = 1.0
    output_path: str | None = None

    def __post_init__(self) -> None:
        for name in ("generations", "population_size", "shortlist_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_lines", "max_stanzas", "max_syllables"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("crossover_probability", "diversity_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        for name in ("structural_weight", "objective_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.structural_weight == 0.0:
            raise ValueError("structural_weight must be positive")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProposerConfig":
        fields = cls.__dataclass_fields__
        return cls(**{key: value[key] for key in fields if key in value})

    @classmethod
    def from_json(cls, path: str | Path) -> "ProposerConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FeasibilityCheck:
    """One explicit, JSON-serializable piece of structural evidence."""

    name: str
    passed: bool
    expected: Any
    observed: Any
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "expected": self.expected,
            "observed": self.observed,
            "errors": list(self.errors),
        }


@dataclass(frozen=True, slots=True)
class FeasibilityReport:
    """Complete structural feasibility evidence for one proposed specification."""

    feasible: bool
    checks: tuple[FeasibilityCheck, ...]
    spec: GenerativeFormSpec | None = field(default=None, repr=False, compare=False)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.passed)

    @property
    def schema_valid(self) -> bool:
        return any(
            check.name == "schema_validity" and check.passed for check in self.checks
        )

    def check(self, name: str) -> FeasibilityCheck:
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "evidence_scope": _EVIDENCE_SCOPE,
            "lexical_satisfiability": "not_checked",
            "failed_checks": list(self.failed_checks),
            "checks": [check.to_dict() for check in self.checks],
        }


@runtime_checkable
class ObjectiveScorer(Protocol):
    """Optional objective scoring hook.

    Implementations return a mapping with a finite numeric ``total`` and any
    number of finite numeric components.  The hook is called only after all
    feasibility checks pass.  It is an extension point, not an M4 model API.
    """

    def score(
        self, spec: GenerativeFormSpec, feasibility: FeasibilityReport
    ) -> Mapping[str, float]: ...


class InfeasibleCandidateError(ValueError):
    """Raised before scoring when a candidate fails structural feasibility."""

    def __init__(self, report: FeasibilityReport):
        super().__init__(f"Infeasible candidate: {', '.join(report.failed_checks)}")
        self.report = report


def _spec_dict(value: GenerativeFormSpec | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, GenerativeFormSpec):
        return value.to_dict()
    if not isinstance(value, Mapping):
        raise TypeError("A candidate must be a GenerativeFormSpec or a mapping")
    return dict(value)


def canonical_spec_json(value: GenerativeFormSpec | Mapping[str, Any]) -> str:
    """Return the canonical JSON representation used for stable identity."""

    return json.dumps(
        _spec_dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def candidate_hash(value: GenerativeFormSpec | Mapping[str, Any]) -> str:
    """Hash the complete specification JSON, including its name/description."""

    return hashlib.sha256(canonical_spec_json(value).encode("utf-8")).hexdigest()


def _raw_stanzas(data: Mapping[str, Any]) -> list[Any]:
    stanzas = data.get("stanzas")
    return list(stanzas) if isinstance(stanzas, (list, tuple)) else []


def _raw_lines(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    lines: list[Mapping[str, Any]] = []
    for stanza in _raw_stanzas(data):
        if not isinstance(stanza, Mapping):
            continue
        raw_lines = stanza.get("lines")
        if not isinstance(raw_lines, (list, tuple)):
            continue
        lines.extend(line for line in raw_lines if isinstance(line, Mapping))
    return lines


def assess_feasibility(
    value: GenerativeFormSpec | Mapping[str, Any],
    *,
    max_lines: int = 24,
    max_stanzas: int = 6,
    max_syllables: int = 16,
) -> FeasibilityReport:
    """Check schema, repetitions, rhyme groups, bounds, and contradictions.

    Raw mappings are deliberately accepted so that constructor-rejected specs
    still receive explicit evidence (for example, a forward repeat reference).
    No dictionary lookup or lexical realization is attempted.
    """

    for name, bound in (
        ("max_lines", max_lines),
        ("max_stanzas", max_stanzas),
        ("max_syllables", max_syllables),
    ):
        if type(bound) is not int or bound < 1:
            raise ValueError(f"{name} must be a positive integer")

    data = _spec_dict(value)
    parsed: GenerativeFormSpec | None = None
    schema_errors: tuple[str, ...] = ()
    try:
        parsed = GenerativeFormSpec.from_dict(data)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        schema_errors = (f"{type(error).__name__}: {error}",)

    raw_stanzas = _raw_stanzas(data)
    lines = _raw_lines(data)
    line_count = len(lines)

    earlier_errors: list[str] = []
    syllable_errors: list[str] = []
    stress_errors: list[str] = []
    rhyme_errors: list[str] = []
    valid_repeats: list[tuple[int, int]] = []
    for number, line in enumerate(lines, 1):
        source = line.get("repeat_of")
        if source is None:
            continue
        if type(source) is not int or not 1 <= source < number:
            earlier_errors.append(
                f"line {number} repeat_of={source!r}; expected an earlier one-based line"
            )
            continue
        if source > line_count:
            earlier_errors.append(f"line {number} refers to missing line {source}")
            continue
        valid_repeats.append((number, source))
        origin = lines[source - 1]
        if line.get("syllables") != origin.get("syllables"):
            syllable_errors.append(
                f"line {number} has {line.get('syllables')!r} syllables; "
                f"source {source} has {origin.get('syllables')!r}"
            )
        destination_stress = line.get("stress")
        source_stress = origin.get("stress")
        if (
            destination_stress is not None
            and source_stress is not None
            and destination_stress != source_stress
        ):
            stress_errors.append(
                f"line {number} stress {destination_stress!r} != "
                f"source {source} stress {source_stress!r}"
            )
        destination_rhyme = line.get("rhyme")
        source_rhyme = origin.get("rhyme")
        if (
            destination_rhyme is not None
            and source_rhyme is not None
            and destination_rhyme != source_rhyme
        ):
            rhyme_errors.append(
                f"line {number} rhyme {destination_rhyme!r} != "
                f"source {source} rhyme {source_rhyme!r}"
            )

    rhyme_counts: dict[Any, int] = {}
    unhashable_rhymes: list[str] = []
    for number, line in enumerate(lines, 1):
        label = line.get("rhyme")
        if label is None:
            continue
        try:
            rhyme_counts[label] = rhyme_counts.get(label, 0) + 1
        except TypeError:
            unhashable_rhymes.append(f"line {number} has an unhashable rhyme label")
    trivial_rhymes = sorted(
        (repr(label) for label, count in rhyme_counts.items() if count < 2)
    )
    rhyme_group_errors = unhashable_rhymes + [
        f"rhyme label {label} occurs only once; use null for an ungrouped line"
        for label in trivial_rhymes
    ]

    syllable_values = [line.get("syllables") for line in lines]
    invalid_syllables = [
        f"line {number} has syllables={value!r}"
        for number, value in enumerate(syllable_values, 1)
        if type(value) is not int or not 1 <= value <= max_syllables
    ]
    total_syllables = sum(
        value for value in syllable_values if type(value) is int and value > 0
    )
    total_syllable_bound = max_lines * max_syllables
    if total_syllables > total_syllable_bound:
        invalid_syllables.append(
            f"total syllables {total_syllables} exceeds {total_syllable_bound}"
        )

    no_contradiction_errors = (
        earlier_errors + syllable_errors + stress_errors + rhyme_errors
    )
    checks = (
        FeasibilityCheck(
            "schema_validity",
            parsed is not None,
            "valid GenerativeFormSpec schema_version 0.1.0",
            "valid" if parsed is not None else "invalid",
            schema_errors,
        ),
        FeasibilityCheck(
            "repeat_sources_earlier",
            not earlier_errors,
            "every repeat_of is an integer in [1, destination_line)",
            {str(number): source for number, source in valid_repeats},
            tuple(earlier_errors),
        ),
        FeasibilityCheck(
            "repeat_syllable_compatibility",
            not syllable_errors,
            "a repeated line and its source have equal syllable counts",
            len(valid_repeats),
            tuple(syllable_errors),
        ),
        FeasibilityCheck(
            "repeat_stress_compatibility",
            not stress_errors,
            "explicit stress patterns on a repeat and its source are equal",
            len(valid_repeats),
            tuple(stress_errors),
        ),
        FeasibilityCheck(
            "repeat_rhyme_compatibility",
            not rhyme_errors,
            "explicit rhyme labels on a repeat and its source are equal",
            len(valid_repeats),
            tuple(rhyme_errors),
        ),
        FeasibilityCheck(
            "nontrivial_rhyme_groups",
            not rhyme_group_errors,
            "every non-null rhyme label occurs on at least two lines",
            {repr(label): count for label, count in sorted(
                rhyme_counts.items(), key=lambda item: repr(item[0])
            )},
            tuple(rhyme_group_errors),
        ),
        FeasibilityCheck(
            "bounded_line_count",
            1 <= line_count <= max_lines,
            {"minimum": 1, "maximum": max_lines},
            line_count,
            () if 1 <= line_count <= max_lines else (f"line count is {line_count}",),
        ),
        FeasibilityCheck(
            "bounded_stanza_count",
            1 <= len(raw_stanzas) <= max_stanzas,
            {"minimum": 1, "maximum": max_stanzas},
            len(raw_stanzas),
            ()
            if 1 <= len(raw_stanzas) <= max_stanzas
            else (f"stanza count is {len(raw_stanzas)}",),
        ),
        FeasibilityCheck(
            "bounded_syllables",
            not invalid_syllables,
            {"per_line": [1, max_syllables], "total_maximum": total_syllable_bound},
            {"per_line": syllable_values, "total": total_syllables},
            tuple(invalid_syllables),
        ),
        FeasibilityCheck(
            "no_constraint_contradictions",
            not no_contradiction_errors,
            "no earlier-source, syllable, stress, or rhyme repeat conflict",
            "none" if not no_contradiction_errors else "conflicts",
            tuple(no_contradiction_errors),
        ),
    )
    return FeasibilityReport(
        feasible=all(check.passed for check in checks),
        checks=checks,
        spec=parsed,
    )


def _numbered(line_specs: Sequence[LineSpec]) -> list[tuple[int, LineSpec]]:
    return list(enumerate(line_specs, 1))


def _flat_lines(spec: GenerativeFormSpec) -> list[LineSpec]:
    return [line for stanza in spec.stanzas for line in stanza.lines]


def _from_flat(
    spec: GenerativeFormSpec, lines: Sequence[LineSpec], lengths: Sequence[int], operation: str
) -> GenerativeFormSpec:
    stanzas = []
    offset = 0
    for length in lengths:
        stanzas.append(StanzaSpec(tuple(lines[offset : offset + length])))
        offset += length
    if offset != len(lines):
        raise ValueError("Stanza lengths do not consume all lines")
    return GenerativeFormSpec(
        name=f"{spec.name}~{operation}",
        description=spec.description,
        stanzas=tuple(stanzas),
    )


def _compatible_repeat(destination: LineSpec, source: LineSpec) -> bool:
    return (
        destination.syllables == source.syllables
        and (
            destination.stress is None
            or source.stress is None
            or destination.stress == source.stress
        )
        and (
            destination.rhyme is None
            or source.rhyme is None
            or destination.rhyme == source.rhyme
        )
    )


def _mutation_operations(
    spec: GenerativeFormSpec, *, max_lines: int, max_stanzas: int, max_syllables: int
) -> list[str]:
    lines = _flat_lines(spec)
    operations = ["syllable_shift"]
    if any(line.stress for line in lines):
        operations.append("stress_toggle")
    if sum(line.rhyme is not None for line in lines) >= 2:
        operations.append("rhyme_swap")
    if any(line.repeat_of is not None for line in lines):
        operations.append("repeat_remove")
    if any(
        destination.repeat_of is None
        and _compatible_repeat(destination, source)
        for number, destination in _numbered(lines)
        for source in lines[: number - 1]
    ):
        operations.append("repeat_add")
    if len(spec.stanzas) < max_stanzas and any(
        len(stanza.lines) >= 2 for stanza in spec.stanzas
    ):
        operations.append("stanza_split")
    if len(spec.stanzas) >= 2:
        operations.append("stanza_merge")
    if len(lines) < max_lines:
        operations.append("line_append_repeat")
    if any(len(stanza.lines) > 1 for stanza in spec.stanzas):
        operations.append("line_delete")
    return operations


def _apply_mutation(
    spec: GenerativeFormSpec,
    operation: str,
    rng: random.Random,
    *,
    max_syllables: int,
) -> GenerativeFormSpec:
    lines = _flat_lines(spec)
    lengths = spec.stanza_lengths

    if operation == "syllable_shift":
        choices = [
            (number, delta)
            for number, line in _numbered(lines)
            for delta in (-1, 1)
            if 1 <= line.syllables + delta <= max_syllables
        ]
        if not choices:
            raise ValueError("No syllable shift is available within the bounds")
        number, delta = rng.choice(choices)
        line = lines[number - 1]
        stress = line.stress
        if stress is not None:
            stress = stress[:-1] if delta < 0 else stress + ("-" if stress[-1] == "+" else "+")
        lines[number - 1] = replace(
            line, syllables=line.syllables + delta, stress=stress
        )

    elif operation == "stress_toggle":
        choices = [number for number, line in _numbered(lines) if line.stress]
        number = rng.choice(choices)
        line = lines[number - 1]
        assert line.stress is not None
        position = rng.randrange(len(line.stress))
        stress = (
            line.stress[:position]
            + ("+" if line.stress[position] == "-" else "-")
            + line.stress[position + 1 :]
        )
        lines[number - 1] = replace(line, stress=stress)

    elif operation == "rhyme_swap":
        choices = [
            (first, second)
            for first, left in _numbered(lines)
            for second, right in _numbered(lines)
            if first < second
            and left.rhyme is not None
            and right.rhyme is not None
            and left.rhyme != right.rhyme
        ]
        if not choices:
            raise ValueError("No distinct rhyme labels are available to swap")
        first, second = rng.choice(choices)
        left, right = lines[first - 1], lines[second - 1]
        lines[first - 1] = replace(left, rhyme=right.rhyme)
        lines[second - 1] = replace(right, rhyme=left.rhyme)

    elif operation == "repeat_remove":
        choices = [
            number for number, line in _numbered(lines) if line.repeat_of is not None
        ]
        number = rng.choice(choices)
        lines[number - 1] = replace(lines[number - 1], repeat_of=None)

    elif operation == "repeat_add":
        choices = [
            (number, source_number)
            for number, destination in _numbered(lines)
            if destination.repeat_of is None
            for source_number, source in _numbered(lines[: number - 1])
            if _compatible_repeat(destination, source)
        ]
        number, source_number = rng.choice(choices)
        lines[number - 1] = replace(lines[number - 1], repeat_of=source_number)

    elif operation == "stanza_split":
        choices = [
            (stanza_number, cut)
            for stanza_number, stanza in enumerate(spec.stanzas, 1)
            for cut in range(1, len(stanza.lines))
        ]
        stanza_number, cut = rng.choice(choices)
        stanza = spec.stanzas[stanza_number - 1]
        stanzas = list(spec.stanzas)
        stanzas[stanza_number - 1 : stanza_number] = [
            StanzaSpec(stanza.lines[:cut]),
            StanzaSpec(stanza.lines[cut:]),
        ]
        return GenerativeFormSpec(
            name=f"{spec.name}~{operation}",
            description=spec.description,
            stanzas=tuple(stanzas),
        )

    elif operation == "stanza_merge":
        index = rng.randrange(len(spec.stanzas) - 1)
        stanzas = list(spec.stanzas)
        merged = StanzaSpec(stanzas[index].lines + stanzas[index + 1].lines)
        stanzas[index : index + 2] = [merged]
        return GenerativeFormSpec(
            name=f"{spec.name}~{operation}",
            description=spec.description,
            stanzas=tuple(stanzas),
        )

    elif operation == "line_append_repeat":
        source_number = rng.randrange(1, len(lines) + 1)
        source = lines[source_number - 1]
        lines.append(replace(source, repeat_of=source_number))
        lengths = [*lengths[:-1], lengths[-1] + 1]

    elif operation == "line_delete":
        referenced = {line.repeat_of for line in lines if line.repeat_of is not None}
        rhyme_counts: dict[str, int] = {}
        for line in lines:
            if line.rhyme is not None:
                rhyme_counts[line.rhyme] = rhyme_counts.get(line.rhyme, 0) + 1
        stanza_for_line = [
            stanza_number
            for stanza_number, stanza in enumerate(spec.stanzas, 1)
            for _ in stanza.lines
        ]
        choices = [
            number
            for number, line in _numbered(lines)
            if number not in referenced
            and len(spec.stanzas[stanza_for_line[number - 1] - 1].lines) > 1
            and (line.rhyme is None or rhyme_counts[line.rhyme] != 2)
        ]
        if not choices:
            raise ValueError("No line can be deleted without creating a trivial group")
        number = rng.choice(choices)
        stanza_index = stanza_for_line[number - 1] - 1
        del lines[number - 1]
        remapped = []
        for line in lines:
            source = line.repeat_of
            if source is not None and source > number:
                source -= 1
            remapped.append(replace(line, repeat_of=source))
        lines = remapped
        lengths[stanza_index] -= 1

    else:  # pragma: no cover - internal operation registry guards this branch
        raise ValueError(f"Unknown mutation operation: {operation}")

    return _from_flat(spec, lines, lengths, operation)


def _mutate_with_operator(
    spec: GenerativeFormSpec,
    rng: random.Random,
    *,
    max_lines: int,
    max_stanzas: int,
    max_syllables: int,
) -> tuple[GenerativeFormSpec, str]:
    operations = _mutation_operations(
        spec,
        max_lines=max_lines,
        max_stanzas=max_stanzas,
        max_syllables=max_syllables,
    )
    # Some registered operations can have no valid choice after rhyme/repeat
    # details are considered.  Bounded retries preserve deterministic behavior.
    for operation in rng.sample(operations, len(operations)):
        try:
            child = _apply_mutation(
                spec, operation, rng, max_syllables=max_syllables
            )
        except ValueError:
            continue
        return child, f"mutation:{operation}"
    raise ValueError("No mutation is available within the configured bounds")


def mutate_spec(
    spec: GenerativeFormSpec,
    *,
    seed: int,
    max_lines: int = 24,
    max_stanzas: int = 6,
    max_syllables: int = 16,
) -> GenerativeFormSpec:
    """Apply one deterministic, seed-local structural mutation."""

    if not isinstance(spec, GenerativeFormSpec):
        raise TypeError("spec must be a GenerativeFormSpec")
    for name, bound in (
        ("max_lines", max_lines),
        ("max_stanzas", max_stanzas),
        ("max_syllables", max_syllables),
    ):
        if type(bound) is not int or bound < 1:
            raise ValueError(f"{name} must be a positive integer")
    return _mutate_with_operator(
        spec,
        random.Random(seed),
        max_lines=max_lines,
        max_stanzas=max_stanzas,
        max_syllables=max_syllables,
    )[0]


def _crossover_side(
    stanzas: Sequence[StanzaSpec], start: int, stop: int
) -> tuple[list[LineSpec], dict[int, int], int]:
    lines: list[LineSpec] = []
    mapping: dict[int, int] = {}
    old_number = 1
    for index, stanza in enumerate(stanzas):
        for line in stanza.lines:
            if start <= index < stop:
                lines.append(line)
                mapping[old_number] = len(lines)
            old_number += 1
    return lines, mapping, old_number - 1


def _remap_crossover_repeats(
    lines: Sequence[LineSpec], mapping: Mapping[int, int]
) -> list[LineSpec]:
    remapped = []
    for new_number, line in enumerate(lines, 1):
        source = mapping.get(line.repeat_of) if line.repeat_of is not None else None
        if source is not None and source >= new_number:
            source = None
        # References to omitted parent lines cannot be preserved.  Clearing only
        # those references keeps the resulting specification schema-valid.
        remapped.append(replace(line, repeat_of=source))
    return remapped


def crossover_specs(
    left: GenerativeFormSpec,
    right: GenerativeFormSpec,
    *,
    seed: int,
) -> GenerativeFormSpec:
    """One-point stanza crossover with local repeat-reference remapping.

    Both parents contribute at least one stanza.  Repeat references are retained
    only when their source from the same parent survives; omitted sources cause
    the repeat constraint (not the whole line) to be removed.
    """

    if not isinstance(left, GenerativeFormSpec) or not isinstance(
        right, GenerativeFormSpec
    ):
        raise TypeError("left and right must be GenerativeFormSpec values")
    rng = random.Random(seed)
    left_cut = rng.randint(1, len(left.stanzas))
    right_cut = rng.randint(0, len(right.stanzas) - 1)

    left_lines, left_map, _ = _crossover_side(left.stanzas, 0, left_cut)
    right_lines, right_map, _ = _crossover_side(
        right.stanzas, right_cut, len(right.stanzas)
    )
    left_lines = _remap_crossover_repeats(left_lines, left_map)
    right_lines = _remap_crossover_repeats(right_lines, right_map)

    output_stanzas = []
    offset = 0
    for stanza in left.stanzas[:left_cut]:
        length = len(stanza.lines)
        output_stanzas.append(StanzaSpec(tuple(left_lines[offset : offset + length])))
        offset += length
    offset = 0
    for stanza in right.stanzas[right_cut:]:
        length = len(stanza.lines)
        output_stanzas.append(StanzaSpec(tuple(right_lines[offset : offset + length])))
        offset += length
    return GenerativeFormSpec(
        name=f"{left.name}+{right.name}~crossover",
        description="Specification-only one-point stanza crossover.",
        stanzas=tuple(output_stanzas),
    )


def _bounded(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def structural_score(spec: GenerativeFormSpec) -> dict[str, float]:
    """Return non-subjective complexity/coherence components and their mean.

    Every component is in [0, 1].  The total is an unweighted arithmetic mean;
    it expresses only this module's fixed structural ranking preference.
    """

    lines = _flat_lines(spec)
    count = len(lines)
    syllables = [line.syllables for line in lines]
    lengths = spec.stanza_lengths
    mean_syllables = statistics.fmean(syllables)
    syllable_cv = (
        statistics.pstdev(syllables) / mean_syllables if mean_syllables else 0.0
    )
    stanza_regularity = 1.0 - (max(lengths) - min(lengths)) / max(lengths)
    components = {
        "complexity.line_count": _bounded(count / 32),
        "complexity.stanza_count": _bounded(len(spec.stanzas) / 8),
        "complexity.syllable_variation": _bounded(syllable_cv),
        "complexity.unique_syllable_counts": _bounded(len(set(syllables)) / count),
        "complexity.rhyme_group_count": _bounded(
            len(spec.rhyme_groups) / max(1, count // 2)
        ),
        "complexity.repeat_density": _bounded(
            sum(line.repeat_of is not None for line in lines) / count
        ),
        "coherence.stanza_regularity": _bounded(stanza_regularity),
        "coherence.syllable_regularity": _bounded(1.0 - syllable_cv),
        "coherence.stress_coverage": _bounded(
            sum(line.stress is not None for line in lines) / count
        ),
        "coherence.rhyme_coverage": _bounded(
            sum(line.rhyme is not None for line in lines) / count
        ),
    }
    return {**components, "total": statistics.fmean(components.values())}


def _aggregate_features(spec: GenerativeFormSpec) -> tuple[float, ...]:
    lines = _flat_lines(spec)
    count = len(lines)
    syllables = [line.syllables for line in lines]
    lengths = spec.stanza_lengths
    return (
        _bounded(count / 32),
        _bounded(len(spec.stanzas) / 8),
        _bounded(statistics.fmean(syllables) / 24),
        _bounded(statistics.pstdev(syllables) / 24),
        _bounded(statistics.fmean(lengths) / 32),
        _bounded(statistics.pstdev(lengths) / 32),
        _bounded(len(set(syllables)) / count),
        _bounded(len({line.stress for line in lines if line.stress}) / count),
        _bounded(len(spec.rhyme_groups) / count),
        _bounded(sum(line.stress is not None for line in lines) / count),
        _bounded(sum(line.rhyme is not None for line in lines) / count),
        _bounded(sum(line.repeat_of is not None for line in lines) / count),
    )


def _substitution_cost(left: Any, right: Any, scale: float = 1.0) -> float:
    if isinstance(left, int) and isinstance(right, int):
        return _bounded(abs(left - right) / scale)
    return float(left != right)


def _edit_distance(left: Sequence[Any], right: Sequence[Any], scale: float = 1.0) -> float:
    """Normalized Levenshtein distance with fractional numeric substitutions."""

    if not left and not right:
        return 0.0
    previous = [float(index) for index in range(len(right) + 1)]
    for i, left_item in enumerate(left, 1):
        current = [float(i)]
        for j, right_item in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1.0,
                    previous[j] + 1.0,
                    previous[j - 1]
                    + _substitution_cost(left_item, right_item, scale),
                )
            )
        previous = current
    return _bounded(previous[-1] / max(len(left), len(right)))


def _rhyme_tokens(spec: GenerativeFormSpec) -> list[str | None]:
    canonical: dict[str, str] = {}
    tokens = []
    for line in _flat_lines(spec):
        label = line.rhyme
        if label is not None and label not in canonical:
            canonical[label] = f"r{len(canonical)}"
        tokens.append(canonical.get(label) if label is not None else None)
    return tokens


def structural_distance(left: GenerativeFormSpec, right: GenerativeFormSpec) -> float:
    """Return a symmetric [0, 1] distance over aggregate and sequence features."""

    if left == right:
        return 0.0
    aggregate = math.sqrt(
        statistics.fmean(
            (a - b) ** 2
            for a, b in zip(
                _aggregate_features(left), _aggregate_features(right), strict=True
            )
        )
    )
    left_lines, right_lines = _flat_lines(left), _flat_lines(right)
    repeat_tokens_left = [
        None if line.repeat_of is None else number - line.repeat_of
        for number, line in enumerate(left_lines, 1)
    ]
    repeat_tokens_right = [
        None if line.repeat_of is None else number - line.repeat_of
        for number, line in enumerate(right_lines, 1)
    ]
    distances = (
        aggregate,
        _edit_distance(left.stanza_lengths, right.stanza_lengths, scale=32),
        _edit_distance(
            [line.syllables for line in left_lines],
            [line.syllables for line in right_lines],
            scale=24,
        ),
        _edit_distance(
            [line.stress for line in left_lines],
            [line.stress for line in right_lines],
        ),
        _edit_distance(_rhyme_tokens(left), _rhyme_tokens(right)),
        _edit_distance(repeat_tokens_left, repeat_tokens_right),
    )
    return _bounded(statistics.fmean(distances))


def _finite_components(
    values: Mapping[str, float], *, source: str
) -> dict[str, float]:
    if "total" not in values:
        raise ValueError(f"{source} score must contain a total")
    components: dict[str, float] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{source} score component names must be nonempty strings")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"{source} score components must be finite")
        components[key] = converted
    return components


@dataclass(frozen=True, slots=True)
class Candidate:
    """A feasible, scored specification and all shortlist provenance."""

    spec: GenerativeFormSpec
    candidate_hash: str
    feasibility: FeasibilityReport
    score: float
    score_components: dict[str, float]
    lineage: dict[str, Any]
    novelty: dict[str, Any]
    scorer: str

    def to_dict(self, *, selected_rank: int | None = None) -> dict[str, Any]:
        record = {
            "candidate_hash": self.candidate_hash,
            "spec": self.spec.to_dict(),
            "feasibility": self.feasibility.to_dict(),
            "score": self.score,
            "score_components": dict(self.score_components),
            "scorer": self.scorer,
            "lineage": dict(self.lineage),
            "novelty": dict(self.novelty),
        }
        if selected_rank is not None:
            record["selected_rank"] = selected_rank
        return record


def _novelty(
    spec: GenerativeFormSpec, known_specs: Sequence[GenerativeFormSpec]
) -> dict[str, Any]:
    distances = {
        candidate_hash(parent): structural_distance(spec, parent)
        for parent in known_specs
    }
    if not distances:
        return {
            "value": 1.0,
            "nearest_known_parent_hash": None,
            "known_parent_distances": {},
        }
    nearest = min(distances, key=lambda digest: (distances[digest], digest))
    return {
        "value": distances[nearest],
        "nearest_known_parent_hash": nearest,
        "known_parent_distances": distances,
    }


def _score_feasible(
    spec: GenerativeFormSpec,
    report: FeasibilityReport,
    *,
    known_specs: Sequence[GenerativeFormSpec],
    lineage: dict[str, Any],
    config: ProposerConfig,
    objective_scorer: ObjectiveScorer | None,
) -> Candidate:
    structural = _finite_components(structural_score(spec), source="structural")
    components = {f"structural.{key}": value for key, value in structural.items()}
    weighted_total = config.structural_weight * structural["total"]
    total_weight = config.structural_weight
    scorer_name = "deterministic_structural"
    if objective_scorer is not None:
        objective = _finite_components(
            objective_scorer.score(spec, report), source="objective"
        )
        components.update({f"objective.{key}": value for key, value in objective.items()})
        weighted_total += config.objective_weight * objective["total"]
        total_weight += config.objective_weight
        scorer_name = "deterministic_structural_plus_objective_hook"
    if total_weight <= 0.0:
        raise ValueError("At least one active scoring weight must be positive")
    return Candidate(
        spec=spec,
        candidate_hash=candidate_hash(spec),
        feasibility=report,
        score=weighted_total / total_weight,
        score_components=components,
        lineage=lineage,
        novelty=_novelty(spec, known_specs),
        scorer=scorer_name,
    )


def evaluate_candidate(
    value: GenerativeFormSpec | Mapping[str, Any],
    *,
    known_specs: Sequence[GenerativeFormSpec] = (),
    lineage: Mapping[str, Any] | None = None,
    config: ProposerConfig | None = None,
    objective_scorer: ObjectiveScorer | None = None,
) -> Candidate:
    """Reject infeasible input before invoking any scoring hook."""

    config = config or ProposerConfig()
    report = assess_feasibility(
        value,
        max_lines=config.max_lines,
        max_stanzas=config.max_stanzas,
        max_syllables=config.max_syllables,
    )
    if not report.feasible or report.spec is None:
        raise InfeasibleCandidateError(report)
    return _score_feasible(
        report.spec,
        report,
        known_specs=known_specs,
        lineage=dict(
            lineage
            or {
                "generation": 0,
                "operator": "direct_evaluation",
                "parents": [],
                "parent_names": [],
            }
        ),
        config=config,
        objective_scorer=objective_scorer,
    )


def rank_diverse(
    candidates: Iterable[Candidate],
    *,
    shortlist_size: int,
    diversity_weight: float = 0.45,
) -> list[dict[str, Any]]:
    """Greedily maximize score plus max-min structural novelty/diversity.

    At the first step diversity is distance from the nearest known parent.  At
    later steps it is the minimum of that novelty and distance to every already
    selected candidate.  Hash order is the final deterministic tie-breaker.
    """

    if type(shortlist_size) is not int or shortlist_size < 1:
        raise ValueError("shortlist_size must be a positive integer")
    if not math.isfinite(diversity_weight) or not 0.0 <= diversity_weight <= 1.0:
        raise ValueError("diversity_weight must be between zero and one")
    candidate_list = list(candidates)
    remaining = {candidate.candidate_hash: candidate for candidate in candidate_list}
    if len(remaining) != len(candidate_list):
        raise ValueError("Candidate hashes must be unique")
    for candidate in remaining.values():
        if not candidate.feasibility.feasible:
            raise ValueError("Infeasible candidates cannot be ranked")

    selected: list[Candidate] = []
    output: list[dict[str, Any]] = []
    while remaining and len(selected) < shortlist_size:
        ranked = []
        for digest, candidate in remaining.items():
            distances = [
                structural_distance(candidate.spec, other.spec) for other in selected
            ]
            diversity = min(
                [float(candidate.novelty["value"]), *distances]
            )
            combined = (
                (1.0 - diversity_weight) * candidate.score
                + diversity_weight * diversity
            )
            ranked.append(
                (-combined, -candidate.score, -diversity, digest, candidate, diversity, combined)
            )
        *_, digest, candidate, diversity, combined = min(
            ranked, key=lambda item: item[:4]
        )
        record = candidate.to_dict(selected_rank=len(selected) + 1)
        record["selection"] = {
            "diversity_at_selection": diversity,
            "combined_score": combined,
            "diversity_weight": diversity_weight,
        }
        output.append(record)
        selected.append(candidate)
        del remaining[digest]
    return output


def _proposal_seed(seed: int, generation: int, index: int) -> int:
    digest = hashlib.sha256(f"{seed}:{generation}:{index}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def _population_order(spec: GenerativeFormSpec, digest: str) -> tuple[Any, ...]:
    return (-structural_score(spec)["total"], spec.name, digest)


def propose_shortlist(
    known_specs: Iterable[GenerativeFormSpec] | None = None,
    *,
    config: ProposerConfig | None = None,
    objective_scorer: ObjectiveScorer | None = None,
) -> dict[str, Any]:
    """Run bounded mutation/crossover search and return a complete shortlist."""

    config = config or ProposerConfig()
    parents = list(GENERATIVE_SPECS.values()) if known_specs is None else list(known_specs)
    if not parents:
        raise ValueError("At least one known parent specification is required")
    if any(not isinstance(spec, GenerativeFormSpec) for spec in parents):
        raise TypeError("known_specs must contain only GenerativeFormSpec values")
    parents = sorted(parents, key=lambda spec: (spec.name, candidate_hash(spec)))
    for parent in parents:
        report = assess_feasibility(
            parent,
            max_lines=config.max_lines,
            max_stanzas=config.max_stanzas,
            max_syllables=config.max_syllables,
        )
        if not report.feasible:
            raise ValueError(
                f"Known parent {parent.name!r} is infeasible: {report.failed_checks}"
            )

    known_hashes = {candidate_hash(parent) for parent in parents}
    if len(known_hashes) != len(parents):
        raise ValueError("Known parent specifications must have unique hashes")
    population = sorted(
        ((parent, candidate_hash(parent)) for parent in parents),
        key=lambda item: _population_order(*item),
    )[: config.population_size]
    seen = set(known_hashes)
    archive: dict[str, Candidate] = {}
    rejections: list[dict[str, Any]] = []
    generation_records = []

    for generation in range(1, config.generations + 1):
        feasible_count = 0
        rejected_count = 0
        duplicate_count = 0
        offspring_population: list[tuple[GenerativeFormSpec, str]] = []
        for index in range(config.population_size):
            rng = random.Random(_proposal_seed(config.seed, generation, index))
            choices = sorted(population, key=lambda item: item[1])
            left, left_hash = rng.choice(choices)
            selected_parents = [(left, left_hash)]
            use_crossover = (
                len(choices) > 1 and rng.random() < config.crossover_probability
            )
            if use_crossover:
                right, right_hash = rng.choice(
                    [item for item in choices if item[1] != left_hash]
                )
                selected_parents.append((right, right_hash))
                child = crossover_specs(left, right, seed=rng.randrange(2**63))
                operator = "crossover:stanza_one_point"
            else:
                child, operator = _mutate_with_operator(
                    left,
                    rng,
                    max_lines=config.max_lines,
                    max_stanzas=config.max_stanzas,
                    max_syllables=config.max_syllables,
                )
            digest = candidate_hash(child)
            lineage = {
                "generation": generation,
                "operator": operator,
                "parents": [parent_hash for _, parent_hash in selected_parents],
                "parent_names": [parent.name for parent, _ in selected_parents],
            }
            if digest in seen:
                duplicate_count += 1
                continue
            seen.add(digest)
            report = assess_feasibility(
                child,
                max_lines=config.max_lines,
                max_stanzas=config.max_stanzas,
                max_syllables=config.max_syllables,
            )
            if not report.feasible or report.spec is None:
                rejected_count += 1
                rejections.append(
                    {
                        "candidate_hash": digest,
                        "spec": child.to_dict(),
                        "lineage": lineage,
                        "feasibility": report.to_dict(),
                        "rejected_before_scoring": True,
                    }
                )
                continue
            candidate = _score_feasible(
                child,
                report,
                known_specs=parents,
                lineage=lineage,
                config=config,
                objective_scorer=objective_scorer,
            )
            archive[digest] = candidate
            offspring_population.append((child, digest))
            feasible_count += 1

        population = sorted(
            [*population, *offspring_population],
            key=lambda item: _population_order(*item),
        )[: config.population_size]
        generation_records.append(
            {
                "generation": generation,
                "proposal_attempts": config.population_size,
                "feasible": feasible_count,
                "rejected_before_scoring": rejected_count,
                "duplicates": duplicate_count,
                "population_hashes": [digest for _, digest in population],
            }
        )

    shortlist = rank_diverse(
        archive.values(),
        shortlist_size=config.shortlist_size,
        diversity_weight=config.diversity_weight,
    )
    return {
        "m5": {
            "status": "shortlist_ready" if shortlist else "empty",
            "mode": "specification_only",
            "poem_realization": False,
            "skeleton_instantiation": False,
            "m4_model_scoring": "unavailable_data_gate_blocked",
            "feasibility_scope": _EVIDENCE_SCOPE,
            "structural_score_is_trained_model_score": False,
        },
        "config": config.to_dict(),
        "known_parents": [
            {"candidate_hash": candidate_hash(parent), "spec": parent.to_dict()}
            for parent in parents
        ],
        "counts": {
            "unique_feasible_candidates": len(archive),
            "rejected_before_scoring": len(rejections),
            "selected": len(shortlist),
        },
        "generations": generation_records,
        "rejections": rejections,
        "shortlist": shortlist,
    }


def write_shortlist(result: Mapping[str, Any], path: str | Path) -> Path:
    """Write a complete shortlist result as deterministic, strict JSON."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return output


def run_m5_config(
    path: str | Path,
    *,
    known_specs: Iterable[GenerativeFormSpec] | None = None,
    objective_scorer: ObjectiveScorer | None = None,
) -> dict[str, Any]:
    """Run a JSON configuration, optionally writing its configured output path."""

    config = ProposerConfig.from_json(path)
    result = propose_shortlist(
        known_specs, config=config, objective_scorer=objective_scorer
    )
    if config.output_path:
        write_shortlist(result, config.output_path)
    return result
