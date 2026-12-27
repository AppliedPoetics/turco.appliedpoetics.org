"""Generative form-spec language and independent structural checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from form_model.form_specs import ConstraintResult, FormMatch
from form_model.models import FormRecord

GENERATIVE_SCHEMA_VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class LineSpec:
    syllables: int
    stress: str | None = None
    rhyme: str | None = None
    repeat_of: int | None = None

    def __post_init__(self) -> None:
        if self.syllables < 1:
            raise ValueError("Line syllable count must be positive")
        if self.stress is not None:
            if set(self.stress) - {"-", "+"} or len(self.stress) != self.syllables:
                raise ValueError(
                    "Stress pattern must contain only -/+ and match syllables"
                )
        if self.rhyme is not None and not self.rhyme:
            raise ValueError("Rhyme labels cannot be empty")
        if self.repeat_of is not None and self.repeat_of < 1:
            raise ValueError("repeat_of uses one-based global line numbers")


@dataclass(frozen=True, slots=True)
class StanzaSpec:
    lines: tuple[LineSpec, ...]

    def __post_init__(self) -> None:
        if not self.lines:
            raise ValueError("A stanza requires at least one line")


@dataclass(frozen=True, slots=True)
class GenerativeFormSpec:
    name: str
    stanzas: tuple[StanzaSpec, ...]
    description: str = ""
    schema_version: str = field(default=GENERATIVE_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A generative form requires a name")
        if not self.stanzas:
            raise ValueError("A generative form requires at least one stanza")
        for number, line in self.numbered_lines:
            if line.repeat_of is not None and line.repeat_of >= number:
                raise ValueError(
                    f"Line {number} repeats line {line.repeat_of}; "
                    "sources must be earlier"
                )

    @property
    def numbered_lines(self) -> list[tuple[int, LineSpec]]:
        return [
            (number, line)
            for number, line in enumerate(
                (line for stanza in self.stanzas for line in stanza.lines), 1
            )
        ]

    @property
    def line_count(self) -> int:
        return sum(len(stanza.lines) for stanza in self.stanzas)

    @property
    def stanza_lengths(self) -> list[int]:
        return [len(stanza.lines) for stanza in self.stanzas]

    @property
    def rhyme_groups(self) -> set[str]:
        return {line.rhyme for _, line in self.numbered_lines if line.rhyme is not None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "stanzas": [
                {
                    "lines": [
                        {
                            "syllables": line.syllables,
                            **(
                                {"stress": line.stress}
                                if line.stress is not None
                                else {}
                            ),
                            **({"rhyme": line.rhyme} if line.rhyme is not None else {}),
                            **(
                                {"repeat_of": line.repeat_of}
                                if line.repeat_of is not None
                                else {}
                            ),
                        }
                        for line in stanza.lines
                    ]
                }
                for stanza in self.stanzas
            ],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GenerativeFormSpec":
        if value.get("schema_version") != GENERATIVE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATIVE_SCHEMA_VERSION}")
        return cls(
            name=value["name"],
            description=value.get("description", ""),
            stanzas=tuple(
                StanzaSpec(
                    tuple(
                        LineSpec(
                            syllables=line["syllables"],
                            stress=line.get("stress"),
                            rhyme=line.get("rhyme"),
                            repeat_of=line.get("repeat_of"),
                        )
                        for line in stanza["lines"]
                    )
                )
                for stanza in value["stanzas"]
            ),
        )


def evaluate_generative_form(record: FormRecord, spec: GenerativeFormSpec) -> FormMatch:
    """Check a form record against the exact generative constraints."""
    constraints: list[ConstraintResult] = []
    structure = record.poem_structure

    def add(name: str, expected: Any, observed: Any, passed: bool | None) -> None:
        constraints.append(
            ConstraintResult(
                name,
                expected,
                observed,
                "unknown" if passed is None else "pass" if passed else "fail",
            )
        )

    add(
        "line_count",
        spec.line_count,
        len(record.lines),
        len(record.lines) == spec.line_count,
    )
    add(
        "stanza_lengths",
        spec.stanza_lengths,
        structure.stanza_lengths if structure else None,
        structure.stanza_lengths == spec.stanza_lengths if structure else None,
    )
    for number, line_spec in spec.numbered_lines:
        line = record.lines[number - 1] if number <= len(record.lines) else None
        add(
            f"line_{number}_syllables",
            line_spec.syllables,
            line.syllable_count if line else None,
            line.syllable_count == line_spec.syllables if line and structure else None,
        )
        if line_spec.stress is not None:
            observed = line.meter.stress if line and line.meter else None
            add(
                f"line_{number}_stress",
                line_spec.stress,
                observed,
                observed == line_spec.stress if observed else None,
            )

    global_groups = structure.global_rhyme_groups if structure else []
    expected_rhyme = {
        label: sorted(
            number for number, line in spec.numbered_lines if line.rhyme == label
        )
        for label in spec.rhyme_groups
    }
    if expected_rhyme:
        observed_rhyme = {
            label: sorted(
                {
                    global_groups[number - 1]
                    for number in numbers
                    if number <= len(global_groups)
                }
            )
            if global_groups
            else None
            for label, numbers in expected_rhyme.items()
        }
        compatible = bool(global_groups) and len(record.lines) == spec.line_count
        if compatible:
            predicted_labels = list(observed_rhyme.values())
            compatible = all(len(groups) == 1 for groups in predicted_labels)
            flattened = [groups[0] for groups in predicted_labels if len(groups) == 1]
            compatible = compatible and len(flattened) == len(set(flattened))
        add(
            "rhyme_groups",
            expected_rhyme,
            observed_rhyme,
            compatible if global_groups else None,
        )

    repeated = structure.repeated_lines if structure else []
    repeat_map: dict[int, set[int]] = {}
    for item in repeated:
        lines = set(item["lines"])
        for number in lines:
            repeat_map.setdefault(number, set()).update(lines - {number})
    for number, line_spec in spec.numbered_lines:
        if line_spec.repeat_of is None:
            continue
        observed = sorted(repeat_map.get(number, set()))
        add(
            f"line_{number}_repeats",
            line_spec.repeat_of,
            observed,
            line_spec.repeat_of in repeat_map.get(number, set()) if structure else None,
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


def quatrain(
    *,
    name: str,
    syllables: int = 10,
    stress: str | None = "-+-+-+-+-+",
    refrain: bool = False,
) -> GenerativeFormSpec:
    """Create small deterministic fixtures for realizer validation."""
    if stress is not None and len(stress) != syllables:
        raise ValueError("The quatrain stress pattern must match its syllable count")
    first = StanzaSpec(
        tuple(LineSpec(syllables, stress, rhyme) for rhyme in ("a", "b", "a", "b"))
    )
    if not refrain:
        return GenerativeFormSpec(name, (first,), "Four-line realizer fixture")
    second = StanzaSpec(
        (
            LineSpec(syllables, stress, "a", repeat_of=1),
            LineSpec(syllables, stress, "b"),
            LineSpec(syllables, stress, "a", repeat_of=3),
            LineSpec(syllables, stress, "b"),
        )
    )
    return GenerativeFormSpec(name, (first, second), "Two-stanza refrain fixture")


RHYMED_QUATRAIN = quatrain(name="rhymed_quatrain", stress=None)
IAMBIC_QUATRAIN = quatrain(name="iambic_quatrain")
REFRAIN_OCTAVE = quatrain(name="refrain_octave", stress=None, refrain=True)
GENERATIVE_SPECS = {
    spec.name: spec for spec in (RHYMED_QUATRAIN, IAMBIC_QUATRAIN, REFRAIN_OCTAVE)
}
