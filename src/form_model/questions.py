"""Typed question generation with deterministic soft target distributions."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from form_model.grammar import GenerativeFormSpec, evaluate_generative_form
from form_model.models import FormRecord
from form_model.realizer import RealizedPoem
from form_model.rhyme import canonical_groups, groups_to_scheme

QuestionType = Literal["noul", "choice", "score"]


@dataclass(frozen=True, slots=True)
class QuestionOption:
    identifier: str
    text: str
    criteria: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.identifier, "text": self.text, "criteria": self.criteria}


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    type: QuestionType
    text: str
    options: tuple[QuestionOption, ...]
    criteria: dict[str, Any] = field(default_factory=dict)
    depends_on: None = None

    def __post_init__(self) -> None:
        if self.type not in {"noul", "choice", "score"}:
            raise ValueError(f"Unsupported question type: {self.type}")
        if not self.options:
            raise ValueError("A question requires at least one option")
        if self.depends_on is not None:
            raise ValueError("Dependent questions require a separate request")

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "type": self.type,
            "text": self.text,
            "options": [option.to_dict() for option in self.options],
            "criteria": self.criteria,
            "depends_on": self.depends_on,
        }


@dataclass(frozen=True, slots=True)
class QuestionTriple:
    poem_text: str
    question: Question
    target: dict[str, float]
    source: dict[str, Any]

    def __post_init__(self) -> None:
        identifiers = [option.identifier for option in self.question.options]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Question option IDs must be unique")
        if set(self.target) - set(identifiers):
            raise ValueError("Target refers to an unknown option")
        if not self.target:
            raise ValueError("A target distribution requires at least one option")
        if any(not math.isfinite(value) or value < 0 for value in self.target.values()):
            raise ValueError("Target probabilities must be finite and non-negative")
        total = sum(self.target.values())
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"Target probabilities must sum to one, got {total}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "poem": self.poem_text,
            "question": self.question.to_dict(),
            "target": self.target,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QuestionTriple":
        question = value["question"]
        return cls(
            poem_text=value["poem"],
            question=Question(
                key=question["key"],
                type=question["type"],
                text=question["text"],
                options=tuple(
                    QuestionOption(option["id"], option["text"], option["criteria"])
                    for option in question["options"]
                ),
                criteria=question.get("criteria", {}),
                depends_on=question.get("depends_on"),
            ),
            target={
                key: float(probability) for key, probability in value["target"].items()
            },
            source=value.get("source", {}),
        )


def _rng(*parts: object) -> random.Random:
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _expected_schemes(spec: GenerativeFormSpec) -> list[str]:
    schemes = []
    for stanza in spec.stanzas:
        labels = [line.rhyme for line in stanza.lines]
        if any(label is None for label in labels):
            return []
        schemes.append(groups_to_scheme(canonical_groups(labels)))
    return schemes


def _scheme_id(scheme: str) -> str:
    return "scheme_" + scheme.replace("/", "_").replace("|", "_")


def _distractors(scheme: str) -> list[str]:
    variants = ["aabb", "abcb", "abba", "aaaa", "abab", "aabc"]
    stanzas = scheme.split("/")
    if len(stanzas[0]) != 4:
        return []
    output = []
    for variant in variants:
        candidate = "/".join([variant, *stanzas[1:]])
        if candidate != scheme:
            output.append(candidate)
    return output


class QuestionGenerator:
    """Generate independent noul, choice, and score questions for M1 instances."""

    def generate(
        self,
        poem: RealizedPoem,
        record: FormRecord,
        *,
        kind: str = "positive",
        mutation: dict[str, Any] | None = None,
    ) -> list[QuestionTriple]:
        spec = poem.spec
        evaluated = evaluate_generative_form(record, spec)
        statuses = {
            constraint.name: constraint.status for constraint in evaluated.constraints
        }
        source = {
            "spec": spec.name,
            "seed": poem.seed,
            "kind": kind,
            "mutation": mutation,
        }
        triples: list[QuestionTriple] = []

        def add_noul(
            key: str,
            text_options: list[str],
            status: str,
            criteria: dict[str, Any],
        ) -> None:
            if status == "unknown":
                return
            options = (
                QuestionOption("true", "True", "The statement is correct."),
                QuestionOption("false", "False", "The statement is not correct."),
            )
            options = tuple(
                _rng(key, poem.seed, "options").sample(options, len(options))
            )
            target_id = "true" if status == "pass" else "false"
            text = _rng(key, poem.seed, "paraphrase").choice(text_options)
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(key, "noul", text, options, criteria),
                    {target_id: 1.0},
                    source,
                )
            )

        for number, line in spec.numbered_lines:
            add_noul(
                f"line_{number}_syllables",
                [
                    f"Does line {number} contain exactly {line.syllables} syllables?",
                    f"Is the syllable count of line {number} "
                    f"equal to {line.syllables}?",
                    f"Does line {number} have {line.syllables} syllables?",
                ],
                statuses[f"line_{number}_syllables"],
                {"rule": "syllable_count", "line": number, "expected": line.syllables},
            )
            if line.stress is not None:
                add_noul(
                    f"line_{number}_stress",
                    [
                        f"Does line {number} scan as {line.stress}?",
                        f"Is line {number} realized with the stress pattern "
                        f"{line.stress}?",
                        f"Does line {number} follow the metrical pattern "
                        f"{line.stress}?",
                    ],
                    statuses[f"line_{number}_stress"],
                    {"rule": "stress_pattern", "line": number, "expected": line.stress},
                )
            if line.repeat_of is not None:
                add_noul(
                    f"line_{number}_repeats",
                    [
                        f"Does line {number} repeat line {line.repeat_of} exactly?",
                        f"Is line {number} an exact repetition of "
                        f"line {line.repeat_of}?",
                        f"Does the text of line {number} match line {line.repeat_of}?",
                    ],
                    statuses[f"line_{number}_repeats"],
                    {
                        "rule": "whole_line_repetition",
                        "line": number,
                        "source_line": line.repeat_of,
                    },
                )

        expected = _expected_schemes(spec)
        actual = [stanza.rhyme_scheme for stanza in record.stanzas]
        if expected and actual and all(actual):
            actual_joined = "/".join(actual)
            expected_joined = "/".join(expected)
            schemes = [actual_joined]
            if expected_joined != actual_joined:
                schemes.append(expected_joined)
            for scheme in list(schemes):
                schemes.extend(_distractors(scheme))
            schemes = list(dict.fromkeys(schemes))[:6]
            options = tuple(
                QuestionOption(
                    _scheme_id(scheme),
                    scheme,
                    "Letters name rhyme groups; slashes separate stanzas.",
                )
                for scheme in schemes
            )
            options = tuple(
                _rng("rhyme_scheme", poem.seed, "options").sample(options, len(options))
            )
            text = _rng("rhyme_scheme", poem.seed, "paraphrase").choice(
                [
                    "Which rhyme scheme best describes the poem?",
                    "Select the poem's stanza rhyme pattern.",
                    "Which of these rhyme schemes is present?",
                ]
            )
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        "rhyme_scheme",
                        "choice",
                        text,
                        options,
                        {"rule": "stanza_rhyme_scheme", "expected": expected_joined},
                    ),
                    {_scheme_id(actual_joined): 1.0},
                    source,
                )
            )

        stress_statuses = [
            statuses[f"line_{number}_stress"]
            for number, line in spec.numbered_lines
            if line.stress is not None
        ]
        if stress_statuses and "unknown" not in stress_statuses:
            ratio = stress_statuses.count("pass") / len(stress_statuses)
            position = 1 + 4 * ratio
            lower = math.floor(position)
            upper = math.ceil(position)
            target = {}
            if lower == upper:
                target[f"level_{lower}"] = 1.0
            else:
                target[f"level_{lower}"] = upper - position
                target[f"level_{upper}"] = position - lower
            anchors = {
                1: "No consistent metrical pattern",
                2: "Large deviations from the stated pattern",
                3: "A mixed but recognizable pattern",
                4: "Mostly consistent with isolated deviations",
                5: "Exact or near-exact consistency",
            }
            options = tuple(
                QuestionOption(f"level_{level}", str(level), anchors[level])
                for level in range(1, 6)
            )
            text = _rng("meter_regularity", poem.seed, "paraphrase").choice(
                [
                    "How regular is the poem's meter?",
                    "How closely does the poem follow its stated metrical pattern?",
                    "Rate the metrical regularity of this poem.",
                ]
            )
            triples.append(
                QuestionTriple(
                    record.text,
                    Question(
                        "meter_regularity",
                        "score",
                        text,
                        options,
                        {"rule": "fraction_of_matching_stress_lines", "ratio": ratio},
                    ),
                    target,
                    source,
                )
            )
        return triples
