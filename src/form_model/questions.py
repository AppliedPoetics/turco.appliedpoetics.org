"""Typed question generation with deterministic soft target distributions."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from form_model.form_specs import ConstraintResult, FormSpec, evaluate_named_forms
from form_model.grammar import GenerativeFormSpec, evaluate_generative_form
from form_model.models import FormRecord
from form_model.realizer import RealizedPoem
from form_model.registry import named_form_names, named_form_spec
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


def _english_list(values: Iterable[object]) -> str:
    items = [str(value) for value in values]
    if len(items) < 2:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _form_criteria(spec: FormSpec) -> str:
    definition = json.dumps(asdict(spec), sort_keys=True)
    return f"The poem must satisfy every constraint in this specification: {definition}"


def named_form_choice_question(
    seed: int = 0, names: Iterable[str] | None = None
) -> Question:
    """Build the named-form choice interface without producing a label."""
    names = named_form_names() if names is None else tuple(names)
    unknown = sorted(set(names) - set(named_form_names()))
    if unknown:
        raise ValueError(f"Unknown form specifications: {', '.join(unknown)}")
    if not names:
        raise ValueError("Named-form choice requires at least one form")
    options = tuple(
        QuestionOption(
            f"form_{name}",
            name.replace("_", " "),
            _form_criteria(named_form_spec(name)),
        )
        for name in names
    ) + (
        QuestionOption(
            "none",
            "None of these forms",
            "The poem does not fully match any other supplied form.",
        ),
    )
    options = tuple(_rng("named_form", seed, "options").sample(options, len(options)))
    text = _rng("named_form", seed, "paraphrase").choice(
        [
            "Which of these forms best describes the poem?",
            "What form does this poem follow?",
            "Can you identify this poem's form from these choices?",
        ]
    )
    return Question(
        "named_form",
        "choice",
        text,
        options,
        {"rule": "named_form_choice", "forms": list(names)},
    )


def _constraint_questions(form: str, constraint: ConstraintResult) -> list[str]:
    """Describe expected structure without exposing the observed result."""
    name = constraint.name
    expected = constraint.expected
    if name == "line_count":
        return [
            f"Does the poem contain exactly {expected} lines?",
            f"Is the poem {expected} lines long?",
        ]
    if name == "stanza_lengths":
        lengths = _english_list(expected)
        return [
            f"Do the stanzas contain {lengths} lines, in that order?",
            f"Is the poem arranged into stanzas of {lengths} lines respectively?",
        ]
    if name == "global_rhyme_group_count":
        return [
            f"Does the poem use exactly {expected} rhyme groups across the whole poem?",
            f"Are there precisely {expected} poem-wide rhyme groups?",
        ]
    if name.startswith("refrain_line_"):
        source = name.removeprefix("refrain_line_")
        destinations = list(expected)
        if len(destinations) == 1:
            return [
                f"Does line {destinations[0]} repeat line {source} exactly?",
                f"Is line {source} repeated verbatim at line {destinations[0]}?",
            ]
        return [
            (
                f"Is line {source} repeated verbatim at lines "
                f"{_english_list(destinations)}?"
            ),
            (
                f"Does line {source} return exactly at lines "
                f"{_english_list(destinations)}?"
            ),
        ]
    if name.startswith("repeated_end_line_"):
        source = name.removeprefix("repeated_end_line_")
        destinations = list(expected)
        if len(destinations) == 1:
            return [
                f"Does line {destinations[0]} end with the same word as line {source}?",
                f"Do lines {source} and {destinations[0]} share their final word?",
            ]
        return [
            (
                f"Do lines {_english_list(destinations)} each end with the same word "
                f"as line {source}?"
            ),
            (
                f"Is the final word of line {source} also used at the end of lines "
                f"{_english_list(destinations)}?"
            ),
        ]
    if name == "local_rhyme_schemes":
        schemes = _english_list(expected)
        return [
            f"Do the stanzas follow the rhyme schemes {schemes}, in that order?",
            f"Is the stanza-by-stanza rhyme pattern {schemes}?",
        ]
    if name == "dominant_foot_type":
        return [
            f"Is the poem's dominant metrical foot {expected}?",
            f"Does {expected} dominate the poem's meter?",
        ]
    if name == "syllable_count":
        return [
            f"Does every line in the poem contain exactly {expected} syllables?",
            f"Are all of the poem's lines {expected} syllables long?",
        ]
    return [
        (
            f"Does the poem satisfy the {name} constraint for the {form} form, "
            f"with expected value {json.dumps(expected, sort_keys=True)}?"
        )
    ]


class QuestionGenerator:
    """Generate independent noul, choice, and score questions."""

    def generate_named_forms(
        self,
        poem_text: str,
        record: FormRecord,
        *,
        seed: int = 0,
        source: dict[str, Any] | None = None,
        named_forms: Iterable[str] | None = None,
        skipped: list[dict[str, Any]] | None = None,
    ) -> list[QuestionTriple]:
        """Generate named-form questions for synthetic or real poem records."""
        source = dict(
            source
            or {
                "spec": "real_poem",
                "form_group": "real_poem",
                "generator_spec": None,
                "source_kind": "real_poem",
                "seed": seed,
                "kind": "real_poem",
                "mutation": None,
            }
        )
        names = named_form_names() if named_forms is None else tuple(named_forms)
        matches = evaluate_named_forms(record, names)
        triples: list[QuestionTriple] = []

        def skip(key: str, reason: str, criteria: dict[str, Any]) -> None:
            if skipped is not None:
                skipped.append(
                    {
                        "question_key": key,
                        "reason": reason,
                        "criteria": criteria,
                        "source": dict(source),
                    }
                )

        def add_noul(
            key: str,
            text_options: list[str],
            status: str,
            criteria: dict[str, Any],
        ) -> None:
            if status == "unknown":
                skip(key, "analyzer_unknown", criteria)
                return
            options = (
                QuestionOption("true", "True", "The statement is correct."),
                QuestionOption("false", "False", "The statement is not correct."),
            )
            options = tuple(_rng(key, seed, "options").sample(options, len(options)))
            target_id = "true" if status == "pass" else "false"
            text = _rng(key, seed, "paraphrase").choice(text_options)
            triples.append(
                QuestionTriple(
                    poem_text,
                    Question(key, "noul", text, options, criteria),
                    {target_id: 1.0},
                    source,
                )
            )

        for match in matches:
            spec = named_form_spec(match.name)
            display_name = match.name.replace("_", " ")
            form_criteria = {
                "rule": "named_form",
                "form": match.name,
                "spec": asdict(spec),
            }
            if match.status == "candidate":
                skip(f"named_form_{match.name}", "candidate_form", form_criteria)
            else:
                add_noul(
                    f"named_form_{match.name}",
                    [
                        f"Is this poem a {display_name}?",
                        f"Does this poem follow the {display_name} form?",
                        f"Would you classify this poem as a {display_name}?",
                    ],
                    "pass" if match.status == "match" else "fail",
                    form_criteria,
                )
            for constraint in match.constraints:
                criteria = {
                    "rule": "named_form_constraint",
                    "form": match.name,
                    "constraint": constraint.name,
                    "expected": constraint.expected,
                }
                if constraint.status == "unknown":
                    skip(
                        f"named_form_{match.name}_constraint_{constraint.name}",
                        "analyzer_unknown",
                        criteria,
                    )
                    continue
                add_noul(
                    f"named_form_{match.name}_constraint_{constraint.name}",
                    _constraint_questions(match.name, constraint),
                    constraint.status,
                    criteria,
                )

        matched = [match.name for match in matches if match.status == "match"]
        candidates = [match.name for match in matches if match.status == "candidate"]
        choice_criteria = {"rule": "named_form_choice", "forms": list(names)}
        if candidates:
            skip(
                "named_form",
                "candidate_forms",
                {**choice_criteria, "candidates": candidates},
            )
        elif len(matched) > 1:
            skip(
                "named_form",
                "multiple_matching_forms",
                {**choice_criteria, "matches": matched},
            )
        elif matches:
            question = named_form_choice_question(seed, names)
            target_id = f"form_{matched[0]}" if matched else "none"
            triples.append(
                QuestionTriple(
                    poem_text,
                    question,
                    {target_id: 1.0},
                    source,
                )
            )
        return triples

    def generate(
        self,
        poem: RealizedPoem,
        record: FormRecord,
        *,
        kind: str = "positive",
        mutation: dict[str, Any] | None = None,
        named_forms: Iterable[str] | None = None,
        skipped: list[dict[str, Any]] | None = None,
    ) -> list[QuestionTriple]:
        spec = poem.spec
        evaluated = evaluate_generative_form(record, spec)
        statuses = {
            constraint.name: constraint.status for constraint in evaluated.constraints
        }
        source = {
            "spec": spec.name,
            "form_group": spec.name,
            "generator_spec": spec.name,
            "source_kind": "synthetic_fixture",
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
                if skipped is not None:
                    skipped.append(
                        {
                            "question_key": key,
                            "reason": "analyzer_unknown",
                            "criteria": criteria,
                            "source": dict(source),
                        }
                    )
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
                    (
                        f"Is the syllable count of line {number} "
                        f"equal to {line.syllables}?"
                    ),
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
                        (
                            f"Is line {number} realized with the stress pattern "
                            f"{line.stress}?"
                        ),
                        (
                            f"Does line {number} follow the metrical pattern "
                            f"{line.stress}?"
                        ),
                    ],
                    statuses[f"line_{number}_stress"],
                    {"rule": "stress_pattern", "line": number, "expected": line.stress},
                )
            if line.repeat_of is not None:
                add_noul(
                    f"line_{number}_repeats",
                    [
                        f"Does line {number} repeat line {line.repeat_of} exactly?",
                        (
                            f"Is line {number} an exact repetition of "
                            f"line {line.repeat_of}?"
                        ),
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

        triples.extend(
            self.generate_named_forms(
                record.text,
                record,
                seed=poem.seed,
                source=source,
                named_forms=named_forms,
                skipped=skipped,
            )
        )
        return triples
