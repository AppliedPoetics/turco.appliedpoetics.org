import math

import pytest

from form_model.grammar import GenerativeFormSpec, LineSpec, StanzaSpec
from form_model.m5_questions import build_spec_questions, constraint_parent_mix
from form_model.models import (
    FormRecord,
    LineRecord,
    ParseRecord,
    PoemStructureRecord,
    StanzaRecord,
)
from form_model.questions import QuestionTriple


def tiny_spec(name="tiny-refrain", *, repeat=True):
    lines = [
        LineSpec(syllables=2, stress="-+", rhyme="a"),
        LineSpec(
            syllables=2,
            stress="-+",
            rhyme="a",
            repeat_of=1 if repeat else None,
        ),
    ]
    return GenerativeFormSpec(name, (StanzaSpec(tuple(lines)),))


def manual_record(
    *,
    poem_id="poem-a",
    matching=True,
    structure=True,
    meter=True,
):
    """Construct analyzer records directly; no poem realization is involved."""

    stanza_lengths = [2] if matching else [1, 1]
    syllables = [2, 2] if matching else [2, 3]
    stresses = ["-+", "-+"] if matching else ["-+", "+-"]
    texts = ["same line", "same line"] if matching else ["first line", "other line"]
    rhyme_groups = [1, 1] if matching else [1, 2]

    lines = []
    for number in range(1, 3):
        stanza = 1 if number == 1 or matching else 2
        parse = None
        if meter:
            parse = ParseRecord(
                pattern=stresses[number - 1],
                stress=stresses[number - 1],
                scansion="manual",
                feet=[],
                foot_type=None,
                score=0.0,
            )
        lines.append(
            LineRecord(
                number=number,
                stanza=stanza,
                text=texts[number - 1],
                end_word="line",
                syllable_count=syllables[number - 1],
                words=[],
                meter=parse,
                alternatives=[],
                rhyme_group=rhyme_groups[number - 1],
            )
        )

    stanzas = []
    offset = 0
    for index, length in enumerate(stanza_lengths, 1):
        numbers = list(range(offset + 1, offset + length + 1))
        stanzas.append(
            StanzaRecord(
                number=index,
                lines=numbers,
                rhyme_scheme="aa" if matching else "ab",
                rhyme_groups=rhyme_groups[offset : offset + length],
                rhyme_links=[],
            )
        )
        offset += length

    poem_structure = None
    if structure:
        poem_structure = PoemStructureRecord(
            stanza_lengths=stanza_lengths,
            syllable_pattern=syllables,
            meter_pattern=stresses if meter else [None, None],
            global_rhyme_scheme="aa" if matching else "ab",
            global_rhyme_groups=rhyme_groups,
            global_rhyme_links=[],
            repeated_lines=[{"lines": [1, 2]}] if matching else [],
        )
    return FormRecord(
        analyzer={"name": "manual-fixture"},
        text="\n".join(texts),
        lines=lines,
        stanzas=stanzas,
        summary={},
        source={"poem_id": poem_id, "corpus": "manual"},
        poem_structure=poem_structure,
    )


@pytest.mark.parametrize("matching", [True, False])
def test_every_known_constraint_has_the_evaluator_pass_fail_target(matching):
    spec = tiny_spec()
    triples, evidence = build_spec_questions(manual_record(matching=matching), spec)

    expected_statuses = {
        "line_count": "pass",
        "stanza_lengths": "pass" if matching else "fail",
        "line_1_syllables": "pass",
        "line_2_syllables": "pass" if matching else "fail",
        "line_1_stress": "pass",
        "line_2_stress": "pass" if matching else "fail",
        "rhyme_groups": "pass" if matching else "fail",
        "line_2_repeats": "pass" if matching else "fail",
    }

    assert {triple.question.key for triple in triples} == set(expected_statuses)
    assert len(triples) == evidence["total_constraints"] == 8
    assert evidence["known_constraints"] == 8
    assert evidence["unknown_constraints"] == 0
    assert evidence["positive_constraints"] == (
        8 if matching else sum(value == "pass" for value in expected_statuses.values())
    )
    assert evidence["question_count"] == len(triples)
    assert evidence["evidence_coverage"] == 1.0
    assert evidence["coverage_fractions"]["known_of_total"] == 1.0

    for triple in triples:
        key = triple.question.key
        status = expected_statuses[key]
        expected_target = "true" if status == "pass" else "false"
        assert triple.question.type == "noul"
        assert triple.target == {expected_target: 1.0}
        assert {option.identifier for option in triple.question.options} == {
            "true",
            "false",
        }
        assert triple.poem_text == (
            "same line\nsame line" if matching else "first line\nother line"
        )

        source = triple.source
        assert source["poem_id"] == "poem-a"
        assert len(source["candidate_hash"]) == 64
        assert source["constraint"] == key
        assert source["status"] == status
        criteria = triple.question.criteria
        assert criteria["rule"] == "evaluate_generative_form"
        assert criteria["spec"] == spec.to_dict()
        assert criteria["poem_id"] == source["poem_id"]
        assert criteria["candidate_hash"] == source["candidate_hash"]
        for field in ("constraint", "status", "expected", "observed"):
            assert criteria[field] == source[field]
        assert QuestionTriple.from_dict(triple.to_dict()).to_dict() == triple.to_dict()


def test_unknown_evidence_is_reported_but_never_becomes_a_false_question():
    triples, evidence = build_spec_questions(
        manual_record(structure=False, meter=False), tiny_spec()
    )

    assert [triple.question.key for triple in triples] == ["line_count"]
    assert triples[0].target == {"true": 1.0}
    assert evidence["total_constraints"] == 8
    assert evidence["known_constraints"] == 1
    assert evidence["positive_constraints"] == 1
    assert evidence["negative_constraints"] == 0
    assert evidence["unknown_constraints"] == 7
    assert evidence["question_count"] == 1
    assert evidence["evidence_coverage"] == pytest.approx(1 / 8)
    assert evidence["positive_fraction"] == 1.0
    assert evidence["positive_of_total"] == pytest.approx(1 / 8)
    assert evidence["unknown_fraction"] == pytest.approx(7 / 8)
    assert evidence["coverage_fractions"] == {
        "known_of_total": pytest.approx(1 / 8),
        "positive_of_known": 1.0,
        "positive_of_total": pytest.approx(1 / 8),
        "unknown_of_total": pytest.approx(7 / 8),
    }
    assert {
        item["constraint"]
        for item in evidence["constraints"]
        if item["status"] == "unknown"
    } == {
        "stanza_lengths",
        "line_1_syllables",
        "line_2_syllables",
        "line_1_stress",
        "line_2_stress",
        "rhyme_groups",
        "line_2_repeats",
    }


def test_option_order_is_deterministic_and_uses_all_shuffle_material():
    spec = tiny_spec()
    first, _ = build_spec_questions(manual_record(), spec)
    second, _ = build_spec_questions(manual_record(), spec)
    assert [triple.to_dict() for triple in first] == [
        triple.to_dict() for triple in second
    ]

    def line_count_order(poem_id, candidate):
        triples, _ = build_spec_questions(
            manual_record(poem_id=poem_id), candidate
        )
        line_count = next(
            triple for triple in triples if triple.question.key == "line_count"
        )
        return tuple(option.identifier for option in line_count.question.options)

    # Fixed inputs exercise both orders without relying on ambient randomness.
    assert {line_count_order(f"poem-{index}", spec) for index in range(8)} == {
        ("true", "false"),
        ("false", "true"),
    }
    renamed = GenerativeFormSpec("renamed", spec.stanzas, spec.description)
    assert line_count_order("poem-a", spec) != line_count_order("poem-a", renamed)


def test_parent_mix_uses_structural_multisets_and_normalizes_shares():
    candidate = tiny_spec()
    exact = tiny_spec("exact-parent")
    without_repeat = tiny_spec("no-repeat-parent", repeat=False)

    exact_mix = constraint_parent_mix(candidate, [exact])
    assert exact_mix == {"exact-parent": 1.0, "other": 0.0}

    partial_mix = constraint_parent_mix(candidate, [without_repeat])
    assert partial_mix == {
        "no-repeat-parent": pytest.approx(7 / 8),
        "other": pytest.approx(1 / 8),
    }

    shared_mix = constraint_parent_mix(candidate, [without_repeat, exact])
    reversed_mix = constraint_parent_mix(candidate, [exact, without_repeat])
    assert shared_mix == reversed_mix
    assert list(shared_mix) == ["exact-parent", "no-repeat-parent", "other"]
    assert shared_mix["exact-parent"] == pytest.approx(8 / 15)
    assert shared_mix["no-repeat-parent"] == pytest.approx(7 / 15)
    assert shared_mix["other"] == 0.0
    assert math.fsum(shared_mix.values()) == pytest.approx(1.0)
    assert constraint_parent_mix(candidate, []) == {"other": 1.0}
