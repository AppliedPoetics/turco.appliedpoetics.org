from types import SimpleNamespace

import pytest

from form_model.form_specs import (
    NAMED_SPECS,
    PANTOUM,
    SESTINA,
    SHAKESPEAREAN_SONNET,
    VILLANELLE,
    evaluate_form_spec,
    evaluate_named_forms,
)
from form_model.grammar import GENERATIVE_SPECS
from form_model.models import (
    FormRecord,
    LineRecord,
    PoemStructureRecord,
    StanzaRecord,
)
from form_model.questions import QuestionGenerator


def repetitions(lines, key):
    groups = {}
    for number, line in enumerate(lines, 1):
        groups.setdefault(key(line), []).append(number)
    return [
        {"lines": numbers, "cross_stanza": True}
        for numbers in groups.values()
        if len(numbers) > 1
    ]


def make_record(lines, stanza_lengths, schemes, groups, foot="iambic"):
    line_records = [
        LineRecord(
            number=number,
            stanza=next(
                index + 1
                for index, length in enumerate(stanza_lengths)
                if number <= sum(stanza_lengths[: index + 1])
            ),
            text=text,
            end_word=text.split()[-1],
            syllable_count=10,
            words=[],
            meter=None,
            alternatives=[],
            rhyme_group=groups[number - 1] if groups else 0,
        )
        for number, text in enumerate(lines, 1)
    ]
    stanzas = []
    start = 0
    for index, (length, scheme) in enumerate(
        zip(stanza_lengths, schemes, strict=True), 1
    ):
        numbers = list(range(start + 1, start + length + 1))
        stanzas.append(
            StanzaRecord(
                number=index,
                lines=numbers,
                rhyme_scheme=scheme,
                rhyme_groups=[1] * length,
                rhyme_links=[],
            )
        )
        start += length
    structure = PoemStructureRecord(
        stanza_lengths=list(stanza_lengths),
        syllable_pattern=[10] * len(lines),
        meter_pattern=["-+-+-+-+-+"] * len(lines),
        global_rhyme_scheme="x" if groups else None,
        global_rhyme_groups=groups,
        global_rhyme_links=[],
        repeated_lines=repetitions(lines, lambda text: text),
        repeated_end_words=repetitions(lines, lambda text: text.split()[-1]),
    )
    return FormRecord(
        analyzer={},
        text="\n".join(lines),
        lines=line_records,
        stanzas=stanzas,
        summary={"dominant_foot_type": foot},
        poem_structure=structure,
    )


def test_villanelle_match_and_broken_refrain():
    lines = [f"Line {number}" for number in range(1, 20)]
    for source, destinations in VILLANELLE.refrain_lines:
        for destination in destinations:
            lines[destination - 1] = lines[source - 1]
    record = make_record(lines, [3, 3, 3, 3, 3, 4], ["aba"] * 6, [1, 2] * 9 + [1])
    result = evaluate_form_spec(record, VILLANELLE)
    assert result.status == "match"

    lines[17] = "A broken refrain"
    broken = make_record(lines, [3, 3, 3, 3, 3, 4], ["aba"] * 6, [1, 2] * 9 + [1])
    result = evaluate_form_spec(broken, VILLANELLE)
    assert result.status == "not_match"
    assert any(constraint.status == "fail" for constraint in result.constraints)


def pantoum_record():
    stanza_lines = [
        ["A", "B", "C", "D"],
        ["B", "E", "D", "F"],
        ["E", "G", "F", "H"],
        ["G", "C", "H", "A"],
    ]
    lines = [line for stanza in stanza_lines for line in stanza]
    return make_record(lines, [4, 4, 4, 4], ["abab"] * 4, [])


def test_pantoum_line_permutation():
    assert evaluate_form_spec(pantoum_record(), PANTOUM).status == "match"


def test_named_form_questions_use_match_and_constraint_labels():
    poem = SimpleNamespace(spec=GENERATIVE_SPECS["rhymed_quatrain"], seed=0)
    triples = QuestionGenerator().generate(
        poem, pantoum_record(), named_forms=("pantoum",)
    )
    named = {triple.question.key: triple for triple in triples}
    assert named["named_form_pantoum"].target == {"true": 1.0}
    assert named["named_form"].target == {"form_pantoum": 1.0}
    constraints = [
        triple
        for key, triple in named.items()
        if key.startswith("named_form_pantoum_constraint_")
    ]
    assert len(constraints) == len(PANTOUM.refrain_lines) + 3
    assert all(triple.target == {"true": 1.0} for triple in constraints)

    broken = pantoum_record()
    broken.lines[4].text = "A broken refrain"
    broken.poem_structure.repeated_lines = repetitions(
        [line.text for line in broken.lines], lambda text: text
    )
    broken_triples = QuestionGenerator().generate(
        poem, broken, named_forms=("pantoum",)
    )
    broken_named = {triple.question.key: triple for triple in broken_triples}
    assert broken_named["named_form_pantoum"].target == {"false": 1.0}
    key = "named_form_pantoum_constraint_refrain_line_2"
    assert broken_named[key].target == {"false": 1.0}


def test_named_form_questions_skip_candidate_labels():
    record = pantoum_record()
    record.poem_structure = None
    assert evaluate_form_spec(record, PANTOUM).status == "candidate"
    poem = SimpleNamespace(spec=GENERATIVE_SPECS["rhymed_quatrain"], seed=0)
    triples = QuestionGenerator().generate(poem, record, named_forms=("pantoum",))
    keys = {triple.question.key for triple in triples}
    assert "named_form" not in keys
    assert "named_form_pantoum" not in keys
    named_constraints = {
        key for key in keys if key.startswith("named_form_pantoum_constraint_")
    }
    assert named_constraints == {"named_form_pantoum_constraint_line_count"}


def test_sestina_end_word_permutation():
    order = list("ABCDEF")
    lines = []
    for _ in range(6):
        lines.extend(f"Line {index} {word}" for index, word in enumerate(order, 1))
        order = [order[index - 1] for index in (6, 1, 5, 2, 4, 3)]
    lines.extend(["Envoi A", "Envoi B", "Envoi C"])
    groups = [ord(line[-1]) - ord("A") + 1 for line in lines]
    record = make_record(lines, [6] * 6 + [3], ["abcdef"] * 6 + ["abc"], groups)
    assert evaluate_form_spec(record, SESTINA).status == "match"


def test_sonnet_spec_checks_stanzas_rhyme_and_meter():
    record = make_record(
        [f"Line {number}" for number in range(1, 15)],
        [4, 4, 4, 2],
        ["abab", "cdcd", "efef", "gg"],
        [],
    )
    assert evaluate_form_spec(record, SHAKESPEAREAN_SONNET).status == "match"


def test_missing_structure_is_candidate_not_false_match():
    record = make_record(["one"], [1], ["a"], [])
    record.poem_structure = None
    result = evaluate_form_spec(record, VILLANELLE)
    assert result.status == "not_match"  # line count fails before evidence is needed


def test_unknown_named_form_is_rejected():
    record = make_record(["one"], [1], ["a"], [])
    with pytest.raises(ValueError):
        evaluate_named_forms(record, ["nonexistent"])
    assert set(NAMED_SPECS) == {
        "villanelle",
        "pantoum",
        "sestina",
        "shakespearean_sonnet",
    }
