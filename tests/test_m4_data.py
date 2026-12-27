import json

import pytest

from form_model.m4_data import (
    RealPoemQuestionGenerator,
    operator_signature,
    read_question_jsonl,
    split_real_poems,
    structural_form_key,
    write_question_jsonl,
)
from form_model.models import FormRecord, LineRecord, ParseRecord, StanzaRecord
from form_model.questions import Question, QuestionOption, QuestionTriple


def parse(pattern, weight, score):
    return ParseRecord(
        pattern=pattern,
        stress="01" * (len(pattern) // 2),
        scansion="fixture",
        feet=[],
        foot_type=None,
        score=score,
        weight=weight,
    )


def line(number, stanza, text, syllables, status, alternatives=()):
    alternatives = list(alternatives)
    return LineRecord(
        number=number,
        stanza=stanza,
        text=text,
        end_word=text.split()[-1],
        syllable_count=syllables,
        words=[],
        meter=alternatives[0] if alternatives else None,
        alternatives=alternatives,
        rhyme_group=0,
        label_status={"meter": status, "rhyme": "hard"},
    )


def fixture_record():
    lines = [
        line(
            1,
            1,
            "A line returns",
            4,
            "hard",
            [parse("-+", 3.0, 0.2), parse("+-", 1.0, 1.2)],
        ),
        line(
            2,
            1,
            "A different line",
            5,
            "hard",
            [parse("-+", 2.0, 0.0)],
        ),
        line(
            3,
            2,
            "A line returns",
            6,
            "soft",
            [parse("-+", None, 0.0)],
        ),
        line(
            4,
            2,
            "A closing line",
            7,
            "abstain",
            [parse("++", 1.0, 0.0)],
        ),
    ]
    stanzas = [
        StanzaRecord(
            number=1,
            lines=[1, 2],
            rhyme_scheme="ab",
            rhyme_groups=[1, 2],
            rhyme_links=[],
            label_status="hard",
        ),
        StanzaRecord(
            number=2,
            lines=[3, 4],
            rhyme_scheme="aa",
            rhyme_groups=[1, 1],
            rhyme_links=[],
            label_status="abstain",
        ),
    ]
    return FormRecord(
        analyzer={"name": "manual-fixture"},
        text="A line returns\nA different line\n\nA line returns\nA closing line",
        lines=lines,
        stanzas=stanzas,
        summary={"dominant_meter_pattern": "this summary is not used"},
        source={"corpus": "manual"},
    )


def test_real_poem_questions_preserve_objective_evidence_and_weights():
    record = fixture_record()
    generator = RealPoemQuestionGenerator()
    triples = generator.generate(record, poem_id="poem-a")
    by_key = {triple.question.key: triple for triple in triples}

    assert set(by_key) == {
        "line_1_syllables",
        "line_1_syllables_decoy",
        "line_2_syllables",
        "line_2_syllables_decoy",
        "line_2_does_not_repeat_line_1",
        "line_3_does_not_repeat_line_2",
        "line_3_repeats_line_1",
        "line_4_does_not_repeat_line_3",
        "stanza_1_rhyme_scheme",
        "line_1_stress",
        "line_2_stress",
        "dominant_stress_pattern_mass",
    }
    assert all(triple.poem_text == record.text for triple in triples)
    assert all(triple.source["poem_id"] == "poem-a" for triple in triples)
    assert all(
        triple.source["structural_form"] == "lines=4;stanza_lengths=2,2"
        for triple in triples
    )
    assert all(
        triple.source["operators"]
        == ["repetition", "rhyme", "stress", "syllable_count"]
        for triple in triples
    )

    noul = [triple for triple in triples if triple.question.type == "noul"]
    assert any(triple.target == {"true": 1.0} for triple in noul)
    assert any(triple.target == {"false": 1.0} for triple in noul)
    assert all(
        triple.target in ({"true": 1.0}, {"false": 1.0}) for triple in noul
    )
    for triple in noul:
        if triple.question.criteria["rule"] == "syllable_count":
            expected = (
                triple.source["stated_syllables"]
                == triple.source["observed_syllables"]
            )
        else:
            expected = triple.source["first_text"] == triple.source["second_text"]
        assert triple.target == {("true" if expected else "false"): 1.0}

    decoy = by_key["line_1_syllables_decoy"]
    assert decoy.target == {"false": 1.0}
    assert decoy.source["observed_syllables"] == 4
    assert decoy.source["stated_syllables"] == 5
    assert decoy.source["statement_kind"] == "decoy"
    assert decoy.question.criteria["stated_syllables"] != 4
    assert "exactly 5 syllables" in decoy.question.text

    non_repetition = by_key["line_2_does_not_repeat_line_1"]
    assert non_repetition.target == {"false": 1.0}
    assert non_repetition.source["first_text"] == "A line returns"
    assert non_repetition.source["second_text"] == "A different line"
    assert non_repetition.source["first_text"] != non_repetition.source["second_text"]
    assert non_repetition.source["observed_repetition"] is False
    assert non_repetition.question.criteria["comparison"] == (
        "exact string equality of LineRecord.text"
    )

    stress = by_key["line_1_stress"]
    assert stress.question.type == "choice"
    stress_weights = {
        option.text: stress.target[option.identifier]
        for option in stress.question.options
    }
    assert stress_weights == {
        "-+": pytest.approx(0.75),
        "+-": pytest.approx(0.25),
    }
    assert stress.question.criteria["alternatives"] == [
        {
            "pattern": "-+",
            "weight": 3.0,
            "normalized_weight": 0.75,
            "score": 0.2,
        },
        {
            "pattern": "+-",
            "weight": 1.0,
            "normalized_weight": 0.25,
            "score": 1.2,
        },
    ]
    assert stress.source["alternatives"] == stress.question.criteria["alternatives"]

    score = by_key["dominant_stress_pattern_mass"]
    assert score.question.type == "score"
    assert len(score.question.options) == 5
    assert score.question.criteria["dominant_pattern"] == "-+"
    assert score.question.criteria["dominant_mass"] == pytest.approx(0.875)
    assert score.question.criteria["ordinal_position"] == pytest.approx(4.5)
    assert score.question.criteria["eligible_lines"] == [1, 2]
    assert score.question.criteria["skipped_lines"] == [3, 4]
    assert set(score.question.criteria["line_alternatives"]) == {"1", "2"}
    assert score.target == {
        "level_4": pytest.approx(0.5),
        "level_5": pytest.approx(0.5),
    }
    assert all("dominant mass" in option.criteria for option in score.question.options)

    assert by_key["line_3_repeats_line_1"].target == {"true": 1.0}
    rhyme = by_key["stanza_1_rhyme_scheme"]
    assert rhyme.question.type == "choice"
    correct_rhyme = next(
        option for option in rhyme.question.options if option.identifier in rhyme.target
    )
    assert correct_rhyme.text == "ab"
    assert rhyme.target[correct_rhyme.identifier] == 1.0
    assert "line_3_syllables" not in by_key
    assert "line_3_stress" not in by_key
    assert "line_4_stress" not in by_key
    assert "stanza_2_rhyme_scheme" not in by_key

    repeated = generator.generate(record, poem_id="poem-a")
    assert [triple.to_dict() for triple in repeated] == [
        triple.to_dict() for triple in triples
    ]


def test_option_shuffling_is_deterministic_and_preserves_target_alignment():
    record = fixture_record()
    generator = RealPoemQuestionGenerator()
    noul_first_ids = set()
    rhyme_correct_positions = set()
    rhyme_correct_ids = set()
    stress_option_orders = set()

    for index in range(12):
        triples = generator.generate(record, f"shuffle-{index}")
        by_key = {triple.question.key: triple for triple in triples}
        for triple in triples:
            identifiers = [option.identifier for option in triple.question.options]
            assert set(triple.target) <= set(identifiers)
            if triple.question.type == "noul":
                noul_first_ids.add(identifiers[0])

        rhyme = by_key["stanza_1_rhyme_scheme"]
        correct_id = next(iter(rhyme.target))
        correct_index = next(
            index
            for index, option in enumerate(rhyme.question.options)
            if option.identifier == correct_id
        )
        assert rhyme.question.options[correct_index].text == "ab"
        rhyme_correct_positions.add(correct_index)
        rhyme_correct_ids.add(correct_id)

        stress = by_key["line_1_stress"]
        stress_option_orders.add(
            tuple(option.text for option in stress.question.options)
        )
        stress_weights = {
            option.text: stress.target[option.identifier]
            for option in stress.question.options
        }
        assert stress_weights == {
            "-+": pytest.approx(0.75),
            "+-": pytest.approx(0.25),
        }
        assert [
            item["pattern"] for item in stress.question.criteria["alternatives"]
        ] == ["-+", "+-"]
        assert [
            item["pattern"] for item in stress.source["alternatives"]
        ] == ["-+", "+-"]

    assert noul_first_ids == {"true", "false"}
    assert len(rhyme_correct_positions) > 1
    assert len(rhyme_correct_ids) > 1
    assert len(stress_option_orders) > 1

    repeatable = generator.generate(record, "repeatable-order")
    assert [triple.to_dict() for triple in repeatable] == [
        triple.to_dict()
        for triple in generator.generate(record, "repeatable-order")
    ]


def test_unavailable_evidence_is_skipped_without_score_fallbacks():
    record = fixture_record()
    record.lines[0].alternatives = [
        parse("-+", float("nan"), 0.0),
        parse("+-", 1.0, 1.0),
    ]
    record.lines[1].alternatives = []
    record.lines[1].meter = None
    triples = RealPoemQuestionGenerator().generate(record, "poem-b")
    keys = {triple.question.key for triple in triples}

    assert "line_1_stress" not in keys
    assert "line_2_stress" not in keys
    assert "line_3_stress" not in keys
    assert "line_4_stress" not in keys
    assert "dominant_stress_pattern_mass" not in keys
    assert operator_signature(record) == {"syllable_count", "repetition", "rhyme"}
    json.dumps([triple.to_dict() for triple in triples], allow_nan=False)


def test_structural_key_uses_only_lines_and_stanza_lengths():
    record = fixture_record()
    expected = "lines=4;stanza_lengths=2,2"
    assert structural_form_key(record) == expected
    record.summary["dominant_meter_pattern"] = "changed"
    record.form_matches.append({"name": "unused-classification"})
    assert structural_form_key(record) == expected


def test_generation_preserves_json_safe_ingest_provenance():
    record = fixture_record()
    record.source = {
        "corpus": "PoeTree",
        "dataset": "PoeTree",
        "dataset_version": "1.0.0",
        "license": "CC BY-SA 4.0",
        "archive_md5": "0123456789abcdef0123456789abcdef",
        "archive_checksum": {
            "algorithm": "md5",
            "value": "0123456789abcdef0123456789abcdef",
        },
        "rights_review": {"status": "cleared", "reviewer": "fixture-reviewer"},
        "source_book": {
            "title": "A manually cited source book",
            "year": 1900,
            "page": 12,
        },
        "poem_id": "ingest-id-must-not-replace-argument",
        "structural_form": "ingest metadata cannot replace the structural key",
        "operators": ["ingest metadata cannot replace operators"],
    }
    triples = RealPoemQuestionGenerator().generate(record, "training-poem")

    assert triples
    for triple in triples:
        assert triple.source["corpus"] == "PoeTree"
        assert triple.source["dataset"] == "PoeTree"
        assert triple.source["poem_id"] == "training-poem"
        assert triple.source["structural_form"] == "lines=4;stanza_lengths=2,2"
        assert triple.source["operators"] == [
            "repetition",
            "rhyme",
            "stress",
            "syllable_count",
        ]
        assert triple.source["provenance"] == record.source
        assert triple.source["provenance"]["license"] == "CC BY-SA 4.0"
        assert triple.source["provenance"]["rights_review"]["status"] == "cleared"
        assert triple.source["provenance"]["archive_checksum"]["algorithm"] == "md5"
        assert triple.source["provenance"]["source_book"]["page"] == 12
        json.dumps(triple.to_dict(), allow_nan=False)

    first = triples[0]
    record.source["source_book"]["title"] = "changed after generation"
    assert first.source["provenance"]["source_book"]["title"] == (
        "A manually cited source book"
    )
    first.source["provenance"]["license"] = "changed in one triple"
    assert triples[1].source["provenance"]["license"] == "CC BY-SA 4.0"


def split_triple(poem_id, form, operators, suffix="only"):
    return QuestionTriple(
        "Manually supplied fixture text",
        Question(
            f"question_{suffix}",
            "noul",
            "Is the fixture statement true?",
            (
                QuestionOption("true", "True", "True fixture option."),
                QuestionOption("false", "False", "False fixture option."),
            ),
            {"rule": "fixture"},
        ),
        {"true": 1.0},
        {
            "poem_id": poem_id,
            "structural_form": form,
            "operators": sorted(operators),
        },
    )


def split_fixture():
    specifications = [
        ("p1", "form-a", {"rhyme"}),
        ("p2", "form-b", {"rhyme", "stress"}),
        ("p3", "form-b", {"rhyme", "stress", "repetition"}),
        ("p4", "form-b", {"rhyme"}),
        ("p5", "form-c", {"stress"}),
        ("p6", "form-c", {"repetition"}),
        ("p7", "form-d", {"syllable_count"}),
    ]
    triples = [
        split_triple(poem_id, form, operators)
        for poem_id, form, operators in specifications
    ]
    triples.append(split_triple("p1", "form-a", {"rhyme"}, "second"))
    return triples


def test_whole_poem_split_uses_subset_holdouts_and_stable_calibration():
    triples = split_fixture()
    kwargs = {
        "holdout_forms": ["form-a"],
        "holdout_operator_combinations": [("rhyme", "stress")],
        "calibration_fraction": 0.25,
    }
    train, calibration, test, metadata = split_real_poems(triples, **kwargs)

    assert metadata["form_holdout_poem_ids"] == ["p1"]
    assert metadata["operator_holdout_poem_ids"] == ["p2", "p3"]
    assert metadata["test_poem_ids"] == ["p1", "p2", "p3"]
    assert metadata["poem_counts"] == {
        "total": 7,
        "train": 3,
        "calibration": 1,
        "test": 3,
    }
    assert metadata["counts"] == {
        "train": 3,
        "calibration": 1,
        "test": 4,
    }
    assert metadata["total_count"] == 8
    assert len(train) == 3
    assert len(calibration) == 1
    assert len(test) == 4
    assert set(metadata["train_poem_ids"] + metadata["calibration_poem_ids"]) == {
        "p4",
        "p5",
        "p6",
        "p7",
    }

    partitions = [train, calibration, test]
    poem_partitions = {}
    for index, partition in enumerate(partitions):
        for triple in partition:
            poem_id = triple.source["poem_id"]
            assert poem_partitions.setdefault(poem_id, index) == index
    assert set(poem_partitions) == {f"p{number}" for number in range(1, 8)}
    assert sum(len(partition) for partition in partitions) == len(triples)

    reversed_result = split_real_poems(list(reversed(triples)), **kwargs)
    assert reversed_result[3]["train_poem_ids"] == metadata["train_poem_ids"]
    assert (
        reversed_result[3]["calibration_poem_ids"]
        == metadata["calibration_poem_ids"]
    )
    assert reversed_result[3]["test_poem_ids"] == metadata["test_poem_ids"]
    assert reversed_result[3]["calibration_selection"]["method"] == "sha256_rank"


def test_split_rejects_empty_partitions_and_inconsistent_poem_metadata():
    with pytest.raises(ValueError, match="nonempty test"):
        split_real_poems(split_fixture(), holdout_forms=["absent"])
    with pytest.raises(ValueError, match="At least two non-test"):
        split_real_poems(
            split_fixture(),
            holdout_forms=["form-a", "form-b", "form-c", "form-d"],
        )
    with pytest.raises(ValueError, match="cannot be empty"):
        split_real_poems(split_fixture(), holdout_operator_combinations=[()])
    with pytest.raises(ValueError, match="calibration_fraction"):
        split_real_poems(
            split_fixture(), holdout_forms=["form-a"], calibration_fraction=0
        )

    inconsistent = [
        split_triple("same", "form-a", {"rhyme"}, "first"),
        split_triple("same", "form-b", {"rhyme"}, "second"),
    ]
    with pytest.raises(ValueError, match="Inconsistent"):
        split_real_poems(inconsistent, holdout_forms=["form-a"])


def test_question_jsonl_round_trip(tmp_path):
    triples = RealPoemQuestionGenerator().generate(fixture_record(), "json-poem")
    path = tmp_path / "nested" / "questions.jsonl"
    assert write_question_jsonl(path, triples) == len(triples)
    restored = read_question_jsonl(path)
    assert [triple.to_dict() for triple in restored] == [
        triple.to_dict() for triple in triples
    ]
    for original, recovered in zip(triples, restored, strict=True):
        original_by_text = {
            option.text: original.target.get(option.identifier, 0.0)
            for option in original.question.options
        }
        recovered_by_text = {
            option.text: recovered.target.get(option.identifier, 0.0)
            for option in recovered.question.options
        }
        assert recovered_by_text == original_by_text
        assert recovered.target == original.target


def test_many_stress_alternatives_are_aggregated_without_losing_evidence():
    record = fixture_record()
    record.lines[0].alternatives = [
        parse(f"pattern-{index}", 1.0, float(index)) for index in range(32)
    ]
    triples = RealPoemQuestionGenerator().generate(record, "many-alternatives")
    stress = next(triple for triple in triples if triple.question.key == "line_1_stress")
    assert len(stress.question.options) == 16
    assert len(stress.question.criteria["alternatives"]) == 32
    assert len(stress.source["alternatives"]) == 32
    other = next(
        option for option in stress.question.options if option.text == "Other stress patterns"
    )
    assert stress.target[other.identifier] == pytest.approx(17 / 32)
    assert sum(stress.target.values()) == pytest.approx(1.0)
    aggregation = stress.question.criteria["option_aggregation"]
    assert aggregation["aggregated_alternative_count"] == 17
    assert aggregation["full_evidence_preserved"] is True


def test_long_stanza_rhyme_questions_are_chunked_with_full_evidence():
    record = fixture_record()
    record.stanzas[0].lines = list(range(1, 41))
    record.stanzas[0].rhyme_groups = list(range(1, 41))
    triples = RealPoemQuestionGenerator().generate(record, "long-stanza")
    rhyme = [
        triple
        for triple in triples
        if triple.question.key.startswith("stanza_1_rhyme_scheme")
    ]
    assert [triple.question.key for triple in rhyme] == [
        "stanza_1_rhyme_scheme_lines_1_16",
        "stanza_1_rhyme_scheme_lines_17_32",
        "stanza_1_rhyme_scheme_lines_33_40",
    ]
    for triple in rhyme:
        assert len(triple.question.criteria["rhyme_groups"]) == 40
        assert len(triple.source["rhyme_groups"]) == 40
        assert triple.question.criteria["observed_scheme"]
        assert "chunk_observed_scheme" in triple.question.criteria
        assert len(triple.question.options) <= 6
        assert all(len(option.text) <= 50 for option in triple.question.options)
