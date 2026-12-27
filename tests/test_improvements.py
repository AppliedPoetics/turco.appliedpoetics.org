from types import SimpleNamespace

import pytest

from form_model import FormAnalyzer
from form_model.rhyme import complete_link_groups, hybrid_rhyme_groups


def parse(pattern, family, score, beats=2):
    feet = {"iambic": ["ws"], "trochaic": ["sw"], "dactylic": ["sww"]}[family]
    return SimpleNamespace(
        meter_str=pattern,
        stress_str=pattern,
        scansion="ws" if family == "iambic" else "sw",
        feet=feet * beats,
        foot_type=family,
        score=float(score),
        num_peaks=beats,
    )


def test_complete_link_does_not_merge_friends_of_friends():
    groups, conflicts = complete_link_groups(3, [(0, 1), (1, 2)])
    assert groups == [1, 1, 2]
    assert conflicts[0]["reason"] == "incomplete_group_links"
    assert conflicts[0]["line"] == 3


def test_complete_link_reports_competing_groups():
    groups, conflicts = complete_link_groups(
        5,
        [(0, 1), (2, 3), (0, 4), (1, 4), (2, 4), (3, 4)],
    )
    assert groups == [1, 1, 2, 2, 1]
    assert conflicts[0]["reason"] == "competing_complete_groups"


def test_hybrid_keeps_strong_groups_but_requires_complete_weak_merges():
    groups, conflicts = hybrid_rhyme_groups(3, [(0, 1)], [(1, 2)])
    assert groups == [1, 1, 2]
    assert conflicts[0]["reason"] == "incomplete_group_links"

    groups, conflicts = hybrid_rhyme_groups(3, [(0, 1)], [(0, 2), (1, 2)])
    assert groups == [1, 1, 1]
    assert conflicts == []

    groups, _ = hybrid_rhyme_groups(3, [(0, 1)], [(1, 2)], min_support=0.5)
    assert groups == [1, 1, 1]
    groups, _ = hybrid_rhyme_groups(3, [(0, 1)], [(1, 2)], min_support=0.75)
    assert groups == [1, 1, 2]


def test_repetition_and_closing_refrains_are_poem_wide_evidence():
    text = """A line of time
A different day

A line of time
A different day"""
    record = FormAnalyzer().analyze(text, meter=False)
    assert record.stanzas[0].rhyme_scheme == "ab"
    assert record.stanzas[1].rhyme_scheme == "ab"
    assert record.poem_structure.global_rhyme_scheme == "abab"
    assert record.poem_structure.repeated_lines[0]["cross_stanza"]
    assert {item["line"] for item in record.poem_structure.closing_repetitions} == {
        3,
        4,
    }
    assert {
        (link.first_line, link.second_line, link.type)
        for link in record.poem_structure.global_rhyme_links
    } == {(1, 3, "repetition"), (2, 4, "repetition")}
    # Local stanza labels remain soft; cross-stanza evidence is poem-wide.
    assert all(line.label_status["rhyme"] == "soft" for line in record.lines)


def test_slant_nucleus_cap_can_reject_weak_slant():
    text = "I gave you love\nYou gave me prove"
    strict = FormAnalyzer(
        rhyme_types=("slant",),
        include_repetition=False,
        slant_nucleus_max=0,
        poem_structure=False,
    ).analyze(text, meter=False, poem_structure=False)
    baseline = FormAnalyzer(
        rhyme_types=("slant",),
        include_repetition=False,
        slant_nucleus_max=None,
        poem_structure=False,
    ).analyze(text, meter=False, poem_structure=False)
    assert strict.stanzas[0].rhyme_links == []
    assert len(baseline.stanzas[0].rhyme_links) == 1
    assert baseline.stanzas[0].rhyme_links[0].type == "slant"


def test_alternative_retention_deduplicates_and_preserves_diversity():
    best = parse("-+", "iambic", 0)
    duplicate = parse("-+", "iambic", 0)
    other_family = parse("+-", "trochaic", 5)
    other_length = parse("-+-+", "iambic", 7)
    line = SimpleNamespace(
        parses=SimpleNamespace(unbounded=[best, duplicate, other_family, other_length])
    )
    analyzer = FormAnalyzer(max_alternatives=2)
    alternatives, unique_count = analyzer._alternatives(line)
    assert unique_count == 3
    assert len(alternatives) == 2
    assert alternatives[0].pattern == "-+"
    assert {alternative.foot_type for alternative in alternatives} == {
        "iambic",
        "trochaic",
    }
    assert sum(alternative.weight for alternative in alternatives) == pytest.approx(1)


def test_poem_consensus_can_override_one_outlying_line():
    lines = []
    for best, alternative in [
        (parse("-+", "iambic", 0), parse("+-", "trochaic", 1)),
        (parse("+-", "trochaic", 0), parse("-+", "iambic", 1)),
        (parse("-+", "iambic", 0), parse("+-", "trochaic", 1)),
    ]:
        lines.append(
            SimpleNamespace(
                best_parse=best,
                parses=SimpleNamespace(unbounded=[best, alternative]),
            )
        )
    selected, selections, consensus = FormAnalyzer(poem_meter=True)._select_meter(
        SimpleNamespace(lines=lines)
    )
    assert consensus["foot_type"] == "iambic"
    assert selections == ["line", "poem_consensus", "line"]
    assert [parse.foot_type for parse in selected] == ["iambic"] * 3


def test_poem_consensus_respects_max_score_delta():
    lines = []
    for best, alternative in [
        (parse("-+", "iambic", 0), parse("+-", "trochaic", 1)),
        (parse("+-", "trochaic", 0), parse("-+", "iambic", 1)),
        (parse("-+", "iambic", 0), parse("+-", "trochaic", 1)),
    ]:
        lines.append(
            SimpleNamespace(
                best_parse=best,
                parses=SimpleNamespace(unbounded=[best, alternative]),
            )
        )
    selected, selections, _ = FormAnalyzer(
        poem_meter=True,
        poem_meter_max_delta=0.5,
    )._select_meter(SimpleNamespace(lines=lines))
    assert selections == ["line", "line", "line"]
    assert selected[1] is lines[1].best_parse
