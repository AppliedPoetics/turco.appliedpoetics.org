from form_model.evaluation import _pair_metrics
from form_model.rhyme import (
    canonical_groups,
    groups_to_scheme,
    rhyme_groups,
    rhyme_pairs,
)


def test_groups_and_scheme_follow_first_occurrence_order():
    groups = rhyme_groups(4, [(0, 2), (1, 3)])
    assert groups == [1, 2, 1, 2]
    assert groups_to_scheme(groups) == "abab"
    assert groups_to_scheme(["x", "y", "x", "x"]) == "abaa"


def test_unrhymed_lines_retain_distinct_groups():
    assert rhyme_groups(3, []) == [1, 2, 3]
    assert groups_to_scheme([1, 2, 3]) == "abc"


def test_schemes_beyond_z_are_unambiguous():
    groups = list(range(1, 29))
    assert (
        groups_to_scheme(groups)
        == "a|b|c|d|e|f|g|h|i|j|k|l|m|n|o|p|q|r|s|t|u|v|w|x|y|z|aa|ab"
    )


def test_pairwise_metrics_do_not_depend_on_group_names():
    gold = canonical_groups(["a", "b", "a", "c"])
    predicted = canonical_groups(["x", "y", "x", "z"])
    assert rhyme_pairs(gold) == {(0, 2)}
    metrics = _pair_metrics(gold, predicted)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
