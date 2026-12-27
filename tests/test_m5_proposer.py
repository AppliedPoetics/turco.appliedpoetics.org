import json

import pytest

from form_model.grammar import GenerativeFormSpec, LineSpec, StanzaSpec
from form_model.m5_proposer import (
    InfeasibleCandidateError,
    ProposerConfig,
    assess_feasibility,
    candidate_hash,
    crossover_specs,
    evaluate_candidate,
    mutate_spec,
    propose_shortlist,
    structural_distance,
)


def tiny_spec(
    name="alpha",
    *,
    stanza_lengths=(4,),
    syllables=None,
    stresses="-+-+",
    rhymes=("a", "b", "a", "b"),
    repeats=None,
):
    """Build only small form specifications; no text or poem records."""

    line_count = sum(stanza_lengths)
    syllables = syllables or [4] * line_count
    rhymes = list(rhymes) + [None] * (line_count - len(rhymes))
    repeats = repeats or {}
    lines = [
        LineSpec(
            syllables=syllables[number - 1],
            stress=stresses,
            rhyme=rhymes[number - 1],
            repeat_of=repeats.get(number),
        )
        for number in range(1, line_count + 1)
    ]
    stanzas = []
    offset = 0
    for length in stanza_lengths:
        stanzas.append(StanzaSpec(tuple(lines[offset : offset + length])))
        offset += length
    return GenerativeFormSpec(name=name, stanzas=tuple(stanzas))


def test_valid_tiny_spec_has_explicit_feasibility_evidence():
    report = assess_feasibility(tiny_spec(), max_lines=6, max_stanzas=3)

    assert report.feasible
    assert report.schema_valid
    assert not report.failed_checks
    assert {
        "schema_validity",
        "repeat_sources_earlier",
        "repeat_syllable_compatibility",
        "repeat_stress_compatibility",
        "repeat_rhyme_compatibility",
        "nontrivial_rhyme_groups",
        "bounded_line_count",
        "bounded_stanza_count",
        "bounded_syllables",
        "no_constraint_contradictions",
    } == {check.name for check in report.checks}
    assert report.to_dict()["lexical_satisfiability"] == "not_checked"


def test_forward_repeat_raw_spec_is_rejected_with_evidence():
    raw = tiny_spec().to_dict()
    raw["stanzas"][0]["lines"][0]["repeat_of"] = 2

    report = assess_feasibility(raw)

    assert not report.feasible
    assert not report.check("schema_validity").passed
    assert not report.check("repeat_sources_earlier").passed
    assert not report.check("no_constraint_contradictions").passed


@pytest.mark.parametrize(
    ("overrides", "check_name"),
    [
        ({"syllables": [4, 5, 4, 4], "repeats": {2: 1}}, "repeat_syllable_compatibility"),
        ({"repeats": {2: 1}, "rhymes": ("a", "a", "b", "b")}, None),
        ({"repeats": {2: 1}}, "repeat_rhyme_compatibility"),
    ],
)
def test_incompatible_repeat_constraints_are_rejected(overrides, check_name):
    if check_name is None:
        # A valid same-rhyme repeat is the control for the conflict cases.
        overrides["stresses"] = None
        report = assess_feasibility(tiny_spec(**overrides))
        assert report.feasible
        return

    overrides["stresses"] = None
    report = assess_feasibility(tiny_spec(**overrides))

    assert not report.feasible
    assert not report.check(check_name).passed
    assert not report.check("no_constraint_contradictions").passed


def test_repeat_stress_conflict_is_rejected():
    left = LineSpec(4, "-+-+", "a")
    right = LineSpec(4, "+-+-", "a", repeat_of=1)
    spec = GenerativeFormSpec(
        "stress-conflict",
        (StanzaSpec((left, right, LineSpec(4, "-+-+", "b"), LineSpec(4, "-+-+", "b"))),),
    )

    report = assess_feasibility(spec)

    assert not report.feasible
    assert not report.check("repeat_stress_compatibility").passed


def test_singleton_rhyme_group_and_bounds_are_rejected():
    singleton = tiny_spec(rhymes=("a", "a", "b", None))
    report = assess_feasibility(singleton, max_lines=3, max_stanzas=1, max_syllables=3)

    assert not report.feasible
    assert not report.check("nontrivial_rhyme_groups").passed
    assert not report.check("bounded_line_count").passed
    assert not report.check("bounded_syllables").passed


def test_mutation_crossover_and_hashes_are_deterministic():
    left = tiny_spec("left")
    right = tiny_spec("right", stanza_lengths=(2, 2), rhymes=("a", "a", "b", "b"))

    assert mutate_spec(left, seed=19).to_dict() == mutate_spec(left, seed=19).to_dict()
    crossed = crossover_specs(left, right, seed=23)
    assert crossed.to_dict() == crossover_specs(left, right, seed=23).to_dict()
    assert len(crossed.stanzas) >= 2
    assert candidate_hash(left) == candidate_hash(
        json.loads(json.dumps(left.to_dict()))
    )
    assert len(candidate_hash(crossed)) == 64


def test_infeasible_candidate_is_rejected_before_objective_scoring():
    class NoCallScorer:
        def score(self, spec, feasibility):
            raise AssertionError("an infeasible candidate reached the scorer")

    invalid = tiny_spec(stresses=None, repeats={2: 1})
    with pytest.raises(InfeasibleCandidateError) as caught:
        evaluate_candidate(invalid, objective_scorer=NoCallScorer())

    assert "repeat_rhyme_compatibility" in caught.value.report.failed_checks


def test_objective_hook_components_are_preserved_after_feasibility():
    class FixedScorer:
        def score(self, spec, feasibility):
            assert feasibility.feasible
            return {"constraint_density": 0.25, "total": 0.25}

    candidate = evaluate_candidate(tiny_spec(), objective_scorer=FixedScorer())

    assert candidate.score_components["objective.constraint_density"] == 0.25
    assert candidate.scorer == "deterministic_structural_plus_objective_hook"
    assert candidate.score == pytest.approx(
        (candidate.score_components["structural.total"] + 0.25) / 2
    )


def test_bounded_search_has_deterministic_lineage_and_diverse_shortlist():
    parents = [
        tiny_spec("alpha"),
        tiny_spec("beta", stanza_lengths=(2, 2), rhymes=("a", "a", "b", "b")),
    ]
    config = ProposerConfig(
        seed=31,
        generations=3,
        population_size=10,
        shortlist_size=4,
        max_lines=9,
        max_stanzas=5,
        max_syllables=8,
        crossover_probability=0.4,
        diversity_weight=0.55,
    )

    first = propose_shortlist(parents, config=config)
    second = propose_shortlist(parents, config=config)

    assert first == second
    assert first["m5"]["mode"] == "specification_only"
    assert first["m5"]["m4_model_scoring"] == "unavailable_data_gate_blocked"
    assert not first["m5"]["skeleton_instantiation"]
    assert len(first["shortlist"]) >= 2
    assert [item["selected_rank"] for item in first["shortlist"]] == list(
        range(1, len(first["shortlist"]) + 1)
    )
    assert any(
        structural_distance(
            GenerativeFormSpec.from_dict(left["spec"]),
            GenerativeFormSpec.from_dict(right["spec"]),
        )
        > 0
        for index, left in enumerate(first["shortlist"])
        for right in first["shortlist"][index + 1 :]
    )
    for record in first["shortlist"]:
        assert record["lineage"]["generation"] >= 1
        assert record["lineage"]["parents"]
        assert record["lineage"]["operator"]
        assert record["feasibility"]["feasible"]
        assert record["score_components"]
        assert record["novelty"]["known_parent_distances"]
    assert sum(
        generation["proposal_attempts"] for generation in first["generations"]
    ) == config.generations * config.population_size
    assert all(
        "score" not in rejection and rejection["rejected_before_scoring"]
        for rejection in first["rejections"]
    )


def test_m5_cli_returns_shortlist(monkeypatch, capsys):
    from form_model.cli import main

    expected = {"m5": {"status": "shortlist_ready"}, "shortlist": []}
    monkeypatch.setattr("form_model.m5_proposer.run_m5_config", lambda _: expected)
    assert main(["m5-propose", "configs/m5-small.json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
