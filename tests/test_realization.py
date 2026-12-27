import json

from form_model.grammar import GENERATIVE_SPECS, GenerativeFormSpec
from form_model.realization import run_realizer_checks, write_realization
from form_model.realizer import TemplatedRealizer


def test_generative_spec_json_roundtrip():
    for spec in GENERATIVE_SPECS.values():
        restored = GenerativeFormSpec.from_dict(spec.to_dict())
        assert restored.to_dict() == spec.to_dict()


def test_realization_is_deterministic():
    realizer = TemplatedRealizer()
    spec = GENERATIVE_SPECS["rhymed_quatrain"]
    first = realizer.realize(spec, seed=42)
    second = realizer.realize(spec, seed=42)
    different = realizer.realize(spec, seed=43)
    assert first.text == second.text
    assert first.text != different.text


def test_refrain_mutation_does_not_change_source_lines():
    realizer = TemplatedRealizer()
    poem = realizer.realize(GENERATIVE_SPECS["refrain_octave"], seed=42)
    miss = realizer.mutate(poem, "repetition")
    mutated_lines = [line for line in miss.text.splitlines() if line.strip()]
    original_lines = [line for line in poem.text.splitlines() if line.strip()]
    assert miss.mutation["line"] in {5, 7}
    assert mutated_lines[0] == original_lines[0]
    assert mutated_lines[2] == original_lines[2]
    assert (
        mutated_lines[miss.mutation["line"] - 1]
        != original_lines[miss.mutation["line"] - 1]
    )


def test_realizer_check_passes_all_builtin_forms(tmp_path):
    summary = run_realizer_checks(seeds=(42,), output_dir=tmp_path)
    assert summary["check_pass"]
    assert summary["positive_matches"] == summary["positive_instances"] == 3
    assert summary["near_misses_flagged"] == summary["near_misses"] == 7
    assert summary["intended_constraints_detected"] == 7
    instances = (tmp_path / "instances.jsonl").read_text().splitlines()
    assert len(instances) == 10


def test_custom_json_spec_path(tmp_path):
    spec = GENERATIVE_SPECS["rhymed_quatrain"]
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec.to_dict()))
    result = write_realization(
        str(path),
        seed=42,
        include_near_misses=True,
        analyze=True,
    )
    assert result["evaluation"]["status"] == "match"
    assert result["near_misses"]
