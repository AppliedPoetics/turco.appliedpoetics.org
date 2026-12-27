import json
from dataclasses import replace

import pytest
from test_form_specs import pantoum_record

from form_model.dataset import (
    build_dataset,
    format_manifest,
    load_dataset,
    paraphrase_dataset,
)


class FakeAnalyzer:
    def analyze(self, text):
        return pantoum_record()


class FakeRealizer:
    pass


class FakeDatasetParaphraser:
    model = "fake-paraphraser"

    def paraphrase(self, triples):
        output = []
        for triple in triples:
            for index in (1, 2):
                parent = triple.source["example_id"]
                output.append(
                    replace(
                        triple,
                        question=replace(
                            triple.question,
                            text=f"Variant {index}: {triple.question.text}",
                        ),
                        source={
                            **triple.source,
                            "example_id": f"{parent}:p{index}",
                            "paraphrase": {
                                "model": self.model,
                                "variant": index,
                                "parent_example_id": parent,
                            },
                        },
                    )
                )
        return output


@pytest.fixture
def frozen_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr("form_model.dataset.FormAnalyzer", FakeAnalyzer)
    monkeypatch.setattr("form_model.dataset.TemplatedRealizer", FakeRealizer)
    poems = tmp_path / "poems.jsonl"
    rows = [
        {"id": "pantoum-a", "text": "A\nB\nC\nD", "form": "pantoum"},
        {
            "id": "pantoum-b",
            "text": "A\nB\nC\nD",
            "form_group": "refrain_octave",
        },
    ]
    poems.write_text("".join(json.dumps(row) + "\n" for row in rows))
    root = tmp_path / "form-v1"
    manifest = build_dataset(
        root,
        fixtures={"forms": []},
        poems_path=poems,
        holdout_forms=("refrain_octave",),
        holdout_operators=(),
    )
    return root, manifest


def test_dataset_build_writes_frozen_artifacts_and_coverage(frozen_dataset):
    root, manifest = frozen_dataset
    assert manifest["paraphrase"]["enabled"] is False
    assert manifest["training"]["named_forms"]["pantoum"]["positive"] == 2
    assert manifest["training"]["named_forms"]["villanelle"]["negative"] == 2
    assert manifest["splits"]["held_out_forms"]["train_examples"] > 0
    assert manifest["splits"]["held_out_forms"]["validation_examples"] > 0
    for name in (
        "canonical.jsonl",
        "training.jsonl",
        "manifest.json",
        "review.jsonl",
        "skipped.jsonl",
    ):
        assert (root / name).exists()
    canonical = (root / "canonical.jsonl").read_text()
    assert (root / "training.jsonl").read_text() == canonical
    triples, loaded = load_dataset(root)
    assert len(triples) == manifest["training"]["examples"]
    assert loaded["training"]["source_kinds"] == {"real_poem": len(triples)}
    assert all(triple.source["example_id"] for triple in triples)
    assert all(triple.source["poem_id"] for triple in triples)
    assert "Named-form coverage" in format_manifest(manifest)


def test_zero_positive_coverage_is_an_explicit_warning(tmp_path, monkeypatch):
    monkeypatch.setattr("form_model.dataset.FormAnalyzer", FakeAnalyzer)
    monkeypatch.setattr("form_model.dataset.TemplatedRealizer", FakeRealizer)
    # Limit generation to villanelle so the other forms have no positive labels.
    poems = tmp_path / "one.jsonl"
    poems.write_text(
        json.dumps({"text": "A\nB\nC\nD", "named_forms": ["villanelle"]}) + "\n"
    )
    manifest = build_dataset(
        tmp_path / "coverage",
        fixtures={"forms": []},
        poems_path=poems,
        holdout_forms=(),
        holdout_operators=(),
    )
    assert any(
        "No positive named-form examples for pantoum" in item
        for item in manifest["warnings"]
    )


def test_paraphrase_is_explicit_and_preserves_canonical_data(frozen_dataset):
    root, original = frozen_dataset
    canonical_before = (root / "canonical.jsonl").read_text()
    manifest = paraphrase_dataset(root, paraphraser=FakeDatasetParaphraser())
    triples, _ = load_dataset(root)
    assert len(triples) == original["training"]["examples"] * 2
    assert (root / "canonical.jsonl").read_text() == canonical_before
    assert (root / "paraphrased.jsonl").exists()
    assert manifest["review_file"] == "paraphrase_review.jsonl"
    assert manifest["splits"]["held_out_forms"]["train_examples"] == (
        original["splits"]["held_out_forms"]["train_examples"] * 2
    )
    assert any("require semantic review" in item for item in manifest["warnings"])
    with pytest.raises(ValueError, match="already contains"):
        paraphrase_dataset(root, paraphraser=FakeDatasetParaphraser())


def test_training_reads_frozen_dataset(frozen_dataset, tmp_path, monkeypatch):
    root, manifest = frozen_dataset
    captured = {}

    class CaptureTrainer:
        def __init__(self, config):
            captured["config"] = config

        def train(self, triples):
            captured["triples"] = triples
            return {"examples": len(triples)}

    monkeypatch.setattr("form_model.training.FormModelTrainer", CaptureTrainer)
    from form_model.training import run_training

    config = tmp_path / "train.json"
    config.write_text("{}")
    summary = run_training(config, data=root)
    assert summary["examples"] == manifest["training"]["examples"]
    assert len(captured["triples"]) == manifest["training"]["examples"]
    assert all(triple.source["example_id"] for triple in captured["triples"])
