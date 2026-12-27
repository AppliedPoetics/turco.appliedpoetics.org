import json

from form_model.pipeline import format_pipeline_result, run_pipeline


def test_pipeline_builds_then_trains_from_same_dataset(tmp_path, monkeypatch):
    calls = []
    dataset = tmp_path / "dataset"
    checkpoint = tmp_path / "run" / "best_model"
    manifest = {"training": {"examples": 3}, "warnings": []}

    def build(data, **kwargs):
        calls.append(("build", data, kwargs))
        return manifest

    def train(config, **kwargs):
        calls.append(("train", config, kwargs))
        return {"best_model": str(checkpoint), "steps": 2}

    monkeypatch.setattr("form_model.pipeline.build_dataset", build)
    monkeypatch.setattr("form_model.pipeline.run_training", train)
    result = run_pipeline(
        config=tmp_path / "train.json",
        data=dataset,
        fixtures={"forms": []},
        smoke=True,
        device="cpu",
        output_dir=tmp_path / "run",
    )
    assert [call[0] for call in calls] == ["build", "train"]
    assert calls[1][2]["data"] == dataset
    assert calls[1][2]["smoke"] is True
    assert result["dataset_manifest"]["training"]["examples"] == 3
    assert (tmp_path / "run" / "pipeline-summary.json").exists()
    saved = json.loads((tmp_path / "run" / "pipeline-summary.json").read_text())
    assert saved["dataset"] == str(dataset)
    assert "Pipeline complete" in format_pipeline_result(result)


def test_pipeline_paraphrase_is_an_explicit_intermediate_step(tmp_path, monkeypatch):
    calls = []
    manifest = {"training": {"examples": 2}, "warnings": []}
    monkeypatch.setattr(
        "form_model.pipeline.build_dataset", lambda *args, **kwargs: manifest
    )
    monkeypatch.setattr(
        "form_model.pipeline.paraphrase_dataset",
        lambda data, variants: calls.append(("paraphrase", data, variants)) or manifest,
    )
    monkeypatch.setattr(
        "form_model.pipeline.run_training",
        lambda *args, **kwargs: {
            "best_model": str(tmp_path / "run" / "best_model"),
            "steps": 1,
        },
    )
    result = run_pipeline(
        config=tmp_path / "train.json",
        data=tmp_path / "dataset",
        paraphrase=True,
        paraphrase_variants=3,
    )
    assert calls == [("paraphrase", tmp_path / "dataset", 3)]
    assert result["pipeline"] == "dataset_build_and_train"
