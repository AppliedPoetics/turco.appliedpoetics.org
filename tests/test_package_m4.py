import importlib.util
import json
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "package_m4", Path(__file__).parents[1] / "scripts" / "package_m4.py"
)
package_m4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package_m4)
package_checkpoint = package_m4.package_checkpoint
sha256_file = package_m4.sha256_file


def checkpoint_files(tmp_path):
    source = tmp_path / "run" / "best_model"
    source.mkdir(parents=True)
    values = {
        "config.json": json.dumps({"model_type": "deberta-v2", "hidden_size": 768}),
        "model.safetensors": b"binary-weights",
        "option_head.pt": b"option-head",
        "tokenizer.json": json.dumps({"version": "1.0"}),
        "tokenizer_config.json": json.dumps({"cls_token": "[CLS]"}),
    }
    for name, value in values.items():
        (source / name).write_bytes(value if isinstance(value, bytes) else value.encode())
    temperature = tmp_path / "run" / "temperature.json"
    temperature.write_text(json.dumps({"choice": 1.1, "noul": 1.35, "score": 1.25}))
    return source, temperature


def test_package_checkpoint_creates_verifiable_bundle(tmp_path):
    source, temperature = checkpoint_files(tmp_path)
    output = tmp_path / "dist" / "form-model-test"
    result = package_checkpoint(source, temperature, output)
    manifest = json.loads((output / "model-manifest.json").read_text())
    assert manifest["architecture"] == "OptionDebertaClassifier"
    assert manifest["runtime"] == {
        "max_length": 384,
        "max_options": 16,
        "phonetic": True,
    }
    assert manifest["temperatures"]["score"] == 1.25
    for item in manifest["files"]:
        path = output / item["path"]
        assert path.stat().st_size == item["bytes"]
        assert sha256_file(path) == item["sha256"]
    archive = tmp_path / "dist" / "form-model-test.tar.gz"
    assert result["archive"] == str(archive)
    assert archive.is_file()
    assert (tmp_path / "dist" / "form-model-test.tar.gz.sha256").is_file()
    with tarfile.open(archive, "r:gz") as handle:
        names = set(handle.getnames())
    assert "form-model-test/best_model/model.safetensors" in names
    assert "form-model-test/model-manifest.json" in names


def test_package_checkpoint_refuses_overwrite(tmp_path):
    source, temperature = checkpoint_files(tmp_path)
    output = tmp_path / "bundle"
    package_checkpoint(source, temperature, output)
    with pytest.raises(FileExistsError):
        package_checkpoint(source, temperature, output)
