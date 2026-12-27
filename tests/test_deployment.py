import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "package_m4", Path("scripts/package_m4.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sha256_file = module.sha256_file


def test_model_bundle_has_required_files_and_hashes(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "deberta-v2", "hidden_size": 768})
    )
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (checkpoint / "option_head.pt").write_bytes(b"head")
    (checkpoint / "tokenizer.json").write_text("{}")
    (checkpoint / "tokenizer_config.json").write_text("{}")
    temperature = tmp_path / "temperature.json"
    temperature.write_text('{"noul": 1.25}')

    result = module.package_checkpoint(
        checkpoint=checkpoint,
        temperature=temperature,
        output_dir=tmp_path / "bundle",
        max_length=384,
        max_options=16,
        phonetic=True,
    )
    archive = tmp_path / "bundle.tar.gz"
    manifest = json.loads((tmp_path / "bundle" / "model-manifest.json").read_text())

    assert manifest["run_id"] == tmp_path.name
    assert manifest["runtime"] == {
        "max_length": 384,
        "max_options": 16,
        "phonetic": True,
    }
    assert manifest["temperatures"] == {"noul": 1.25}
    weight_entry = next(
        item for item in manifest["files"] if item["path"] == "best_model/model.safetensors"
    )
    assert weight_entry["sha256"] == sha256_file(
        checkpoint / "model.safetensors"
    )
    assert weight_entry["bytes"] == len(b"weights")
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as handle:
        names = set(handle.getnames())
    assert "bundle/best_model/model.safetensors" in names
    assert "bundle/best_model/option_head.pt" in names
    assert "bundle/temperature.json" in names
    assert "bundle/model-manifest.json" in names
    assert result["archive_sha256"] == hashlib.sha256(
        archive.read_bytes()
    ).hexdigest()

    with pytest.raises(FileExistsError):
        module.package_checkpoint(
            checkpoint=checkpoint,
            temperature=temperature,
            output_dir=tmp_path / "bundle",
        )
