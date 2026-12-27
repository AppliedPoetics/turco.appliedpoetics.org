"""Create a checksummed, self-contained M4 inference bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "option_head.pt",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def package_checkpoint(
    checkpoint: str | Path,
    temperature: str | Path,
    output_dir: str | Path,
    *,
    max_length: int = 384,
    max_options: int = 16,
    phonetic: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    source = Path(checkpoint).resolve()
    temperature_path = Path(temperature).resolve()
    destination = Path(output_dir).resolve()
    for name in REQUIRED_CHECKPOINT_FILES:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {source / name}")
    if not temperature_path.is_file():
        raise FileNotFoundError(f"Missing temperature file: {temperature_path}")
    if destination.exists() and any(destination.iterdir()) and not force:
        raise FileExistsError(
            f"Refusing to overwrite nonempty bundle directory: {destination}"
        )
    archive = destination.with_suffix(".tar.gz")
    checksum_path = Path(str(archive) + ".sha256")
    for path in (archive, checksum_path):
        if path.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite archive: {path}")

    destination.mkdir(parents=True, exist_ok=True)
    model_destination = destination / "best_model"
    model_destination.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_CHECKPOINT_FILES:
        copied = model_destination / name
        shutil.copy2(source / name, copied)
        copied.chmod(0o644)
    copied_temperature = destination / "temperature.json"
    shutil.copy2(temperature_path, copied_temperature)
    copied_temperature.chmod(0o644)

    temperatures = json.loads(copied_temperature.read_text(encoding="utf-8"))
    model_config = json.loads(
        (model_destination / "config.json").read_text(encoding="utf-8")
    )
    files = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name != "model-manifest.json":
            files.append(
                {
                    "path": path.relative_to(destination).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    manifest = {
        "format_version": 1,
        "run_id": source.parent.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "OptionDebertaClassifier",
        "backbone_config": model_config,
        "runtime": {
            "max_length": max_length,
            "max_options": max_options,
            "phonetic": phonetic,
        },
        "temperatures": temperatures,
        "files": files,
    }
    (destination / "model-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.make_archive(
        str(destination),
        "gztar",
        root_dir=destination.parent,
        base_dir=destination.name,
    )
    archive_digest = sha256_file(archive)
    checksum_path.write_text(
        f"{archive_digest}  {archive.name}\n", encoding="utf-8"
    )
    return {
        "bundle": str(destination),
        "manifest": str(destination / "model-manifest.json"),
        "archive": str(archive),
        "archive_sha256": archive_digest,
        "archive_bytes": archive.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--temperature", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-options", type=int, default=16)
    parser.add_argument("--no-phonetic", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = package_checkpoint(
        args.checkpoint,
        args.temperature,
        args.output_dir,
        max_length=args.max_length,
        max_options=args.max_options,
        phonetic=not args.no_phonetic,
        force=args.force,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
