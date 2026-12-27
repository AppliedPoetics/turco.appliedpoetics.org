"""Immutable, self-describing directories for training artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def _write_json(path: Path, value: Any) -> bytes:
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return payload


@dataclass(slots=True)
class RunArtifacts:
    """A unique run directory whose completion marker is written last."""

    directory: Path
    run_id: str
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        base_directory: str | Path,
        *,
        config: dict[str, Any],
        runtime: dict[str, Any],
    ) -> "RunArtifacts":
        started = _utc_now()
        git = _git_metadata()
        commit = git["commit"]
        run_id = (
            f"{started:%Y%m%dT%H%M%SZ}-{commit[:12] if commit else 'nogit'}"
        )
        directory = Path(base_directory) / run_id
        directory.mkdir(parents=True, exist_ok=False)

        config_payload = _write_json(directory / "config.json", config)
        metadata = {
            "run_id": run_id,
            "status": "running",
            "started_at": _timestamp(started),
            "completed_at": None,
            "git": git,
            "config_sha256": hashlib.sha256(config_payload).hexdigest(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "form_model": _package_version("form-model"),
                "torch": torch.__version__,
                "transformers": _package_version("transformers"),
                "cuda": torch.version.cuda,
                "hip": torch.version.hip,
            },
            "runtime": runtime,
        }
        _write_json(directory / "run.json", metadata)
        return cls(directory=directory, run_id=run_id, metadata=metadata)

    def complete(self) -> None:
        completed = _utc_now()
        self.metadata["status"] = "completed"
        self.metadata["completed_at"] = _timestamp(completed)
        _write_json(self.directory / "run.json", self.metadata)
        (self.directory / "COMPLETED").write_text(
            _timestamp(completed) + "\n", encoding="utf-8"
        )
