"""Fetch the immutable Turco model bundle, then start the inference API."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import boto3
from botocore.config import Config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(
    *,
    model_home: Path | None = None,
    archive_key: str | None = None,
    expected_sha256: str | None = None,
) -> None:
    """Download and verify a bundle unless this container already has it."""
    model_home = model_home or Path(
        os.environ.get("FORM_MODEL_HOME", "/opt/form-model")
    )
    manifest = model_home / "model-manifest.json"
    if manifest.is_file():
        print(f"Model bundle already present at {model_home}", flush=True)
        return

    access_key = os.environ.get("DO_TURCO_ACCESS")
    secret_key = os.environ.get("DO_TURCO_SECRET")
    if not access_key or not secret_key:
        raise RuntimeError("DO_TURCO_ACCESS and DO_TURCO_SECRET are required")

    bucket = os.environ.get("MODEL_BUCKET", "turco-applied-poetics")
    region = os.environ.get("MODEL_REGION", "nyc3")
    archive_key = archive_key or os.environ.get(
        "MODEL_ARCHIVE_KEY", "development/dist/form-model-m6-tags-v2.tar.gz"
    )
    expected_sha256 = expected_sha256 or os.environ.get(
        "MODEL_ARCHIVE_SHA256",
        "983cc759fc8dbce63ff6f9b6a92fb6300886ddb30f8c86f3af6d73773941f3d1",
    )
    endpoint = os.environ.get(
        "MODEL_ENDPOINT", f"https://{region}.digitaloceanspaces.com"
    )
    client = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            retries={"max_attempts": 8, "mode": "adaptive"},
            connect_timeout=15,
            read_timeout=120,
        ),
    )

    model_home.parent.mkdir(parents=True, exist_ok=True)
    archive_fd, archive_name = tempfile.mkstemp(prefix="turco-model-", suffix=".tar.gz")
    os.close(archive_fd)
    archive = Path(archive_name)
    staging = Path(
        tempfile.mkdtemp(prefix=".turco-model-", dir=model_home.parent)
    )
    try:
        print(f"Downloading model bundle s3://{bucket}/{archive_key}", flush=True)
        client.download_file(bucket, archive_key, str(archive))
        actual_sha256 = sha256_file(archive)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Model archive SHA-256 mismatch: expected {expected_sha256}, "
                f"got {actual_sha256}"
            )
        print(f"Verified model archive SHA-256 {actual_sha256}", flush=True)

        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(staging, filter="data")
        bundle_name = Path(archive_key).name.removesuffix(".tar.gz")
        extracted = staging / bundle_name
        if not (extracted / "model-manifest.json").is_file():
            raise RuntimeError("Model archive does not contain the expected bundle")
        os.replace(extracted, model_home)
        print(f"Model bundle installed at {model_home}", flush=True)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    download_model()
    if os.environ.get("FORM_TAG_MODEL_HOME") or os.environ.get(
        "TAG_MODEL_ARCHIVE_KEY"
    ):
        download_model(
            model_home=Path(
                os.environ.get("FORM_TAG_MODEL_HOME", "/opt/form-tag-model")
            ),
            archive_key=os.environ.get(
                "TAG_MODEL_ARCHIVE_KEY",
                "development/dist/form-model-m7-tags-v3.tar.gz",
            ),
            expected_sha256=os.environ.get(
                "TAG_MODEL_ARCHIVE_SHA256",
                "d35617d2d46571d547f7ea9310cda2cddbfe653fca7400f38aa4408ade21392b",
            ),
        )
    from form_model.inference_app import main as serve

    serve()


if __name__ == "__main__":
    main()
