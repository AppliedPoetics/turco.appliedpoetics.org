"""Upload resumable development artifacts to the project DigitalOcean Space."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "turco-applied-poetics"
PREFIX = "development"
ENDPOINT = "https://nyc3.digitaloceanspaces.com"
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def files_below(path: Path) -> Iterable[Path]:
    if not path.exists():
        return
    if path.is_file():
        yield path
        return
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and not SKIP_PARTS.intersection(candidate.parts):
            yield candidate


def successful_runs() -> Iterable[Path]:
    for project in ("m3-small", "m3-smoke"):
        if (ROOT / "checkpoints" / project).is_dir():
            yield from files_below(ROOT / "checkpoints" / project)
    for parent in (ROOT / "checkpoints").glob("m4-*"):
        if not parent.is_dir():
            continue
        for run in parent.iterdir():
            if run.is_dir() and (run / "best_model").is_dir():
                yield from files_below(run)


def inventory() -> list[Path]:
    sources = ROOT / "data" / "sources"
    included = [
        sources / "en.zip",
        sources / "manifest.json",
        sources / "poetree-rights.json",
        sources / "gutenberg-ebook-mapping.json",
        sources / "gutenberg-ebook-mapping.csv",
        sources / "pg_catalog.csv",
        sources / "haider",
        sources / "chicago",
        sources / "poetree-m4",
        sources / "poetree-m4-full" / "accepted.jsonl",
        sources / "poetree-m4-full" / "summary.json",
        sources / "poetree-m4-full" / "report.json",
        sources / "poetree-m4-full" / "NOTICE",
        sources / "poetree-m4-full" / "analysis",
        sources / "poetree-m4-full" / "partitioned",
        ROOT / "dist",
    ]
    paths = {path for item in included for path in files_below(item)}
    paths.discard(ROOT / "dist" / "development-upload-manifest.json")
    paths.update(successful_runs())
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def current_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def manifest(paths: list[Path], *, hashes: bool) -> dict[str, Any]:
    files = []
    for path in paths:
        item = {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
        }
        if hashes:
            item["sha256"] = sha256_file(path)
        files.append(item)
    return {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": current_commit(),
        "bucket": BUCKET,
        "prefix": PREFIX,
        "endpoint": ENDPOINT,
        "root_layout": "Extract/download the development prefix into the repository root.",
        "excluded": [
            ".venv",
            "data/sources/en/ (redundant with en.zip and accepted.jsonl)",
            "analysis-input/ (rebuildable from accepted.jsonl)",
            "failed runs without best_model",
        ],
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def resume_document(commit: str) -> str:
    return f"""# Resume development

1. Clone https://github.com/AppliedPoetics/turco.appliedpoetics.org.git.
2. Check out `{commit}` or a later compatible commit.
3. Download `s3://{BUCKET}/{PREFIX}/` into the repository root, preserving paths.
4. Run `uv sync --extra dev`.
5. Install the appropriate PyTorch backend. This project used ROCm 10.2 with
   `torch[device-gfx942]==2.15.0+rocm10.2.0` on AMD; use `--no-sync` afterward.
6. Use `data/sources/poetree-m4-full/partitioned/splits.json` to reproduce the
   full split. `configs/m4-full.json` and `configs/m5-full.json` contain the
   exact training/proposal configurations. Update the hard-coded M4/M5 run ID
   only if you intend to start a new run from a different checkpoint.

The development prefix mirrors the repository layout. Failed runs, virtual
environments, and redundant extracted source files are intentionally excluded.
"""


def parse_credential(value: str) -> tuple[str, str]:
    value = value.strip()
    if value.startswith("{"):
        payload = json.loads(value)
        access = payload.get("access_key") or payload.get("aws_access_key_id")
        secret = payload.get("secret_key") or payload.get("aws_secret_access_key")
        if access and secret:
            return access, secret
        raise ValueError("Credential JSON requires access_key and secret_key")
    if ":" in value:
        access, secret = value.split(":", 1)
    elif " " in value:
        access, secret = value.split(None, 1)
    else:
        raise ValueError(
            "TURCO_DO_SPACE must be 'access_key:secret_key', 'access_key secret_key', or credential JSON"
        )
    if not access.strip() or not secret.strip():
        raise ValueError("DigitalOcean Spaces credentials cannot be empty")
    return access.strip(), secret.strip()


def upload(paths: list[Path], details: dict[str, Any]) -> None:
    import boto3
    from boto3.s3.transfer import TransferConfig

    credential = os.environ.get("TURCO_DO_SPACE")
    if not credential:
        raise RuntimeError("TURCO_DO_SPACE is not set in the OpenCode service environment")
    access, secret = parse_credential(credential)
    client = boto3.client(
        "s3",
        region_name="nyc3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
    )
    client.head_bucket(Bucket=BUCKET)
    config = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )
    for index, path in enumerate(paths, 1):
        key = f"{PREFIX}/{path.relative_to(ROOT).as_posix()}"
        print(f"[{index}/{len(paths)}] {key}", flush=True)
        client.upload_file(str(path), BUCKET, key, Config=config)
    commit = current_commit()
    client.put_object(
        Bucket=BUCKET,
        Key=f"{PREFIX}/RESUME.md",
        Body=resume_document(commit).encode("utf-8"),
        ContentType="text/markdown",
    )
    client.put_object(
        Bucket=BUCKET,
        Key=f"{PREFIX}/manifest.json",
        Body=(json.dumps(details, indent=2) + "\n").encode("utf-8"),
        ContentType="application/json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hash", action="store_true", help="Hash every artifact")
    parser.add_argument("--upload", action="store_true", help="Perform the upload")
    args = parser.parse_args()
    if args.upload and not os.environ.get("TURCO_DO_SPACE"):
        raise RuntimeError(
            "TURCO_DO_SPACE is not set in the OpenCode service environment"
        )
    paths = inventory()
    details = manifest(paths, hashes=args.hash or args.upload)
    output = ROOT / "dist" / "development-upload-manifest.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "file_count": details["file_count"],
        "total_bytes": details["total_bytes"],
        "manifest": str(output),
        "destination": f"s3://{BUCKET}/{PREFIX}/",
        "dry_run": args.dry_run,
    }, indent=2))
    if args.upload:
        upload(paths, details)


if __name__ == "__main__":
    main()
