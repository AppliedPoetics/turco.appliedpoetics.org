#!/usr/bin/env python3
"""Fetch pinned, sparse copies of the external M0 gold corpora."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

SOURCES = {
    "haider": {
        "repository": "https://github.com/tnhaider/metrical-tagging-in-the-wild.git",
        "commit": "3934b28bec7177850343d452ccc4df9c6e70ae0e",
        "sparse": ["data/English/SmallGold"],
        "license": (
            "No repository-wide license; individual TEI files retain "
            "Project Gutenberg notices."
        ),
    },
    "chicago": {
        "repository": "https://github.com/sravanareddy/rhymedata.git",
        "commit": "ba25424061778b97b7bcb1dac5b19beac257c8c2",
        "sparse": ["english_raw", "english_gold"],
        "license": "Public-domain poetry and annotations, according to README.txt.",
    },
}


def run(*arguments: str) -> str:
    result = subprocess.run(arguments, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def fetch(name: str, root: Path) -> dict[str, object]:
    source = SOURCES[name]
    destination = root / name
    if not (destination / ".git").exists():
        if destination.exists():
            raise RuntimeError(f"{destination} exists but is not a Git checkout")
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            str(source["repository"]),
            str(destination),
        )
    run("git", "-C", str(destination), "sparse-checkout", "set", *source["sparse"])
    current = run("git", "-C", str(destination), "rev-parse", "HEAD")
    if current != source["commit"]:
        run(
            "git",
            "-C",
            str(destination),
            "fetch",
            "--depth",
            "1",
            "origin",
            str(source["commit"]),
        )
        run("git", "-C", str(destination), "checkout", str(source["commit"]))
    actual = run("git", "-C", str(destination), "rev-parse", "HEAD")
    if actual != source["commit"]:
        raise RuntimeError(
            f"Could not check out pinned {name} commit {source['commit']}"
        )
    return {
        "repository": source["repository"],
        "commit": actual,
        "path": str(destination),
        "sparse_paths": source["sparse"],
        "license_note": source["license"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/sources")
    args = parser.parse_args()
    root = Path(args.data_dir)
    manifest = {name: fetch(name, root) for name in SOURCES}
    manifest["cmudict"] = {
        "repository": "https://github.com/cmusphinx/cmudict.git",
        "commit": "74790861f652b15e4ac49015a90074ad62a27690",
        "path": "src/form_model/resources/cmudict/cmudict.dict",
        "license_note": (
            "BSD-style upstream data license; see "
            "src/form_model/resources/cmudict/LICENSE."
        ),
    }
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)


if __name__ == "__main__":
    main()
