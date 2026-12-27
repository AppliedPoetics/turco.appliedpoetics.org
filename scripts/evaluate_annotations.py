#!/usr/bin/env python3
"""Evaluate a versioned future-annotation bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from form_model.annotations import AnnotationBundle, evaluate_annotation_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", help="Bundle directory with metadata.json and records.jsonl"
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = evaluate_annotation_bundle(AnnotationBundle.load(args.data_dir))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = report.pop("results")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "results.jsonl").write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
