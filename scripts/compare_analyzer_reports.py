#!/usr/bin/env python3
"""Compare two analyzer runs, including fixed and introduced disagreements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def identity(row: dict, dataset: str) -> tuple:
    if dataset == "chicago":
        return row["poem_id"], row["stanza"]
    return row["poem_id"], row["line"]


def predicted(row: dict, dataset: str) -> object:
    return row["predicted_scheme"] if dataset == "chicago" else row["predicted_pattern"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--dataset", choices=("chicago", "haider"), required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    baseline_dir = Path(args.baseline)
    candidate_dir = Path(args.candidate)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    baseline_summary = json.loads((baseline_dir / "summary.json").read_text())
    candidate_summary = json.loads((candidate_dir / "summary.json").read_text())
    baseline_rows = load_jsonl(baseline_dir / "disagreements.jsonl")
    candidate_rows = load_jsonl(candidate_dir / "disagreements.jsonl")
    baseline = {identity(row, args.dataset): row for row in baseline_rows}
    candidate = {identity(row, args.dataset): row for row in candidate_rows}

    fixed = [row for key, row in baseline.items() if key not in candidate]
    introduced = [row for key, row in candidate.items() if key not in baseline]
    changed = [
        {"baseline": baseline[key], "candidate": candidate[key]}
        for key in baseline.keys() & candidate.keys()
        if predicted(baseline[key], args.dataset)
        != predicted(candidate[key], args.dataset)
    ]
    metrics = {
        key: {
            "baseline": baseline_summary["metrics"].get(key),
            "candidate": candidate_summary["metrics"].get(key),
            "delta": (
                candidate_summary["metrics"][key] - baseline_summary["metrics"][key]
                if key in baseline_summary["metrics"]
                and key in candidate_summary["metrics"]
                else None
            ),
        }
        for key in baseline_summary["metrics"].keys()
        | candidate_summary["metrics"].keys()
    }
    report = {
        "dataset": args.dataset,
        "baseline": str(baseline_dir),
        "candidate": str(candidate_dir),
        "baseline_disagreements": len(baseline),
        "candidate_disagreements": len(candidate),
        "fixed_count": len(fixed),
        "introduced_count": len(introduced),
        "changed_disagreement_count": len(changed),
        "metrics": metrics,
    }
    (output / "regression.json").write_text(json.dumps(report, indent=2) + "\n")
    write_jsonl(output / "fixed.jsonl", fixed)
    write_jsonl(output / "introduced.jsonl", introduced)
    write_jsonl(output / "changed.jsonl", changed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
