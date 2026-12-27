#!/usr/bin/env python3
"""Compare form outcomes between two future-annotation evaluation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != "evaluated":
            continue
        for check in row["checks"]:
            key = (row["id"], check["name"])
            rows[key] = {
                "id": row["id"],
                "name": check["name"],
                "expected": check["expected"],
                "actual": check["actual"],
                "agreement": check["agreement"],
            }
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    baseline = load(Path(args.baseline))
    candidate = load(Path(args.candidate))
    shared = baseline.keys() & candidate.keys()
    fixed = [
        baseline[key]
        for key in shared
        if not baseline[key]["agreement"] and candidate[key]["agreement"]
    ]
    introduced = [
        candidate[key]
        for key in shared
        if baseline[key]["agreement"] and not candidate[key]["agreement"]
    ]
    changed = [
        {"baseline": baseline[key], "candidate": candidate[key]}
        for key in shared
        if (
            baseline[key]["expected"] != candidate[key]["expected"]
            or baseline[key]["actual"] != candidate[key]["actual"]
        )
    ]
    report = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        "baseline_checks": len(baseline),
        "candidate_checks": len(candidate),
        "fixed_count": len(fixed),
        "introduced_count": len(introduced),
        "changed_count": len(changed),
        "expected_annotation_changes": sum(
            baseline[key]["expected"] != candidate[key]["expected"] for key in shared
        ),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "regression.json").write_text(json.dumps(report, indent=2) + "\n")
    write(output / "fixed.jsonl", fixed)
    write(output / "introduced.jsonl", introduced)
    write(output / "changed.jsonl", changed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
