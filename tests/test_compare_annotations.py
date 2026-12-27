import json
import subprocess
import sys


def result(identifier, name, expected, actual, agreement):
    return {
        "id": identifier,
        "status": "evaluated",
        "checks": [
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                "agreement": agreement,
            }
        ],
    }


def test_annotation_regression_comparison(tmp_path):
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    baseline.write_text(
        json.dumps(result("a", "villanelle", "match", "not_match", False))
        + "\n"
        + json.dumps(result("b", "pantoum", "match", "match", True))
        + "\n"
        + json.dumps(result("c", "sestina", "match", "not_match", False))
        + "\n"
    )
    candidate.write_text(
        json.dumps(result("a", "villanelle", "match", "match", True))
        + "\n"
        + json.dumps(result("b", "pantoum", "not_match", "match", False))
        + "\n"
        + json.dumps(result("c", "sestina", "match", "not_match", False))
        + "\n"
    )
    output = tmp_path / "comparison"
    subprocess.run(
        [
            sys.executable,
            "scripts/compare_annotation_reports.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads((output / "regression.json").read_text())
    assert report["fixed_count"] == 1
    assert report["introduced_count"] == 1
    assert report["expected_annotation_changes"] == 1
    assert report["changed_count"] == 2
