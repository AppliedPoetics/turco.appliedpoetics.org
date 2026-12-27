import json
import subprocess
import sys


def test_regression_report_lists_fixed_introduced_and_changed(tmp_path):
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    (baseline / "summary.json").write_text(
        json.dumps({"metrics": {"score": 0.5, "baseline_only": 1.0}})
    )
    (candidate / "summary.json").write_text(
        json.dumps({"metrics": {"score": 0.75, "candidate_only": 1.0}})
    )
    baseline_rows = [
        {"poem_id": "a", "stanza": 1, "predicted_scheme": "abab"},
        {"poem_id": "b", "stanza": 1, "predicted_scheme": "aabb"},
        {"poem_id": "c", "stanza": 1, "predicted_scheme": "abcb"},
    ]
    candidate_rows = [
        {"poem_id": "a", "stanza": 1, "predicted_scheme": "abcb"},
        {"poem_id": "c", "stanza": 1, "predicted_scheme": "abcb"},
        {"poem_id": "d", "stanza": 1, "predicted_scheme": "abaa"},
    ]
    for directory, rows in ((baseline, baseline_rows), (candidate, candidate_rows)):
        (directory / "disagreements.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    output = tmp_path / "comparison"
    subprocess.run(
        [
            sys.executable,
            "scripts/compare_analyzer_reports.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--dataset",
            "chicago",
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads((output / "regression.json").read_text())
    assert report["fixed_count"] == 1
    assert report["introduced_count"] == 1
    assert report["changed_disagreement_count"] == 1
    assert report["metrics"]["score"]["delta"] == 0.25
    assert (output / "fixed.jsonl").read_text().count("\n") == 1
    assert (output / "introduced.jsonl").read_text().count("\n") == 1
