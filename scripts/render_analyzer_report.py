#!/usr/bin/env python3
"""Render the machine-readable analyzer summaries as one Markdown report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def metric_rows(metrics: dict[str, float], labels: dict[str, str]) -> str:
    return "\n".join(
        f"| {label} | {percent(metrics[key])} |"
        for key, label in labels.items()
        if key in metrics
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", default="reports/analyzer")
    parser.add_argument("--haider-dir", help="Override the Haider summary directory")
    parser.add_argument("--chicago-dir", help="Override the Chicago summary directory")
    args = parser.parse_args()
    root = Path(args.report_dir)
    root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    directories = {
        "haider": Path(args.haider_dir) if args.haider_dir else root / "haider",
        "chicago": Path(args.chicago_dir) if args.chicago_dir else root / "chicago",
    }
    for dataset, directory in directories.items():
        path = directory / "summary.json"
        summaries[dataset] = json.loads(path.read_text(encoding="utf-8"))

    haider = summaries["haider"]
    chicago = summaries["chicago"]
    links = {
        dataset: {
            name: os.path.relpath(directory / f"{name}.jsonl", root)
            for name in ("disagreements", "data_issues")
        }
        | {"summary": os.path.relpath(directory / "summary.json", root)}
        for dataset, directory in directories.items()
    }
    document = f"""# Analyzer agreement report

Analyzer evaluation requires agreement to be measured and reported; the project outline
does not define a minimum passing percentage. These results therefore report
coverage, errors, and disagreements without inventing a pass/fail threshold.
Machine-readable summaries and complete JSONL logs accompany this report.

## Haider EPG64 meter

- Source: `{haider["source"]}`
- Split: {haider.get("split", "all")}.
- Generated: {haider["generated_at"]}
- Corpus coverage: {haider["lines_evaluated"]} evaluated lines out of
  {haider["lines_seen"]} seen, across {haider["poems_evaluated"]} evaluated
  poems out of {haider["poems_seen"]} seen.
- Analyzer errors: {haider["analyzer_errors"]}; invalid gold records:
  {haider["invalid_gold_records"]}.

| Metric | Value |
| --- | ---: |
{
        metric_rows(
            haider["metrics"],
            {
                "exact_line_pattern_accuracy": "Exact best-parse line accuracy",
                "retained_alternative_pattern_coverage": (
                    "Gold found in retained alternatives"
                ),
                "length_match_rate": "Predicted/gold pattern length match",
                "position_accuracy_on_length_matched": (
                    "Position accuracy on length-matched lines"
                ),
                "foot_type_accuracy": "Derived foot-type accuracy",
                "foot_count_accuracy": "Foot-count accuracy",
                "beat_count_accuracy": "Beat-count accuracy",
                "hard_exact_line_pattern_accuracy": "Hard-label exact line accuracy",
                "hard_label_coverage": "Hard-label line coverage",
                "evaluation_coverage": "Line evaluation coverage",
            },
        )
    }

Logs: [disagreements]({links["haider"]["disagreements"]}) ·
[data issues]({links["haider"]["data_issues"]}) ·
[summary]({links["haider"]["summary"]})

## Chicago English rhyme

- Source: `{chicago["source"]}`
- Split: {chicago.get("split", "all")}.
- Generated: {chicago["generated_at"]}
- Accepted rhyme relations: {", ".join(chicago["analyzer"]["rhyme_types"])}.
- Corpus coverage: {chicago["stanzas_evaluated"]} evaluated stanzas out of
  {chicago["stanzas_seen"]} seen, across {chicago["poems_seen"]} poems.
- Analyzer errors: {chicago["analyzer_errors"]}; analyzer warnings:
  {chicago.get("analyzer_warnings", 0)}; invalid gold records:
  {chicago["invalid_gold_records"]}.
- Pair counts: {chicago["pair_true_positive"]} true positive,
  {chicago["pair_false_positive"]} false positive, and
  {chicago["pair_false_negative"]} false negative.

| Metric | Value |
| --- | ---: |
{
        metric_rows(
            chicago["metrics"],
            {
                "exact_scheme_accuracy": "Exact stanza-scheme accuracy",
                "pairwise_rhyme_precision": "Pairwise rhyme precision",
                "pairwise_rhyme_recall": "Pairwise rhyme recall",
                "pairwise_rhyme_f1": "Pairwise rhyme F1",
                "hard_exact_scheme_accuracy": "Hard-label exact scheme accuracy",
                "hard_pairwise_rhyme_precision": "Hard-label pair precision",
                "hard_pairwise_rhyme_recall": "Hard-label pair recall",
                "hard_pairwise_rhyme_f1": "Hard-label pair F1",
                "hard_label_coverage": "Hard-label stanza coverage",
                "evaluation_coverage": "Stanza evaluation coverage",
            },
        )
    }

Logs: [disagreements]({links["chicago"]["disagreements"]}) ·
[data issues]({links["chicago"]["data_issues"]}) ·
[summary]({links["chicago"]["summary"]})

## Reading the results

Haider's alternative coverage is an ambiguity diagnostic, not best-parse
accuracy. Position accuracy is conditional on equal pattern lengths and is
reported alongside the length match rate to avoid hiding length failures.
Chicago's pairwise scores can remain high when exact schemes fail, because one
missed or spurious link changes the partition of an entire stanza. Use the
JSONL records to inspect those cases individually.
"""
    destination = root / "report.md"
    destination.write_text(document, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
