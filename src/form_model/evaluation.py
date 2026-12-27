"""Analyzer agreement measurements and disagreement logs."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from form_model.analyzer import FormAnalyzer
from form_model.datasets.chicago import iter_chicago_poems
from form_model.datasets.haider import iter_haider_poems
from form_model.rhyme import canonical_groups, groups_to_scheme, rhyme_pairs
from form_model.splits import DataSplit, poem_in_split


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _pair_metrics(gold: list[int], predicted: list[int]) -> dict[str, Any]:
    gold_pairs = rhyme_pairs(gold)
    predicted_pairs = rhyme_pairs(predicted)
    true_positive = len(gold_pairs & predicted_pairs)
    false_positive = len(predicted_pairs - gold_pairs)
    false_negative = len(gold_pairs - predicted_pairs)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": _ratio(true_positive, true_positive + false_positive),
        "recall": _ratio(true_positive, true_positive + false_negative),
        "f1": _ratio(
            2 * true_positive, 2 * true_positive + false_positive + false_negative
        ),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def _write_jsonl(handle: Any, value: dict[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _base_summary(dataset: str, source: str, analyzer: FormAnalyzer) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analyzer": {
            "name": "form-model",
            "version": "0.6.0",
            "prosodic_version": version("prosodic"),
            "rhyme_types": list(analyzer.rhyme_types),
            "include_repetition": getattr(analyzer, "include_repetition", True),
            "slant_nucleus_max": getattr(analyzer, "slant_nucleus_max", None),
            "rhyme_grouping": getattr(analyzer, "rhyme_grouping", "hybrid"),
            "rhyme_merge_min_support": getattr(
                analyzer, "rhyme_merge_min_support", 1.0
            ),
            "poem_meter": getattr(analyzer, "poem_meter", False),
            "poem_meter_max_delta": getattr(analyzer, "poem_meter_max_delta", None),
            "max_alternatives": getattr(analyzer, "max_alternatives", 32),
        },
    }


def evaluate_chicago(
    path: str | Path,
    *,
    analyzer: FormAnalyzer | None = None,
    output_dir: str | Path = "reports/analyzer/chicago",
    limit: int | None = None,
    authors: set[str] | None = None,
    split: DataSplit = "all",
) -> dict[str, Any]:
    """Evaluate local stanza schemes and pairwise rhyme decisions."""
    analyzer = analyzer or FormAnalyzer()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = _base_summary(
        "Chicago Rhyming Poetry Corpus (English)", str(path), analyzer
    )
    summary["split"] = split
    summary.update(
        {
            "poems_seen": 0,
            "stanzas_seen": 0,
            "stanzas_evaluated": 0,
            "exact_scheme_matches": 0,
            "pair_true_positive": 0,
            "pair_false_positive": 0,
            "pair_false_negative": 0,
            "label_status_counts": {"hard": 0, "soft": 0, "abstain": 0},
            "hard_stanzas": 0,
            "hard_exact_scheme_matches": 0,
            "hard_pair_true_positive": 0,
            "hard_pair_false_positive": 0,
            "hard_pair_false_negative": 0,
            "analyzer_errors": 0,
            "analyzer_warnings": 0,
            "invalid_gold_records": 0,
        }
    )
    stop = False
    with (
        (output / "disagreements.jsonl").open("w", encoding="utf-8") as disagreements,
        (output / "data_issues.jsonl").open("w", encoding="utf-8") as issues,
    ):
        for poem in iter_chicago_poems(path):
            if stop:
                break
            if authors is not None and poem.source_path.stem not in authors:
                continue
            if not poem_in_split(poem.identifier, split):
                continue
            summary["poems_seen"] += 1
            try:
                poem_record = analyzer.analyze(
                    "\n\n".join(stanza.text for stanza in poem.stanzas),
                    source={"corpus": "chicago", "poem_id": poem.identifier},
                    meter=False,
                    rhyme=True,
                    poem_structure=False,
                )
            except Exception:
                poem_record = None
            for stanza in poem.stanzas:
                if limit is not None and summary["stanzas_seen"] >= limit:
                    stop = True
                    break
                summary["stanzas_seen"] += 1
                identity = {
                    "poem_id": poem.identifier,
                    "title": poem.title,
                    "author": poem.author,
                    "source_path": str(poem.source_path),
                    "stanza": stanza.number,
                }
                if len(stanza.rhyme) != len(stanza.lines) or not stanza.rhyme:
                    summary["invalid_gold_records"] += 1
                    _write_jsonl(
                        issues,
                        {
                            **identity,
                            "reason": "gold_scheme_length_mismatch",
                            "line_count": len(stanza.lines),
                            "gold_labels": list(stanza.rhyme),
                        },
                    )
                    continue
                try:
                    if poem_record is None:
                        record = analyzer.analyze(
                            stanza.text,
                            source={"corpus": "chicago", **identity},
                            meter=False,
                            rhyme=True,
                            poem_structure=False,
                        )
                        predicted_stanza = record.stanzas[0]
                        active_record = record
                    else:
                        predicted_stanza = poem_record.stanzas[stanza.number - 1]
                        active_record = poem_record
                    predicted = predicted_stanza.rhyme_groups
                except Exception as error:  # keep corpus evaluation batch-resilient
                    summary["analyzer_errors"] += 1
                    _write_jsonl(
                        issues,
                        {**identity, "reason": "analyzer_error", "error": str(error)},
                    )
                    continue

                local_line_numbers = {
                    number: index + 1
                    for index, number in enumerate(predicted_stanza.lines)
                }
                for warning in active_record.warnings:
                    if warning["code"] != "prosodic_input_sanitized":
                        continue
                    warning_lines = set(warning.get("lines", []))
                    if warning_lines and not warning_lines.intersection(
                        predicted_stanza.lines
                    ):
                        continue
                    summary["analyzer_warnings"] += 1
                    _write_jsonl(
                        issues,
                        {
                            **identity,
                            "reason": "analyzer_warning",
                            "warning": warning,
                        },
                    )
                gold = canonical_groups(stanza.rhyme)
                metrics = _pair_metrics(gold, predicted)
                exact = groups_to_scheme(gold) == groups_to_scheme(predicted)
                summary["stanzas_evaluated"] += 1
                summary["exact_scheme_matches"] += int(exact)
                summary["pair_true_positive"] += metrics["true_positive"]
                summary["pair_false_positive"] += metrics["false_positive"]
                summary["pair_false_negative"] += metrics["false_negative"]
                label_status = predicted_stanza.label_status
                summary["label_status_counts"][label_status] += 1
                if label_status == "hard":
                    summary["hard_stanzas"] += 1
                    summary["hard_exact_scheme_matches"] += int(exact)
                    summary["hard_pair_true_positive"] += metrics["true_positive"]
                    summary["hard_pair_false_positive"] += metrics["false_positive"]
                    summary["hard_pair_false_negative"] += metrics["false_negative"]
                if not exact:
                    _write_jsonl(
                        disagreements,
                        {
                            **identity,
                            "lines": list(stanza.lines),
                            "gold_labels": list(stanza.rhyme),
                            "gold_scheme": groups_to_scheme(gold),
                            "predicted_scheme": groups_to_scheme(predicted),
                            "predicted_groups": predicted,
                            "label_status": label_status,
                            "predicted_links": [
                                {
                                    "first_line": local_line_numbers[link.first_line],
                                    "second_line": local_line_numbers[link.second_line],
                                    "type": link.type,
                                    "distance": link.distance,
                                }
                                for link in predicted_stanza.rhyme_links
                            ],
                            "pairwise": metrics,
                        },
                    )

    true_positive = summary["pair_true_positive"]
    false_positive = summary["pair_false_positive"]
    false_negative = summary["pair_false_negative"]
    summary["metrics"] = {
        "exact_scheme_accuracy": _ratio(
            summary["exact_scheme_matches"], summary["stanzas_evaluated"]
        ),
        "pairwise_rhyme_precision": _ratio(
            true_positive, true_positive + false_positive
        ),
        "pairwise_rhyme_recall": _ratio(true_positive, true_positive + false_negative),
        "pairwise_rhyme_f1": _ratio(
            2 * true_positive, 2 * true_positive + false_positive + false_negative
        ),
        "evaluation_coverage": _ratio(
            summary["stanzas_evaluated"], summary["stanzas_seen"]
        ),
    }
    hard_tp = summary["hard_pair_true_positive"]
    hard_fp = summary["hard_pair_false_positive"]
    hard_fn = summary["hard_pair_false_negative"]
    summary["metrics"].update(
        {
            "hard_label_coverage": _ratio(
                summary["hard_stanzas"], summary["stanzas_evaluated"]
            ),
            "hard_exact_scheme_accuracy": _ratio(
                summary["hard_exact_scheme_matches"], summary["hard_stanzas"]
            ),
            "hard_pairwise_rhyme_precision": _ratio(hard_tp, hard_tp + hard_fp),
            "hard_pairwise_rhyme_recall": _ratio(hard_tp, hard_tp + hard_fn),
            "hard_pairwise_rhyme_f1": _ratio(
                2 * hard_tp, 2 * hard_tp + hard_fp + hard_fn
            ),
        }
    )
    summary["analyzer_validation"] = {
        "status": "measured_and_reported"
        if summary["stanzas_evaluated"]
        else "not_measured",
        "note": (
            "Analyzer evaluation requires measurement and reporting; "
            "it does not set a minimum agreement threshold."
        ),
    }
    _write_json(output / "summary.json", summary)
    return summary


def _gold_pattern(meter: str) -> str | None:
    pattern = re.sub(r"[\s|]", "", meter)
    if not pattern or set(pattern) - {"-", "+"}:
        return None
    return pattern


def _gold_foot_type(meter: str) -> str | None:
    names = {
        "-+": "iambic",
        "+-": "trochaic",
        "--+": "anapestic",
        "+--": "dactylic",
        "++": "spondaic",
        "--": "pyrrhic",
    }
    feet = [names[foot] for foot in meter.split("|") if foot in names]
    if not feet:
        return None
    return Counter(feet).most_common(1)[0][0]


def _gold_foot_count(meter: str) -> int:
    return sum(bool(foot) for foot in meter.split("|"))


def evaluate_haider(
    path: str | Path,
    *,
    analyzer: FormAnalyzer | None = None,
    output_dir: str | Path = "reports/analyzer/haider",
    limit: int | None = None,
    split: DataSplit = "all",
) -> dict[str, Any]:
    """Evaluate best/alternative meter parses and derived foot labels."""
    analyzer = analyzer or FormAnalyzer()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = _base_summary(
        "Haider EPG64 SmallGold meter annotations", str(path), analyzer
    )
    summary["split"] = split
    summary.update(
        {
            "poems_seen": 0,
            "poems_evaluated": 0,
            "lines_seen": 0,
            "lines_evaluated": 0,
            "exact_pattern_matches": 0,
            "alternative_pattern_matches": 0,
            "length_matches": 0,
            "position_matches_on_length_matched": 0,
            "positions_on_length_matched": 0,
            "foot_type_evaluated": 0,
            "foot_type_matches": 0,
            "foot_count_evaluated": 0,
            "foot_count_matches": 0,
            "beat_count_evaluated": 0,
            "beat_count_matches": 0,
            "meter_status_counts": {"hard": 0, "soft": 0, "abstain": 0},
            "hard_meter_lines": 0,
            "hard_exact_pattern_matches": 0,
            "analyzer_errors": 0,
            "invalid_gold_records": 0,
        }
    )
    with (
        (output / "disagreements.jsonl").open("w", encoding="utf-8") as disagreements,
        (output / "data_issues.jsonl").open("w", encoding="utf-8") as issues,
    ):
        for poem in iter_haider_poems(path):
            if limit is not None and summary["poems_seen"] >= limit:
                break
            if not poem_in_split(poem.identifier, split):
                continue
            summary["poems_seen"] += 1
            summary["lines_seen"] += len(poem.lines)
            identity = {
                "poem_id": poem.identifier,
                "title": poem.title,
                "author": poem.author,
                "source_path": str(poem.source_path),
            }
            try:
                record = analyzer.analyze(
                    poem.text,
                    source={"corpus": "haider", **identity},
                    meter=True,
                    rhyme=False,
                    poem_structure=False,
                )
            except Exception as error:
                summary["analyzer_errors"] += 1
                _write_jsonl(
                    issues,
                    {**identity, "reason": "analyzer_error", "error": str(error)},
                )
                continue
            summary["poems_evaluated"] += 1
            poem_had_valid_line = False
            for gold_line, predicted_line in zip(poem.lines, record.lines, strict=True):
                gold = _gold_pattern(gold_line.meter)
                line_identity = {
                    **identity,
                    "line": gold_line.number,
                    "text": gold_line.text,
                }
                if gold is None:
                    summary["invalid_gold_records"] += 1
                    _write_jsonl(
                        issues,
                        {
                            **line_identity,
                            "reason": "invalid_gold_meter",
                            "gold": gold_line.meter,
                        },
                    )
                    continue
                poem_had_valid_line = True
                summary["lines_evaluated"] += 1
                predicted = (
                    predicted_line.meter.pattern
                    if predicted_line.meter is not None
                    else ""
                )
                exact = predicted == gold
                alternative = any(
                    parse.pattern == gold for parse in predicted_line.alternatives
                )
                summary["exact_pattern_matches"] += int(exact)
                meter_status = predicted_line.label_status.get("meter", "abstain")
                summary["meter_status_counts"][meter_status] += 1
                if meter_status == "hard":
                    summary["hard_meter_lines"] += 1
                    summary["hard_exact_pattern_matches"] += int(exact)
                summary["alternative_pattern_matches"] += int(alternative)
                if len(predicted) == len(gold):
                    summary["length_matches"] += 1
                    summary["position_matches_on_length_matched"] += sum(
                        first == second
                        for first, second in zip(predicted, gold, strict=True)
                    )
                    summary["positions_on_length_matched"] += len(gold)

                gold_foot_type = _gold_foot_type(gold_line.meter)
                predicted_foot_type = (
                    predicted_line.meter.foot_type
                    if predicted_line.meter is not None
                    else None
                )
                foot_type_reason = False
                if gold_foot_type is not None and predicted_foot_type is not None:
                    summary["foot_type_evaluated"] += 1
                    foot_type_match = gold_foot_type == predicted_foot_type
                    summary["foot_type_matches"] += int(foot_type_match)
                    foot_type_reason = not foot_type_match

                gold_foot_count = _gold_foot_count(gold_line.meter)
                predicted_foot_count = (
                    len(predicted_line.meter.feet)
                    if predicted_line.meter is not None
                    else None
                )
                foot_count_reason = False
                if gold_foot_count and predicted_foot_count is not None:
                    summary["foot_count_evaluated"] += 1
                    foot_count_match = gold_foot_count == predicted_foot_count
                    summary["foot_count_matches"] += int(foot_count_match)
                    foot_count_reason = not foot_count_match

                predicted_beat_count = (
                    predicted_line.meter.beat_count
                    if predicted_line.meter is not None
                    else None
                )
                beat_count_reason = False
                if gold_foot_count and predicted_beat_count is not None:
                    summary["beat_count_evaluated"] += 1
                    beat_count_match = gold_foot_count == predicted_beat_count
                    summary["beat_count_matches"] += int(beat_count_match)
                    beat_count_reason = not beat_count_match

                reasons = []
                if not exact:
                    reasons.append("meter_pattern")
                if foot_type_reason:
                    reasons.append("foot_type")
                if foot_count_reason:
                    reasons.append("foot_count")
                if beat_count_reason:
                    reasons.append("beat_count")
                if reasons:
                    _write_jsonl(
                        disagreements,
                        {
                            **line_identity,
                            "reasons": reasons,
                            "gold_meter": gold_line.meter,
                            "gold_pattern": gold,
                            "predicted_pattern": predicted,
                            "gold_foot_type": gold_foot_type,
                            "predicted_foot_type": predicted_foot_type,
                            "gold_foot_count": gold_foot_count,
                            "predicted_foot_count": predicted_foot_count,
                            "predicted_beat_count": predicted_beat_count,
                            "meter_selection": predicted_line.meter_selection,
                            "label_status": meter_status,
                            "gold_in_retained_alternatives": alternative,
                            "alternatives": [
                                {
                                    "pattern": parse.pattern,
                                    "foot_type": parse.foot_type,
                                    "feet": parse.feet,
                                    "score": parse.score,
                                    "weight": parse.weight,
                                    "beat_count": parse.beat_count,
                                }
                                for parse in predicted_line.alternatives
                            ],
                        },
                    )
            if not poem_had_valid_line:
                _write_jsonl(
                    issues, {**identity, "reason": "poem_has_no_valid_gold_lines"}
                )

    summary["metrics"] = {
        "exact_line_pattern_accuracy": _ratio(
            summary["exact_pattern_matches"], summary["lines_evaluated"]
        ),
        "retained_alternative_pattern_coverage": _ratio(
            summary["alternative_pattern_matches"], summary["lines_evaluated"]
        ),
        "length_match_rate": _ratio(
            summary["length_matches"], summary["lines_evaluated"]
        ),
        "position_accuracy_on_length_matched": _ratio(
            summary["position_matches_on_length_matched"],
            summary["positions_on_length_matched"],
        ),
        "foot_type_accuracy": _ratio(
            summary["foot_type_matches"], summary["foot_type_evaluated"]
        ),
        "foot_count_accuracy": _ratio(
            summary["foot_count_matches"], summary["foot_count_evaluated"]
        ),
        "beat_count_accuracy": _ratio(
            summary["beat_count_matches"], summary["beat_count_evaluated"]
        ),
        "evaluation_coverage": _ratio(
            summary["lines_evaluated"], summary["lines_seen"]
        ),
    }
    summary["metrics"].update(
        {
            "hard_label_coverage": _ratio(
                summary["hard_meter_lines"], summary["lines_evaluated"]
            ),
            "hard_exact_line_pattern_accuracy": _ratio(
                summary["hard_exact_pattern_matches"], summary["hard_meter_lines"]
            ),
        }
    )
    summary["analyzer_validation"] = {
        "status": "measured_and_reported"
        if summary["lines_evaluated"]
        else "not_measured",
        "note": (
            "Analyzer evaluation requires measurement and reporting; "
            "it does not set a minimum agreement threshold."
        ),
    }
    _write_json(output / "summary.json", summary)
    return summary
