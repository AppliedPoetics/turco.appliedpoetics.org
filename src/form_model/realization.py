"""Realizer validation with positive instances and targeted near-misses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from form_model.analyzer import FormAnalyzer
from form_model.grammar import GENERATIVE_SPECS, evaluate_generative_form
from form_model.realizer import TemplatedRealizer

_CONSTRAINT_NAMES = {
    "rhyme": "rhyme_groups",
    "syllable_count": "syllables",
    "stress": "stress",
    "repetition": "repeats",
}


def run_realizer_checks(
    *,
    seeds: Iterable[int] = (0, 1, 2),
    output_dir: str | Path = "reports/realizer",
) -> dict[str, Any]:
    seeds = tuple(seeds)
    analyzer = FormAnalyzer()
    realizer = TemplatedRealizer()
    instances = []
    for seed in seeds:
        for name, spec in GENERATIVE_SPECS.items():
            poem = realizer.realize(spec, seed=seed)
            positive = evaluate_generative_form(analyzer.analyze(poem.text), spec)
            instances.append(
                {
                    "kind": "positive",
                    "spec": name,
                    "seed": seed,
                    "text": poem.text,
                    "evaluation": positive.to_dict(),
                }
            )
            for miss in realizer.near_misses(poem):
                evaluated = evaluate_generative_form(analyzer.analyze(miss.text), spec)
                intended = _CONSTRAINT_NAMES[miss.mutation["constraint"]]
                intended_matches = [
                    constraint.status == "fail" and constraint.name.endswith(intended)
                    for constraint in evaluated.constraints
                ]
                instances.append(
                    {
                        "kind": "near_miss",
                        "spec": name,
                        "seed": seed,
                        "text": miss.text,
                        "mutation": miss.mutation,
                        "intended_constraint_detected": any(intended_matches),
                        "evaluation": evaluated.to_dict(),
                    }
                )
    positives = [instance for instance in instances if instance["kind"] == "positive"]
    misses = [instance for instance in instances if instance["kind"] == "near_miss"]
    positive_matches = sum(
        instance["evaluation"]["status"] == "match" for instance in positives
    )
    flagged = sum(
        instance["evaluation"]["status"] == "not_match" for instance in misses
    )
    intended_flags = sum(
        instance["intended_constraint_detected"] for instance in misses
    )
    summary = {
        "report_type": "realizer_validation",
        "positive_instances": len(positives),
        "positive_matches": positive_matches,
        "near_misses": len(misses),
        "near_misses_flagged": flagged,
        "intended_constraints_detected": intended_flags,
        "check_pass": (
            positive_matches == len(positives)
            and flagged == len(misses)
            and intended_flags == len(misses)
            and bool(misses)
        ),
        "seeds": list(seeds),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "instances.jsonl").write_text(
        "".join(
            json.dumps(instance, ensure_ascii=False) + "\n" for instance in instances
        )
    )
    rows = [
        f"| {instance['kind']} | {instance['spec']} | {instance['seed']} | "
        f"{instance['evaluation']['status']} | "
        f"{instance.get('mutation', {}).get('constraint', '—')} |"
        for instance in instances
    ]
    report = f"""# Realizer validation

- Positive instances matched: {positive_matches}/{len(positives)}
- Near-misses flagged: {flagged}/{len(misses)}
- Intended constraints detected: {intended_flags}/{len(misses)}
- Checks: {"PASS" if summary["check_pass"] else "FAIL"}

| Kind | Spec | Seed | Result | Broken constraint |
| --- | --- | ---: | --- | --- |
{chr(10).join(rows)}

Positive instances must satisfy every generative constraint. Near-misses must
be rejected and must fail the single constraint named by their mutation record.
`instances.jsonl` contains all generated text and constraint-level evidence.
"""
    (output / "report.md").write_text(report)
    return summary


def write_realization(
    spec_name: str,
    *,
    seed: int,
    include_near_misses: bool,
    analyze: bool,
) -> dict[str, Any]:
    from form_model.grammar import GENERATIVE_SPECS, GenerativeFormSpec

    if spec_name in GENERATIVE_SPECS:
        spec = GENERATIVE_SPECS[spec_name]
    else:
        path = Path(spec_name)
        if not path.exists():
            raise ValueError(f"Unknown generative form or spec path: {spec_name}")
        spec = GenerativeFormSpec.from_dict(
            json.loads(path.read_text(encoding="utf-8"))
        )
    realizer = TemplatedRealizer()
    poem = realizer.realize(spec, seed=seed)
    result = poem.to_dict()
    misses = realizer.near_misses(poem) if include_near_misses else []
    result["near_misses"] = [miss.to_dict() for miss in misses]
    if analyze:
        analyzer = FormAnalyzer()
        result["evaluation"] = evaluate_generative_form(
            analyzer.analyze(poem.text), spec
        ).to_dict()
        for output_miss, miss in zip(result["near_misses"], misses, strict=True):
            output_miss["evaluation"] = evaluate_generative_form(
                analyzer.analyze(miss.text), spec
            ).to_dict()
    return result
