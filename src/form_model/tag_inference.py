"""Canonical, prompt-stable inference for source-directory form tags."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from form_model.m3_predict import OptionDebertaPredictor
from form_model.questions import Question, QuestionOption, QuestionTriple

PROMPT_VERSION = "source-tag-canonical-1.0.0"
VETO_VERSION = "source-tag-structural-veto-1.0.0"
STRUCTURAL_LINE_COUNTS = {"villanelle": 19, "sestina": 39}


def structural_veto(tag: str, line_count: int) -> dict[str, Any] | None:
    """Reject only classifications that violate an unambiguous line-count rule."""
    expected = STRUCTURAL_LINE_COUNTS.get(tag)
    if expected is not None and line_count != expected:
        return {
            "rule": "line_count",
            "expected": expected,
            "actual": line_count,
            "reason": f"{tag} requires exactly {expected} nonempty lines",
        }
    return None


def canonical_tag_question(poem_text: str, tag: str) -> QuestionTriple:
    """Build the exact binary question used by the tag fine-tunes."""
    display = tag.replace("-", " ")
    return QuestionTriple(
        poem_text,
        Question(
            key=f"source_tag_{tag.replace('-', '_')}",
            type="noul",
            text=f'Does this poem have the source form or style tag "{display}"?',
            options=(
                QuestionOption(
                    "true",
                    "True",
                    f'The poem has the source directory tag "{display}".',
                ),
                QuestionOption(
                    "false",
                    "False",
                    f'The poem does not have the source directory tag "{display}".',
                ),
            ),
            criteria={"rule": "source_directory_tag", "tag": tag},
        ),
        {"true": 1.0},
        {
            "spec": "inference",
            "source_kind": "source_directory_tag",
            "provenance": {"prompt_version": PROMPT_VERSION},
        },
    )


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def format_tag_result(result: dict[str, Any]) -> str:
    accepted = ", ".join(result["accepted"]) or "none"
    lines = [f"Accepted tags: {accepted}", "", "Probabilities:"]
    lines.extend(
        f"  {item['tag']}: {item['probability']:.2%} "
        f"(threshold {item['threshold']:.0%}; "
        f"{'accept' if item['accepted'] else 'reject'})"
        for item in result["predictions"]
    )
    return "\n".join(lines)


class TagInferenceEngine:
    """Run stable tag questions rather than arbitrary user-provided prompts."""

    def __init__(
        self,
        bundle: str | Path,
        *,
        predictor: Any | None = None,
        tags: Iterable[str] | None = None,
        thresholds: dict[str, dict[str, Any]] | None = None,
        device: str = "auto",
        max_length: int = 1024,
        max_options: int = 16,
        batch_size: int = 32,
        phonetic: bool = True,
    ):
        self.bundle = Path(bundle)
        manifest = _read_json(self.bundle / "model-manifest.json", {})
        self.tags = tuple(tags or manifest.get("tags") or ())
        self.thresholds = thresholds or _read_json(
            self.bundle / "tag-thresholds.json", {}
        )
        if not self.tags:
            self.tags = tuple(sorted(self.thresholds))
        if not self.tags:
            raise ValueError("The bundle does not declare any source tags")
        unknown = set(self.tags) - set(self.thresholds)
        if unknown:
            raise ValueError(f"Missing thresholds for tags: {sorted(unknown)}")
        self.predictor = predictor or OptionDebertaPredictor.from_pretrained(
            self.bundle,
            device=device,
            max_length=max_length,
            max_options=max_options,
            batch_size=batch_size,
            num_workers=0,
            phonetic=phonetic,
            temperatures={},
        )

    def requested_tags(self, request: str | None = None) -> tuple[str, ...]:
        """Use request text only to select candidates, never as model input."""
        if not request:
            return self.tags
        normalized = re.sub(r"[^a-z0-9]+", " ", request.lower()).strip()
        matches = {
            tag
            for tag in self.tags
            if re.search(
                rf"(?<![a-z0-9]){re.escape(tag.replace('-', ' '))}(?![a-z0-9])",
                normalized,
            )
        }
        # Open-ended and unrecognized requests use the full tag set by design.
        return tuple(sorted(matches)) if matches else self.tags

    def classify(
        self,
        poem_text: str,
        *,
        request: str | None = None,
        tags: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if not poem_text.strip():
            raise ValueError("A nonempty poem is required")
        if tags is not None:
            selected = tuple(sorted(set(tags)))
            unknown = set(selected) - set(self.tags)
            if unknown:
                raise ValueError(f"Unknown source tags: {sorted(unknown)}")
        else:
            selected = self.requested_tags(request)
        line_count = sum(bool(line.strip()) for line in poem_text.splitlines())
        triples = [canonical_tag_question(poem_text, tag) for tag in selected]
        logits, _, masks, _ = self.predictor.predict_logits(triples)
        predictions = []
        for index, triple in enumerate(triples):
            tag = triple.question.criteria["tag"]
            identifiers = [option.identifier for option in triple.question.options]
            mask = masks[index, : len(identifiers)]
            probabilities = (
                logits[index, : len(identifiers)]
                .masked_fill(~mask, -1e9)
                .softmax(-1)
            )
            probability = float(probabilities[identifiers.index("true")])
            details = self.thresholds[tag]
            threshold = float(details.get("threshold", 0.5))
            veto = structural_veto(tag, line_count)
            predictions.append(
                {
                    "tag": tag,
                    "question": triple.question.text,
                    "probability": probability,
                    "threshold": threshold,
                    "accepted": probability >= threshold and veto is None,
                    "threshold_calibrated": bool(details.get("calibrated", False)),
                    "veto": veto,
                }
            )
        predictions.sort(key=lambda item: (-item["probability"], item["tag"]))
        return {
            "model": str(self.bundle),
            "prompt_version": PROMPT_VERSION,
            "veto_version": VETO_VERSION,
            "poem_line_count": line_count,
            "request_tags": list(selected),
            "accepted": [item["tag"] for item in predictions if item["accepted"]],
            "predictions": predictions,
        }
