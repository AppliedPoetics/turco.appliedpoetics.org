"""Analyzer, uniform, and OpenAI-compatible question-answer baselines."""

from __future__ import annotations

import json
import math
import os
import urllib.request
from collections import defaultdict
from typing import Any, Protocol

from form_model.questions import QuestionTriple


class BaselineError(RuntimeError):
    pass


class Baseline(Protocol):
    name: str
    metadata: dict[str, Any]

    def predict(self, triple: QuestionTriple) -> dict[str, float]: ...


class AnalyzerSelfBaseline:
    name = "analyzer_self_consistency"
    metadata = {
        "independent": False,
        "note": "Returns the analyzer target itself; not evidence of generalization.",
    }

    def predict(self, triple: QuestionTriple) -> dict[str, float]:
        return dict(triple.target)


class UniformBaseline:
    name = "uniform_options"
    metadata = {"independent": True}

    def predict(self, triple: QuestionTriple) -> dict[str, float]:
        probability = 1 / len(triple.question.options)
        return {option.identifier: probability for option in triple.question.options}


class OpenAICompatibleBaseline:
    """Query an open-weights model behind an OpenAI-compatible endpoint."""

    name = "openai_compatible_llm"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120,
        temperature: float = 0,
    ):
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.metadata = {
            "independent": True,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
        }

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleBaseline":
        base_url = os.environ.get("FORM_MODEL_LLM_BASE_URL")
        model = os.environ.get("FORM_MODEL_LLM_MODEL")
        if not base_url or not model:
            raise BaselineError(
                "Set FORM_MODEL_LLM_BASE_URL and FORM_MODEL_LLM_MODEL "
                "to run the LLM baseline"
            )
        return cls(
            base_url=base_url,
            model=model,
            api_key=os.environ.get("FORM_MODEL_LLM_API_KEY"),
        )

    @staticmethod
    def _prompt(triple: QuestionTriple) -> str:
        payload = {
            "poem": triple.poem_text,
            "question": triple.question.text,
            "options": [option.to_dict() for option in triple.question.options],
        }
        return (
            "Answer the poetry-form question with a probability distribution only. "
            "Do not generate poetry or explanations. Return JSON in the form "
            '{"probabilities":{"option_id":0.0}}. Use only supplied option IDs. '
            "Probabilities must be non-negative and sum to 1.\n"
            + json.dumps(payload, ensure_ascii=False)
        )

    def _request(self, prompt: str) -> str:
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You return calibrated JSON distributions only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
            return payload["choices"][0]["message"]["content"]
        except Exception as error:
            raise BaselineError(f"LLM request failed: {error}") from error

    def predict(self, triple: QuestionTriple) -> dict[str, float]:
        content = self._request(self._prompt(triple)).strip()
        if content.startswith("```"):
            content = content.removeprefix("```json").removeprefix("```")
            content = content.removesuffix("```").strip()
        try:
            payload = json.loads(content)
            probabilities = payload["probabilities"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise BaselineError(
                "LLM response was not a probabilities JSON object"
            ) from error
        if not isinstance(probabilities, dict) or not probabilities:
            raise BaselineError("LLM probabilities must be a non-empty object")
        allowed = {option.identifier for option in triple.question.options}
        if set(probabilities) - allowed:
            raise BaselineError("LLM returned an unknown option ID")
        try:
            values = {key: float(value) for key, value in probabilities.items()}
        except (TypeError, ValueError) as error:
            raise BaselineError("LLM probabilities must be numeric") from error
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise BaselineError("LLM probabilities must be finite and non-negative")
        total = sum(values.values())
        if total <= 0:
            raise BaselineError("LLM probabilities must have positive mass")
        return {key: value / total for key, value in values.items()}


def _top_option(distribution: dict[str, float], triple: QuestionTriple) -> str:
    ordered = [option.identifier for option in triple.question.options]
    return max(
        ordered,
        key=lambda identifier: (
            distribution.get(identifier, 0.0),
            -ordered.index(identifier),
        ),
    )


def _metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "accuracy": 0.0,
            "brier": 0.0,
            "kl": 0.0,
            "ece": 0.0,
            "reliability": [],
        }
    accuracy = sum(record["correct"] for record in records) / len(records)
    brier = sum(record["brier"] for record in records) / len(records)
    kl = sum(record["kl"] for record in records) / len(records)
    bins = []
    for index in range(10):
        lower = index / 10
        upper = (index + 1) / 10
        members = [
            record
            for record in records
            if lower <= record["confidence"] < upper
            or (index == 9 and record["confidence"] == 1)
        ]
        if members:
            bins.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "count": len(members),
                    "confidence": sum(record["confidence"] for record in members)
                    / len(members),
                    "accuracy": sum(record["correct"] for record in members)
                    / len(members),
                }
            )
    ece = sum(
        item["count"] / len(records) * abs(item["confidence"] - item["accuracy"])
        for item in bins
    )
    return {
        "count": len(records),
        "accuracy": accuracy,
        "brier": brier,
        "kl": kl,
        "ece": ece,
        "reliability": bins,
    }


def evaluate_baseline(
    baseline: Baseline,
    triples: list[QuestionTriple],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    outputs = []
    errors = []
    for triple in triples:
        try:
            predicted = baseline.predict(triple)
            target_top = _top_option(triple.target, triple)
            predicted_top = _top_option(predicted, triple)
            correct = predicted_top == target_top
            ids = [option.identifier for option in triple.question.options]
            brier = sum(
                (predicted.get(identifier, 0.0) - triple.target.get(identifier, 0.0))
                ** 2
                for identifier in ids
            )
            kl = sum(
                probability
                * (
                    math.log(max(probability, 1e-9))
                    - math.log(max(predicted.get(identifier, 1e-9), 1e-9))
                )
                for identifier, probability in triple.target.items()
                if probability > 0
            )
            record = {
                "question_key": triple.question.key,
                "question_type": triple.question.type,
                "source": triple.source,
                "predicted": predicted,
                "target": triple.target,
                "predicted_top": predicted_top,
                "target_top": target_top,
                "correct": correct,
                "confidence": max(predicted.values()) if predicted else 0.0,
                "brier": brier,
                "kl": kl,
            }
            grouped[triple.question.type].append(record)
            outputs.append(record)
        except Exception as error:
            errors.append(
                {
                    "question_key": triple.question.key,
                    "question_type": triple.question.type,
                    "source": triple.source,
                    "error": str(error),
                }
            )
    metrics = {
        question_type: _metrics(records) for question_type, records in grouped.items()
    }
    metrics["all"] = _metrics(outputs)
    return {
        "baseline": baseline.name,
        "metadata": baseline.metadata,
        "questions": len(triples),
        "answered": len(outputs),
        "coverage": len(outputs) / len(triples) if triples else 0.0,
        "errors": errors,
        "metrics": metrics,
        "outputs": outputs,
    }
