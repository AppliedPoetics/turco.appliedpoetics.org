"""Neural question answering from a frozen option-classifier checkpoint."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import torch

from form_model.encoding import OptionMarkerCollator
from form_model.option_model import OptionDebertaClassifier
from form_model.questions import (
    Question,
    QuestionOption,
    QuestionTriple,
    named_form_choice_question,
)
from form_model.registry import named_form_names


def _slug(text: str) -> str:
    value = re.sub(r"[^\w]+", "_", text.lower(), flags=re.UNICODE).strip("_")
    return value or "option"


def is_form_identification(question: str) -> bool:
    lowered = question.casefold()
    phrases = (
        "what form",
        "which form",
        "identify this poem's form",
        "identify the form",
        "classify this poem",
        "kind of poem",
        "type of poem",
        "poetic form",
    )
    return any(phrase in lowered for phrase in phrases)


def inference_triple(
    poem_text: str,
    question_text: str,
    *,
    names: Iterable[str] | None = None,
    options: Iterable[str] | None = None,
    seed: int = 0,
) -> QuestionTriple:
    """Construct an unlabeled inference input while preserving user wording."""
    if not question_text.strip():
        raise ValueError("Question text must not be empty")
    supplied = tuple(option.strip() for option in options or () if option.strip())
    if is_form_identification(question_text) and not supplied:
        question = named_form_choice_question(seed, names)
        question = Question(
            question.key,
            question.type,
            question_text.strip(),
            question.options,
            question.criteria,
            question.depends_on,
        )
    else:
        if len(supplied) < 2:
            raise ValueError(
                "This question needs --options with at least two "
                "comma-separated choices"
            )
        identifiers = [_slug(option) for option in supplied]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Option names must have unique normalized IDs")
        boolean = set(identifiers) == {"true", "false"} and len(identifiers) == 2
        question = Question(
            "custom_noul" if boolean else "custom_choice",
            "noul" if boolean else "choice",
            question_text.strip(),
            tuple(
                QuestionOption(
                    identifier,
                    text,
                    "The statement is correct."
                    if identifier == "true"
                    else "The statement is not correct."
                    if identifier == "false"
                    else f"User-supplied answer choice: {text}",
                )
                for identifier, text in zip(identifiers, supplied, strict=True)
            ),
            {"rule": "user_supplied_question"},
        )
    # Targets are required by the training collator but are not used in inference.
    placeholder = {question.options[0].identifier: 1.0}
    return QuestionTriple(
        poem_text,
        question,
        placeholder,
        {"spec": "inference", "seed": seed, "kind": "inference", "mutation": None},
    )


def predict_question(
    triple: QuestionTriple,
    *,
    model: OptionDebertaClassifier,
    collator: OptionMarkerCollator,
    max_length: int = 256,
    device: str = "auto",
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Return one masked, optionally temperature-scaled distribution."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    selected = (
        torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else "cpu"
        )
        if device == "auto"
        else torch.device(device)
    )
    if device == "cuda" and selected.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    model = model.to(selected)
    model.eval()
    batch = collator([triple], max_length=max_length)
    batch = {key: value.to(selected) for key, value in batch.items()}
    with torch.inference_mode():
        logits = model(batch)[0].cpu()
    mask = batch["option_mask"][0].cpu()
    probabilities = (logits / temperature).masked_fill(~mask, -1e9).softmax(-1)
    valid = int(mask.sum())
    choices = []
    for index, option in enumerate(triple.question.options[:valid]):
        choices.append(
            {
                "id": option.identifier,
                "text": option.text,
                "probability": float(probabilities[index]),
            }
        )
    ranked = sorted(choices, key=lambda choice: choice["probability"], reverse=True)
    return {
        "question": triple.question.text,
        "question_type": triple.question.type,
        "prediction": ranked[0],
        "options": ranked,
        "distribution": {choice["id"]: choice["probability"] for choice in choices},
        "temperature": temperature,
    }


def answer_question(
    poem_text: str,
    question_text: str,
    *,
    checkpoint: str | Path,
    names: Iterable[str] | None = None,
    options: Iterable[str] | None = None,
    device: str = "auto",
    max_length: int | None = None,
    phonetic: bool | None = None,
) -> dict[str, Any]:
    """Load a saved option-classifier checkpoint and answer one poem/question pair."""
    from transformers import AutoTokenizer

    checkpoint = Path(checkpoint)
    run_root = checkpoint.parent if checkpoint.name == "best_model" else checkpoint
    summary_path = run_root / "summary.json"
    training = {}
    if summary_path.exists():
        training = json.loads(summary_path.read_text(encoding="utf-8")).get(
            "config", {}
        )
    max_length = max_length or int(training.get("max_length", 256))
    phonetic = bool(training.get("phonetic", True) if phonetic is None else phonetic)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    collator = OptionMarkerCollator(
        tokenizer,
        max_options=int(training.get("max_options", 16)),
        phonetic=phonetic,
    )
    model = OptionDebertaClassifier.from_pretrained(checkpoint)
    triple = inference_triple(
        poem_text, question_text, names=names or named_form_names(), options=options
    )
    temperature = 1.0
    temperature_path = run_root / "temperature.json"
    if temperature_path.exists():
        temperatures = json.loads(temperature_path.read_text(encoding="utf-8"))
        temperature = float(temperatures.get(triple.question.type, 1.0))
    result = predict_question(
        triple,
        model=model,
        collator=collator,
        max_length=max_length,
        device=device,
        temperature=temperature,
    )
    result.update(
        {
            "checkpoint": str(checkpoint),
            "max_length": max_length,
            "phonetic": phonetic,
        }
    )
    return result


def format_prediction(result: dict[str, Any]) -> str:
    lines = [
        f"Question: {result['question']}",
        f"Prediction: {result['prediction']['text']} "
        f"({result['prediction']['probability']:.2%})",
        "",
        "Options:",
    ]
    lines.extend(
        f"  {choice['text']}: {choice['probability']:.2%}"
        for choice in result["options"]
    )
    return "\n".join(lines)
