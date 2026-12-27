"""M3 tokenization, phonetic features, and leakage-aware data splits."""

from __future__ import annotations

import re
from typing import Any, Iterable

import torch

from form_model.poem import Poem
from form_model.pronunciation import CMUDictionary
from form_model.questions import Question, QuestionTriple

_WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)
_SYLLABLE_QUESTION = re.compile(
    r"Does line ([1-9]\d*) contain exactly [1-9]\d* syllables\?"
)


def _syllable_question_line(question: Question) -> int | None:
    """Return the referenced line for a line-local syllable-count question."""
    if question.type != "noul":
        return None
    criteria = question.criteria
    if criteria.get("rule") == "syllable_count":
        number = criteria.get("line")
        if type(number) is int and number >= 1:
            return number
    match = _SYLLABLE_QUESTION.fullmatch(question.text)
    return int(match.group(1)) if match is not None else None


class PhoneticRenderer:
    """Render inline word/phoneme-stress features using the first CMU variant."""

    def __init__(self, dictionary: CMUDictionary | None = None):
        self.dictionary = dictionary or CMUDictionary()

    def __call__(self, text: str) -> str:
        rendered = []
        for token in re.findall(r"\S+|\n", text):
            if token == "\n":
                rendered.append(token)
                continue
            match = _WORD.search(token)
            if match is None:
                rendered.append(token)
                continue
            word = match.group(0)
            variants = self.dictionary.lookup(word)
            if variants:
                rendered.append(f"{word}/{'-'.join(variants[0])}")
            else:
                rendered.append(f"{word}/<unk>")
        return " ".join(rendered)


class OptionMarkerCollator:
    def __init__(
        self,
        tokenizer: Any,
        *,
        max_options: int = 16,
        phonetic: bool = True,
        dictionary: CMUDictionary | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_options = max_options
        self.marker_tokens = [f"<option_{index}>" for index in range(max_options)]
        tokenizer.add_special_tokens({"additional_special_tokens": self.marker_tokens})
        self.marker_ids = [
            tokenizer.convert_tokens_to_ids(token) for token in self.marker_tokens
        ]
        self.renderer = PhoneticRenderer(dictionary) if phonetic else None

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _poem_text(triple: QuestionTriple) -> str:
        """Keep syllable questions line-local; retain context for other rules."""
        number = _syllable_question_line(triple.question)
        if number is None:
            return triple.poem_text
        lines = Poem.from_text(triple.poem_text).lines
        if number > len(lines):
            return triple.poem_text
        return lines[number - 1].text

    def _input_ids(
        self, triple: QuestionTriple, max_length: int
    ) -> tuple[list[int], list[int]]:
        question = triple.question
        if len(question.options) > self.max_options:
            raise ValueError(
                f"Question has {len(question.options)} options; "
                f"max is {self.max_options}"
            )
        ids = [self.tokenizer.cls_token_id]
        ids.extend(self._encode(question.text))
        positions = []
        for index, option in enumerate(question.options):
            positions.append(len(ids))
            ids.append(self.marker_ids[index])
            ids.extend(self._encode(f"{option.text} {option.criteria}"))
        ids.append(self.tokenizer.sep_token_id)
        prefix_length = len(ids)
        poem_text = self._poem_text(triple)
        poem = self.renderer(poem_text) if self.renderer else poem_text
        poem_ids = self._encode(poem)
        available = max_length - prefix_length - 1
        if available < 1:
            raise ValueError("Question and options exceed the configured token limit")
        ids.extend(poem_ids[:available])
        ids.append(self.tokenizer.sep_token_id)
        return ids, positions

    def __call__(
        self,
        triples: Iterable[QuestionTriple],
        *,
        max_length: int = 256,
    ) -> dict[str, torch.Tensor]:
        triples = list(triples)
        if not triples:
            raise ValueError("Cannot collate an empty batch")
        encoded = [self._input_ids(triple, max_length) for triple in triples]
        width = max(len(ids) for ids, _ in encoded)
        batch_size = len(triples)
        option_count = max(len(triple.question.options) for triple in triples)
        input_ids = torch.full(
            (batch_size, width), self.tokenizer.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
        positions = torch.full((batch_size, option_count), -1, dtype=torch.long)
        option_mask = torch.zeros((batch_size, option_count), dtype=torch.bool)
        target = torch.zeros((batch_size, option_count), dtype=torch.float32)
        ordinal = torch.zeros(batch_size, dtype=torch.bool)
        for row, (triple, (ids, marker_positions)) in enumerate(
            zip(triples, encoded, strict=True)
        ):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, : len(ids)] = 1
            for column, (option, position) in enumerate(
                zip(triple.question.options, marker_positions, strict=True)
            ):
                positions[row, column] = position
                option_mask[row, column] = True
                target[row, column] = triple.target.get(option.identifier, 0.0)
            ordinal[row] = triple.question.type == "score"
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "marker_positions": positions,
            "option_mask": option_mask,
            "target": target,
            "target_mask": option_mask.clone(),
            "is_ordinal": ordinal,
        }


def split_by_forms(
    triples: Iterable[QuestionTriple],
    holdout_forms: Iterable[str],
) -> tuple[list[QuestionTriple], list[QuestionTriple], dict[str, Any]]:
    holdout = set(holdout_forms)
    train = [triple for triple in triples if triple.source["spec"] not in holdout]
    validation = [triple for triple in triples if triple.source["spec"] in holdout]
    if not train or not validation:
        raise ValueError("Form holdout must leave nonempty train and validation sets")
    return (
        train,
        validation,
        {
            "strategy": "held_out_forms",
            "train_forms": sorted({triple.source["spec"] for triple in train}),
            "holdout_forms": sorted(holdout),
            "train_count": len(train),
            "validation_count": len(validation),
        },
    )


def operator_signature(triple: QuestionTriple) -> set[str]:
    from form_model.grammar import GENERATIVE_SPECS

    spec = GENERATIVE_SPECS[triple.source["spec"]]
    operators = {"syllable_count"}
    if any(line.stress is not None for _, line in spec.numbered_lines):
        operators.add("stress")
    if spec.rhyme_groups:
        operators.add("rhyme")
    if any(line.repeat_of is not None for _, line in spec.numbered_lines):
        operators.add("repetition")
    return operators


def split_by_operators(
    triples: Iterable[QuestionTriple],
    holdout_combinations: Iterable[Iterable[str]],
) -> tuple[list[QuestionTriple], list[QuestionTriple], dict[str, Any]]:
    combinations = [frozenset(combo) for combo in holdout_combinations]
    if any(not combo for combo in combinations):
        raise ValueError("Operator holdout combinations cannot be empty")

    def is_held_out(triple: QuestionTriple) -> bool:
        signature = frozenset(operator_signature(triple))
        return any(combo <= signature for combo in combinations)

    train = [triple for triple in triples if not is_held_out(triple)]
    validation = [triple for triple in triples if is_held_out(triple)]
    if not train or not validation:
        raise ValueError(
            "Operator holdout must leave nonempty train and validation sets"
        )
    return (
        train,
        validation,
        {
            "strategy": "held_out_operator_combinations",
            "holdout_combinations": [sorted(combo) for combo in combinations],
            "train_count": len(train),
            "validation_count": len(validation),
            "train_operators": sorted(
                set().union(*(operator_signature(triple) for triple in train))
            ),
            "validation_operators": sorted(
                set().union(*(operator_signature(triple) for triple in validation))
            ),
        },
    )
