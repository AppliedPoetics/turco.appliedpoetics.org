"""Batched inference for option-classifier checkpoints."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from form_model.m3_data import OptionMarkerCollator
from form_model.m3_model import (
    OptionDebertaClassifier,
    apply_temperature,
    cat_option_batches,
)
from form_model.questions import QuestionTriple


class _ReIterableDatasetAdapter(IterableDataset):
    def __init__(self, source: Iterable[QuestionTriple]):
        super().__init__()
        self.source = source

    def __len__(self) -> int:
        return len(self.source)  # type: ignore[arg-type]

    def __iter__(self):
        worker = get_worker_info()
        values = iter(self.source)
        if worker is not None:
            values = islice(values, worker.id, None, worker.num_workers)
        yield from values


def _dataloader_dataset(triples: Iterable[QuestionTriple]) -> Iterable[QuestionTriple]:
    if isinstance(triples, (Sequence, IterableDataset)):
        return triples
    return _ReIterableDatasetAdapter(triples)


def _prediction_values(triples: Iterable[QuestionTriple]) -> Iterable[QuestionTriple]:
    # Preserve support for one-shot iterators; re-iterable corpora stay streamed.
    return list(triples) if isinstance(triples, Iterator) else triples


class OptionDebertaPredictor:
    """Restore a complete checkpoint and produce option-ID distributions."""

    def __init__(
        self,
        model: OptionDebertaClassifier,
        collator: OptionMarkerCollator,
        *,
        device: str = "auto",
        max_length: int = 256,
        batch_size: int = 32,
        num_workers: int = 0,
        temperatures: dict[str, float] | None = None,
    ):
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        if device == "cuda" and self.device.type != "cuda":
            raise RuntimeError("CUDA was requested but is unavailable")
        self.model = model.to(self.device).eval()
        self.collator = collator
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.temperatures = dict(temperatures or {})

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        device: str = "auto",
        max_length: int = 256,
        max_options: int = 16,
        batch_size: int = 32,
        num_workers: int = 0,
        phonetic: bool = True,
        temperature_path: str | Path | None = None,
        temperatures: dict[str, float] | None = None,
    ) -> "OptionDebertaPredictor":
        from transformers import AutoTokenizer

        checkpoint = Path(directory)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        collator = OptionMarkerCollator(
            tokenizer,
            max_options=max_options,
            phonetic=phonetic,
        )
        model = OptionDebertaClassifier.from_pretrained(str(checkpoint))
        model.backbone_model.resize_token_embeddings(len(tokenizer))
        if temperatures is None:
            path = (
                Path(temperature_path)
                if temperature_path is not None
                else checkpoint.parent / "temperature.json"
            )
            if path.is_file():
                temperatures = {
                    key: float(value)
                    for key, value in json.loads(
                        path.read_text(encoding="utf-8")
                    ).items()
                }
        return cls(
            model,
            collator,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            num_workers=num_workers,
            temperatures=temperatures,
        )

    def predict_logits(
        self, triples: Iterable[QuestionTriple]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        triples = _prediction_values(triples)

        def collate(batch):
            values = self.collator(batch, max_length=self.max_length)
            return values, [triple.question.type for triple in batch]

        loader = DataLoader(
            _dataloader_dataset(triples),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate,
        )
        logits, targets, masks, types = [], [], [], []
        with torch.inference_mode():
            for batch, batch_types in loader:
                types.extend(batch_types)
                batch = {
                    key: value.to(self.device) for key, value in batch.items()
                }
                logits.append(self.model(batch).float().cpu())
                targets.append(batch["target"].float().cpu())
                masks.append(batch["target_mask"].cpu())
        if not types:
            raise ValueError("Cannot predict an empty question set")
        return (
            cat_option_batches(logits),
            cat_option_batches(targets),
            cat_option_batches(masks),
            types,
        )

    def predict(
        self,
        triples: Iterable[QuestionTriple],
        *,
        temperatures: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        triples = _prediction_values(triples)
        raw_logits, _, masks, types = self.predict_logits(triples)
        scales = self.temperatures if temperatures is None else temperatures
        scaled_logits = apply_temperature(raw_logits, types, scales)
        outputs = []
        for index, triple in enumerate(triples):
            identifiers = [
                option.identifier for option in triple.question.options
            ]
            mask = masks[index]
            logits = scaled_logits[index].masked_fill(~mask, -1e9)
            probabilities = logits.softmax(-1)
            distribution = {
                identifier: float(probabilities[column])
                for column, identifier in enumerate(identifiers)
            }
            outputs.append(
                {
                    "question_key": triple.question.key,
                    "question_type": triple.question.type,
                    "source": triple.source,
                    "probabilities": distribution,
                    "predicted": max(distribution, key=distribution.get),
                    "target": dict(triple.target),
                }
            )
        return outputs
