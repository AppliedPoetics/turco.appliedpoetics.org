"""DeBERTa option classifier, losses, and calibration utilities."""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from form_model.baselines import _metrics


def cat_option_batches(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    """Concatenate batch tensors while zero-padding their option dimension."""
    values = list(tensors)
    if not values:
        raise ValueError("Cannot concatenate empty prediction batches")
    max_options = max(value.size(1) for value in values)
    padded = []
    for value in values:
        missing = max_options - value.size(1)
        if missing:
            padding = value.new_zeros((value.size(0), missing))
            value = torch.cat((value, padding), dim=1)
        padded.append(value)
    return torch.cat(padded, dim=0)


class OptionDebertaClassifier(nn.Module):
    def __init__(self, backbone_model: Any):
        super().__init__()
        self.backbone_model = backbone_model
        self.option_head = nn.Linear(backbone_model.config.hidden_size, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.backbone_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        hidden = output.last_hidden_state
        positions = batch["marker_positions"].clamp_min(0)
        markers = hidden.gather(
            1, positions.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        )
        return self.option_head(markers).squeeze(-1)

    def save_pretrained(self, directory: str) -> None:
        from pathlib import Path

        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.backbone_model.save_pretrained(root)
        torch.save(self.option_head.state_dict(), root / "option_head.pt")

    @classmethod
    def from_pretrained(cls, directory: str) -> "OptionDebertaClassifier":
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(directory, torch_dtype=torch.float32)
        instance = cls(backbone)
        instance.option_head.load_state_dict(
            torch.load(
                f"{directory}/option_head.pt", map_location="cpu", weights_only=True
            )
        )
        return instance


def loss_fn(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    is_ordinal: torch.Tensor,
    w_brier: float = 0.5,
    w_emd: float = 0.5,
) -> torch.Tensor:
    """KL + Brier + ordinal earth-mover loss, as specified for M3."""
    logits = logits.masked_fill(~mask, -1e9)
    logp = F.log_softmax(logits, dim=-1)
    probabilities = logp.exp()
    kl = (target * (target.clamp_min(1e-9).log() - logp)).sum(-1)
    brier = ((probabilities - target) ** 2).sum(-1)
    emd = (probabilities.cumsum(-1) - target.cumsum(-1)).abs().sum(-1) * is_ordinal
    return (kl + w_brier * brier + w_emd * emd).mean()


def fit_temperature(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    question_types: Iterable[str],
) -> dict[str, float]:
    """Fit one NLL-optimal temperature per question type on held-out data."""
    question_types = list(question_types)
    temperatures = {}
    for question_type in sorted(set(question_types)):
        indices = torch.tensor(
            [
                index
                for index, value in enumerate(question_types)
                if value == question_type
            ],
            dtype=torch.long,
        )
        subset_logits = logits[indices]
        subset_target = target[indices]
        subset_mask = mask[indices]
        best_temperature, best_loss = 1.0, float("inf")
        for temperature in torch.linspace(0.25, 4.0, 76):
            scaled = (subset_logits / temperature).masked_fill(~subset_mask, -1e9)
            logp = F.log_softmax(scaled, dim=-1)
            nll = -(subset_target * logp).sum(-1).mean()
            if float(nll) < best_loss:
                best_loss = float(nll)
                best_temperature = float(temperature)
        temperatures[question_type] = best_temperature
    return temperatures


def apply_temperature(
    logits: torch.Tensor,
    question_types: Iterable[str],
    temperatures: dict[str, float],
) -> torch.Tensor:
    scales = torch.tensor(
        [temperatures.get(question_type, 1.0) for question_type in question_types],
        dtype=logits.dtype,
        device=logits.device,
    )
    return logits / scales.unsqueeze(-1)


def evaluate_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    question_types: Iterable[str],
) -> dict[str, Any]:
    """Compute accuracy, Brier, KL, ECE, and reliability curves by type."""
    question_types = list(question_types)
    records = []
    for index, question_type in enumerate(question_types):
        predicted = logits[index].masked_fill(~mask[index], -1e9)
        predicted_top = int(predicted.argmax(-1))
        target_top = int(target[index].argmax(-1))
        target_probabilities = target[index][mask[index]]
        predicted_probabilities = predicted.softmax(-1)[mask[index]].detach()
        correct = predicted_top == target_top
        records.append(
            {
                "question_type": question_type,
                "correct": correct,
                "confidence": float(predicted_probabilities.max()),
                "brier": float(
                    ((predicted_probabilities - target_probabilities) ** 2).sum()
                ),
                "kl": float(
                    (
                        target_probabilities
                        * (
                            target_probabilities.clamp_min(1e-9).log()
                            - predicted_probabilities.clamp_min(1e-9).log()
                        )
                    ).sum()
                ),
            }
        )
    grouped = {
        question_type: [
            record for record in records if record["question_type"] == question_type
        ]
        for question_type in sorted(set(question_types))
    }
    return {
        **{question_type: _metrics(items) for question_type, items in grouped.items()},
        "all": _metrics(records),
    }
