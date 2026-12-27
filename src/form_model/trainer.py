"""Training loop, checkpoints, and reproducible configuration."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from form_model.baselines import (
    AnalyzerSelfBaseline,
    OpenAICompatibleBaseline,
    UniformBaseline,
    evaluate_baseline,
)
from form_model.encoding import OptionMarkerCollator, split_by_forms, split_by_operators
from form_model.option_model import (
    OptionDebertaClassifier,
    apply_temperature,
    evaluate_logits,
    fit_temperature,
    loss_fn,
)
from form_model.questions import QuestionTriple


@dataclass(slots=True)
class TrainingConfig:
    output_dir: str = "checkpoints/form-smoke"
    backbone: str = "microsoft/deberta-v3-small"
    max_length: int = 256
    max_options: int = 16
    phonetic: bool = True
    batch_size: int = 16
    epochs: int = 1
    max_steps: int | None = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    eval_every: int = 2
    log_every: int = 1
    seed: int = 42
    device: str = "auto"
    bf16: bool = True
    num_workers: int = 0
    holdout_forms: tuple[str, ...] = ("refrain_octave",)
    holdout_operator_combinations: tuple[tuple[str, ...], ...] = (
        ("repetition", "rhyme"),
    )
    llm_baseline: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrainingConfig":
        fields = cls.__dataclass_fields__
        values = {key: value[key] for key in fields if key in value}
        if "llm" in value and "llm_baseline" not in value:
            values["llm_baseline"] = bool(value["llm"])
        if "holdout_forms" in values:
            values["holdout_forms"] = tuple(values["holdout_forms"])
        if "holdout_operator_combinations" in values:
            values["holdout_operator_combinations"] = tuple(
                tuple(combo) for combo in values["holdout_operator_combinations"]
            )
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainingConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FormModelTrainer:
    def __init__(
        self,
        config: TrainingConfig,
        *,
        model: OptionDebertaClassifier | None = None,
        collator: OptionMarkerCollator | None = None,
    ):
        self.config = config
        self.device = self._device(config.device)
        if config.device == "cuda" and self.device.type != "cuda":
            raise RuntimeError("CUDA was requested but is unavailable")
        if model is None or collator is None:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(config.backbone)
            collator = OptionMarkerCollator(
                tokenizer,
                max_options=config.max_options,
                phonetic=config.phonetic,
            )
            backbone = AutoModel.from_pretrained(config.backbone)
            backbone.resize_token_embeddings(len(tokenizer))
            model = OptionDebertaClassifier(backbone)
        self.collator = collator
        self.model = model.to(self.device)
        self.tokenizer = getattr(collator, "tokenizer", None)
        self.bf16 = (
            config.bf16 and self.device.type == "cuda" and self._bf16_supported()
        )

    @staticmethod
    def _device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(requested)

    @staticmethod
    def _bf16_supported() -> bool:
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False

    def _loader(self, triples: list[QuestionTriple]) -> DataLoader:
        generator = torch.Generator().manual_seed(self.config.seed)
        return DataLoader(
            triples,
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=lambda batch: self.collator(
                batch, max_length=self.config.max_length
            ),
        )

    def _move(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.to(self.device) for key, value in batch.items()}

    def _predict(
        self, triples: list[QuestionTriple]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        self.model.eval()
        logits, targets, masks, types = [], [], [], []
        loader = DataLoader(
            triples,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=lambda batch: self.collator(
                batch, max_length=self.config.max_length
            ),
        )
        with torch.inference_mode():
            for batch in loader:
                batch = self._move(batch)
                batch_logits = self.model(batch).cpu()
                batch_targets = batch["target"].cpu()
                batch_masks = batch["target_mask"].cpu()
                padding = self.config.max_options - batch_logits.shape[1]
                if padding < 0:
                    raise ValueError("Batch exceeds configured maximum option count")
                if padding:
                    batch_logits = F.pad(batch_logits, (0, padding), value=-1e9)
                    batch_targets = F.pad(batch_targets, (0, padding))
                    batch_masks = F.pad(batch_masks, (0, padding), value=False)
                logits.append(batch_logits)
                targets.append(batch_targets)
                masks.append(batch_masks)
        if not types:
            types = [triple.question.type for triple in triples]
        return (
            torch.cat(logits),
            torch.cat(targets),
            torch.cat(masks),
            types,
        )

    def _checkpoint(self, directory: Path) -> None:
        self.model.save_pretrained(directory)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(directory)

    def train(self, triples: list[QuestionTriple]) -> dict[str, Any]:
        config = self.config
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        train_form, validation_form, form_meta = split_by_forms(
            triples, config.holdout_forms
        )
        _, validation_operators, operator_meta = split_by_operators(
            triples,
            config.holdout_operator_combinations,
        )
        output = Path(config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        log_path = output / "training_log.jsonl"
        log_handle = log_path.open("w", encoding="utf-8")
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        loader = self._loader(train_form)
        steps_per_epoch = len(loader)
        total_steps = (
            config.max_steps
            if config.max_steps is not None
            else config.epochs * steps_per_epoch
        )
        if total_steps < 1:
            raise ValueError("Training requires at least one step")

        def lr_lambda(step: int) -> float:
            warmup = max(1, int(total_steps * config.warmup_ratio))
            if step < warmup:
                return (step + 1) / warmup
            return max(0.0, (total_steps - step - 1) / max(1, total_steps - warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        best_brier = float("inf")
        best_step = 0
        step = 0
        done = False
        for _ in range(config.epochs):
            if done:
                break
            self.model.train()
            for batch in loader:
                batch = self._move(batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.bf16,
                ):
                    logits = self.model(batch)
                    loss = loss_fn(
                        logits,
                        batch["target"],
                        batch["target_mask"],
                        batch["is_ordinal"],
                    )
                loss.backward()
                clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                if step % config.log_every == 0 or step == total_steps:
                    log_handle.write(
                        json.dumps(
                            {
                                "step": step,
                                "loss": float(loss.detach()),
                                "learning_rate": scheduler.get_last_lr()[0],
                            }
                        )
                        + "\n"
                    )
                    log_handle.flush()
                if step % config.eval_every == 0 or step == total_steps:
                    raw = self._predict(validation_form)
                    metrics = evaluate_logits(*raw)
                    if metrics["all"]["brier"] < best_brier:
                        best_brier = metrics["all"]["brier"]
                        best_step = step
                        self._checkpoint(output / "best_model")
                if step >= total_steps:
                    done = True
                    break
        log_handle.close()

        raw = self._predict(validation_form)
        temperatures = fit_temperature(*raw)
        scaled = (apply_temperature(raw[0], raw[3], temperatures), *raw[1:])
        baselines = [AnalyzerSelfBaseline(), UniformBaseline()]
        if config.llm_baseline:
            baselines.append(OpenAICompatibleBaseline.from_environment())
        baseline_metrics = {}
        for baseline in baselines:
            report = evaluate_baseline(baseline, validation_form)
            report.pop("outputs")
            baseline_metrics[baseline.name] = report
        validation = {
            "status": "metrics_reported",
            "held_out_forms": form_meta["strategy"] == "held_out_forms",
            "held_out_operator_combinations": (
                operator_meta["strategy"] == "held_out_operator_combinations"
            ),
            "per_question_type_temperature": set(temperatures)
            == {
                "noul",
                "choice",
                "score",
            },
        }
        summary = {
            "report_type": "training_run",
            "backbone": config.backbone,
            "device": str(self.device),
            "bf16": self.bf16,
            "steps": step,
            "best_step": best_step,
            "best_model": str(output / "best_model"),
            "split": form_meta,
            "operator_split": operator_meta,
            "before_temperature": evaluate_logits(*raw),
            "after_temperature": evaluate_logits(*scaled),
            "temperatures": temperatures,
            "baselines": baseline_metrics,
            "training_validation": validation,
            "config": config.to_dict(),
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output / "temperature.json").write_text(
            json.dumps(temperatures, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary


def run_training(
    config: TrainingConfig, triples: list[QuestionTriple]
) -> dict[str, Any]:
    return FormModelTrainer(config).train(triples)
