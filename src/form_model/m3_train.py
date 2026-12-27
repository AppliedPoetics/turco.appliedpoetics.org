"""M3 training loop, checkpoints, and reproducible configuration."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from form_model.artifacts import RunArtifacts
from form_model.baselines import (
    AnalyzerSelfBaseline,
    OpenAICompatibleBaseline,
    UniformBaseline,
    evaluate_baseline,
)
from form_model.m3_data import OptionMarkerCollator, split_by_forms, split_by_operators
from form_model.m3_model import (
    OptionDebertaClassifier,
    apply_temperature,
    cat_option_batches,
    evaluate_logits,
    fit_temperature,
    loss_fn,
)
from form_model.questions import QuestionTriple


class _ReIterableDatasetAdapter(IterableDataset):
    """Adapt a non-Sequence re-iterable without eagerly materializing it."""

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

    def set_epoch(self, epoch: int) -> None:
        set_epoch = getattr(self.source, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)


def _dataloader_dataset(
    triples: Iterable[QuestionTriple],
) -> Iterable[QuestionTriple]:
    if isinstance(triples, (Sequence, IterableDataset)):
        return triples
    return _ReIterableDatasetAdapter(triples)


@dataclass(slots=True)
class TrainingConfig:
    output_dir: str = "checkpoints/m3-smoke"
    backbone: str = "microsoft/deberta-v3-small"
    initial_checkpoint: str | None = None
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
    seeds: tuple[int, ...] = (0,)
    llm: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrainingConfig":
        fields = cls.__dataclass_fields__
        values = {key: value[key] for key in fields if key in value}
        for key in ("holdout_forms", "seeds"):
            if key in values:
                values[key] = tuple(values[key])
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


class M3Trainer:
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

            tokenizer_source = config.initial_checkpoint or config.backbone
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
            collator = OptionMarkerCollator(
                tokenizer,
                max_options=config.max_options,
                phonetic=config.phonetic,
            )
            if config.initial_checkpoint:
                model = OptionDebertaClassifier.from_pretrained(
                    config.initial_checkpoint
                )
                model.backbone_model.resize_token_embeddings(len(tokenizer))
            else:
                backbone = AutoModel.from_pretrained(
                    config.backbone, torch_dtype=torch.float32
                )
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

    def _loader(self, triples: Iterable[QuestionTriple]) -> DataLoader:
        generator = torch.Generator().manual_seed(self.config.seed)
        # RandomSampler requires a Sequence and would index/materialize streams.
        shuffle = isinstance(triples, Sequence)
        return DataLoader(
            _dataloader_dataset(triples),
            batch_size=self.config.batch_size,
            shuffle=shuffle,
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
        self, triples: Iterable[QuestionTriple]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        self.model.eval()
        logits, targets, masks, types = [], [], [], []

        def collate(batch):
            values = self.collator(batch, max_length=self.config.max_length)
            return values, [triple.question.type for triple in batch]

        loader = DataLoader(
            _dataloader_dataset(triples),
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=collate,
        )
        with torch.inference_mode():
            for batch, batch_types in loader:
                types.extend(batch_types)
                batch = self._move(batch)
                logits.append(self.model(batch).cpu())
                targets.append(batch["target"].cpu())
                masks.append(batch["target_mask"].cpu())
        if not types:
            raise ValueError("Cannot predict an empty question set")
        return (
            cat_option_batches(logits),
            cat_option_batches(targets),
            cat_option_batches(masks),
            types,
        )

    def _checkpoint(self, directory: Path) -> None:
        self.model.save_pretrained(directory)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(directory)

    def train(
        self,
        triples: Iterable[QuestionTriple],
        *,
        calibration_triples: Iterable[QuestionTriple] | None = None,
        split_metadata: dict[str, Any] | None = None,
        operator_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = self.config
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        if calibration_triples is None:
            if split_metadata is not None or operator_metadata is not None:
                raise ValueError(
                    "Explicit split metadata requires explicit calibration triples"
                )
            train_form, validation_form, form_meta = split_by_forms(
                triples, config.holdout_forms
            )
            _, validation_operators, operator_meta = split_by_operators(
                triples,
                config.holdout_operator_combinations,
            )
        else:
            # Explicit M4 streams already represent their complete partitions.
            train_form = triples
            validation_form = calibration_triples
            if len(train_form) == 0 or len(validation_form) == 0:
                raise ValueError(
                    "Explicit training and calibration sets must be nonempty"
                )
            form_meta = split_metadata or {"strategy": "explicit_calibration"}
            operator_meta = operator_metadata or {"strategy": "explicit_calibration"}
        artifacts = RunArtifacts.create(
            config.output_dir,
            config=config.to_dict(),
            runtime={"device": str(self.device), "bf16": self.bf16},
        )
        output = artifacts.directory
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
        for epoch in range(config.epochs):
            if done:
                break
            set_epoch = getattr(loader.dataset, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(epoch)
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
        if config.llm:
            baselines.append(OpenAICompatibleBaseline.from_environment())
        baseline_metrics = {}
        for baseline in baselines:
            report = evaluate_baseline(baseline, validation_form)
            report.pop("outputs")
            baseline_metrics[baseline.name] = report
        gate = {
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
            "milestone": "M3 First model",
            "run_id": artifacts.run_id,
            "run_dir": str(output),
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
            "m3_gate": gate,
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
        artifacts.complete()
        return summary


def run_m3_training(
    config: TrainingConfig, triples: Iterable[QuestionTriple]
) -> dict[str, Any]:
    return M3Trainer(config).train(triples)
