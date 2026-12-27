"""M4 real-poem fine-tuning, calibration, evaluation, and data gates."""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import IterableDataset

from form_model.datasets.poetree import (
    PUBLICATION_CLEARANCE_MAX_YEARS,
    PUBLICATION_YEAR_ATTESTATION_BASES,
    SCHOLARLY_CLEARANCE_BASES,
)
from form_model.baselines import (
    AnalyzerSelfBaseline,
    OpenAICompatibleBaseline,
    UniformBaseline,
    evaluate_baseline,
)
from form_model.m3_model import apply_temperature, evaluate_logits, fit_temperature
from form_model.m3_predict import OptionDebertaPredictor
from form_model.m3_train import M3Trainer, TrainingConfig
from form_model.m4_data import read_question_jsonl, split_real_poems
from form_model.m4_eval import (
    calibration_shift,
    evaluate_distributions,
    write_evaluation,
)
from form_model.m4_gold import run_gold_evaluations
from form_model.questions import QuestionTriple

_EXPECTED_MD5 = "19912a9e048744f6eea150a15d829c2f"
_EXPECTED_LICENSE = "CC BY-SA 4.0"


@dataclass(slots=True)
class M4Config:
    questions_path: str
    initial_checkpoint: str
    output_dir: str = "checkpoints/m4-real"
    initial_temperature_path: str | None = None
    holdout_forms: tuple[str, ...] = ()
    holdout_operator_combinations: tuple[tuple[str, ...], ...] = ()
    calibration_fraction: float = 0.2
    calibration_poem_limit: int | None = None
    test_poem_limit: int | None = None
    max_poems: int | None = None
    llm: bool = False
    haider_path: str | None = None
    chicago_path: str | None = None
    gold_limit: int | None = None
    training: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "M4Config":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = cls.__dataclass_fields__
        values = {key: value[key] for key in fields if key in value}
        for key in ("holdout_forms",):
            if key in values:
                values[key] = tuple(values[key])
        if "holdout_operator_combinations" in values:
            values["holdout_operator_combinations"] = tuple(
                tuple(combo) for combo in values["holdout_operator_combinations"]
            )
        return cls(**values)

    def training_config(self) -> TrainingConfig:
        values = dict(self.training)
        values.update(
            output_dir=self.output_dir,
            initial_checkpoint=self.initial_checkpoint,
        )
        return TrainingConfig.from_dict(values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rights_review(triple: QuestionTriple) -> dict[str, Any]:
    source = triple.source
    provenance = source.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Every M4 question requires embedded PoeTree provenance")
    expected = {
        "dataset": "PoeTree",
        "dataset_version": "1.0.0",
        "archive_md5": _EXPECTED_MD5,
        "license": _EXPECTED_LICENSE,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"M4 provenance mismatch for {key}: poem {source.get('poem_id')}")
    rights = provenance.get("rights_review")
    if not isinstance(rights, dict) or rights.get("status") != "cleared":
        raise ValueError("M4 requires a cleared rights review for every poem")
    for key in ("jurisdictions", "reviewer", "reviewed_at", "rights_statement"):
        if not rights.get(key):
            raise ValueError(f"M4 rights review requires {key}")
    basis = rights.get("clearance_basis")
    maximum_year = PUBLICATION_CLEARANCE_MAX_YEARS.get(basis)
    if maximum_year is not None:
        publication_year = rights.get("publication_year")
        attested_unknown = (
            publication_year is None and basis in PUBLICATION_YEAR_ATTESTATION_BASES
        )
        if not attested_unknown and (
            type(publication_year) is not int or publication_year > maximum_year
        ):
            raise ValueError("M4 publication-year clearance requires a verified year")
        source_book = provenance.get("source_book")
        if not isinstance(source_book, dict) or source_book.get(
            "year_published"
        ) != publication_year:
            raise ValueError("M4 clearance year does not match source-book metadata")
    elif basis not in SCHOLARLY_CLEARANCE_BASES:
        if basis is not None:
            raise ValueError(f"Unsupported M4 clearance basis: {basis}")
        for key in ("gutenberg_ebook_id", "gutenberg_url"):
            if not rights.get(key):
                raise ValueError(f"M4 rights review requires {key}")
    return rights


def _load_and_validate(config: M4Config) -> list[QuestionTriple]:
    triples = read_question_jsonl(config.questions_path)
    if not triples:
        raise ValueError("M4 question input is empty")
    by_poem: dict[str, QuestionTriple] = {}
    for triple in triples:
        _rights_review(triple)
        poem_id = str(triple.source.get("poem_id", ""))
        if not poem_id:
            raise ValueError("Every M4 question requires a poem_id")
        by_poem.setdefault(poem_id, triple)
    if config.max_poems is not None:
        if config.max_poems < 1:
            raise ValueError("max_poems must be positive")
        keep = set(sorted(by_poem)[: config.max_poems])
        triples = [
            triple for triple in triples if str(triple.source["poem_id"]) in keep
        ]
    return triples


class _ValidatedQuestionDataset(IterableDataset):
    """Validate rights as examples stream through training and evaluation."""

    def __init__(self, source):
        super().__init__()
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __iter__(self):
        for triple in self.source:
            _rights_review(triple)
            yield triple

    def set_epoch(self, epoch: int) -> None:
        set_epoch = getattr(self.source, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)


def _training_partitions(config: M4Config):
    source = Path(config.questions_path)
    if source.is_dir():
        if config.max_poems is not None:
            raise ValueError("max_poems is not supported for partitioned bundles")
        from form_model.m4_stream import load_question_bundle

        bundle = load_question_bundle(
            source,
            seed=config.training_config().seed,
        )
        train = _ValidatedQuestionDataset(bundle.train)
        calibration = _ValidatedQuestionDataset(bundle.calibration)
        test = list(_ValidatedQuestionDataset(bundle.test))
        return train, calibration, test, bundle.metadata
    triples = _load_and_validate(config)
    return split_real_poems(
        triples,
        holdout_forms=config.holdout_forms,
        holdout_operator_combinations=config.holdout_operator_combinations,
        calibration_fraction=config.calibration_fraction,
    )


def _temperature_file(path: str | None, checkpoint: str) -> tuple[dict[str, float], str | None]:
    candidate = (
        Path(path)
        if path is not None
        else Path(checkpoint).parent / "temperature.json"
    )
    if not candidate.is_file():
        return {}, str(candidate)
    values = json.loads(candidate.read_text(encoding="utf-8"))
    return {key: float(value) for key, value in values.items()}, None


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _evaluate_model(
    predictor: OptionDebertaPredictor,
    triples: list[QuestionTriple],
    *,
    temperatures: dict[str, float],
    name: str,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions = predictor.predict(triples, temperatures=temperatures)
    report = evaluate_distributions(triples, predictions, name=name)
    return write_evaluation(report, output_dir, name), predictions


def run_m4_training(config: M4Config) -> dict[str, Any]:
    train, calibration, test, split = _training_partitions(config)
    synthetic_temperatures, temperature_gap = _temperature_file(
        config.initial_temperature_path, config.initial_checkpoint
    )
    data_gaps = []
    if temperature_gap:
        data_gaps.append(f"Synthetic temperatures unavailable: {temperature_gap}")
    if "score" not in synthetic_temperatures:
        data_gaps.append("Synthetic score temperature is unavailable; using 1.0")

    trainer = M3Trainer(config.training_config())
    training_summary = trainer.train(
        train,
        calibration_triples=calibration,
        split_metadata=split,
        operator_metadata=split,
    )
    run_dir = Path(training_summary["run_dir"])
    evaluation_dir = run_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    training_config = config.training_config()
    predictor = OptionDebertaPredictor.from_pretrained(
        training_summary["best_model"],
        device=training_config.device,
        max_length=training_config.max_length,
        max_options=training_config.max_options,
        batch_size=training_config.batch_size,
        num_workers=0,
        phonetic=training_config.phonetic,
        temperatures={},
    )
    raw_calibration = predictor.predict_logits(calibration)
    real_temperatures = fit_temperature(*raw_calibration)
    training_summary["temperatures"] = real_temperatures
    training_summary["before_temperature"] = evaluate_logits(*raw_calibration)
    scaled_calibration = (
        apply_temperature(raw_calibration[0], raw_calibration[3], real_temperatures),
        *raw_calibration[1:],
    )
    training_summary["after_temperature"] = evaluate_logits(*scaled_calibration)
    training_summary["m3_gate"]["per_question_type_temperature"] = set(
        real_temperatures
    ) == {"noul", "choice", "score"}
    (run_dir / "temperature.json").write_text(
        json.dumps(real_temperatures, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary(run_dir / "summary.json", training_summary)

    reports = {}
    reports["uncalibrated"], _ = _evaluate_model(
        predictor,
        test,
        temperatures={},
        name="uncalibrated",
        output_dir=evaluation_dir,
    )
    reports["synthetic_temperature"], _ = _evaluate_model(
        predictor,
        test,
        temperatures=synthetic_temperatures,
        name="synthetic_temperature",
        output_dir=evaluation_dir,
    )
    reports["real_temperature"], real_predictions = _evaluate_model(
        predictor,
        test,
        temperatures=real_temperatures,
        name="real_temperature",
        output_dir=evaluation_dir,
    )
    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    holdout_reports = {}
    for name, key in (
        ("structural_form_holdout", "form_holdout_poem_ids"),
        ("operator_combination_holdout", "operator_holdout_poem_ids"),
    ):
        identifiers = set(split[key])
        subset = [
            triple for triple in test if str(triple.source["poem_id"]) in identifiers
        ]
        predictions = [
            prediction
            for triple, prediction in zip(test, real_predictions, strict=True)
            if str(triple.source["poem_id"]) in identifiers
        ]
        if subset:
            report = evaluate_distributions(subset, predictions, name=name)
            holdout_reports[name] = write_evaluation(
                report, evaluation_dir, name
            )

    initial_predictor = OptionDebertaPredictor.from_pretrained(
        config.initial_checkpoint,
        device=training_config.device,
        max_length=training_config.max_length,
        max_options=training_config.max_options,
        batch_size=training_config.batch_size,
        num_workers=0,
        phonetic=training_config.phonetic,
        temperatures=synthetic_temperatures,
    )
    reports["m3_initial"], _ = _evaluate_model(
        initial_predictor,
        test,
        temperatures=synthetic_temperatures,
        name="m3_initial",
        output_dir=evaluation_dir,
    )
    del initial_predictor
    gc.collect()

    baseline_reports = {}
    baselines = [AnalyzerSelfBaseline(), UniformBaseline()]
    if config.llm:
        baselines.append(OpenAICompatibleBaseline.from_environment())
    else:
        data_gaps.append("No independent LLM baseline was configured")
    for baseline in baselines:
        report = evaluate_baseline(baseline, test)
        baseline_reports[baseline.name] = write_evaluation(
            report, evaluation_dir, baseline.name
        )

    gold = run_gold_evaluations(
        evaluation_dir,
        haider_path=config.haider_path,
        chicago_path=config.chicago_path,
        limit=config.gold_limit,
    )
    for name, result in gold.items():
        if result["status"] != "complete":
            data_gaps.append(f"{name}: {result.get('gap', result['status'])}")
    for question_type in ("noul", "choice", "score"):
        if question_type not in real_temperatures:
            data_gaps.append(f"No real calibration questions for {question_type}")
        if question_type not in reports["real_temperature"]["metrics"]:
            data_gaps.append(f"No real test questions for {question_type}")

    gate_complete = not any(
        gap.startswith(("No real", "haider_", "chicago_")) for gap in data_gaps
    )
    summary = {
        "milestone": "M4 Real poems",
        "status": "complete" if gate_complete else "partial",
        "run_id": training_summary["run_id"],
        "run_dir": str(run_dir),
        "initial_checkpoint": config.initial_checkpoint,
        "best_model": training_summary["best_model"],
        "config": config.to_dict(),
        "input": {
            "questions_path": config.questions_path,
            "sha256": _file_sha256(
                Path(config.questions_path)
                if Path(config.questions_path).is_file()
                else Path(config.questions_path) / "splits.json"
            ),
            "max_poems": config.max_poems,
        },
        "split": split,
        "temperatures": {
            "synthetic": synthetic_temperatures,
            "real": real_temperatures,
        },
        "evaluation": reports,
        "holdouts": holdout_reports,
        "baselines": baseline_reports,
        "calibration_shift": calibration_shift(reports),
        "gold": gold,
        "data_gaps": sorted(set(data_gaps)),
        "m4_gate": {
            "complete": gate_complete,
            "all_question_types_calibrated": set(real_temperatures)
            == {"noul", "choice", "score"},
            "all_question_types_evaluated": all(
                question_type in reports["real_temperature"]["metrics"]
                for question_type in ("noul", "choice", "score")
            ),
            "gold_complete": all(
                result["status"] == "complete" for result in gold.values()
            ),
            "complete_disagreement_logs": all(
                Path(report["artifacts"]["disagreements"]).is_file()
                for report in (
                    *reports.values(),
                    *holdout_reports.values(),
                    *baseline_reports.values(),
                )
            ),
        },
    }
    _write_summary(run_dir / "m4_summary.json", summary)
    (run_dir / "M4_STATUS.json").write_text(
        json.dumps({"status": summary["status"], "data_gaps": summary["data_gaps"]})
        + "\n",
        encoding="utf-8",
    )
    if gate_complete:
        (run_dir / "M4_COMPLETED").write_text("complete\n", encoding="utf-8")
    return summary


def run_m4_config(path: str | Path) -> dict[str, Any]:
    return run_m4_training(M4Config.from_json(path))
