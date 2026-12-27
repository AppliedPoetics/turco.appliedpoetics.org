"""Memory-bounded JSONL partitioning and re-iterable M4 question datasets."""

from __future__ import annotations

import glob
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import IterableDataset, get_worker_info

from form_model.m4_data import (
    _collect_real_poem_metadata,
    _split_real_poem_metadata,
)
from form_model.questions import QuestionTriple

__all__ = [
    "BufferedShuffleQuestionDataset",
    "IterableQuestionDataset",
    "QuestionBundle",
    "ShuffledShardQuestionDataset",
    "analysis_question_jsonl_paths",
    "load_question_bundle",
    "partition_question_jsonl",
]

_PARTITIONS = ("train", "calibration", "test")
_CAP_SALT = "form-model-m4-poem-cap-v1"


def analysis_question_jsonl_paths(analysis_dir: str | Path) -> tuple[Path, ...]:
    """Find full-analysis shard inputs without concatenating their JSONL files."""

    root = Path(analysis_dir)
    shards = tuple(sorted(root.glob("shard-*/questions.jsonl")))
    if shards:
        return shards
    direct = root / "questions.jsonl"
    if direct.is_file():
        return (direct,)
    raise ValueError(f"No analysis question JSONL files found in {root}")


def _question_input_paths(
    input_path: str | Path | Iterable[str | Path],
) -> tuple[Path, ...]:
    supplied = (
        (input_path,) if isinstance(input_path, (str, Path)) else tuple(input_path)
    )
    if not supplied:
        raise ValueError("At least one question JSONL input path is required")
    paths: list[Path] = []
    seen: set[Path] = set()
    for item in supplied:
        text = str(item)
        candidate = Path(item)
        if candidate.is_dir():
            expanded = analysis_question_jsonl_paths(candidate)
        elif any(character in text for character in "*?["):
            expanded = tuple(
                sorted(
                    Path(match)
                    for match in glob.glob(text, recursive=True)
                    if Path(match).is_file()
                )
            )
            if not expanded:
                raise ValueError(f"Question JSONL glob matched no files: {text}")
        else:
            expanded = (candidate,)
        for path in expanded:
            if not path.is_file():
                raise ValueError(f"Question JSONL input is not a file: {path}")
            identity = path.resolve()
            if identity in seen:
                raise ValueError(f"Duplicate question JSONL input path: {path}")
            seen.add(identity)
            paths.append(path)
    return tuple(paths)


def _iter_json_records(paths: tuple[Path, ...]) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield one parsed record and its original line, retaining only that line."""

    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path} on line {line_number}") from error
                if not isinstance(value, dict) or not isinstance(
                    value.get("source"), dict
                ):
                    raise ValueError(
                        f"Question in {path} on line {line_number} requires a source object"
                    )
                yield value, line


def _poem_limit(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return value


def _cap_rank(partition: str, poem_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(
        f"{_CAP_SALT}:{partition}:{poem_id}".encode()
    ).hexdigest()
    return digest, poem_id


def _capped_poems(
    identifiers: set[str], limit: int | None, partition: str
) -> set[str]:
    if limit is None or len(identifiers) <= limit:
        return set(identifiers)
    ranked = sorted(identifiers, key=lambda poem_id: _cap_rank(partition, poem_id))
    return set(ranked[:limit])


def _partition_metadata(
    full_assignments: dict[str, set[str]],
    full_metadata: dict[str, Any],
    poems: dict[str, dict[str, Any]],
    *,
    calibration_poem_limit: int | None,
    test_poem_limit: int | None,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Apply output-only caps while retaining the complete global assignment."""

    assignments = {
        "train": set(full_assignments["train"]),
        "calibration": _capped_poems(
            full_assignments["calibration"], calibration_poem_limit, "calibration"
        ),
        "test": _capped_poems(
            full_assignments["test"], test_poem_limit, "test"
        ),
    }
    metadata = dict(full_metadata)
    metadata["assigned_total_count"] = full_metadata["total_count"]
    metadata["assigned_counts"] = dict(full_metadata["counts"])
    metadata["assigned_poem_counts"] = dict(full_metadata["poem_counts"])
    for name in _PARTITIONS:
        metadata[f"assigned_{name}_poem_ids"] = list(
            full_metadata[f"{name}_poem_ids"]
        )
    metadata["assigned_form_holdout_poem_ids"] = list(
        full_metadata["form_holdout_poem_ids"]
    )
    metadata["assigned_operator_holdout_poem_ids"] = list(
        full_metadata["operator_holdout_poem_ids"]
    )

    def question_count(identifiers: set[str]) -> int:
        return sum(poems[poem_id]["question_count"] for poem_id in identifiers)

    def forms(identifiers: set[str]) -> list[str]:
        return sorted({poems[poem_id]["signature"][0] for poem_id in identifiers})

    def operators(identifiers: set[str]) -> list[str]:
        return sorted(
            set().union(
                *(poems[poem_id]["signature"][1] for poem_id in sorted(identifiers))
            )
        )

    counts = {
        name: question_count(identifiers) for name, identifiers in assignments.items()
    }
    metadata["counts"] = counts
    metadata["total_count"] = sum(counts.values())
    metadata["poem_counts"] = {
        "total": sum(len(identifiers) for identifiers in assignments.values()),
        **{name: len(identifiers) for name, identifiers in assignments.items()},
    }
    for name, identifiers in assignments.items():
        metadata[f"{name}_count"] = counts[name]
        metadata[f"{name}_poem_ids"] = sorted(identifiers)
        metadata[f"{name}_forms"] = forms(identifiers)
        metadata[f"{name}_operators"] = operators(identifiers)
    test_ids = assignments["test"]
    metadata["form_holdout_poem_ids"] = sorted(
        test_ids & set(full_metadata["form_holdout_poem_ids"])
    )
    metadata["operator_holdout_poem_ids"] = sorted(
        test_ids & set(full_metadata["operator_holdout_poem_ids"])
    )
    metadata["calibration_selection"] = {
        **full_metadata["calibration_selection"],
        "assigned_selected_poem_count": full_metadata["calibration_selection"][
            "selected_poem_count"
        ],
        "selected_poem_count": len(assignments["calibration"]),
        "poem_limit": calibration_poem_limit,
    }
    metadata["calibration_poem_limit"] = calibration_poem_limit
    metadata["test_poem_limit"] = test_poem_limit
    metadata["poem_limits"] = {
        "calibration": calibration_poem_limit,
        "test": test_poem_limit,
    }
    metadata["poem_cap_selection"] = {
        "method": "sha256_rank",
        "salt": _CAP_SALT,
        "rank_material": f"{_CAP_SALT}:<partition>:<poem_id>",
        "train_capped": False,
    }
    metadata["omitted_count"] = (
        full_metadata["total_count"] - metadata["total_count"]
    )
    return assignments, metadata


def partition_question_jsonl(
    input_path: str | Path | Iterable[str | Path],
    output_dir: str | Path,
    holdout_forms: Iterable[str] = (),
    holdout_operator_combinations: Iterable[Iterable[str]] = (),
    calibration_fraction: float = 0.2,
    shard_count: int = 16,
    calibration_poem_limit: int | None = None,
    test_poem_limit: int | None = None,
) -> dict[str, Any]:
    """Partition JSONL in two streaming passes and write balanced split shards.

    ``input_path`` may be one file, an analysis directory, a glob, or an iterable
    of files/globs. Only per-poem signatures and question counts survive the
    first pass. The second pass copies each original JSON record, preserving all
    provenance and option evidence without constructing an in-memory corpus.
    Calibration/test poem caps omit data only from the emitted bundle; training
    always retains its complete assignment.
    """

    if type(shard_count) is not int or shard_count < 1:
        raise ValueError("shard_count must be a positive integer")
    calibration_poem_limit = _poem_limit(
        "calibration_poem_limit", calibration_poem_limit
    )
    test_poem_limit = _poem_limit("test_poem_limit", test_poem_limit)
    paths = _question_input_paths(input_path)

    # Pass 1: parse one line at a time and retain only poem-level metadata.
    records = _iter_json_records(paths)
    poems, input_count = _collect_real_poem_metadata(
        value["source"] for value, _ in records
    )
    full_assignments, full_metadata = _split_real_poem_metadata(
        poems,
        input_count,
        holdout_forms=holdout_forms,
        holdout_operator_combinations=holdout_operator_combinations,
        calibration_fraction=calibration_fraction,
    )
    assignments, metadata = _partition_metadata(
        full_assignments,
        full_metadata,
        poems,
        calibration_poem_limit=calibration_poem_limit,
        test_poem_limit=test_poem_limit,
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in _PARTITIONS:
        (destination / name).mkdir(parents=True, exist_ok=True)
    shards = {
        name: [
            {
                "path": f"{name}/shard-{index:05d}.jsonl",
                "count": 0,
            }
            for index in range(shard_count)
        ]
        for name in _PARTITIONS
    }
    positions = {name: 0 for name in _PARTITIONS}

    # Pass 2: copy original records directly to their assigned output shard.
    with ExitStack() as stack:
        handles = {
            name: [
                stack.enter_context(
                    (destination / shard["path"]).open("w", encoding="utf-8")
                )
                for shard in shards[name]
            ]
            for name in _PARTITIONS
        }
        for value, line in _iter_json_records(paths):
            poem_id = str(value["source"].get("poem_id", ""))
            partition = next(
                (
                    name
                    for name in _PARTITIONS
                    if poem_id in assignments[name]
                ),
                None,
            )
            if partition is None:
                if any(poem_id in identifiers for identifiers in full_assignments.values()):
                    continue  # Omitted by a calibration/test output cap.
                raise RuntimeError(f"Input changed between passes: unknown poem {poem_id}")
            position = positions[partition]
            shard_index = position % shard_count
            handles[partition][shard_index].write(
                line if line.endswith("\n") else line + "\n"
            )
            positions[partition] += 1
            shards[partition][shard_index]["count"] += 1

    for name in _PARTITIONS:
        if positions[name] != metadata["counts"][name]:
            raise RuntimeError(f"Input changed between passes in {name} partition")
    metadata["input_paths"] = [str(path) for path in paths]
    metadata["input_count"] = input_count
    metadata["shard_count"] = shard_count
    metadata["shards"] = shards
    (destination / "splits.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


@dataclass(frozen=True, slots=True)
class _QuestionShard:
    path: Path
    count: int


def _count_questions(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _read_questions(path: Path) -> Iterator[QuestionTriple]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} on line {line_number}") from error
            yield QuestionTriple.from_dict(value)


class IterableQuestionDataset(IterableDataset):
    """Re-iterable, worker-sharded streaming views over question JSONL files."""

    def __init__(
        self,
        paths: str | Path | Iterable[str | Path],
        *,
        counts: int | Iterable[int] | None = None,
    ):
        super().__init__()
        path_values = (paths,) if isinstance(paths, (str, Path)) else tuple(paths)
        if not path_values:
            raise ValueError("IterableQuestionDataset requires at least one shard")
        if counts is None:
            count_values = tuple(_count_questions(Path(path)) for path in path_values)
        elif isinstance(counts, int):
            count_values = (counts,)
        else:
            count_values = tuple(counts)
        if len(path_values) != len(count_values):
            raise ValueError("Each question shard requires exactly one count")
        if any(type(count) is not int or count < 0 for count in count_values):
            raise ValueError("Question shard counts must be non-negative integers")
        self._entries = tuple(
            _QuestionShard(Path(path), count)
            for path, count in zip(path_values, count_values, strict=True)
        )

    def __len__(self) -> int:
        return sum(entry.count for entry in self._entries)

    @property
    def paths(self) -> tuple[Path, ...]:
        return tuple(entry.path for entry in self._entries)

    def _worker_entries(self, worker: Any = None) -> tuple[_QuestionShard, ...]:
        if worker is None:
            worker = get_worker_info()
        if worker is None:
            return self._entries
        return self._entries[worker.id :: worker.num_workers]

    def __iter__(self) -> Iterator[QuestionTriple]:
        for entry in self._worker_entries():
            yield from _read_questions(entry.path)


class BufferedShuffleQuestionDataset(IterableQuestionDataset):
    """Deterministically shuffle shard order and a bounded question buffer.

    Epochs are explicit so constructing an iterator never mutates global RNG or
    dataset state. Call ``set_epoch(epoch)`` before each training epoch. Worker
    processes receive disjoint shards and independent deterministic RNG streams.
    """

    def __init__(
        self,
        source: IterableQuestionDataset | str | Path | Iterable[str | Path],
        *,
        buffer_size: int = 128,
        seed: int = 42,
        counts: int | Iterable[int] | None = None,
    ):
        if type(buffer_size) is not int or buffer_size < 1:
            raise ValueError("buffer_size must be a positive integer")
        if isinstance(source, IterableQuestionDataset):
            if counts is not None:
                raise ValueError("counts are inherited when source is a dataset")
            super().__init__(source.paths, counts=tuple(entry.count for entry in source._entries))
        else:
            super().__init__(source, counts=counts)
        self.buffer_size = buffer_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def __iter__(self) -> Iterator[QuestionTriple]:
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        entries = list(self._worker_entries(worker))
        shard_rng = random.Random(f"{self.seed}:{self.epoch}:{worker_id}:shards")
        item_rng = random.Random(f"{self.seed}:{self.epoch}:{worker_id}:items")
        shard_rng.shuffle(entries)
        buffer: list[QuestionTriple] = []
        for entry in entries:
            for triple in _read_questions(entry.path):
                buffer.append(triple)
                if len(buffer) >= self.buffer_size:
                    index = item_rng.randrange(len(buffer))
                    yield buffer.pop(index)
        while buffer:
            index = item_rng.randrange(len(buffer))
            yield buffer.pop(index)


# A descriptive alias for callers that prefer the shard-first name.
ShuffledShardQuestionDataset = BufferedShuffleQuestionDataset


@dataclass(frozen=True, slots=True)
class QuestionBundle:
    """Streaming M4 partitions plus their detailed split/shard metadata."""

    train: IterableQuestionDataset
    calibration: IterableQuestionDataset
    test: IterableQuestionDataset
    metadata: dict[str, Any]

    @property
    def split_metadata(self) -> dict[str, Any]:
        return self.metadata

    def __iter__(self) -> Iterator[Any]:
        # Supports the same four-value unpacking shape as split_real_poems.
        yield self.train
        yield self.calibration
        yield self.test
        yield self.metadata


def load_question_bundle(
    directory: str | Path,
    *,
    shuffle_train: bool = True,
    shuffle_buffer_size: int = 128,
    seed: int = 42,
) -> QuestionBundle:
    """Load partitioned M4 shards without reading question records into memory."""

    root = Path(directory)
    metadata = json.loads((root / "splits.json").read_text(encoding="utf-8"))

    def dataset(name: str) -> IterableQuestionDataset:
        shards = metadata["shards"][name]
        return IterableQuestionDataset(
            [root / shard["path"] for shard in shards],
            counts=[shard["count"] for shard in shards],
        )

    train = dataset("train")
    if shuffle_train:
        train = BufferedShuffleQuestionDataset(
            train,
            buffer_size=shuffle_buffer_size,
            seed=seed,
        )
    return QuestionBundle(
        train=train,
        calibration=dataset("calibration"),
        test=dataset("test"),
        metadata=metadata,
    )
