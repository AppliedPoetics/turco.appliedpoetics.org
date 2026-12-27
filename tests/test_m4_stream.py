import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from form_model.m3_data import OptionMarkerCollator
from form_model.m3_model import OptionDebertaClassifier
from form_model.m3_predict import OptionDebertaPredictor
from form_model.m3_train import M3Trainer, TrainingConfig
from form_model.m4_data import split_real_poems, write_question_jsonl
from form_model.m4_stream import (
    BufferedShuffleQuestionDataset,
    IterableQuestionDataset,
    analysis_question_jsonl_paths,
    load_question_bundle,
    partition_question_jsonl,
)
from form_model.questions import Question, QuestionOption, QuestionTriple


def make_triple(poem_id, suffix, form, operators, option_count=2, aggregation=False):
    options = tuple(
        QuestionOption(f"option_{index}", f"Option {index}", "Fixture criterion")
        for index in range(option_count)
    )
    criteria = {"rule": "streaming_fixture"}
    source_aggregation = None
    if aggregation:
        source_aggregation = {
            "individual_alternative_count": 2,
            "aggregated_alternative_count": 3,
            "aggregated_patterns": ["x", "y", "z"],
            "aggregated_weight": 0.25,
            "full_evidence_preserved": True,
        }
        criteria["option_aggregation"] = source_aggregation
    provenance = {
        "dataset": "PoeTree",
        "poem": poem_id,
        "nested": {"license": "CC BY-SA 4.0", "values": [1, 2, 3]},
    }
    return QuestionTriple(
        f"Poem text for {poem_id}",
        Question(
            f"{poem_id}_{suffix}",
            "choice",
            "Which streaming fixture option is correct?",
            options,
            criteria,
        ),
        {"option_0": 1.0},
        {
            "poem_id": poem_id,
            "structural_form": form,
            "operators": sorted(operators),
            "provenance": provenance,
            "option_aggregation": source_aggregation,
        },
    )


def make_analysis(tmp_path):
    specifications = [
        ("p1", "form-a", {"rhyme"}, 1),
        ("p2", "form-b", {"rhyme", "stress"}, 2),
        ("p3", "form-b", {"rhyme", "stress", "repetition"}, 1),
        ("p4", "form-b", {"rhyme"}, 3),
        ("p5", "form-c", {"stress"}, 2),
        ("p6", "form-c", {"repetition"}, 1),
        ("p7", "form-d", {"syllable_count"}, 2),
        ("p8", "form-e", {"stress"}, 3),
    ]
    triples = []
    for poem_index, (poem_id, form, operators, count) in enumerate(specifications):
        for question_index in range(count):
            triples.append(
                make_triple(
                    poem_id,
                    f"question_{question_index}",
                    form,
                    operators,
                    option_count=2 + (poem_index + question_index) % 3,
                    aggregation=(poem_index + question_index) % 4 == 0,
                )
            )
    analysis = tmp_path / "analysis"
    shards = [[], []]
    for index, triple in enumerate(triples):
        shards[index % 2].append(triple)
    for index, values in enumerate(shards):
        write_question_jsonl(
            analysis / f"shard-{index:02d}" / "questions.jsonl", values
        )
    ordered = [triple for values in shards for triple in values]
    kwargs = {
        "holdout_forms": ["form-a"],
        "holdout_operator_combinations": [("rhyme", "stress")],
        "calibration_fraction": 0.25,
    }
    return analysis, ordered, kwargs


def identity(triple):
    return triple.source["poem_id"], triple.question.key


def identities(triples):
    return [identity(triple) for triple in triples]


def make_bundle(tmp_path, shard_count=3, **kwargs):
    analysis, triples, split_kwargs = make_analysis(tmp_path)
    output = tmp_path / "bundle"
    metadata = partition_question_jsonl(
        str(analysis / "shard-*" / "questions.jsonl"),
        output,
        shard_count=shard_count,
        **split_kwargs,
        **kwargs,
    )
    return output, metadata, triples, split_real_poems(triples, **split_kwargs)


def test_partition_glob_matches_global_split_and_preserves_records(tmp_path):
    analysis = make_analysis(tmp_path)[0]
    assert len(analysis_question_jsonl_paths(analysis)) == 2
    output, metadata, triples, expected = make_bundle(tmp_path)
    expected_metadata = expected[3]

    for name, partition in zip(
        ("train", "calibration", "test"), expected[:3], strict=True
    ):
        assert metadata[f"{name}_poem_ids"] == expected_metadata[
            f"{name}_poem_ids"
        ]
        assert metadata["counts"][name] == len(partition)
    assert metadata["assigned_counts"] == expected_metadata["counts"]
    assert metadata["assigned_poem_counts"] == expected_metadata["poem_counts"]
    assert metadata["total_count"] == len(triples)
    assert json.loads((output / "splits.json").read_text()) == metadata

    bundle = load_question_bundle(output, shuffle_train=False)
    train, calibration, test, unpacked_metadata = bundle
    assert unpacked_metadata == metadata
    for name, dataset, partition in zip(
        ("train", "calibration", "test"),
        (train, calibration, test),
        expected[:3],
        strict=True,
    ):
        recovered = list(dataset)
        assert len(dataset) == len(partition) == len(recovered)
        assert set(identities(recovered)) == set(identities(partition))
        expected_by_identity = {identity(triple): triple.to_dict() for triple in partition}
        for triple in recovered:
            # Raw-line copying retains nested provenance and option aggregation.
            assert triple.to_dict() == expected_by_identity[identity(triple)]
        assert sum(shard["count"] for shard in metadata["shards"][name]) == len(
            partition
        )
    assert any(
        triple.question.criteria.get("option_aggregation", {}).get(
            "full_evidence_preserved"
        )
        for triple in test
    )


def test_caps_retain_all_train_and_record_assignment_and_actual_counts(tmp_path):
    output, metadata, _, expected = make_bundle(
        tmp_path,
        calibration_poem_limit=1,
        test_poem_limit=2,
    )
    expected_metadata = expected[3]
    bundle = load_question_bundle(output, shuffle_train=False)

    assert metadata["calibration_poem_limit"] == 1
    assert metadata["test_poem_limit"] == 2
    assert metadata["assigned_counts"] == expected_metadata["counts"]
    assert metadata["assigned_poem_counts"] == expected_metadata["poem_counts"]
    assert metadata["train_poem_ids"] == expected_metadata["train_poem_ids"]
    assert len(metadata["calibration_poem_ids"]) == 1
    assert len(metadata["test_poem_ids"]) == 2
    assert set(metadata["calibration_poem_ids"]) <= set(
        expected_metadata["calibration_poem_ids"]
    )
    assert set(metadata["test_poem_ids"]) <= set(
        expected_metadata["test_poem_ids"]
    )
    assert set(identities(bundle.train)) == set(identities(expected[0]))
    assert metadata["input_count"] == expected_metadata["total_count"]
    assert metadata["total_count"] == sum(metadata["counts"].values())
    assert metadata["omitted_count"] == (
        metadata["input_count"] - metadata["total_count"]
    )
    for name, dataset in (
        ("train", bundle.train),
        ("calibration", bundle.calibration),
        ("test", bundle.test),
    ):
        assert len(dataset) == metadata["counts"][name]
        assert {triple.source["poem_id"] for triple in dataset} == set(
            metadata[f"{name}_poem_ids"]
        )

    # Sequence input is also accepted and selects the same hash-ranked caps.
    repeated = partition_question_jsonl(
        list(analysis_question_jsonl_paths(tmp_path / "analysis")),
        tmp_path / "repeated",
        holdout_forms=["form-a"],
        holdout_operator_combinations=[("rhyme", "stress")],
        calibration_fraction=0.25,
        shard_count=2,
        calibration_poem_limit=1,
        test_poem_limit=2,
    )
    for name in ("train", "calibration", "test"):
        assert repeated[f"{name}_poem_ids"] == metadata[f"{name}_poem_ids"]
        assert repeated["counts"][name] == metadata["counts"][name]


def test_reiterable_buffered_shuffle_is_complete_deterministic_and_sized(tmp_path):
    output, _, _, _ = make_bundle(tmp_path)
    bundle = load_question_bundle(output, shuffle_train=False)
    plain = bundle.train
    first = list(plain)
    assert identities(plain) == identities(first)
    assert len(plain) == len(first)

    shuffled = BufferedShuffleQuestionDataset(plain, buffer_size=2, seed=19)
    shuffled_first = list(shuffled)
    assert identities(shuffled) == identities(shuffled_first)
    assert set(identities(shuffled_first)) == set(identities(first))
    assert len(shuffled_first) == len(first)
    assert identities(shuffled_first) != identities(first)
    assert len(DataLoader(shuffled, batch_size=2)) == math.ceil(len(first) / 2)

    shuffled.set_epoch(1)
    next_epoch = list(shuffled)
    assert set(identities(next_epoch)) == set(identities(first))
    assert identities(next_epoch) == identities(shuffled)


def test_simulated_workers_have_disjoint_complete_coverage(tmp_path, monkeypatch):
    output, _, _, _ = make_bundle(tmp_path, shard_count=4)
    plain = load_question_bundle(output, shuffle_train=False).train
    expected_ids = set(identities(plain))
    shuffled = BufferedShuffleQuestionDataset(plain, buffer_size=3, seed=7)
    worker = SimpleNamespace(id=0, num_workers=2)
    monkeypatch.setattr("form_model.m4_stream.get_worker_info", lambda: worker)

    for dataset in (plain, shuffled):
        by_worker = []
        for worker_id in range(2):
            worker.id = worker_id
            values = list(dataset)
            by_worker.append(values)
            if dataset is shuffled:
                assert identities(values) == identities(dataset)
        assert set(identities(by_worker[0])).isdisjoint(identities(by_worker[1]))
        assert set(identities(by_worker[0] + by_worker[1])) == expected_ids
        assert sum(map(len, by_worker)) == len(dataset)


class FakeTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    pad_token_id = 2

    def __len__(self):
        return 1000

    def add_special_tokens(self, _):
        pass

    def convert_tokens_to_ids(self, token):
        return 100 + int(token.split("_")[-1].rstrip(">"))

    def encode(self, text, add_special_tokens=False):
        return [10 + sum(ord(character) for character in word) % 50 for word in text.split()]

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer.json").write_text("fixture")


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(1000, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")


class CountingReIterable:
    def __init__(self, dataset):
        self.dataset = dataset
        self.iterations = 0

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        self.iterations += 1
        yield from self.dataset


def streaming_components():
    return (
        OptionDebertaClassifier(TinyBackbone()),
        OptionMarkerCollator(FakeTokenizer(), phonetic=False),
    )


def test_predictor_streams_reiterable_mixed_option_widths_in_order(tmp_path):
    output, _, _, _ = make_bundle(tmp_path)
    dataset = load_question_bundle(output, shuffle_train=False).calibration
    stream = CountingReIterable(dataset)
    model, collator = streaming_components()
    predictor = OptionDebertaPredictor(
        model,
        collator,
        device="cpu",
        batch_size=1,
    )
    expected = list(dataset)

    logits, _, masks, types = predictor.predict_logits(stream)
    option_counts = [len(triple.question.options) for triple in expected]
    assert stream.iterations == 1
    assert len(set(option_counts)) > 1
    assert logits.shape == (len(expected), max(option_counts))
    assert masks.shape == logits.shape
    assert types == [triple.question.type for triple in expected]

    outputs = predictor.predict(stream)
    # One inference pass and one output-metadata pass; no list(stream) pass.
    assert stream.iterations == 3
    assert [output["question_key"] for output in outputs] == [
        triple.question.key for triple in expected
    ]
    for output, triple in zip(outputs, expected, strict=True):
        assert set(output["probabilities"]) == {
            option.identifier for option in triple.question.options
        }
        assert output["source"]["provenance"] == triple.source["provenance"]


def test_explicit_stream_training_preserves_lengths_and_epochs(tmp_path):
    output, _, _, _ = make_bundle(tmp_path)
    bundle = load_question_bundle(
        output, shuffle_train=True, shuffle_buffer_size=2, seed=11
    )
    model, collator = streaming_components()
    config = TrainingConfig(
        output_dir=str(tmp_path / "training"),
        device="cpu",
        batch_size=2,
        epochs=2,
        max_steps=None,
        eval_every=100,
        log_every=100,
        bf16=False,
    )
    trainer = M3Trainer(config, model=model, collator=collator)
    split = {"strategy": "whole_poem_structural_and_operator_holdouts"}
    summary = trainer.train(
        bundle.train,
        calibration_triples=bundle.calibration,
        split_metadata=split,
        operator_metadata=split,
    )
    assert summary["steps"] == 2 * math.ceil(len(bundle.train) / 2)
    assert summary["before_temperature"]["all"]["count"] == len(bundle.calibration)
    assert summary["baselines"]["uniform_options"]["metrics"]["all"]["count"] == len(
        bundle.calibration
    )
    assert bundle.train.epoch == 1
