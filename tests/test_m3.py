import json
from pathlib import Path
from types import SimpleNamespace

from torch import nn

from form_model.m3_data import OptionMarkerCollator, split_by_operators
from form_model.m3_model import (
    OptionDebertaClassifier,
    apply_temperature,
    evaluate_logits,
    fit_temperature,
    loss_fn,
)
from form_model.m3_predict import OptionDebertaPredictor
from form_model.m3_train import M3Trainer, TrainingConfig
from form_model.pronunciation import CMUDictionary
from form_model.questions import Question, QuestionOption, QuestionTriple


class FakeTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    pad_token_id = 2

    def __init__(self):
        self.next_id = 10
        self.encoded_texts = []

    def __len__(self):
        return 1000

    def add_special_tokens(self, _):
        pass

    def convert_tokens_to_ids(self, token):
        return 100 + int(token.split("_")[-1].rstrip(">"))

    def encode(self, text, add_special_tokens=False):
        self.encoded_texts.append(text)
        return [
            self.next_id + sum(ord(char) for char in word) % 50 for word in text.split()
        ]

    def save_pretrained(self, directory):
        from pathlib import Path

        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "tokenizer.json").write_text("fixture")


def triple(spec="rhymed_quatrain", question_type="choice"):
    options = (
        QuestionOption("scheme_abab", "abab", "Rhyme scheme"),
        QuestionOption("scheme_aabb", "aabb", "Rhyme scheme"),
    )
    if question_type == "score":
        options = (
            QuestionOption("level_1", "1", "No consistency"),
            QuestionOption("level_5", "5", "Exact consistency"),
        )
    target = (
        {options[0].identifier: 1.0}
        if question_type != "score"
        else {
            "level_1": 0.5,
            "level_5": 0.5,
        }
    )
    return QuestionTriple(
        "time rhyme",
        Question(
            "rhyme_scheme",
            question_type,
            "Which scheme?",
            options,
            {"rule": "test"},
        ),
        target,
        {"spec": spec, "seed": 0, "kind": "positive"},
    )


def wide_triple():
    options = tuple(
        QuestionOption(f"option_{index}", str(index), "Wide option")
        for index in range(3)
    )
    return QuestionTriple(
        "time rhyme",
        Question("wide_choice", "choice", "Which option?", options),
        {"option_0": 1.0},
        {"spec": "refrain_octave", "seed": 0, "kind": "positive"},
    )


def test_collator_preserves_markers_targets_and_types():
    collator = OptionMarkerCollator(FakeTokenizer(), phonetic=False)
    batch = collator([triple(), triple(question_type="score")], max_length=64)
    assert batch["marker_positions"].shape == (2, 2)
    assert batch["marker_positions"].min() >= 0
    assert batch["option_mask"].all()
    assert batch["target"][0, 0] == 1
    assert batch["target"][1].sum() == 1
    assert not batch["is_ordinal"][0]
    assert batch["is_ordinal"][1]
    assert batch["input_ids"].shape[1] <= 64


def test_syllable_question_encodes_only_its_referenced_line():
    tokenizer = FakeTokenizer()
    collator = OptionMarkerCollator(tokenizer, phonetic=False)
    poem = """Like a wind going in the tops of the sessile oak, the holm oak,
the living harp, the dead harp. Debt’s fingers
sparkle as they play, as if they wore rings. They wear nothing.
I’m watching, I’m listening for the curse they remove from the air.
The air that spoke to us kindly, or allowed kind words
to move, from mouth to ear, from ear to the amen of tarrying."""
    options = (
        QuestionOption("true", "True", "The statement is correct."),
        QuestionOption("false", "False", "The statement is not correct."),
    )
    example = QuestionTriple(
        poem,
        Question(
            "line_1_syllables",
            "noul",
            "Does line 1 contain exactly 10 syllables?",
            options,
        ),
        {"false": 1.0},
        {"interface": "regression_test"},
    )

    collator([example], max_length=384)

    assert tokenizer.encoded_texts[-1] == poem.splitlines()[0]


def test_syllable_paraphrase_uses_criteria_without_narrowing_other_rules():
    poem = "first line\nsecond line"
    options = (
        QuestionOption("true", "True", "The statement is correct."),
        QuestionOption("false", "False", "The statement is not correct."),
    )
    syllable_example = QuestionTriple(
        poem,
        Question(
            "line_2_syllables",
            "noul",
            "Is the syllable count of line 2 equal to 2?",
            options,
            {"rule": "syllable_count", "line": 2},
        ),
        {"true": 1.0},
        {},
    )
    tokenizer = FakeTokenizer()
    collator = OptionMarkerCollator(tokenizer, phonetic=False)
    collator([syllable_example])
    assert tokenizer.encoded_texts[-1] == "second line"

    rhyme_example = QuestionTriple(
        poem,
        Question(
            "rhyme_scheme",
            "noul",
            "Does this poem have a rhyme scheme?",
            options,
            {"rule": "rhyme_scheme"},
        ),
        {"false": 1.0},
        {},
    )
    tokenizer = FakeTokenizer()
    collator = OptionMarkerCollator(tokenizer, phonetic=False)
    collator([rhyme_example])
    assert tokenizer.encoded_texts[-1] == poem


def test_phonetic_renderer_uses_cmu_variants():
    dictionary = CMUDictionary(
        {
            "time": [["T", "AY1", "M"]],
            "rhyme": [["R", "AY1", "M"]],
        }
    )
    collator = OptionMarkerCollator(
        FakeTokenizer(),
        phonetic=True,
        dictionary=dictionary,
    )
    assert collator.renderer("time rhyme") == "time/T-AY1-M rhyme/R-AY1-M"


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(1000, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    def save_pretrained(self, directory):
        from pathlib import Path

        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "config.json").write_text("{}")


def test_model_loss_backprop_and_temperature():
    collator = OptionMarkerCollator(FakeTokenizer(), phonetic=False)
    batch = collator([triple(), triple(question_type="score")])
    model = OptionDebertaClassifier(TinyBackbone())
    logits = model(batch)
    loss = loss_fn(logits, batch["target"], batch["target_mask"], batch["is_ordinal"])
    loss.backward()
    assert model.option_head.weight.grad is not None
    types = ["choice", "score"]
    temperatures = fit_temperature(
        logits.detach(), batch["target"], batch["target_mask"], types
    )
    assert set(temperatures) == {"choice", "score"}
    scaled = apply_temperature(logits, types, temperatures)
    assert scaled.shape == logits.shape
    metrics = evaluate_logits(scaled, batch["target"], batch["target_mask"], types)
    assert metrics["all"]["count"] == 2
    assert "reliability" in metrics["all"]


def test_predictor_returns_option_id_distributions():
    triples = [triple(), wide_triple(), triple(question_type="score")]
    predictor = OptionDebertaPredictor(
        OptionDebertaClassifier(TinyBackbone()),
        OptionMarkerCollator(FakeTokenizer(), phonetic=False),
        device="cpu",
        batch_size=1,
        temperatures={"choice": 2.0, "score": 0.5},
    )
    raw_logits, _, masks, types = predictor.predict_logits(triples)
    assert raw_logits.shape == (3, 3)
    assert masks.shape == (3, 3)
    assert not masks[0, 2]
    assert masks[1, 2]
    assert not masks[2, 2]
    assert types == ["choice", "choice", "score"]
    outputs = predictor.predict(triples)
    assert len(outputs) == 3
    for item, expected in zip(outputs, triples, strict=True):
        identifiers = {option.identifier for option in expected.question.options}
        assert set(item["probabilities"]) == identifiers
        assert abs(sum(item["probabilities"].values()) - 1.0) < 1e-6
        assert item["predicted"] in identifiers


def test_operator_holdout_uses_composition():
    held = split_by_operators(
        [triple("rhymed_quatrain"), triple("refrain_octave")],
        [("repetition", "rhyme")],
    )
    train, validation, metadata = held
    assert len(train) == 1
    assert len(validation) == 1
    assert metadata["strategy"] == "held_out_operator_combinations"


def test_smoke_training_writes_checkpoint_and_metrics(tmp_path):
    config = TrainingConfig(
        output_dir=str(tmp_path),
        device="cpu",
        batch_size=1,
        max_steps=2,
        eval_every=2,
        log_every=1,
    )
    trainer = M3Trainer(
        config,
        model=OptionDebertaClassifier(TinyBackbone()),
        collator=OptionMarkerCollator(FakeTokenizer(), phonetic=False),
    )
    summary = trainer.train(
        [triple("rhymed_quatrain"), triple("iambic_quatrain"), triple("refrain_octave")]
    )
    assert summary["m3_gate"]["status"] == "metrics_reported"
    output = Path(summary["run_dir"])
    assert output.parent == tmp_path
    assert output.name == summary["run_id"]
    assert (output / "best_model" / "option_head.pt").exists()
    assert (output / "best_model" / "config.json").exists()
    assert (output / "best_model" / "tokenizer.json").exists()
    assert (output / "temperature.json").exists()
    assert (output / "summary.json").exists()
    assert (output / "training_log.jsonl").exists()
    assert len((output / "training_log.jsonl").read_text().splitlines()) == 2
    assert summary["baselines"]["uniform_options"]["metrics"]["all"]["count"] == 1
    assert summary["split"]["strategy"] == "held_out_forms"
    assert summary["operator_split"]["strategy"] == "held_out_operator_combinations"

    restored = TrainingConfig.from_json(output / "config.json")
    assert restored.to_dict() == config.to_dict()
    metadata = json.loads((output / "run.json").read_text())
    assert metadata["run_id"] == summary["run_id"]
    assert metadata["status"] == "completed"
    assert metadata["runtime"] == {"device": "cpu", "bf16": False}
    assert len(metadata["config_sha256"]) == 64
    assert (output / "COMPLETED").is_file()


def test_explicit_calibration_bypasses_synthetic_splits(tmp_path):
    config = TrainingConfig(
        output_dir=str(tmp_path),
        device="cpu",
        batch_size=1,
        max_steps=1,
        eval_every=1,
        log_every=1,
    )
    trainer = M3Trainer(
        config,
        model=OptionDebertaClassifier(TinyBackbone()),
        collator=OptionMarkerCollator(FakeTokenizer(), phonetic=False),
    )
    split = {"strategy": "whole_poem_structural_and_operator_holdouts"}
    summary = trainer.train(
        [triple("rhymed_quatrain")],
        calibration_triples=[triple("refrain_octave"), wide_triple()],
        split_metadata=split,
        operator_metadata=split,
    )
    assert summary["split"] == split
    assert summary["operator_split"] == split
    assert summary["steps"] == 1


def test_config_files_parse():
    for name in ("m3-smoke.json", "m3-small.json"):
        config = TrainingConfig.from_json(f"configs/{name}")
        assert config.backbone == "microsoft/deberta-v3-small"
        assert config.holdout_forms == ("refrain_octave",)
        assert config.holdout_operator_combinations == (("repetition", "rhyme"),)


def test_smoke_cli_returns_summary(monkeypatch, capsys, tmp_path):
    from form_model.cli import main

    expected = {"steps": 2}
    monkeypatch.setattr("form_model.m3.run_m3_smoke", lambda **_: expected)
    result = main(
        [
            "m3-smoke",
            "--device",
            "cuda",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert result == 0
    assert json.loads(capsys.readouterr().out) == expected
