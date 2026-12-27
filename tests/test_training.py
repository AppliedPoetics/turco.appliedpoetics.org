from dataclasses import replace
from types import SimpleNamespace

from torch import nn

from form_model.encoding import OptionMarkerCollator, split_by_operators
from form_model.option_model import (
    OptionDebertaClassifier,
    apply_temperature,
    evaluate_logits,
    fit_temperature,
    loss_fn,
)
from form_model.pronunciation import CMUDictionary
from form_model.questions import Question, QuestionOption, QuestionTriple
from form_model.trainer import FormModelTrainer, TrainingConfig


class FakeTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    pad_token_id = 2

    def __init__(self):
        self.next_id = 10

    def __len__(self):
        return 1000

    def add_special_tokens(self, _):
        pass

    def convert_tokens_to_ids(self, token):
        return 100 + int(token.split("_")[-1].rstrip(">"))

    def encode(self, text, add_special_tokens=False):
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


def test_prediction_pads_variable_option_counts():
    wide = triple()
    wide = replace(
        wide,
        question=replace(
            wide.question,
            options=wide.question.options
            + (QuestionOption("scheme_abba", "abba", "Rhyme scheme"),),
        ),
    )
    trainer = FormModelTrainer(
        TrainingConfig(device="cpu", batch_size=1, max_options=4),
        model=OptionDebertaClassifier(TinyBackbone()),
        collator=OptionMarkerCollator(FakeTokenizer(), max_options=4, phonetic=False),
    )
    logits, targets, masks, types = trainer._predict([triple(), wide])
    assert logits.shape == targets.shape == masks.shape == (2, 4)
    assert types == ["choice", "choice"]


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
        batch_size=1,
        max_steps=2,
        eval_every=2,
        log_every=1,
    )
    trainer = FormModelTrainer(
        config,
        model=OptionDebertaClassifier(TinyBackbone()),
        collator=OptionMarkerCollator(FakeTokenizer(), phonetic=False),
    )
    summary = trainer.train(
        [triple("rhymed_quatrain"), triple("iambic_quatrain"), triple("refrain_octave")]
    )
    assert summary["training_validation"]["status"] == "metrics_reported"
    assert (tmp_path / "best_model" / "option_head.pt").exists()
    assert (tmp_path / "best_model" / "config.json").exists()
    assert (tmp_path / "best_model" / "tokenizer.json").exists()
    assert (tmp_path / "temperature.json").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "training_log.jsonl").exists()
    assert len((tmp_path / "training_log.jsonl").read_text().splitlines()) == 2
    assert summary["baselines"]["uniform_options"]["metrics"]["all"]["count"] == 1
    assert summary["split"]["strategy"] == "held_out_forms"
    assert summary["operator_split"]["strategy"] == "held_out_operator_combinations"


def test_config_files_parse():
    for name in ("train-smoke.json", "train-small.json"):
        config = TrainingConfig.from_json(f"configs/{name}")
        assert config.backbone == "microsoft/deberta-v3-small"
        assert config.holdout_forms == ("refrain_octave",)
        assert config.holdout_operator_combinations == (("repetition", "rhyme"),)
