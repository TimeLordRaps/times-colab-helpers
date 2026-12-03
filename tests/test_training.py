import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from times_colab_helpers.training import LoRAConfig, SFTTraining, TrainingConfig, dataset_identity


class FakeTrainer:
    def __init__(self, request):
        self.request = request
        self.state = SimpleNamespace(global_step=3)
        self.resume = None

    def train(self, *, resume_from_checkpoint=None):
        self.resume = resume_from_checkpoint
        return SimpleNamespace(metrics={"loss": 0.4, "epoch": 1, "description": "ignored"})

    def save_model(self, output_dir):
        path = Path(output_dir)
        path.mkdir(exist_ok=True)
        (path / "synthetic.txt").write_text("contract fixture, no model weights")

    def save_state(self):
        pass


def test_injected_training_preserves_data_and_disables_publication(tmp_path):
    cfg = TrainingConfig("synthetic/model", tmp_path / "train", max_steps=3, use_cpu=True)
    rows = [{"text": "synthetic sample"}]
    calls = []

    def factory(request):
        calls.append(request)
        return FakeTrainer(request)

    result = SFTTraining(cfg, trainer_factory=factory).run(rows)
    assert calls[0].train_dataset is rows
    assert cfg.arguments()["push_to_hub"] is False
    assert cfg.arguments()["report_to"] == "none"
    assert result.status == "completed" and result.backend == "custom"
    assert result.global_step == 3 and result.metrics == {"loss": 0.4, "epoch": 1.0}
    receipt = json.loads(result.receipt_path.read_text())
    assert "synthetic sample" not in result.receipt_path.read_text()
    assert receipt["model_weights_published"] is False
    assert not (result.output_dir / ".training.lock").exists()


def test_resume_requires_exact_configuration_and_explicit_checkpoint(tmp_path):
    output = tmp_path / "train"
    job = SFTTraining(TrainingConfig("synthetic/model", output), trainer_factory=FakeTrainer)
    rows = [{"text": "one"}]
    job.run(rows)
    with pytest.raises(ValueError, match="explicit resume"):
        job.run(rows)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="different training"):
        job.run([{"text": "changed"}], resume_from_checkpoint=checkpoint)
    assert job.run(rows, resume_from_checkpoint=checkpoint).status == "completed"


def test_unowned_directory_and_concurrent_writer_rejected(tmp_path):
    output = tmp_path / "train"
    output.mkdir()
    (output / "valuable.txt").write_text("keep")
    job = SFTTraining(TrainingConfig("synthetic/model", output), trainer_factory=FakeTrainer)
    with pytest.raises(ValueError, match="unowned"):
        job.run([{"text": "one"}])
    assert (output / "valuable.txt").read_text() == "keep"


def test_failed_training_records_error_type_without_exception_data(tmp_path):
    def fail(_):
        raise RuntimeError("do not persist private example text")

    output = tmp_path / "train"
    with pytest.raises(RuntimeError):
        SFTTraining(TrainingConfig("synthetic/model", output), trainer_factory=fail).run([{"text": "a"}])
    receipt = (output / "training_receipt.json").read_text()
    assert json.loads(receipt)["status"] == "failed"
    assert "private example" not in receipt
    assert not (output / ".training.lock").exists()


@pytest.mark.parametrize("options", [{"api_key": "fixture"}, {"nested": {"token": "fixture"}}])
def test_credentials_rejected_in_configuration(tmp_path, options):
    with pytest.raises(ValueError, match="Credentials"):
        TrainingConfig("synthetic/model", tmp_path, model_options=options)


def test_training_options_cannot_publish_or_override_explicit_fields(tmp_path):
    for options in ({"push_to_hub": True}, {"output_dir": "elsewhere"}, {"learning_rate": 9}):
        with pytest.raises(ValueError, match="override"):
            TrainingConfig("synthetic/model", tmp_path, trainer_options=options)


def test_dataset_fingerprint_and_lora_validation():
    assert dataset_identity([{"text": "a"}]) != dataset_identity([{"text": "b"}])
    assert dataset_identity(object(), "data-v1") == dataset_identity(object(), "data-v1")
    with pytest.raises(ValueError, match="dataset_id"):
        dataset_identity(object())
    with pytest.raises(ValueError):
        LoRAConfig(())
    assert LoRAConfig(("q_proj",)).rank == 16


def test_real_sft_adapter_passes_tokenized_rows_and_exact_backend_arguments(tmp_path, monkeypatch):
    from times_colab_helpers.training import TrainingRequest, _sft_factory

    class Dataset:
        def __init__(self, rows):
            self.rows = rows
            self.column_names = list(rows[0])

        @classmethod
        def from_list(cls, rows):
            return cls(rows)

        def map(self, function, *, batched, remove_columns):
            assert batched is True and remove_columns == ["text"]
            return function({"text": [row["text"] for row in self.rows]})

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, values, **kwargs):
            assert kwargs == {"truncation": True, "max_length": 16}
            return {"input_ids": [[3, 2] for _ in values]}

    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=Dataset))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=object,
            AutoTokenizer=object,
            Trainer=Trainer,
            TrainingArguments=lambda **kwargs: kwargs,
        ),
    )
    tokenizer, model = Tokenizer(), object()
    cfg = TrainingConfig("synthetic/model", tmp_path, max_length=16, use_cpu=True)
    trainer = _sft_factory(TrainingRequest(cfg, [{"text": "one"}], model=model, tokenizer=tokenizer))
    assert trainer.kwargs["model"] is model and trainer.kwargs["processing_class"] is tokenizer
    assert trainer.kwargs["train_dataset"] == {"input_ids": [[3, 2]]}
    assert trainer.kwargs["args"]["use_cpu"] is True
    assert trainer.kwargs["args"]["push_to_hub"] is False


def test_causal_collator_preserves_genuine_eos_and_masks_only_padding(monkeypatch):
    from times_colab_helpers.training import _causal_collator

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(long="long", tensor=lambda values, **_: values))

    class Tokenizer:
        padding_side = "right"

        def pad(self, values, **kwargs):
            assert "labels" not in values[0]
            return {"input_ids": SimpleNamespace(shape=(2, 3))}

    tokenizer = Tokenizer()
    data = [{"input_ids": [4, 2]}, {"input_ids": [6, 7, 2], "labels": [-100, 7, 2]}]
    result = _causal_collator(tokenizer)(data)
    assert result["labels"] == [[4, 2, -100], [-100, 7, 2]]
    tokenizer.padding_side = "left"
    assert _causal_collator(tokenizer)(data)["labels"] == [[-100, 4, 2], [-100, 7, 2]]
    data[0] = {"input_ids": [4, 2, 2], "attention_mask": [1, 1, 0]}
    assert _causal_collator(tokenizer)(data)["labels"][0] == [4, 2, -100]


def test_drive_callback_copies_only_actual_saved_checkpoint(tmp_path, monkeypatch):
    from times_colab_helpers.training import _drive_callback

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object))
    copied = []
    store = SimpleNamespace(commit_directory=lambda path, *, step: copied.append((path, step)))
    callback = _drive_callback(store)
    checkpoint = tmp_path / "checkpoint-10"
    checkpoint.mkdir()
    control = object()
    assert (
        callback.on_save(
            SimpleNamespace(output_dir=tmp_path),
            SimpleNamespace(is_world_process_zero=True, global_step=10),
            control,
        )
        is control
    )
    assert copied == [(checkpoint, 10)]


def test_nonfinite_loss_is_not_reported_as_completed(tmp_path):
    class BadTrainer(FakeTrainer):
        def train(self, **kwargs):
            return SimpleNamespace(metrics={"loss": float("nan")})

    output = tmp_path / "train"
    with pytest.raises(ValueError, match="nonfinite"):
        SFTTraining(TrainingConfig("synthetic/model", output), trainer_factory=BadTrainer).run(
            [{"text": "a"}]
        )
    assert json.loads((output / "training_receipt.json").read_text())["status"] == "failed"
