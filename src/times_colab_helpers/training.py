"""Explicit supervised training with optional Hugging Face backends.

Importing this module does not import Torch, authenticate, or download models.
The default backend uses Transformers Trainer; a trainer factory is an explicit
extension seam for other backends and inexpensive contract tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from .artifacts import atomic_write_json, canonical_json

_SECRET_KEYS = {"token", "api_key", "password", "secret", "authorization", "hub_token", "access_token"}


def _validate_options(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep credentials out of serializable configuration; use backend auth instead."""

    def check(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if str(key).lower() in _SECRET_KEYS:
                    raise ValueError("Credentials belong in the environment or backend, not configuration")
                check(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check(child)

    check(value)
    return json.loads(canonical_json(dict(value)))


def _positive(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")


def dataset_identity(dataset: Any, explicit_id: str | None = None) -> str:
    """Hash JSON rows, or use a caller-attested identity for non-JSON datasets.

    Callers supplying an identity must change it when data or preprocessing
    changes. Hugging Face Dataset fingerprints are accepted as backend metadata.
    Raw examples are never written into the training receipt.
    """
    if explicit_id is not None:
        if not isinstance(explicit_id, str) or not explicit_id.strip():
            raise ValueError("dataset_id must be a nonempty content/version identity")
        material: Any = {"caller_dataset_id": explicit_id}
    elif isinstance(dataset, (list, tuple)):
        material = {"rows": dataset}
    elif isinstance(getattr(dataset, "_fingerprint", None), str):
        material = {"dataset_fingerprint": dataset._fingerprint}
    else:
        raise ValueError("Supply dataset_id for a dataset without JSON rows or a backend fingerprint")
    return hashlib.sha256(canonical_json(material)).hexdigest()


@dataclass(frozen=True)
class LoRAConfig:
    """Optional PEFT configuration; target modules are model-specific caller input."""

    target_modules: tuple[str, ...]
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_modules, str)
            or not self.target_modules
            or not all(isinstance(x, str) and x for x in self.target_modules)
        ):
            raise ValueError("LoRA target_modules must name model modules")
        object.__setattr__(self, "target_modules", tuple(self.target_modules))
        if type(self.rank) is not int or self.rank <= 0 or type(self.alpha) is not int or self.alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive integers")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1)")

    def to_peft(self) -> Any:
        try:
            from peft import LoraConfig
        except ImportError as error:
            raise ImportError("LoRA requires the optional peft package") from error
        return LoraConfig(
            task_type="CAUSAL_LM",
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(self.target_modules),
        )


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    output_dir: str | os.PathLike[str]
    text_column: str = "text"
    max_length: int = 2048
    max_steps: int = -1
    epochs: float = 1.0
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    save_steps: int = 100
    save_total_limit: int = 2
    seed: int = 42
    use_cpu: bool = False
    bf16: bool = False
    fp16: bool = False
    gradient_checkpointing: bool = False
    model_revision: str | None = None
    lora: LoRAConfig | None = None
    trainer_options: Mapping[str, Any] = field(default_factory=dict)
    model_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Choose an explicit model identifier or local model directory")
        if not os.fspath(self.output_dir):
            raise ValueError("Choose an explicit output directory")
        if not isinstance(self.text_column, str) or not self.text_column:
            raise ValueError("text_column must be a nonempty column name")
        for name in ("use_cpu", "bf16", "fp16", "gradient_checkpointing"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be Boolean")
        for name in (
            "max_length",
            "batch_size",
            "gradient_accumulation_steps",
            "save_steps",
            "save_total_limit",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_steps) is not int or self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("max_steps must be -1 or a positive integer")
        _positive("epochs", self.epochs)
        _positive("learning_rate", self.learning_rate)
        if self.bf16 and self.fp16:
            raise ValueError("Select at most one mixed precision format")
        if self.use_cpu and self.fp16:
            raise ValueError("CPU training does not support this fp16 configuration")
        options = _validate_options(self.trainer_options)
        protected = set(self.arguments()) | {"hub_model_id", "hub_private_repo", "hub_strategy"}
        if protected & options.keys():
            raise ValueError("trainer_options cannot override explicit training or publication settings")
        object.__setattr__(self, "trainer_options", MappingProxyType(options))
        object.__setattr__(self, "model_options", MappingProxyType(_validate_options(self.model_options)))

    def arguments(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "num_train_epochs": self.epochs,
            "max_steps": self.max_steps,
            "per_device_train_batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "save_strategy": "steps",
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "save_only_model": False,
            "seed": self.seed,
            "use_cpu": self.use_cpu,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "gradient_checkpointing": self.gradient_checkpointing,
            "report_to": "none",
            "push_to_hub": False,
        }

    def identity_data(self) -> dict[str, Any]:
        result = {name: getattr(self, name) for name in self.__dataclass_fields__}
        result.pop("output_dir")  # Checkpoint recovery can use another mounted path.
        result["lora"] = asdict(self.lora) if self.lora else None
        result["trainer_options"] = dict(self.trainer_options)
        result["model_options"] = dict(self.model_options)
        return result


@dataclass(frozen=True)
class TrainingRequest:
    config: TrainingConfig
    train_dataset: Any
    eval_dataset: Any = None
    model: Any = None
    tokenizer: Any = None
    callbacks: tuple[Any, ...] = ()
    checkpoint_store: Any = None
    reward_functions: tuple[Callable[..., Any], ...] = ()


class TrainerLike(Protocol):
    state: Any

    def train(self, *, resume_from_checkpoint: str | None = None) -> Any: ...
    def save_model(self, output_dir: str) -> None: ...
    def save_state(self) -> None: ...


@dataclass(frozen=True)
class TrainingResult:
    status: str
    output_dir: Path
    model_dir: Path
    receipt_path: Path
    global_step: int
    metrics: dict[str, float]
    backend: str


def _drive_callback(store: Any) -> Any:
    from transformers import TrainerCallback

    class PersistSavedCheckpoint(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if state.is_world_process_zero:
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if not checkpoint.is_dir():
                    raise RuntimeError("Trainer announced a checkpoint that is absent")
                store.commit_directory(checkpoint, step=int(state.global_step))
            return control

    return PersistSavedCheckpoint()


def _causal_collator(tokenizer: Any) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Mask padding positions without masking genuine EOS tokens when pad == EOS."""

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        labels = [list(row.get("labels", row["input_ids"])) for row in features]
        if any(len(label) != len(row["input_ids"]) for label, row in zip(labels, features, strict=True)):
            raise ValueError("Causal-LM labels must align with input_ids")
        for index, row in enumerate(features):
            if "attention_mask" in row:
                if len(row["attention_mask"]) != len(labels[index]):
                    raise ValueError("attention_mask must align with input_ids")
                labels[index] = [
                    label if attended else -100
                    for label, attended in zip(labels[index], row["attention_mask"], strict=True)
                ]
        inputs = [{key: value for key, value in row.items() if key != "labels"} for row in features]
        batch = tokenizer.pad(inputs, padding=True, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        padded = []
        for label in labels:
            padding = [-100] * (width - len(label))
            padded.append(padding + label if tokenizer.padding_side == "left" else label + padding)
        batch["labels"] = torch.tensor(padded, dtype=torch.long)
        return batch

    return collate


def _sft_factory(request: TrainingRequest) -> TrainerLike:
    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as error:
        raise ImportError("Supervised training requires the optional training dependencies") from error
    cfg = request.config
    options = {"revision": cfg.model_revision, **dict(cfg.model_options)}
    tokenizer = request.tokenizer or AutoTokenizer.from_pretrained(cfg.model, **options)
    model = request.model or AutoModelForCausalLM.from_pretrained(cfg.model, **options)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Provide a tokenizer with a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    if cfg.lora:
        from peft import get_peft_model

        model = get_peft_model(model, cfg.lora.to_peft())

    def prepare(data: Any) -> Any:
        if data is None:
            return None
        if isinstance(data, (list, tuple)):
            data = Dataset.from_list(list(data))
        if "input_ids" in data.column_names:
            return data
        if cfg.text_column not in data.column_names:
            raise ValueError("Training data needs the selected text column or pretokenized input_ids")

        def encode(batch: dict[str, Any]) -> Any:
            return tokenizer(batch[cfg.text_column], truncation=True, max_length=cfg.max_length)

        return data.map(encode, batched=True, remove_columns=data.column_names)

    callbacks = list(request.callbacks)
    if request.checkpoint_store is not None:
        callbacks.append(_drive_callback(request.checkpoint_store))
    args = TrainingArguments(**cfg.arguments(), **dict(cfg.trainer_options))
    return Trainer(
        model=model,
        args=args,
        train_dataset=prepare(request.train_dataset),
        eval_dataset=prepare(request.eval_dataset),
        processing_class=tokenizer,
        data_collator=_causal_collator(tokenizer),
        callbacks=callbacks,
    )


def _execute(
    request: TrainingRequest,
    factory: Callable[[TrainingRequest], TrainerLike],
    *,
    algorithm: str,
    backend: str,
    dataset_id: str | None,
    eval_dataset_id: str | None,
    resume_from_checkpoint: str | os.PathLike[str] | None,
) -> TrainingResult:
    cfg = request.config
    identity = hashlib.sha256(
        canonical_json(
            {
                "algorithm": algorithm,
                "config": cfg.identity_data(),
                "train": dataset_identity(request.train_dataset, dataset_id),
                "eval": dataset_identity(request.eval_dataset, eval_dataset_id)
                if request.eval_dataset is not None
                else None,
            }
        )
    ).hexdigest()
    output = Path(cfg.output_dir).expanduser().absolute()
    if output.is_symlink() or any(p.is_symlink() for p in output.parents):
        raise ValueError("Training output must use an ordinary directory path")
    receipt_path = output / "training_receipt.json"
    if resume_from_checkpoint is not None and not Path(resume_from_checkpoint).is_dir():
        raise ValueError("resume_from_checkpoint must identify an existing checkpoint directory")
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            raise ValueError("Output directory belongs to a different training/data configuration")
        if resume_from_checkpoint is None:
            raise ValueError(
                "Existing training run requires an explicit resume checkpoint or a new output directory"
            )
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to write into a nonempty, unowned training output directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".training.lock"
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise RuntimeError(
            "Training directory is locked; investigate an interrupted writer before retrying"
        ) from error
    os.close(descriptor)
    receipt: dict[str, Any] = {
        "schema": "times-colab-helpers.training.v1",
        "identity": identity,
        "algorithm": algorithm,
        "backend": backend,
        "status": "running",
        "model_weights_published": False,
    }
    try:
        atomic_write_json(receipt_path, receipt)
        trainer = factory(request)
        result = trainer.train(
            resume_from_checkpoint=os.fspath(resume_from_checkpoint)
            if resume_from_checkpoint is not None
            else None
        )
        model_dir = output / "final-model"
        trainer.save_model(str(model_dir))
        trainer.save_state()
        raw_metrics = getattr(result, "metrics", {})
        if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in raw_metrics.values()):
            raise ValueError("Training returned a nonfinite metric")
        metrics = {
            str(k): float(v)
            for k, v in raw_metrics.items()
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
        }
        step = int(getattr(trainer.state, "global_step", 0))
        receipt.update(status="completed", global_step=step, metrics=metrics, model_directory="final-model")
        atomic_write_json(receipt_path, receipt)
        return TrainingResult("completed", output, model_dir, receipt_path, step, metrics, backend)
    except BaseException as error:
        receipt.update(
            status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
            error_type=type(error).__name__,
        )
        atomic_write_json(receipt_path, receipt)
        raise
    finally:
        lock.unlink(missing_ok=True)


class SFTTraining:
    """Run causal-LM supervised training on caller-selected data and model.

    ``trainer_factory`` receives a TrainingRequest and must return a Trainer-like
    object. A custom factory owns its backend and checkpoint integration; the
    default factory installs a Drive persistence callback when supplied.
    """

    def __init__(
        self,
        config: TrainingConfig,
        *,
        trainer_factory: Callable[[TrainingRequest], TrainerLike] | None = None,
    ):
        self.config = config
        self.trainer_factory = trainer_factory

    def run(
        self,
        train_dataset: Any,
        *,
        eval_dataset: Any = None,
        dataset_id: str | None = None,
        eval_dataset_id: str | None = None,
        resume_from_checkpoint: str | os.PathLike[str] | None = None,
        model: Any = None,
        tokenizer: Any = None,
        callbacks: Sequence[Any] = (),
        checkpoint_store: Any = None,
    ) -> TrainingResult:
        request = TrainingRequest(
            self.config, train_dataset, eval_dataset, model, tokenizer, tuple(callbacks), checkpoint_store
        )
        return _execute(
            request,
            self.trainer_factory or _sft_factory,
            algorithm="supervised_causal_lm",
            backend="custom" if self.trainer_factory else "transformers",
            dataset_id=dataset_id,
            eval_dataset_id=eval_dataset_id,
            resume_from_checkpoint=resume_from_checkpoint,
        )
