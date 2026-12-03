"""Model-agnostic GRPO execution through the optional TRL backend."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .rewards import RewardResult
from .training import (
    TrainerLike,
    TrainingConfig,
    TrainingRequest,
    TrainingResult,
    _drive_callback,
    _execute,
)


@dataclass(frozen=True)
class RLConfig(TrainingConfig):
    """GRPO settings; output length and parallel generation are explicit knobs."""

    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-6
    num_generations: int = 4
    max_completion_length: int = 1024
    temperature: float = 0.8
    beta: float = 0.0
    reward_revision: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.num_generations) is not int or self.num_generations < 2:
            raise ValueError("GRPO needs at least two generations per prompt")
        if type(self.max_completion_length) is not int or self.max_completion_length <= 0:
            raise ValueError("max_completion_length must be a positive token count")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if not isinstance(self.reward_revision, str) or not self.reward_revision.strip():
            raise ValueError("Supply reward_revision identifying the reward/judge/verifier implementation")

    def arguments(self) -> dict[str, Any]:
        return {
            **super().arguments(),
            "num_generations": self.num_generations,
            "max_completion_length": self.max_completion_length,
            "temperature": self.temperature,
            "beta": self.beta,
            "log_completions": False,
            "log_multimodal": False,
        }


def verified_reward_function(function: Callable[..., Sequence[Any]]) -> Callable[..., list[float]]:
    """Adapt a batch reward and reject unknown, failed, or nonfinite scores.

    TRL permits None for inapplicable objectives. This strict adapter instead
    stops an update on missing evidence, making that choice explicit and keeping
    failed judge calls distinct from measured negative rewards.
    """

    def checked(*, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        values = list(function(completions=completions, **kwargs))
        if len(values) != len(completions):
            raise ValueError("Reward batch length differs from completion batch length")
        scores = []
        for value in values:
            if isinstance(value, RewardResult):
                value = value.require_score()
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("GRPO update requires a finite verified reward for every completion")
            scores.append(float(value))
        return scores

    checked.__name__ = "verified_reward"
    return checked


def _grpo_factory(request: TrainingRequest) -> TrainerLike:
    try:
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as error:
        raise ImportError("GRPO requires the optional rl training dependencies") from error
    cfg = request.config
    options = {"revision": cfg.model_revision, **dict(cfg.model_options)}
    tokenizer = request.tokenizer or AutoTokenizer.from_pretrained(cfg.model, **options)
    model = request.model or AutoModelForCausalLM.from_pretrained(cfg.model, **options)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Provide a tokenizer with a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    def prepare(data: Any) -> Any:
        if data is None:
            return None
        if isinstance(data, (list, tuple)):
            data = Dataset.from_list(list(data))
        if "prompt" not in data.column_names:
            raise ValueError("GRPO datasets require a prompt column containing text or chat messages")
        return data

    callbacks = list(request.callbacks)
    if request.checkpoint_store is not None:
        callbacks.append(_drive_callback(request.checkpoint_store))
    return GRPOTrainer(
        model=model,
        args=GRPOConfig(**cfg.arguments(), **dict(cfg.trainer_options)),
        train_dataset=prepare(request.train_dataset),
        eval_dataset=prepare(request.eval_dataset),
        processing_class=tokenizer,
        reward_funcs=list(request.reward_functions),
        callbacks=callbacks,
        peft_config=cfg.lora.to_peft() if cfg.lora else None,
    )


class GRPOTraining:
    """Explicit RL training on caller-selected prompts and verified rewards.

    The backend receives all extra dataset columns when invoking reward callbacks.
    Model selection, dataset selection, reward revision, output directory and
    generation limits belong to the caller. There is no implied cloud upload.
    """

    def __init__(
        self,
        config: RLConfig,
        reward_functions: Sequence[Callable[..., Sequence[Any]]],
        *,
        trainer_factory: Callable[[TrainingRequest], TrainerLike] | None = None,
    ) -> None:
        if not reward_functions or not all(callable(fn) for fn in reward_functions):
            raise ValueError("Supply at least one batch reward function")
        self.config = config
        self.reward_functions = tuple(verified_reward_function(fn) for fn in reward_functions)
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
            self.config,
            train_dataset,
            eval_dataset,
            model,
            tokenizer,
            tuple(callbacks),
            checkpoint_store,
            self.reward_functions,
        )
        return _execute(
            request,
            self.trainer_factory or _grpo_factory,
            algorithm="grpo",
            backend="custom" if self.trainer_factory else "trl",
            dataset_id=dataset_id,
            eval_dataset_id=eval_dataset_id,
            resume_from_checkpoint=resume_from_checkpoint,
        )
