"""Bounded generate/judge/select/train/evaluate orchestration.

This coordinates experiments; it does not assert recursive self-improvement.
Promotion requires measured, finite improvement on an explicitly separate
held-out evaluation. Callbacks own models and must preserve incumbent artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, canonical_json
from .training import dataset_identity


@dataclass(frozen=True)
class Evaluation:
    score: float | None
    passed: bool
    sample_count: int
    metrics: Mapping[str, float] = field(default_factory=dict)
    cost: float = 0.0

    def __post_init__(self) -> None:
        if self.score is not None and (isinstance(self.score, bool) or not math.isfinite(self.score)):
            raise ValueError("Evaluation score must be finite or explicitly unknown")
        if type(self.passed) is not bool or type(self.sample_count) is not int or self.sample_count < 0:
            raise ValueError("Evaluation needs a Boolean gate and nonnegative sample count")
        if any(isinstance(v, bool) or not math.isfinite(v) for v in self.metrics.values()):
            raise ValueError("Evaluation metrics must be finite")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("Evaluation cost must be finite and nonnegative")
        if self.passed and (self.score is None or self.sample_count == 0):
            raise ValueError("A passed evaluation requires measured evidence")


@dataclass(frozen=True)
class Candidate:
    model: str
    cost: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("A candidate needs a distinct model/artifact reference")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("Candidate cost must be finite and nonnegative")


@dataclass(frozen=True)
class RSIConfig:
    output_dir: str | os.PathLike[str]
    policy_revision: str
    max_iterations: int = 3
    min_improvement: float = 0.0
    maximize: bool = True
    max_seconds: float | None = None
    max_total_cost: float | None = None

    def __post_init__(self) -> None:
        if not os.fspath(self.output_dir) or not self.policy_revision.strip():
            raise ValueError("Supply an output directory and versioned callback/policy identity")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not math.isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("min_improvement must be finite and nonnegative")
        if type(self.maximize) is not bool:
            raise ValueError("maximize must be Boolean")
        for name in ("max_seconds", "max_total_cost"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class IterationContext:
    iteration: int
    incumbent: str
    work_dir: Path
    remaining_cost: float | None
    remaining_seconds: float | None


@dataclass(frozen=True)
class RSIResult:
    status: str
    model: str
    evaluation: Evaluation
    iterations: tuple[dict[str, Any], ...]
    report_path: Path
    reported_cost: float


class RSIExperiment:
    """Run bounded improvement attempts through explicit callbacks.

    ``generate(context) -> examples``; ``judge(examples, context) -> judgments``;
    ``select(judgments, context) -> training_data``;
    ``train(training_data, context) -> Candidate``;
    ``evaluate(model_reference, held_out) -> Evaluation``.

    Only evaluate receives held-out data. Candidate.cost must include the
    generate/judge/select/train cost; Evaluation.cost covers evaluation. Limits
    are checked between callbacks, not enforced inside caller code. Callbacks
    must honor remaining budgets and cancellation themselves. This is not a
    billing cap or a claim that callbacks cannot leak held-out data via closures.

    A rejected candidate never replaces the recorded incumbent. Callbacks must
    produce separate immutable artifacts so this also preserves actual weights.
    Interrupted or failed phases are never silently replayed on resume.
    """

    def __init__(
        self,
        config: RSIConfig,
        *,
        generate: Callable[[IterationContext], Any],
        judge: Callable[[Any, IterationContext], Any],
        select: Callable[[Any, IterationContext], Any],
        train: Callable[[Any, IterationContext], Candidate],
        evaluate: Callable[[str, Any], Evaluation],
    ) -> None:
        if not all(callable(fn) for fn in (generate, judge, select, train, evaluate)):
            raise TypeError("All RSI stages must be callable")
        self.config = config
        self.generate = generate
        self.judge = judge
        self.select = select
        self.train = train
        self.evaluate = evaluate

    def run(
        self,
        initial_model: str,
        held_out: Any,
        *,
        held_out_id: str | None = None,
        resume: bool = False,
    ) -> RSIResult:
        if not isinstance(initial_model, str) or not initial_model.strip():
            raise ValueError("Choose an explicit initial model")
        cfg = self.config
        config_identity = asdict(cfg)
        config_identity.pop("output_dir")
        identity = hashlib.sha256(
            canonical_json(
                {
                    "config": config_identity,
                    "initial_model": initial_model,
                    "held_out": dataset_identity(held_out, held_out_id),
                }
            )
        ).hexdigest()
        root = Path(cfg.output_dir).expanduser().absolute()
        if root.is_symlink() or any(p.is_symlink() for p in root.parents):
            raise ValueError("RSI output must use an ordinary directory path")
        report = root / "rsi_report.json"
        previous = None
        if report.exists():
            previous = json.loads(report.read_text(encoding="utf-8"))
            if previous.get("identity") != identity:
                raise ValueError(
                    "RSI configuration, callback revision, initial model, or held-out data changed"
                )
            if not resume:
                raise ValueError("An existing experiment requires resume=True")
            if previous.get("active_phase") or previous.get("status") in {"failed", "cancelled"}:
                raise RuntimeError(
                    "An interrupted/failed phase requires explicit investigation; it is not replayed"
                )
        elif root.exists() and any(root.iterdir()):
            raise ValueError("Refusing a nonempty, unowned RSI output directory")
        root.mkdir(parents=True, exist_ok=True)
        lock = root / ".rsi.lock"
        try:
            descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as error:
            raise RuntimeError("RSI experiment is locked; investigate the writer before retrying") from error
        os.close(descriptor)
        started = time.monotonic()
        state: dict[str, Any] = previous or {
            "schema": "times-colab-helpers.rsi.v1",
            "identity": identity,
            "status": "running",
            "current_model": initial_model,
            "evaluation": None,
            "iterations": [],
            "reported_cost": 0.0,
            "elapsed_seconds": 0.0,
            "active_phase": None,
        }
        prior_elapsed = float(state["elapsed_seconds"])

        def save() -> None:
            state["elapsed_seconds"] = prior_elapsed + time.monotonic() - started
            atomic_write_json(report, state)

        def expired() -> bool:
            elapsed = prior_elapsed + time.monotonic() - started
            return (cfg.max_seconds is not None and elapsed >= cfg.max_seconds) or (
                cfg.max_total_cost is not None and state["reported_cost"] >= cfg.max_total_cost
            )

        def over_budget() -> bool:
            elapsed = prior_elapsed + time.monotonic() - started
            return (cfg.max_seconds is not None and elapsed > cfg.max_seconds) or (
                cfg.max_total_cost is not None and state["reported_cost"] > cfg.max_total_cost
            )

        def context(number: int) -> IterationContext:
            return IterationContext(
                number,
                state["current_model"],
                root / f"iteration-{number:04d}",
                None if cfg.max_total_cost is None else max(0.0, cfg.max_total_cost - state["reported_cost"]),
                None
                if cfg.max_seconds is None
                else max(0.0, cfg.max_seconds - prior_elapsed - time.monotonic() + started),
            )

        try:
            if state["status"] in {"completed", "budget_exhausted", "baseline_unverified"}:
                return self._result(state, report)
            if state["evaluation"] is None:
                state["active_phase"] = "baseline_evaluation"
                save()
                baseline = self.evaluate(initial_model, held_out)
                if not isinstance(baseline, Evaluation):
                    raise TypeError("evaluate must return Evaluation")
                state["reported_cost"] += baseline.cost
                state["evaluation"] = asdict(baseline)
                state["active_phase"] = None
                if baseline.score is None or baseline.sample_count == 0:
                    state["status"] = "baseline_unverified"
                    save()
                    return self._result(state, report)
                save()
            for number in range(len(state["iterations"]) + 1, cfg.max_iterations + 1):
                if expired():
                    state["status"] = "budget_exhausted"
                    break
                ctx = context(number)
                ctx.work_dir.mkdir(exist_ok=True)
                value: Any = None
                for phase, action in (
                    ("generate", lambda: self.generate(context(number))),
                    ("judge", lambda: self.judge(value, context(number))),
                    ("select", lambda: self.select(value, context(number))),
                    ("train", lambda: self.train(value, context(number))),
                ):
                    if expired():
                        state["status"] = "budget_exhausted"
                        state["active_phase"] = None
                        save()
                        return self._result(state, report)
                    state["active_phase"] = {"iteration": number, "stage": phase}
                    save()
                    value = action()
                if not isinstance(value, Candidate):
                    raise TypeError("train must return Candidate")
                candidate = value
                if candidate.model == state["current_model"]:
                    raise ValueError("Candidate must have a separate artifact reference to preserve rollback")
                old_path, new_path = Path(state["current_model"]), Path(candidate.model)
                if old_path.exists() and new_path.exists() and old_path.resolve() == new_path.resolve():
                    raise ValueError("Candidate aliases the incumbent artifact; rollback would be impossible")
                state["reported_cost"] += candidate.cost
                if expired():
                    state["iterations"].append(
                        {
                            "iteration": number,
                            "candidate": candidate.model,
                            "accepted": False,
                            "reason": "budget_exhausted",
                        }
                    )
                    state["status"] = "budget_exhausted"
                    state["active_phase"] = None
                    break
                state["active_phase"] = {"iteration": number, "stage": "held_out_evaluation"}
                save()
                observed = self.evaluate(candidate.model, held_out)
                if not isinstance(observed, Evaluation):
                    raise TypeError("evaluate must return Evaluation")
                state["reported_cost"] += observed.cost
                baseline_score = state["evaluation"]["score"]
                improvement = (
                    None
                    if observed.score is None
                    else (observed.score - baseline_score) * (1 if cfg.maximize else -1)
                )
                accepted = (
                    observed.passed
                    and observed.sample_count > 0
                    and improvement is not None
                    and observed.sample_count == state["evaluation"]["sample_count"]
                    and improvement > cfg.min_improvement
                    and not over_budget()
                )
                state["iterations"].append(
                    {
                        "iteration": number,
                        "candidate": candidate.model,
                        "accepted": accepted,
                        "evaluation": asdict(observed),
                        "improvement": improvement,
                        "reason": "accepted" if accepted else "gate_or_improvement_not_met",
                    }
                )
                if accepted:
                    state["current_model"] = candidate.model
                    state["evaluation"] = asdict(observed)
                state["active_phase"] = None
                save()
            else:
                state["status"] = "completed"
            if expired():
                state["status"] = "budget_exhausted"
            save()
            return self._result(state, report)
        except BaseException as error:
            state.update(
                status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                error_type=type(error).__name__,
            )
            save()
            raise
        finally:
            lock.unlink(missing_ok=True)

    @staticmethod
    def _result(state: Mapping[str, Any], report: Path) -> RSIResult:
        evaluation = Evaluation(**state["evaluation"])
        return RSIResult(
            state["status"],
            state["current_model"],
            evaluation,
            tuple(state["iterations"]),
            report,
            float(state["reported_cost"]),
        )
