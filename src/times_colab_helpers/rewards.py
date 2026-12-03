"""Composable verifier and rubric rewards with explicit unknown outcomes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RewardResult:
    status: str
    score: float | None
    components: Mapping[str, float | None] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"verified", "unknown", "error"}:
            raise ValueError("Unknown reward status")
        if self.status == "verified":
            if self.score is None or isinstance(self.score, bool) or not math.isfinite(self.score):
                raise ValueError("A verified reward requires a finite scalar")
        elif self.score is not None:
            raise ValueError("Unknown/error rewards cannot carry a numeric training score")

    def require_score(self) -> float:
        if self.status != "verified" or self.score is None:
            raise ValueError(
                "Reward is unverified; repair or explicitly filter the observation before training"
            )
        return float(self.score)


@dataclass(frozen=True)
class LengthPenalty:
    """Zero through a caller-chosen length, then an increasingly negative penalty.

    Length is an explicit token count from the caller's tokenizer. This does not
    reward exposing hidden reasoning or infer a token count from character length.
    """

    threshold: int
    coefficient: float = 0.1
    exponent: float = 2.0
    maximum_penalty: float | None = None

    def __post_init__(self) -> None:
        if type(self.threshold) is not int or self.threshold <= 0:
            raise ValueError("threshold must be a positive token count")
        if not math.isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError("coefficient must be finite and nonnegative")
        if not math.isfinite(self.exponent) or self.exponent < 1:
            raise ValueError("exponent must be finite and at least one")
        if self.maximum_penalty is not None and (
            not math.isfinite(self.maximum_penalty) or self.maximum_penalty < 0
        ):
            raise ValueError("maximum_penalty must be finite and nonnegative")

    def __call__(self, token_count: int) -> float:
        if type(token_count) is not int or token_count < 0:
            raise ValueError("token_count must be a nonnegative integer")
        excess = max(0.0, (token_count - self.threshold) / self.threshold)
        value = self.coefficient * excess**self.exponent
        if self.maximum_penalty is not None:
            value = min(value, self.maximum_penalty)
        if not math.isfinite(value):
            raise ValueError("Length penalty overflowed; configure a finite maximum")
        return -value


def verifier_reward(
    verifier: Callable[[Any, Mapping[str, Any]], bool | None],
    response: Any,
    context: Mapping[str, Any] | None = None,
) -> RewardResult:
    """False is a measured rejection; None and exceptions are not zero scores."""
    try:
        result = verifier(response, context or {})
    except Exception as error:
        return RewardResult("error", None, reason=type(error).__name__)
    if result is None:
        return RewardResult("unknown", None, reason="verifier_unavailable")
    if type(result) is not bool:
        return RewardResult("error", None, reason="verifier_returned_non_boolean")
    return RewardResult("verified", 1.0 if result else 0.0)


class WeightedReward:
    """Combine bounded rubric scores after hard verifiers succeed.

    Each score callback receives (response, context) and returns [0, 1], None,
    or RewardResult. Hard verifier rejection produces a verified zero and does
    not spend judge calls. Unknown/error verifier or score outcomes remain
    untrainable. A length penalty is applied only to otherwise verified scores.
    """

    def __init__(
        self,
        scores: Mapping[str, Callable[[Any, Mapping[str, Any]], float | RewardResult | None]],
        *,
        weights: Mapping[str, float] | None = None,
        verifiers: Mapping[str, Callable[[Any, Mapping[str, Any]], bool | None]] | None = None,
        length_penalty: LengthPenalty | None = None,
    ) -> None:
        if not scores:
            raise ValueError("Supply at least one rubric score")
        self.scores = dict(scores)
        self.weights = dict(weights) if weights is not None else {name: 1.0 for name in scores}
        if set(self.weights) != set(scores):
            raise ValueError("Weights must name exactly the supplied score functions")
        if (
            any(not math.isfinite(v) or v < 0 for v in self.weights.values())
            or sum(self.weights.values()) <= 0
        ):
            raise ValueError("Weights must be finite, nonnegative, and have a positive sum")
        self.verifiers = dict(verifiers or {})
        self.length_penalty = length_penalty

    def evaluate(self, response: Any, context: Mapping[str, Any] | None = None) -> RewardResult:
        context = context or {}
        parts: dict[str, float | None] = {}
        for name, verifier in self.verifiers.items():
            result = verifier_reward(verifier, response, context)
            parts["verify:" + name] = result.score
            if result.status != "verified":
                return RewardResult(result.status, None, parts, result.reason)
            if result.score == 0:
                return RewardResult("verified", 0.0, parts, "hard_verifier_rejected")
        total = 0.0
        for name, score in self.scores.items():
            if self.weights[name] == 0:
                continue
            try:
                value = score(response, context)
                if isinstance(value, RewardResult):
                    if value.status != "verified":
                        return RewardResult(value.status, None, {**parts, name: None}, value.reason)
                    value = value.score
                if value is None:
                    return RewardResult("unknown", None, {**parts, name: None}, "score_unavailable")
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    return RewardResult("error", None, {**parts, name: None}, "score_outside_unit_interval")
                parts[name] = float(value)
                total += self.weights[name] * value
            except Exception as error:
                return RewardResult("error", None, {**parts, name: None}, type(error).__name__)
        total /= sum(self.weights.values())
        if self.length_penalty is not None:
            if "token_count" not in context:
                return RewardResult("unknown", None, parts, "token_count_missing")
            try:
                parts["length_penalty"] = self.length_penalty(context["token_count"])
            except (TypeError, ValueError, OverflowError) as error:
                return RewardResult("error", None, parts, type(error).__name__)
            total += parts["length_penalty"]
        return RewardResult("verified", total, parts)
