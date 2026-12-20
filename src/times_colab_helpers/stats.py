"""Interval estimates for the proportions and differences that evaluations report.

Standard library only. Bootstraps are seeded, so a rerun reproduces the same bounds.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist, fmean


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided interval."""

    estimate: float
    low: float
    high: float
    confidence: float


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")


def wilson_interval(successes: int, total: int, *, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Unlike a bootstrap, it stays informative at zero successes: 0 of 1,000 still
    has an upper bound above zero.
    """
    _check_confidence(confidence)
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("need total > 0 and 0 <= successes <= total")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    share = successes / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return Interval(share, low, high, confidence)


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _resampler(
    values: Sequence[float], groups: Sequence[Hashable] | None
) -> Callable[[random.Random], list[float]]:
    if groups is None:
        return lambda rng: rng.choices(values, k=len(values))
    if len(groups) != len(values):
        raise ValueError("groups must name one group for every value")
    buckets: dict[Hashable, list[float]] = {}
    for key, value in zip(groups, values):
        buckets.setdefault(key, []).append(value)
    clusters = list(buckets.values())
    return lambda rng: [v for cluster in rng.choices(clusters, k=len(clusters)) for v in cluster]


def bootstrap_interval(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = fmean,
    *,
    groups: Sequence[Hashable] | None = None,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval of ``statistic`` over ``values``.

    Pass ``groups`` (for example the prompt behind each sample) to resample whole
    groups. Ignoring that clustering makes intervals too narrow.
    """
    _check_confidence(confidence)
    data = list(values)
    if not data or resamples < 1:
        raise ValueError("need at least one value and one resample")
    draw = _resampler(data, groups)
    rng = random.Random(seed)
    ordered = sorted(statistic(draw(rng)) for _ in range(resamples))
    tail = (1 - confidence) / 2
    return Interval(statistic(data), _quantile(ordered, tail), _quantile(ordered, 1 - tail), confidence)


def difference_interval(
    first: Sequence[float],
    second: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = fmean,
    *,
    paired: bool = False,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> Interval:
    """Bootstrap interval of ``statistic(first) - statistic(second)``.

    ``paired=True`` resamples matching positions together, which is right when
    both models answered the same prompts in the same order.
    """
    _check_confidence(confidence)
    a, b = list(first), list(second)
    if not a or not b or resamples < 1:
        raise ValueError("need values on both sides and at least one resample")
    if paired and len(a) != len(b):
        raise ValueError("paired comparisons need equally long sequences")
    rng = random.Random(seed)
    differences = []
    for _ in range(resamples):
        if paired:
            index = rng.choices(range(len(a)), k=len(a))
            differences.append(statistic([a[i] for i in index]) - statistic([b[i] for i in index]))
        else:
            differences.append(statistic(rng.choices(a, k=len(a))) - statistic(rng.choices(b, k=len(b))))
    differences.sort()
    tail = (1 - confidence) / 2
    return Interval(
        statistic(a) - statistic(b),
        _quantile(differences, tail),
        _quantile(differences, 1 - tail),
        confidence,
    )
