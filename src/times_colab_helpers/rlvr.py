"""Run the registered RL/RSI experiment and inspect its scalar reward.

The pipeline retains deterministic HTML/JavaScript checks, isolated rendering,
prompt object checklists, calibrated frozen visual judging, real policy updates,
held-out base/start/final evaluation, and Drive checkpoint recovery. Importing
this module does not import Torch, load a judge, or start training.
"""

from __future__ import annotations

import math
import os
from typing import Any, Mapping, Sequence

from ._commands import ProfileCommand, RunResult, absolute


class RLExperiment(ProfileCommand):
    """Invoke the profile's declared experiment in its isolated RL environment."""

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        *,
        python: str | os.PathLike[str] | None = None,
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(package_root, python=python, environment=environment)

    def run(
        self,
        *,
        native_dir: str | os.PathLike[str],
        base_dir: str | os.PathLike[str],
        drive_root: str | os.PathLike[str],
        report_dir: str | os.PathLike[str],
        config_path: str | os.PathLike[str] | None = None,
    ) -> RunResult:
        """Train/resume and evaluate with exact source/config identity.

        Supply the RL environment's interpreter as ``python=...``. Dependencies,
        native weights, judge weights and mounted Drive must already be prepared
        (the high-level Colab workflow prepares them). Full recovery state goes
        to ``drive_root``; this method does not publish experimental weights.
        Runtime and rollout budgets come from the explicit experiment config.
        A recorded ``no_learning`` terminal result remains a normal, distinct
        outcome rather than an invented improvement or an endless retry.
        """
        destination = absolute(report_dir)
        config = (
            absolute(config_path)
            if config_path is not None
            else (self.package_root / "release_tools" / "rlvr_config.json")
        )
        args = [
            "--config",
            str(config),
            "--package-root",
            str(self.package_root),
            "--native-dir",
            str(absolute(native_dir)),
            "--base-dir",
            str(absolute(base_dir)),
            "--drive-root",
            str(absolute(drive_root)),
            "--report-dir",
            str(destination),
        ]
        self.invoke("release_tools.rlvr_train", args, operation="rlvr_train")
        return self.result(destination, "rlvr_report.json")


def score_result(result: Mapping[str, Any], config: Mapping[str, Any]) -> float | None:
    """Compute the V6.6.21 registered reward; unknown evidence has no reward.

    Accepted outputs receive a modest length bonus up to 16,384 thinking tokens
    and an increasingly negative quadratic penalty beyond that point. ``C`` is
    measured code-span overlap, not proof of faithful reasoning. ``J`` is the
    frozen judge's visual proxy score, not ground truth. Rejected outputs get
    -1; unknown samples return None and must be masked out of all group stats.
    """
    outcome = result.get("outcome")
    if outcome == "unknown":
        return None
    if outcome == "rejected":
        return -1.0
    if outcome != "accepted":
        raise ValueError("Verifier outcome must be accepted, rejected or unknown.")
    tokens = result.get("thinking_tokens")
    consistency, judgment = result.get("C"), result.get("J")
    maximum = config.get("operator_budgets", {}).get("maximum_thinking_tokens", 49152)
    if type(tokens) is not int or not 0 <= tokens <= maximum:
        raise ValueError("Accepted evidence has an invalid thinking-token count.")
    if any(
        type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1
        for value in (consistency, judgment)
    ):
        raise ValueError("Accepted evidence requires finite consistency/visual scores in [0,1].")
    ratio = tokens / 16384.0
    return (
        2.0
        + 0.05 * consistency
        + 0.05 * min(ratio, 1.0)
        - 0.25 * max(ratio - 1.0, 0.0) ** 2
        + 0.25 * judgment
    )


def group_advantages(rewards: Sequence[float | None]) -> dict[str, Any]:
    """Normalize only known rewards, with an authoritative whole-sample mask.

    Population standard deviation is used. Fewer than two known rewards or zero
    reward variance produces no update, including no optimizer weight decay.
    """
    if any(
        value is not None and (type(value) not in (int, float) or not math.isfinite(value))
        for value in rewards
    ):
        raise ValueError("Rewards must be finite or None.")
    indices = [index for index, value in enumerate(rewards) if value is not None]
    result: dict[str, Any] = {
        "advantages": [0.0] * len(rewards),
        "mask": [False] * len(rewards),
        "scorable_count": len(indices),
        "total_count": len(rewards),
        "useful": False,
        "skip_reason": None,
        "mean": None,
        "std": None,
    }
    if len(indices) < 2:
        result["skip_reason"] = "fewer_than_two_scorable"
        return result
    values = [float(rewards[index]) for index in indices]  # type: ignore[arg-type]
    mean = math.fsum(values) / len(values)
    std = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))
    result.update(mean=mean, std=std)
    if std <= 1e-12:
        result["skip_reason"] = "zero_reward_variance"
        return result
    for index in indices:
        result["advantages"][index] = (float(rewards[index]) - mean) / std  # type: ignore[arg-type]
        result["mask"][index] = True
    result["useful"] = True
    return result
