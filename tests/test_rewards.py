import pytest

from times_colab_helpers.rewards import LengthPenalty, RewardResult, WeightedReward, verifier_reward


def test_verifier_false_unknown_and_exception_are_distinct():
    assert verifier_reward(lambda *_: False, "x").require_score() == 0
    unknown = verifier_reward(lambda *_: None, "x")
    assert unknown.status == "unknown" and unknown.score is None
    with pytest.raises(ValueError):
        unknown.require_score()

    def broken(*_):
        raise RuntimeError("private response should not appear")

    error = verifier_reward(broken, "x")
    assert error.status == "error" and error.reason == "RuntimeError"


def test_hard_gate_avoids_judge_and_length_penalty_is_nonpositive():
    calls = []
    scorer = WeightedReward(
        {"quality": lambda *_: calls.append(1) or 1.0}, verifiers={"valid": lambda *_: False}
    )
    assert scorer.evaluate("invalid").require_score() == 0
    assert calls == []
    penalty = LengthPenalty(threshold=100, coefficient=0.1)
    assert penalty(0) == penalty(100) == 0
    assert penalty(300) < penalty(200) < 0


def test_weighted_judging_and_explicit_token_length():
    scorer = WeightedReward(
        {"correct": lambda *_: 1.0, "style": lambda *_: 0.0},
        weights={"correct": 3, "style": 1},
        length_penalty=LengthPenalty(100),
    )
    assert scorer.evaluate("x").status == "unknown"
    assert scorer.evaluate("x", {"token_count": 200}).require_score() == pytest.approx(0.65)


@pytest.mark.parametrize("value", [None, float("nan"), 2.0, True, RewardResult("unknown", None)])
def test_unknown_or_invalid_scores_do_not_become_rewards(value):
    result = WeightedReward({"metric": lambda *_: value}).evaluate("x")
    assert result.score is None and result.status in {"unknown", "error"}


def test_zero_weight_score_is_not_called():
    scorer = WeightedReward(
        {"active": lambda *_: 0.5, "disabled": lambda *_: None}, weights={"active": 1, "disabled": 0}
    )
    assert scorer.evaluate("x").require_score() == 0.5
