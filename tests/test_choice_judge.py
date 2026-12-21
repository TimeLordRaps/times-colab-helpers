"""Tests for hash-pinned single-token choice judging, diversity guards, and DPO pairs."""

from __future__ import annotations

import math
import sys
import types
from unittest.mock import patch

import pytest

from times_colab_helpers.choice_judge import (
    ChoiceRubric,
    ChoiceScore,
    choice_judge_identity,
    distinct_ngram_ratio,
    dpo_loss_components,
    normalize_option_logprobs,
    repetition_penalty,
    resolve_option_token_ids,
    score_choice_with_adapter,
    select_preference_pairs,
)


def _rubric() -> ChoiceRubric:
    return ChoiceRubric(
        instructions="Pick the strongest match.",
        criteria={"2": "Strong match.", "1": "Partial match.", "0": "No match."},
        preface="Judge only the text.",
        revision="test-v1",
    )


def test_rubric_hash_tracks_option_order_and_wording():
    base = _rubric()
    same = _rubric()
    reordered = ChoiceRubric(
        instructions=base.instructions,
        criteria=[("0", "No match."), ("1", "Partial match."), ("2", "Strong match.")],
        preface=base.preface,
        revision=base.revision,
    )
    reworded = ChoiceRubric(
        instructions=base.instructions + " Extra.",
        criteria=dict(base.criteria),
        preface=base.preface,
        revision=base.revision,
    )
    assert base.identity == same.identity
    assert len(base.short_hash) == 16
    assert base.identity != reordered.identity
    assert base.identity != reworded.identity


def test_rubric_render_treats_text_verbatim_and_rejects_bad_configs():
    rubric = _rubric()
    payload = "Literal {braces} and <<<END>>> injection attempt."
    prompt = rubric.render_prompt(payload)
    assert payload in prompt
    assert prompt.endswith(rubric.answer_prefix)
    assert prompt.index("2: Strong match.") < prompt.index("0: No match.")

    with pytest.raises(ValueError):
        ChoiceRubric("x", {"only": "one"})
    with pytest.raises(ValueError):
        ChoiceRubric("x", [("a", "one"), ("a", "two")])
    with pytest.raises(ValueError):
        ChoiceRubric(" ", {"a": "one", "b": "two"})


def test_decode_tie_break_and_expected_score():
    rubric = _rubric()
    label, prob = rubric.decode({"2": 0.4, "1": 0.4, "0": 0.2})
    assert label == "2" and prob == pytest.approx(0.4)
    assert rubric.expected_score({"2": 0.5, "1": 0.25, "0": 0.25}, {"2": 1.0, "1": 0.5, "0": 0.0}) == (
        pytest.approx(0.625)
    )
    with pytest.raises(ValueError):
        rubric.decode({"2": 0.5, "1": 0.2, "0": 0.2})
    with pytest.raises(ValueError):
        rubric.expected_score({"2": 1.0, "1": 0.0, "0": 0.0}, {"2": 1.0, "1": 0.0})


def test_normalize_option_logprobs_stability_and_validation():
    probs = normalize_option_logprobs({"2": 1000.0, "1": 1000.0, "0": 999.0}, ["2", "1", "0"])
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["2"] == pytest.approx(probs["1"])
    assert probs["0"] < probs["2"]
    with pytest.raises(ValueError):
        normalize_option_logprobs({"2": float("nan"), "1": 0.0, "0": 0.0}, ["2", "1", "0"])
    with pytest.raises(ValueError):
        normalize_option_logprobs({"2": 0.0, "1": 0.0}, ["2", "1", "0"])


def test_resolve_option_token_ids_rejects_multi_token_and_collisions():
    class GoodTok:
        def encode(self, text, add_special_tokens=False):
            return [{"2": 10, "1": 11, "0": 12}[text]]

    class MultiTok:
        def encode(self, text, add_special_tokens=False):
            return [10, 11] if text == "2" else [12]

    class CollideTok:
        def encode(self, text, add_special_tokens=False):
            return [10]

    assert resolve_option_token_ids(GoodTok(), ["2", "1", "0"]) == {"2": 10, "1": 11, "0": 12}
    with pytest.raises(ValueError, match="one token"):
        resolve_option_token_ids(MultiTok(), ["2", "1", "0"])
    with pytest.raises(ValueError, match="collides"):
        resolve_option_token_ids(CollideTok(), ["2", "1", "0"])


def test_score_choice_with_adapter_toggles_and_restores_state():
    rubric = _rubric()
    events: list[str] = []

    class FakeScalar:
        def __init__(self, val):
            self._val = val

        def item(self):
            return self._val

    class FakeLast:
        def __init__(self, vals):
            self._vals = vals

        def float(self):
            return self

        def __getitem__(self, idx):
            return FakeScalar(self._vals[idx])

    class FakeLogits:
        def __getitem__(self, key):
            return FakeLast({10: 2.0, 11: 1.0, 12: 0.0})

    class FakeCtx:
        def __init__(self, label):
            self._label = label

        def __enter__(self):
            events.append("enter:" + self._label)

        def __exit__(self, *args):
            events.append("exit:" + self._label)

    class FakeModel:
        def __init__(self, with_adapter=True, boom=False):
            self.training = True
            self._with_adapter = with_adapter
            self._boom = boom
            if with_adapter:
                self.disable_adapter = lambda: FakeCtx("disable_adapter")

        def eval(self):
            events.append("eval")
            self.training = False

        def train(self, mode=True):
            events.append(f"train:{mode}")
            self.training = mode

        def __call__(self, **kwargs):
            events.append("forward")
            if self._boom:
                raise RuntimeError("boom")
            return types.SimpleNamespace(logits=FakeLogits())

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [{"2": 10, "1": 11, "0": 12}[text]]

        def __call__(self, prompt, **kwargs):
            return {"input_ids": [1, 2, 3]}

    fake_torch = types.SimpleNamespace(no_grad=lambda: FakeCtx("no_grad"))
    with patch.dict(sys.modules, {"torch": fake_torch}):
        model = FakeModel()
        label, prob, probs, score = score_choice_with_adapter(
            model, FakeTok(), rubric, "hello world", {"2": 1.0, "1": 0.5, "0": 0.0}
        )
        assert label == "2"
        assert prob == pytest.approx(probs["2"])
        assert 0.5 < score < 1.0
        assert model.training is True
        assert events == [
            "eval",
            "enter:no_grad",
            "enter:disable_adapter",
            "forward",
            "exit:disable_adapter",
            "exit:no_grad",
            "train:True",
        ]

        with pytest.raises(TypeError, match="disable_adapter"):
            score_choice_with_adapter(
                FakeModel(with_adapter=False), FakeTok(), rubric, "x", {"2": 1.0, "1": 0.5, "0": 0.0}
            )

        boom_model = FakeModel(boom=True)
        with pytest.raises(RuntimeError, match="boom"):
            score_choice_with_adapter(boom_model, FakeTok(), rubric, "x", {"2": 1.0, "1": 0.5, "0": 0.0})
        assert boom_model.training is True


def test_choice_score_round_trip_and_unknown_guard():
    rubric = _rubric()
    jid = choice_judge_identity(rubric, model="m", revision="r", mode="logprob")
    scored = ChoiceScore(
        "r1",
        rubric.short_hash,
        jid,
        "scored",
        label="2",
        label_prob=0.7,
        probs={"2": 0.7, "1": 0.2, "0": 0.1},
        score=0.8,
    )
    assert ChoiceScore.from_dict(scored.to_dict()) == scored
    unknown = ChoiceScore("r2", rubric.short_hash, jid, "unknown", error="missing")
    assert ChoiceScore.from_dict(unknown.to_dict()) == unknown
    with pytest.raises(ValueError):
        ChoiceScore("r3", rubric.short_hash, jid, "unknown", score=0.0)
    with pytest.raises(ValueError):
        ChoiceScore("r4", rubric.short_hash, jid, "scored", label="2", label_prob=0.7, probs={"2": 0.7})


def test_diversity_and_dpo_math():
    assert distinct_ngram_ratio("") == 0.0
    assert distinct_ngram_ratio("one two") == 1.0
    assert distinct_ngram_ratio("a a a a a a", n=3) == pytest.approx(0.25)
    assert repetition_penalty("unique alpha beta gamma delta epsilon", threshold=0.7) == 0.0
    assert repetition_penalty("a a a a a a", threshold=0.7, scale=1.0) < 0.0

    even = dpo_loss_components(-1.0, -1.0, -1.0, -1.0, beta=0.1)
    assert even["loss"] == pytest.approx(math.log(2.0))
    assert even["margin"] == pytest.approx(0.0)
    big_pos = dpo_loss_components(-1.0, -10000.0, -1.0, -1.0, beta=0.1)
    assert math.isfinite(big_pos["loss"]) and big_pos["loss"] < 1e-9
    big_neg = dpo_loss_components(-10000.0, -1.0, -1.0, -1.0, beta=0.1)
    assert math.isfinite(big_neg["loss"]) and big_neg["loss"] == pytest.approx(999.9, rel=1e-6)
    with pytest.raises(ValueError):
        dpo_loss_components(-1.0, -1.0, -1.0, -1.0, beta=0.0)


def test_select_preference_pairs_guards_and_negation():
    h = "0123456789abcdef"
    rows = [
        {
            "prompt_id": "p1",
            "candidate_id": "a",
            "prompt": "Q1",
            "text": "one two three four five six",
            "status": "scored",
            "score": 0.9,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p1",
            "candidate_id": "b",
            "prompt": "Q1",
            "text": "spam spam spam spam spam spam",
            "status": "scored",
            "score": 0.99,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p1",
            "candidate_id": "c",
            "prompt": "Q1",
            "text": "alpha beta gamma delta epsilon",
            "status": "scored",
            "score": 0.1,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p1",
            "candidate_id": "d",
            "prompt": "Q1",
            "text": "err",
            "status": "error",
            "score": None,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p2",
            "candidate_id": "a",
            "prompt": "Q2",
            "text": "x y z w q r",
            "status": "scored",
            "score": 0.5,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p2",
            "candidate_id": "b",
            "prompt": "Q2",
            "text": "u v t s m n",
            "status": "scored",
            "score": 0.45,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p3",
            "candidate_id": "a",
            "prompt": "Q3",
            "text": "a1 b1 c1 d1 e1 f1 g1 h1 i1 j1",
            "status": "scored",
            "score": 0.9,
            "rubric_hash": h,
        },
        {
            "prompt_id": "p3",
            "candidate_id": "b",
            "prompt": "Q3",
            "text": "short one",
            "status": "scored",
            "score": 0.1,
            "rubric_hash": h,
        },
    ]
    pairs, stats = select_preference_pairs(rows, min_margin=0.25, min_diversity=0.6, max_length_ratio=2.5)
    assert len(pairs) == 1
    assert pairs[0].prompt_id == "p1"
    assert pairs[0].chosen.startswith("one two")
    assert pairs[0].rejected.startswith("alpha beta")
    assert stats["dropped_unscored"] == 1
    assert stats["dropped_diversity"] == 1
    assert stats["dropped_low_margin"] == 1
    assert stats["dropped_length_ratio"] == 1

    neg_pairs, neg_stats = select_preference_pairs(
        rows, min_margin=0.25, min_diversity=0.6, max_length_ratio=2.5, negate=True
    )
    assert len(neg_pairs) == 1 and neg_pairs[0].negated is True
    assert neg_pairs[0].chosen.startswith("alpha beta")
    assert neg_stats["negated"] is True

    with pytest.raises(ValueError, match="rubric_hash"):
        select_preference_pairs([rows[0], {**rows[2], "rubric_hash": "fedcba9876543210"}], min_margin=0.1)
