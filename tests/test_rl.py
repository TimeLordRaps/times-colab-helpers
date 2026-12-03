import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from times_colab_helpers.rewards import RewardResult
from times_colab_helpers.rl import GRPOTraining, RLConfig, verified_reward_function


def test_grpo_contract_is_explicit_and_rewards_are_verified(tmp_path):
    cfg = RLConfig(
        "synthetic/policy", tmp_path / "rl", reward_revision="fixture-v1", max_completion_length=16384
    )
    seen = []

    class Trainer:
        state = SimpleNamespace(global_step=1)

        def train(self, **kwargs):
            return SimpleNamespace(metrics={"reward": 0.5})

        def save_model(self, output_dir):
            Path(output_dir).mkdir()

        def save_state(self):
            pass

    def factory(request):
        seen.append(request)
        return Trainer()

    def reward(completions, **_):
        return [RewardResult("verified", 0.5) for _ in completions]

    result = GRPOTraining(cfg, [reward], trainer_factory=factory).run([{"prompt": "synthetic task"}])
    assert result.backend == "custom" and result.status == "completed"
    assert seen[0].reward_functions[0](completions=["a", "b"]) == [0.5, 0.5]
    assert cfg.arguments()["max_completion_length"] == 16384
    assert cfg.arguments()["log_completions"] is False


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), True, RewardResult("error", None)])
def test_unverified_grpo_batch_aborts(value):
    function = verified_reward_function(lambda **_: [value])
    with pytest.raises(ValueError):
        function(completions=["one"])


def test_bad_batch_count_and_missing_reward_revision(tmp_path):
    with pytest.raises(ValueError, match="batch length"):
        verified_reward_function(lambda **_: [])(completions=["one"])
    with pytest.raises(ValueError, match="reward_revision"):
        RLConfig("synthetic/policy", tmp_path)


def test_real_grpo_adapter_uses_current_trl_contract(tmp_path, monkeypatch):
    from times_colab_helpers.rl import _grpo_factory
    from times_colab_helpers.training import TrainingRequest

    class Dataset:
        @classmethod
        def from_list(cls, rows):
            return SimpleNamespace(column_names=list(rows[0]), rows=rows)

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=Dataset))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=object, AutoModelForCausalLM=object)
    )
    monkeypatch.setitem(
        sys.modules, "trl", SimpleNamespace(GRPOConfig=lambda **kw: kw, GRPOTrainer=lambda **kw: kw)
    )
    cfg = RLConfig("synthetic/policy", tmp_path, reward_revision="fixture-v1", num_generations=8)
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2, padding_side="right")

    def reward(**_):
        return [1.0]

    request = TrainingRequest(
        cfg, [{"prompt": "one"}], model=object(), tokenizer=tokenizer, reward_functions=(reward,)
    )
    trainer = _grpo_factory(request)
    assert trainer["args"]["num_generations"] == 8
    assert trainer["args"]["log_completions"] is False
    assert trainer["reward_funcs"] == [reward]
    assert trainer["processing_class"] is tokenizer and tokenizer.padding_side == "left"
    assert trainer["train_dataset"].rows == [{"prompt": "one"}]
