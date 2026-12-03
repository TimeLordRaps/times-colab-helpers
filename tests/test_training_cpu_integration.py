"""Opt-in real CPU backend checks: tiny random local models, synthetic data.

These tests never download pretrained weights or contact a hosted judge. They
establish backend execution, not model quality or a production GPU workload.
"""

import math
import os

import pytest

pytestmark = [
    pytest.mark.optional_cpu,
    pytest.mark.skipif(
        os.environ.get("TIMES_COLAB_RUN_CPU_INTEGRATION") != "1", reason="explicit CPU backend opt-in"
    ),
]


def _tiny_model_and_tokenizer(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    torch = pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    vocabulary = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "alpha": 3, "beta": 4, "gamma": 5, "delta": 6}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    core.post_processor = tokenizers.processors.TemplateProcessing(
        single="$A <eos>", special_tokens=[("<eos>", 2)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
    )
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=len(vocabulary),
            n_positions=64,
            n_ctx=64,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=2,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    return model, tokenizer


def test_real_sft_cpu_and_checkpoint_store(tmp_path, monkeypatch):
    from times_colab_helpers.storage import DriveCheckpointStore
    from times_colab_helpers.training import SFTTraining, TrainingConfig

    model, tokenizer = _tiny_model_and_tokenizer(monkeypatch)
    store = DriveCheckpointStore(tmp_path / "mounted-filesystem", run_id="synthetic-cpu", keep=2)
    cfg = TrainingConfig(
        "synthetic-local-model",
        tmp_path / "sft",
        max_steps=2,
        batch_size=2,
        max_length=16,
        save_steps=1,
        use_cpu=True,
        trainer_options={"optim": "adamw_torch", "logging_steps": 1, "disable_tqdm": True},
    )
    result = SFTTraining(cfg).run(
        [{"text": text} for text in ("alpha beta", "gamma delta", "alpha gamma", "beta delta")],
        model=model,
        tokenizer=tokenizer,
        checkpoint_store=store,
    )
    assert result.status == "completed" and result.backend == "transformers"
    assert result.global_step == 2 and math.isfinite(result.metrics["train_loss"])
    assert (result.model_dir / "model.safetensors").is_file()
    assert (result.output_dir / "checkpoint-2" / "optimizer.pt").is_file()
    restored = store.latest()
    assert restored is not None and restored.step == 2
    assert (restored.path / "optimizer.pt").is_file()


def test_real_grpo_cpu_with_verified_reward(tmp_path, monkeypatch):
    from times_colab_helpers.rewards import RewardResult
    from times_colab_helpers.rl import GRPOTraining, RLConfig

    pytest.importorskip("trl")
    model, tokenizer = _tiny_model_and_tokenizer(monkeypatch)
    cfg = RLConfig(
        "synthetic-local-policy",
        tmp_path / "grpo",
        reward_revision="synthetic-nonempty-v1",
        max_steps=1,
        batch_size=1,
        gradient_accumulation_steps=2,
        num_generations=2,
        max_completion_length=8,
        max_length=16,
        save_steps=1,
        use_cpu=True,
        trainer_options={"optim": "adamw_torch", "logging_steps": 1, "disable_tqdm": True},
    )

    def reward(completions, **kwargs):
        return [RewardResult("verified", float(bool(text.strip()))) for text in completions]

    result = GRPOTraining(cfg, [reward]).run(
        [{"prompt": "alpha"}, {"prompt": "beta"}],
        model=model,
        tokenizer=tokenizer,
    )
    assert result.status == "completed" and result.backend == "trl"
    assert result.global_step == 1 and math.isfinite(result.metrics["train_loss"])
    assert (result.model_dir / "model.safetensors").is_file()
