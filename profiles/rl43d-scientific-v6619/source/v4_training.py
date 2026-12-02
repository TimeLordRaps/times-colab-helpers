"""Embedded RL43D V4 training: exact-label SFT, clipped GRPO, real-pair DPO.

No work runs on import. Torch is imported lazily. All stages use runtime's
shared sampler/scorer; none monkeypatch model.generate or use TRL private hooks.
"""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import traceback
import uuid


@dataclass
class TrainingPlanV2:
    output_subdir: str = "training"
    max_sequence_length: int = 262144
    seed: int = 3407
    learning_rate: float = 1e-4
    max_steps: int = 120
    epochs: int = 3
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    eval_every_steps: int = 20
    dev_loss_samples: int = 8
    dev_generation_samples: int = 0
    save_every_steps: int = 20
    head_chunk_tokens: int = 32
    optimizer: str = "adamw8bit"
    restore_best: bool = True
    rl_groups: int = 12
    rl_group_size: int = 2
    rl_updates_per_group: int = 1
    rl_learning_rate: float = 5e-6
    rl_max_new_tokens: int = 8192
    rl_clip_epsilon: float = 0.2
    rl_beta: float = 0.0
    rl_variance_epsilon: float = 1e-6
    dpo_learning_rate: float = 2e-6
    dpo_beta: float = 0.1
    dpo_epochs: int = 1
    dpo_max_pairs: int = 24
    dpo_min_reward_margin: float = 0.05
    dpo_recompute_margin_tolerance: float = 0.001
    native_parity_tolerance: float = 0.06


def _tr_plan(cfg):
    if cfg is None:
        plan = TrainingPlanV2()
    elif isinstance(cfg, TrainingPlanV2):
        plan = cfg
    elif isinstance(cfg, Mapping):
        known = {f.name for f in fields(TrainingPlanV2)}
        if set(cfg) - known:
            raise ValueError(f"Unknown TrainingPlanV2 fields: {sorted(set(cfg)-known)}")
        plan = TrainingPlanV2(**cfg)
    else:
        plan = TrainingPlanV2(**{f.name: getattr(cfg, f.name) for f in fields(TrainingPlanV2) if hasattr(cfg, f.name)})
    for key in ("max_sequence_length", "gradient_accumulation_steps", "head_chunk_tokens", "epochs", "rl_updates_per_group"):
        if getattr(plan, key) < 1:
            raise ValueError(f"{key} must be positive.")
    if plan.rl_group_size < 2 or not 0 < plan.rl_clip_epsilon < 1:
        raise ValueError("GRPO requires group_size>=2 and 0<clip_epsilon<1.")
    if plan.rl_beta < 0 or plan.dpo_beta <= 0:
        raise ValueError("KL beta must be nonnegative and DPO beta positive.")
    if not math.isfinite(plan.dpo_recompute_margin_tolerance) or plan.dpo_recompute_margin_tolerance <= 0:
        raise ValueError("DPO recomputation margin tolerance must be finite and positive.")
    return plan


def _tr_json(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return str(value) if isinstance(value, float) and not math.isfinite(value) else value
    if isinstance(value, Mapping):
        return {str(k): _tr_json(v) for k, v in value.items() if str(k).lower() not in {"hub_token", "hf_token", "api_key", "password"}}
    if isinstance(value, (list, tuple)):
        return [_tr_json(v) for v in value]
    return str(value)


def _tr_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_tr_json(value), indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _tr_log(directory, event):
    with (Path(directory) / "steps.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_tr_json({"time_utc": datetime.now(timezone.utc).isoformat(), **event}), ensure_ascii=False) + "\n")


def _tr_begin(runtime, cfg, stage):
    plan = _tr_plan(cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    directory = Path(runtime.get("output_dir", "rl43d_v2")) / plan.output_subdir / f"{stage}_{stamp}_{uuid.uuid4().hex[:6]}"
    directory.mkdir(parents=True, exist_ok=False)
    report = {"stage": stage, "status": "running", "config": asdict(plan), "directory": str(directory),
              "manifest_path": str(directory / "manifest.json"), "metrics": {"optimizer_updates": 0},
              "checkpoint_paths": [], "policy_version_start": runtime.get("policy_version", 0)}
    _tr_write(report["manifest_path"], report)
    return plan, directory, report


def _tr_finish(runtime, report):
    report.update(policy_version_end=runtime.get("policy_version", 0), finished_at_utc=datetime.now(timezone.utc).isoformat())
    _tr_write(report["manifest_path"], report)
    return report


def _tr_stopped(runtime):
    if runtime.get("persistence_failed"):
        return True
    callback = runtime.get("should_stop")
    return bool(callback()) if callable(callback) else False


def _tr_mode(runtime, training):
    if not training:
        generator_config = getattr(runtime.get("generator"), "config", None)
        if isinstance(generator_config, dict):
            generator_config["checkpoint_id"] = f"policy_version_{runtime.get('policy_version', 0)}:training_rollout"
    callback = runtime.get("set_training" if training else "set_inference")
    if callable(callback):
        callback()
    runtime["model"].train(training)
    if training:
        # Sampling runs with dropout disabled; retain decoder training mode for
        # gradient checkpointing, but disable explicit Dropout modules.
        for module in runtime["model"].modules():
            if "dropout" in type(module).__name__.lower():
                module.eval()


def _tr_attention_dropout_guard(model):
    config = getattr(model, "config", None)
    for current in (config, getattr(config, "text_config", None)):
        if current is not None and float(getattr(current, "attention_dropout", 0.0) or 0.0) != 0:
            raise RuntimeError("Exact policy training requires attention_dropout=0.")


def _tr_ids(tokenizer, text):
    result = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    if hasattr(result, "tolist"):
        result = result.tolist()
    if result and isinstance(result[0], list):
        if len(result) != 1:
            raise ValueError("Expected one tokenized sequence.")
        result = result[0]
    return [int(x) for x in result]


def encode_sft_final_turn(tokenizer, messages, max_length, chat_template_kwargs=None):
    """Mask all history/prefill; retain complete target and template EOT.

    Separate prefix/continuation tokenization preserves inference IDs across BPE
    boundaries. Prefix mismatch/overlength raises; no truncation or fake plans.
    """
    if not isinstance(messages, (list, tuple)) or len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("Example must end with the target assistant response.")
    kwargs = dict(chat_template_kwargs or {})
    if {"tokenize", "add_generation_prompt", "truncation", "max_length"}.intersection(kwargs):
        raise ValueError("Chat kwargs cannot override controlled encoding options.")
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **kwargs)
    if not isinstance(prefix, str) or not isinstance(full, str) or not full.startswith(prefix):
        raise ValueError("Training rendering does not exactly extend the inference prefix.")
    prompt_ids, target_ids = _tr_ids(tokenizer, prefix), _tr_ids(tokenizer, full[len(prefix):])
    if not prompt_ids or not target_ids:
        raise ValueError("Empty prompt or target after chat serialization.")
    ids = prompt_ids + target_ids
    if len(ids) > max_length:
        raise ValueError(f"Complete example has {len(ids)} tokens > {max_length}; rejected without truncation.")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prompt_ids) + target_ids,
            "prompt_ids": prompt_ids, "completion_ids": target_ids, "supervised_token_count": len(target_ids)}


def _tr_task_id(task, fallback=0):
    return str(task.get("task_id", task.get("id", fallback)))


def prepare_training_examples(runtime, rows, plan):
    examples, rejected = [], []
    kwargs = runtime.get("chat_template_kwargs", {"enable_thinking": False})
    for index, row in enumerate(rows):
        if _tr_stopped(runtime):
            rejected.append({"task_id": "remaining_rows", "reason": "deadline"})
            break
        try:
            if "messages" in row:
                messages = deepcopy(row["messages"])
            else:
                html = row.get("reference_html", "")
                if not isinstance(html, str) or "</html>" not in html.lower():
                    raise ValueError("Reference target is not complete HTML.")
                messages = deepcopy(runtime["build_messages"](row)) + [{"role": "assistant", "content": f"```html\n{html}\n```"}]
            target = messages[-1].get("content", "")
            if not isinstance(target, str) or "</html>" not in target.lower():
                raise ValueError("Final target is not a complete HTML response.")
            encoded = encode_sft_final_turn(runtime["tokenizer"], messages, plan.max_sequence_length, kwargs)
            encoded.update(task_id=_tr_task_id(row, index), source_kind="observed_trajectory" if "messages" in row else "dataset_reference_html")
            examples.append(encoded)
        except Exception as exc:
            rejected.append({"task_id": _tr_task_id(row, index), "reason": f"{type(exc).__name__}: {exc}"})
    return examples, rejected


def group_relative_advantages(rewards, epsilon=1e-6):
    if len(rewards) < 2 or any(not math.isfinite(float(x)) for x in rewards):
        raise ValueError("A reward group needs at least two finite rewards.")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / len(rewards))
    return {"mean": mean, "std": std, "std_definition": "population", "has_signal": std > epsilon,
            "advantages": [(x - mean) / (std + epsilon) for x in rewards] if std > epsilon else [0.0] * len(rewards)}


def validate_rl_generation(generation, max_sequence_length):
    if generation.get("rl_logprob_contract", {}).get("eligible") is not True:
        raise ValueError("Sampler did not attest the raw full-softmax RL logprob contract.")
    prompt, completion = generation.get("prompt_ids"), generation.get("completion_ids")
    if not isinstance(prompt, list) or not prompt or not isinstance(completion, list) or not completion:
        raise ValueError("Exact nonempty sampled prompt_ids and completion_ids are required.")
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in prompt + completion):
        raise ValueError("Sampled IDs must be nonnegative integers.")
    if generation.get("prompt_truncated") or len(prompt) + len(completion) > max_sequence_length:
        raise ValueError("Truncated/overlength sample is ineligible; no clipping is allowed.")
    return prompt, completion


def validate_preference_pair(pair, max_sequence_length, min_reward_margin=0.05):
    chosen, rejected = pair.get("chosen", pair.get("chosen_generation")), pair.get("rejected", pair.get("rejected_generation"))
    if not isinstance(chosen, Mapping) or not isinstance(rejected, Mapping):
        raise ValueError("DPO requires two actual generation records.")
    for name, generation in (("chosen", chosen), ("rejected", rejected)):
        if not generation.get("prompt_ids") or not generation.get("completion_ids"):
            raise ValueError(f"{name} has no sampled IDs.")
        if len(generation["prompt_ids"]) + len(generation["completion_ids"]) > max_sequence_length:
            raise ValueError(f"{name} is overlength; no truncation is allowed.")
    if chosen["prompt_ids"] != rejected["prompt_ids"] or chosen["completion_ids"] == rejected["completion_ids"]:
        raise ValueError("DPO requires the same exact prompt and distinct completions.")
    scores = [pair.get("chosen_score"), pair.get("rejected_score")]
    for name, score in zip(("chosen", "rejected"), scores):
        if not isinstance(score, Mapping) or score.get("valid") is not True or score.get("judge_valid") is not True:
            raise ValueError(f"{name} has no valid observed judge result.")
        if not isinstance(score.get("reward"), (int, float)) or not math.isfinite(score["reward"]):
            raise ValueError(f"{name} has no finite observed reward.")
    if scores[0].get("render_success") is not True or scores[0]["reward"] - scores[1]["reward"] < min_reward_margin:
        raise ValueError("Preferred output must render and have a sufficient observed reward margin.")
    return chosen, rejected


class ChunkedPolicyLogprobs:
    """Qwen backbone once, actual output projection in checkpointed chunks.

    Native-forward parity is mandatory before training. Adapter layers remain
    in the original model. No full [sequence, vocabulary] tensor is allocated.
    """
    def __init__(self, runtime, head_chunk_tokens=32):
        import torch
        self.torch, self.model = torch, runtime["model"]
        actual = self.model.get_base_model() if callable(getattr(self.model, "get_base_model", None)) else self.model
        self.backbone = runtime.get("text_backbone")
        if self.backbone is None:
            self.backbone = getattr(actual, "model", None)
        self.head = runtime.get("output_head")
        if self.head is None:
            self.head = self.model.get_output_embeddings()
        if not callable(self.backbone) or not callable(self.head):
            raise RuntimeError("Cannot resolve Qwen backbone/head; no unbounded-logits fallback is allowed.")
        self.chunk = int(head_chunk_tokens)
        self.device = self.model.get_input_embeddings().weight.device
        self.verified = False
        self.metadata = {"model_class": type(self.model).__name__, "base_model_class": type(actual).__name__,
                         "backbone_class": type(self.backbone).__name__, "head_class": type(self.head).__name__,
                         "head_chunk_tokens": self.chunk, "parity": "not_run"}

    def _head_logps(self, hidden, targets):
        logits = self.head(hidden).float()
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - self.torch.logsumexp(logits, dim=-1)

    def _compute(self, input_ids, target_positions, target_ids, differentiable):
        torch = self.torch
        if not target_positions or min(target_positions) < 1 or max(target_positions) >= len(input_ids):
            raise ValueError("Invalid next-token target positions.")
        ids = torch.tensor([input_ids[:-1]], dtype=torch.long, device=self.device)
        positions = torch.tensor([p - 1 for p in target_positions], dtype=torch.long, device=self.device)
        targets = torch.tensor(target_ids, dtype=torch.long, device=self.device)
        with torch.set_grad_enabled(differentiable):
            result = self.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                   return_dict=True, output_hidden_states=False)
            hidden = getattr(result, "last_hidden_state", None)
            if hidden is None and isinstance(result, (tuple, list)):
                hidden = result[0]
            if not torch.is_tensor(hidden) or hidden.ndim != 3 or hidden.shape[1] != len(input_ids) - 1:
                raise RuntimeError("Backbone returned unexpected final hidden states.")
            selected = hidden[0].index_select(0, positions)
            pieces = []
            for start in range(0, len(target_ids), self.chunk):
                h, y = selected[start:start + self.chunk], targets[start:start + self.chunk]
                if differentiable:
                    from torch.utils.checkpoint import checkpoint
                    piece = checkpoint(self._head_logps, h, y, use_reentrant=False)
                else:
                    piece = self._head_logps(h, y)
                pieces.append(piece)
            logps = torch.cat(pieces)
            if not torch.isfinite(logps).all():
                raise RuntimeError("Non-finite token log probabilities.")
            if differentiable and not logps.requires_grad:
                raise RuntimeError("No gradient path from token log probabilities to trainable parameters.")
            return logps

    def for_sample(self, prompt_ids, completion_ids, differentiable=False):
        if not prompt_ids or not completion_ids:
            raise ValueError("Prompt and completion must be nonempty.")
        ids = list(prompt_ids) + list(completion_ids)
        return self._compute(ids, list(range(len(prompt_ids), len(ids))), completion_ids, differentiable)

    def for_labels(self, example, differentiable=False):
        ids, labels = example["input_ids"], example["labels"]
        if len(ids) != len(labels):
            raise ValueError("Input and label lengths differ.")
        positions = [i for i in range(1, len(labels)) if labels[i] != -100]
        return self._compute(ids, positions, [labels[i] for i in positions], differentiable)

    def verify_native(self, example, tolerance=0.06):
        torch = self.torch
        original_mode = self.model.training
        self.model.eval()
        try:
            # Only this bounded numerical preflight takes a short prefix.
            # Complete training examples are never truncated.
            probe = list(example["input_ids"][:32])
            if len(probe) < 4:
                raise ValueError("At least four probe tokens are required.")
            count = min(4, len(probe) - 1)
            prompt, completion = probe[:-count], probe[-count:]
            ids = torch.tensor([probe[:-1]], dtype=torch.long, device=self.device)
            kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            with torch.no_grad():
                try:
                    native = self.model(**kwargs, logits_to_keep=count)
                    native_path = "logits_to_keep"
                except TypeError as exc:
                    if "logits_to_keep" not in str(exc):
                        raise
                    native = self.model(**kwargs)
                    native_path = "bounded_32_token_forward"
                logits = getattr(native, "logits", None)
                if not torch.is_tensor(logits):
                    raise RuntimeError("Native parity returned no real logits. Set UNSLOTH_RETURN_LOGITS=1 before model loading. No unbounded fallback attempted.")
                logits = logits[0, -count:].float()
                targets = torch.tensor(completion, dtype=torch.long, device=self.device)
                native_logps = logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
                ours = self.for_sample(prompt, completion, False)
                error = float((native_logps - ours).abs().max().item())
            self.verified = math.isfinite(error) and error <= tolerance
            self.metadata["parity"] = {"passed": self.verified, "max_abs_logprob_error": error,
                                       "tolerance": tolerance, "probe_tokens": len(probe), "native_path": native_path}
            if not self.verified:
                raise RuntimeError(f"Native/chunked logprob parity failed: {error} > {tolerance}.")
            return dict(self.metadata)
        finally:
            self.model.train(original_mode)


def _tr_parameters(model):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or sum(p.numel() for p in parameters) == 0:
        raise RuntimeError("No trainable parameters are active.")
    return parameters


def _tr_optimizer(parameters, plan, learning_rate):
    if plan.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(parameters, lr=learning_rate, weight_decay=plan.weight_decay)
    if plan.optimizer != "adamw":
        raise ValueError("optimizer must be adamw8bit or adamw.")
    import torch
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=plan.weight_decay)


def _tr_lr(step, total, base, warmup_ratio):
    warmup = int(math.ceil(total * warmup_ratio))
    if warmup and step <= warmup:
        return base * step / warmup
    progress = (step - warmup - 1) / max(1, total - warmup - 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(1, max(0, progress))))


def _tr_snapshot(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def _tr_restore(model, snapshot):
    import torch
    current = dict(model.named_parameters())
    if any(name not in current or tuple(current[name].shape) != tuple(value.shape) for name, value in snapshot.items()):
        raise RuntimeError("Adapter names/shapes changed before best-checkpoint restore.")
    with torch.no_grad():
        for name, value in snapshot.items():
            current[name].copy_(value.to(device=current[name].device, dtype=current[name].dtype))


def _tr_checkpoint(runtime, directory, tag, report):
    path = Path(directory) / tag
    path.mkdir(parents=True, exist_ok=False)
    runtime["model"].save_pretrained(str(path), safe_serialization=True)
    processor = runtime.get("processor", runtime.get("tokenizer"))
    if callable(getattr(processor, "save_pretrained", None)):
        processor.save_pretrained(str(path))
    _tr_write(path / "training_metadata.json", {"stage": report["stage"], "metrics": report["metrics"],
                                               "config": report["config"], "policy_version": runtime.get("policy_version", 0)})
    report["checkpoint_paths"].append(str(path))
    _tr_write(path / "generation_contract.json", runtime.get("generation_contract", {}))
    _tr_write(path / "experiment_config.json", {**runtime.get("config", {}),
        "checkpoint_id":tag,"policy_version":runtime.get("policy_version",0)})
    callback = runtime.get("on_checkpoint_saved")
    if not callable(callback):
        runtime["persistence_failed"] = {"reason": "Required checkpoint publisher is unavailable."}
        raise RuntimeError("Required checkpoint publisher is unavailable; no further updates allowed.")
    try:
        receipt = callback(str(path), stage=Path(report["config"].get("output_subdir", report["stage"])).name,
                           tag=tag, metadata=_tr_json(report))
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Checkpoint upload did not return a verified receipt.")
        report.setdefault("hub_checkpoints", []).append(receipt)
        _tr_write(report["manifest_path"], report)
    except Exception as exc:
        runtime["persistence_failed"] = {"type": type(exc).__name__, "reason": str(exc), "checkpoint": str(path)}
        raise
    return str(path)


def _tr_gradient_step(runtime, optimizer, parameters, maximum_norm):
    import torch
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, maximum_norm).item())
    if not math.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("Non-finite gradients; optimizer update was not performed.")
    if norm == 0:
        optimizer.zero_grad(set_to_none=True)
        return {"updated": False, "grad_norm": norm, "reason": "zero_gradient"}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    runtime["policy_version"] = int(runtime.get("policy_version", 0)) + 1
    return {"updated": True, "grad_norm": norm}


def _tr_dev_loss(runtime, engine, examples, count):
    if not examples or count <= 0:
        return {"status": "unavailable", "reason": "No dev loss examples."}
    _tr_mode(runtime, True)
    nll, tokens, evaluated = 0.0, 0, 0
    for example in examples[:count]:
        if _tr_stopped(runtime):
            break
        logps = engine.for_labels(example, False)
        nll -= float(logps.sum().item())
        tokens += logps.numel()
        evaluated += 1
    return {"status": "observed" if tokens else "deadline", "mean_nll": nll / tokens if tokens else None,
            "supervised_tokens": tokens, "examples": evaluated}


def _tr_profile(runtime):
    profile = runtime.get("rl_profile", globals().get("RL_PROFILE"))
    if profile is None:
        raise RuntimeError("Shared sampler RL_PROFILE is unavailable.")
    return profile

def _tr_generate(runtime, task, stage, **kwargs):
    remaining=runtime.get("generation_seconds_remaining")
    if callable(remaining):
        seconds=float(remaining())
        if seconds<=0: raise TimeoutError("Stage generation allowance exhausted.")
        kwargs["max_seconds"]=seconds
    generation=runtime["generator"].generate(runtime["build_messages"](task),**kwargs)
    callback=runtime.get("on_generation_completed")
    if callable(callback): callback(generation,task_id=_tr_task_id(task),stage=stage)
    return generation


def evaluate_training_development(runtime, tasks, count, stage, plan):
    if count <= 0:
        return {"status": "delegated_to_root", "examples": 0}
    records = []
    for i, task in enumerate(tasks[:count]):
        if _tr_stopped(runtime):
            break
        _tr_mode(runtime, False)
        generation = _tr_generate(runtime,task,stage, seed=plan.seed + 900000 + i,
            max_new_tokens=plan.rl_max_new_tokens, profile=_tr_profile(runtime), candidate_id=f"{stage}_dev_{i}")
        records.append({"task_id": _tr_task_id(task, i), "generation": generation, "score": runtime["score"](task, generation, stage)})
    valid = [r for r in records if r["score"].get("valid")]
    return {"status": "observed", "examples": len(records), "valid_evaluations": len(valid),
            "render_success_rate": sum(r["score"].get("render_success") is True for r in records) / len(records) if records else None,
            "mean_reward_valid": sum(r["score"]["reward"] for r in valid) / len(valid) if valid else None, "records": records}


def _tr_reference(runtime):
    callback = runtime.get("reference_context")
    if not callable(callback):
        raise RuntimeError("Frozen-base reference_context is required for KL/DPO.")
    return callback()


def _tr_hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _tr_failure(report, exc):
    report["status"] = "failed_partial" if report["metrics"]["optimizer_updates"] else "blocked"
    report["error"] = f"{type(exc).__name__}: {exc}"
    report["traceback"] = traceback.format_exc()


def _tr_cleanup(runtime, report):
    try:
        _tr_mode(runtime, False)
    except Exception as exc:
        report["mode_cleanup_error"] = str(exc)


def run_sft(runtime, train_rows, dev_rows, cfg=None):
    """Bounded SFT/trajectory SFT, exact masks, dev NLL, exact adapter restore."""
    plan, directory, report = _tr_begin(runtime, cfg, "sft")
    optimizer, best_snapshot = None, None
    try:
        train_examples, rejected = prepare_training_examples(runtime, train_rows, plan)
        dev_examples, rejected_dev = prepare_training_examples(runtime, dev_rows, plan)
        _tr_write(directory / "data_admission.json", {
            "train_kept": [{"task_id": x["task_id"], "tokens": len(x["input_ids"]), "supervised_tokens": x["supervised_token_count"], "source_kind": x["source_kind"]} for x in train_examples],
            "train_rejected": rejected, "dev_rejected": rejected_dev,
            "dev_kept": [{"task_id": x["task_id"], "tokens": len(x["input_ids"])} for x in dev_examples],
            "truncation": "none", "max_sequence_length": plan.max_sequence_length,
        })
        report["data"] = {"train_kept": len(train_examples), "train_rejected": len(rejected), "dev_kept": len(dev_examples), "dev_rejected": len(rejected_dev)}
        if not train_examples:
            report["status"] = "stopped_deadline" if _tr_stopped(runtime) else "blocked_no_complete_training_examples"
            return _tr_finish(runtime, report)
        if not dev_examples:
            raise RuntimeError("No complete independent dev examples; refusing unmeasured SFT.")
        if {x["task_id"] for x in train_examples}.intersection(x["task_id"] for x in dev_examples):
            raise RuntimeError("Train/dev task IDs overlap.")
        _tr_mode(runtime, True)
        _tr_attention_dropout_guard(runtime["model"])
        parameters = _tr_parameters(runtime["model"])
        report["trainable_parameter_elements"] = sum(p.numel() for p in parameters)
        engine = ChunkedPolicyLogprobs(runtime, plan.head_chunk_tokens)
        report["logprob_engine"] = engine.metadata
        engine.verify_native(train_examples[0], plan.native_parity_tolerance)
        initial_dev = _tr_dev_loss(runtime, engine, dev_examples, plan.dev_loss_samples)
        report["dev_history"] = [{"step": 0, **initial_dev}]
        best_loss, best_step = initial_dev.get("mean_nll"), 0
        if best_loss is None:
            report["status"] = "stopped_deadline"
            return _tr_finish(runtime, report)
        if plan.restore_best:
            best_snapshot = _tr_snapshot(runtime["model"])
        total = min(plan.max_steps, plan.epochs * math.ceil(len(train_examples) / plan.gradient_accumulation_steps))
        optimizer = _tr_optimizer(parameters, plan, plan.learning_rate)
        optimizer.zero_grad(set_to_none=True)
        attempts, trained_tokens, stop = 0, 0, False
        for epoch in range(plan.epochs):
            order = list(range(len(train_examples)))
            random.Random(plan.seed + epoch).shuffle(order)
            for start in range(0, len(order), plan.gradient_accumulation_steps):
                if attempts >= total or _tr_stopped(runtime):
                    stop = True
                    break
                group = [train_examples[i] for i in order[start:start + plan.gradient_accumulation_steps]]
                denominator = sum(x["supervised_token_count"] for x in group)
                step_nll = 0.0
                lr = _tr_lr(attempts + 1, total, plan.learning_rate, plan.warmup_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                _tr_mode(runtime, True)
                for example in group:
                    if _tr_stopped(runtime):
                        optimizer.zero_grad(set_to_none=True)
                        stop = True
                        break
                    logps = engine.for_labels(example, True)
                    step_nll -= float(logps.detach().sum().item())
                    loss = -logps.sum() / denominator
                    loss.backward()
                    del loss, logps
                if stop:
                    break
                update = _tr_gradient_step(runtime, optimizer, parameters, plan.max_grad_norm)
                attempts += 1
                trained_tokens += denominator
                report["metrics"]["optimizer_updates"] += int(update["updated"])
                event = {"event": "sft_step", "step": attempts, "epoch": epoch + 1,
                         "mean_nll": step_nll / denominator, "supervised_tokens": denominator,
                         "learning_rate": lr, "task_ids": [x["task_id"] for x in group], **update}
                _tr_log(directory, event)
                print(f"[SFT {attempts}/{total}] nll={event['mean_nll']:.4f} tokens={denominator} grad={update['grad_norm']:.4g}", flush=True)
                if attempts == total or (plan.eval_every_steps > 0 and attempts % plan.eval_every_steps == 0):
                    dev = _tr_dev_loss(runtime, engine, dev_examples, plan.dev_loss_samples)
                    report["dev_history"].append({"step": attempts, **dev})
                    _tr_log(directory, {"event": "dev_loss", "step": attempts, **dev})
                    value = dev.get("mean_nll")
                    if value is not None and value < best_loss:
                        best_loss, best_step = value, attempts
                        if plan.restore_best:
                            best_snapshot = _tr_snapshot(runtime["model"])
                report["metrics"].update(attempted_steps=attempts, supervised_token_presentations=trained_tokens)
                if plan.save_every_steps > 0 and attempts % plan.save_every_steps == 0:
                    _tr_checkpoint(runtime, directory, f"checkpoint_{attempts:05d}", report)
                _tr_write(report["manifest_path"], report)
            if stop:
                break
        if attempts and report["dev_history"][-1]["step"] != attempts and not _tr_stopped(runtime):
            dev = _tr_dev_loss(runtime, engine, dev_examples, plan.dev_loss_samples)
            report["dev_history"].append({"step": attempts, **dev})
            if dev.get("mean_nll") is not None and dev["mean_nll"] < best_loss:
                best_loss, best_step = dev["mean_nll"], attempts
                if plan.restore_best:
                    best_snapshot = _tr_snapshot(runtime["model"])
        if best_snapshot is not None and plan.restore_best:
            _tr_restore(runtime["model"], best_snapshot)
            runtime["policy_version"] = int(runtime.get("policy_version", 0)) + 1
            report["restored_best"] = {"criterion": "held-out token-weighted final-response NLL", "step": best_step, "mean_nll": best_loss}
        report["metrics"].update(attempted_steps=attempts, supervised_token_presentations=trained_tokens,
                                  best_dev_nll=best_loss, best_dev_step=best_step)
        report["selected_checkpoint"] = _tr_checkpoint(runtime, directory, "selected_adapter", report)
        report["development_execution"] = evaluate_training_development(runtime, dev_rows, plan.dev_generation_samples, "sft_dev", plan) if not _tr_stopped(runtime) else {"status": "deadline"}
        report["status"] = "stopped_deadline" if _tr_stopped(runtime) else "completed" if report["metrics"]["optimizer_updates"] else "completed_no_updates"
    except Exception as exc:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        _tr_failure(report, exc)
    finally:
        _tr_cleanup(runtime, report)
    return _tr_finish(runtime, report)


def run_grpo(runtime, train_tasks, dev_tasks, cfg=None):
    """Original per-sequence-mean clipped GRPO with optional frozen-base KL.

    Exact sampled IDs and pre-update old logprobs are retained. All members of
    one group backpropagate before a step; repeated updates reuse old logprobs.
    """
    plan, directory, report = _tr_begin(runtime, cfg, "grpo")
    report["algorithm"] = {"name": "clipped GRPO", "normalization": "mean of per-sequence token means",
        "advantage_std": "within-prompt population std plus epsilon", "kl_beta": plan.rl_beta,
        "reference": "frozen pretrained base" if plan.rl_beta else "none (beta=0)",
        "sampling": "shared raw full-softmax RL_PROFILE, no TTC logit transformations"}
    report["metrics"].update(groups_attempted=0, groups_with_signal=0, zero_variance_groups=0, invalid_groups=0)
    optimizer = None
    try:
        import torch
        if not train_tasks:
            raise RuntimeError("No GRPO training prompts.")
        if {_tr_task_id(x) for x in train_tasks}.intersection(_tr_task_id(x) for x in dev_tasks):
            raise RuntimeError("Train/dev task IDs overlap.")
        _tr_mode(runtime, True)
        _tr_attention_dropout_guard(runtime["model"])
        parameters = _tr_parameters(runtime["model"])
        engine = ChunkedPolicyLogprobs(runtime, plan.head_chunk_tokens)
        report["logprob_engine"] = engine.metadata
        optimizer = _tr_optimizer(parameters, plan, plan.rl_learning_rate)
        for group_index in range(plan.rl_groups):
            if _tr_stopped(runtime):
                break
            task = train_tasks[group_index % len(train_tasks)]
            group_version = runtime.get("policy_version", 0)
            record = {"group_index": group_index, "task_id": _tr_task_id(task, group_index),
                      "policy_version": group_version, "samples": [], "status": "collecting"}
            report["metrics"]["groups_attempted"] += 1
            policy_computation_started = False
            try:
                for i in range(plan.rl_group_size):
                    if _tr_stopped(runtime):
                        raise TimeoutError("Deadline during rollout collection.")
                    _tr_mode(runtime, False)
                    generation = _tr_generate(runtime,task,"grpo",
                        seed=plan.seed + 10000 + group_index * plan.rl_group_size + i,
                        max_new_tokens=plan.rl_max_new_tokens, profile=_tr_profile(runtime),
                        candidate_id=f"grpo_{group_index:04d}_{i}")
                    prompt_ids, completion_ids = validate_rl_generation(generation, plan.max_sequence_length)
                    if record["samples"] and prompt_ids != record["samples"][0]["generation"]["prompt_ids"]:
                        raise ValueError("Within-group conditioning prompts differ.")
                    score = runtime["score"](task, generation, "grpo")
                    item = {"generation": generation, "score": score,
                            "prompt_sha256": _tr_hash_ids(prompt_ids), "completion_sha256": _tr_hash_ids(completion_ids)}
                    record["samples"].append(item)
                    if score.get("valid") is not True or not isinstance(score.get("reward"), (int, float)) or not math.isfinite(score["reward"]):
                        raise ValueError("Invalid evaluation is an unknown reward, not a zero reward.")
                if runtime.get("policy_version", 0) != group_version:
                    raise RuntimeError("Policy changed during rollout collection.")
                relative = group_relative_advantages([x["score"]["reward"] for x in record["samples"]], plan.rl_variance_epsilon)
                record["relative_rewards"] = relative
                if not relative["has_signal"]:
                    record["status"] = "skipped_zero_reward_variance"
                    report["metrics"]["zero_variance_groups"] += 1
                    _tr_write(directory / f"group_{group_index:04d}.json", record)
                    _tr_log(directory, {"event": "grpo_group_skipped", "group_index": group_index,
                        "reason": record["status"], "rewards": [x["score"]["reward"] for x in record["samples"]]})
                    continue
                report["metrics"]["groups_with_signal"] += 1
                policy_computation_started = True
                _tr_mode(runtime, True)
                first = record["samples"][0]["generation"]
                if not engine.verified:
                    report["logprob_engine"] = engine.verify_native({"input_ids": first["prompt_ids"] + first["completion_ids"]}, plan.native_parity_tolerance)
                    _tr_mode(runtime, True)
                old_logps, reference_logps = [], []
                for item in record["samples"]:
                    if _tr_stopped(runtime):
                        raise TimeoutError("Deadline before policy logprob capture.")
                    generation = item["generation"]
                    old = engine.for_sample(generation["prompt_ids"], generation["completion_ids"], False).detach().cpu()
                    old_logps.append(old)
                    item["old_policy_logprobs"] = old.tolist()
                    if plan.rl_beta:
                        with _tr_reference(runtime):
                            ref = engine.for_sample(generation["prompt_ids"], generation["completion_ids"], False).detach().cpu()
                        reference_logps.append(ref)
                        item["reference_logprobs"] = ref.tolist()
                record["updates"] = []
                for iteration in range(plan.rl_updates_per_group):
                    if _tr_stopped(runtime):
                        record["status"] = "stopped_deadline"
                        break
                    _tr_mode(runtime, True)
                    optimizer.zero_grad(set_to_none=True)
                    total_loss, clipped, token_count, mean_kl, interrupted = 0.0, 0, 0, 0.0, False
                    for i, item in enumerate(record["samples"]):
                        if _tr_stopped(runtime):
                            optimizer.zero_grad(set_to_none=True)
                            interrupted = True
                            break
                        generation = item["generation"]
                        current = engine.for_sample(generation["prompt_ids"], generation["completion_ids"], True)
                        ratios = torch.exp(current - old_logps[i].to(current.device))
                        if not torch.isfinite(ratios).all():
                            raise RuntimeError("Non-finite policy ratio; update aborted.")
                        advantage = relative["advantages"][i]
                        surrogate = torch.minimum(ratios * advantage,
                            ratios.clamp(1 - plan.rl_clip_epsilon, 1 + plan.rl_clip_epsilon) * advantage)
                        if plan.rl_beta:
                            delta = reference_logps[i].to(current.device) - current
                            kl = torch.exp(delta) - delta - 1
                            if not torch.isfinite(kl).all():
                                raise RuntimeError("Non-finite KL; update aborted.")
                            loss = (-surrogate + plan.rl_beta * kl).mean() / plan.rl_group_size
                            mean_kl += float(kl.detach().mean().item()) / plan.rl_group_size
                        else:
                            loss = -surrogate.mean() / plan.rl_group_size
                        total_loss += float(loss.detach().item())
                        clipped += int(((ratios.detach() < 1 - plan.rl_clip_epsilon) | (ratios.detach() > 1 + plan.rl_clip_epsilon)).sum().item())
                        token_count += current.numel()
                        loss.backward()
                        del current, ratios, surrogate, loss
                    if interrupted:
                        record["status"] = "stopped_deadline"
                        break
                    update = _tr_gradient_step(runtime, optimizer, parameters, plan.max_grad_norm)
                    report["metrics"]["optimizer_updates"] += int(update["updated"])
                    update.update(iteration=iteration, loss=total_loss, clip_fraction=clipped / max(1, token_count), mean_kl=mean_kl if plan.rl_beta else None)
                    record["updates"].append(update)
                    _tr_log(directory, {"event": "grpo_update", "group_index": group_index,
                                       "reward_mean": relative["mean"], "reward_std": relative["std"], **update})
                    print(f"[GRPO {group_index+1}/{plan.rl_groups}] reward={relative['mean']:.3f} std={relative['std']:.3f} grad={update['grad_norm']:.4g}", flush=True)
                    if update["updated"] and report["metrics"]["optimizer_updates"] % max(1,min(plan.save_every_steps,4)) == 0:
                        _tr_checkpoint(runtime,directory,f"checkpoint_{report['metrics']['optimizer_updates']:05d}",report)
                if record["status"] != "stopped_deadline":
                    record["status"] = "updated" if any(x["updated"] for x in record["updates"]) else "no_gradient_update"
            except Exception as exc:
                optimizer.zero_grad(set_to_none=True)
                record["status"] = "stopped_deadline" if isinstance(exc, TimeoutError) else "skipped_invalid_group"
                record["error"] = f"{type(exc).__name__}: {exc}"
                report["metrics"]["invalid_groups"] += 1
                fatal_policy_error = bool(runtime.get("persistence_failed")) or (policy_computation_started and not isinstance(exc, TimeoutError))
                if fatal_policy_error or "out of memory" in str(exc).lower():
                    _tr_write(directory / f"group_{group_index:04d}.json", record)
                    raise
            _tr_write(directory / f"group_{group_index:04d}.json", record)
            _tr_write(report["manifest_path"], report)
        report["selected_checkpoint"] = _tr_checkpoint(runtime, directory, "final_adapter", report)
        report["development_execution"] = evaluate_training_development(runtime, dev_tasks, plan.dev_generation_samples, "grpo_dev", plan) if not _tr_stopped(runtime) else {"status": "deadline"}
        report["status"] = "stopped_deadline" if _tr_stopped(runtime) else "completed" if report["metrics"]["optimizer_updates"] else "completed_no_updates"
        if (report["status"] == "completed_no_updates" and report["metrics"]["groups_attempted"] > 0
                and report["metrics"]["invalid_groups"] == report["metrics"]["groups_attempted"]):
            report["status"] = "blocked_no_valid_reward_groups"
    except Exception as exc:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        _tr_failure(report, exc)
    finally:
        _tr_cleanup(runtime, report)
    return _tr_finish(runtime, report)


def dpo_scalar_objective(chosen_logp, rejected_logp, reference_chosen, reference_rejected, beta):
    """DPO loss and exact derivatives with respect to sequence logprob sums."""
    margin = beta * ((chosen_logp - rejected_logp) - (reference_chosen - reference_rejected))
    if not math.isfinite(margin):
        raise ValueError("Non-finite DPO margin.")
    loss = max(0.0, -margin) + math.log1p(math.exp(-abs(margin)))
    sigmoid_negative = math.exp(-margin) / (1 + math.exp(-margin)) if margin >= 0 else 1 / (1 + math.exp(margin))
    derivative = beta * sigmoid_negative
    return {"loss": loss, "margin": margin, "chosen_derivative": -derivative, "rejected_derivative": derivative}


def validate_dpo_recomputation(errors, beta, tolerance=0.001):
    """Bound the absolute preference-margin error, independent of sequence length."""
    if not errors or beta <= 0 or tolerance <= 0 or any(not math.isfinite(x) or x < 0 for x in errors):
        raise ValueError("DPO recomputation requires finite nonnegative branch errors and positive beta/tolerance.")
    bound = beta * math.fsum(errors)
    if not math.isfinite(bound) or bound > tolerance:
        raise RuntimeError(f"DPO gradient/no-grad recomputation changes preference margin by up to {bound:.8g}; tolerance {tolerance:.8g}. No optimizer update allowed.")
    return bound


def run_dpo(runtime, pairs, cfg=None):
    """Real-pair DPO vs frozen base; exact two-pass chain-rule gradients.

    Compute the scalar margin no-grad, then recompute/backpropagate each branch
    separately before updating. This avoids two simultaneous backbone graphs.
    """
    plan, directory, report = _tr_begin(runtime, cfg, "dpo")
    report["algorithm"] = {"name": "DPO", "reference": "frozen pretrained base",
        "sequence_logprob": "sum including genuine stop tokens", "beta": plan.dpo_beta,
        "sequence_reduction_dtype": "float64",
        "gradient_method": "two-pass scalar chain rule, one sequence graph at a time; bounded numerical recomputation error",
        "recomputation_margin_error_tolerance": plan.dpo_recompute_margin_tolerance}
    optimizer = None
    try:
        accepted, rejected_pairs = [], []
        for i, pair in enumerate(pairs[:plan.dpo_max_pairs]):
            if _tr_stopped(runtime):
                break
            try:
                chosen, rejected = validate_preference_pair(pair, plan.max_sequence_length, plan.dpo_min_reward_margin)
                accepted.append((pair, chosen, rejected))
            except Exception as exc:
                rejected_pairs.append({"pair_index": i, "reason": str(exc)})
        report["data"] = {"accepted_pairs": len(accepted), "rejected_pairs": rejected_pairs}
        if not accepted:
            report["status"] = "stopped_deadline" if _tr_stopped(runtime) else "skipped_no_valid_preference_pairs"
            return _tr_finish(runtime, report)
        _tr_mode(runtime, True)
        _tr_attention_dropout_guard(runtime["model"])
        parameters = _tr_parameters(runtime["model"])
        engine = ChunkedPolicyLogprobs(runtime, plan.head_chunk_tokens)
        report["logprob_engine"] = engine.metadata
        first = accepted[0][1]
        engine.verify_native({"input_ids": first["prompt_ids"] + first["completion_ids"]}, plan.native_parity_tolerance)
        _tr_mode(runtime, True)
        optimizer = _tr_optimizer(parameters, plan, plan.dpo_learning_rate)
        references = {}
        _tr_write(directory / "validated_pairs.json", [x[0] for x in accepted])
        for epoch in range(plan.dpo_epochs):
            if _tr_stopped(runtime):
                break
            for i, (pair, chosen, rejected) in enumerate(accepted):
                if _tr_stopped(runtime):
                    break
                _tr_mode(runtime, True)
                if i not in references:
                    with _tr_reference(runtime):
                        ref_chosen = float(engine.for_sample(chosen["prompt_ids"], chosen["completion_ids"], False).double().sum().item())
                        ref_rejected = float(engine.for_sample(rejected["prompt_ids"], rejected["completion_ids"], False).double().sum().item())
                    references[i] = (ref_chosen, ref_rejected)
                ref_chosen, ref_rejected = references[i]
                pi_chosen = float(engine.for_sample(chosen["prompt_ids"], chosen["completion_ids"], False).double().sum().item())
                pi_rejected = float(engine.for_sample(rejected["prompt_ids"], rejected["completion_ids"], False).double().sum().item())
                scalar = dpo_scalar_objective(pi_chosen, pi_rejected, ref_chosen, ref_rejected, plan.dpo_beta)
                optimizer.zero_grad(set_to_none=True)
                errors, interrupted = [], False
                for generation, coefficient, expected in (
                    (chosen, scalar["chosen_derivative"], pi_chosen),
                    (rejected, scalar["rejected_derivative"], pi_rejected),
                ):
                    if _tr_stopped(runtime):
                        optimizer.zero_grad(set_to_none=True)
                        interrupted = True
                        break
                    logps = engine.for_sample(generation["prompt_ids"], generation["completion_ids"], True)
                    sequence_logp = logps.double().sum()
                    error = abs(float(sequence_logp.detach().item()) - expected)
                    errors.append(error)
                    recompute_bound = validate_dpo_recomputation(errors, plan.dpo_beta, plan.dpo_recompute_margin_tolerance)
                    (coefficient * sequence_logp).backward()
                    del logps, sequence_logp
                if interrupted:
                    break
                update = _tr_gradient_step(runtime, optimizer, parameters, plan.max_grad_norm)
                report["metrics"]["optimizer_updates"] += int(update["updated"])
                event = {"event": "dpo_step", "epoch": epoch + 1, "pair_index": i,
                    "task_id": pair.get("task_id"), "true_dpo_loss": scalar["loss"], "preference_margin": scalar["margin"],
                    "reference_chosen_logprob_sum": ref_chosen, "reference_rejected_logprob_sum": ref_rejected,
                    "chosen_logprob_sum": pi_chosen, "rejected_logprob_sum": pi_rejected,
                    "recomputation_abs_errors": errors, "recomputation_margin_error_bound": recompute_bound,
                    "prompt_sha256": _tr_hash_ids(chosen["prompt_ids"]),
                    "chosen_sha256": _tr_hash_ids(chosen["completion_ids"]), "rejected_sha256": _tr_hash_ids(rejected["completion_ids"]), **update}
                _tr_log(directory, event)
                print(f"[DPO {epoch+1}:{i+1}/{len(accepted)}] loss={scalar['loss']:.4f} margin={scalar['margin']:.4f} grad={update['grad_norm']:.4g}", flush=True)
                if update["updated"] and report["metrics"]["optimizer_updates"] % max(1,min(plan.save_every_steps,4)) == 0:
                    _tr_checkpoint(runtime,directory,f"checkpoint_{report['metrics']['optimizer_updates']:05d}",report)
                _tr_write(report["manifest_path"], report)
        report["selected_checkpoint"] = _tr_checkpoint(runtime, directory, "final_adapter", report)
        report["status"] = "stopped_deadline" if _tr_stopped(runtime) else "completed" if report["metrics"]["optimizer_updates"] else "completed_no_updates"
    except Exception as exc:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        _tr_failure(report, exc)
    finally:
        _tr_cleanup(runtime, report)
    return _tr_finish(runtime, report)
