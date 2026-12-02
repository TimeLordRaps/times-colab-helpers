"""Reversible, persistent learner studies after the unchanged V5.1.1 baseline.

All writes belong to gradient_studies/<protocol_hash>. Temporary updates are
conditional on recorded weights, optimizer and RNG, and are not universal data
quality labels. The separate evaluator owns VLM loading and rendered judgments.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import v5_student as student
from v5_campaign import VerifiedArtifacts

SCHEMA = "rl43d-v5.1.1-gradient-student.v1"
LOSS_SCHEMA = "rl43d-v5.1.1-gradient-loss.v1"
CHECKPOINT_SCHEMA = "rl43d-v5.1.1-gradient-checkpoint.v1"


class IncompleteBudget(RuntimeError):
    """A safe boundary was reached before the session reserve was consumed."""


class InvalidMeasurement(RuntimeError):
    """A complete fixed-cohort measurement cannot receive a numeric score."""


def clone_tree(value, torch):
    """Clone optimizer/RNG trees: state_dict() alone aliases live tensors."""
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value, dict): return {key: clone_tree(item, torch) for key, item in value.items()}
    if isinstance(value, tuple): return tuple(clone_tree(item, torch) for item in value)
    if isinstance(value, list): return [clone_tree(item, torch) for item in value]
    return copy.deepcopy(value)


def tree_digest(value, torch):
    """Hash exact tensor bytes independent of device, preserving value types."""
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0" + str(tensor.dtype).encode() + b"\0")
            digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key); visit(item[key])
            digest.update(b"enddict\0")
        elif isinstance(item, (tuple, list)):
            digest.update(("tuple" if isinstance(item, tuple) else "list").encode() + b"\0")
            for part in item: visit(part)
            digest.update(b"endsequence\0")
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(type(item).__name__.encode() + b"\0")
            digest.update(json.dumps(item, ensure_ascii=False, allow_nan=False).encode() + b"\0")
        else:
            name = str(item)
            if name.startswith("torch.") and " at 0x" not in name:
                digest.update(type(item).__name__.encode() + b"\0" + name.encode() + b"\0")
            else: raise TypeError("Unsupported state value in exact digest: " + type(item).__name__)
    visit(value)
    return digest.hexdigest()


def capture_state(model, optimizer, torch, *, step=0):
    state = {
        "parameters": {name: value.detach().cpu().clone()
                       for name, value in model.named_parameters() if value.requires_grad},
        "buffers": {name: value.detach().cpu().clone() for name, value in model.named_buffers()},
        "optimizer": clone_tree(optimizer.state_dict(), torch),
        "optimizer_flags": {name: copy.deepcopy(getattr(optimizer, name))
                            for name in ("initialized", "_step_count") if hasattr(optimizer, name)},
        "rng": clone_tree(student._capture_rng(torch), torch),
        "training": bool(model.training), "step": int(step),
    }
    if not state["parameters"]: raise RuntimeError("Snapshot requires trainable learner parameters.")
    state["parameter_sha256"] = tree_digest(state["parameters"], torch)
    state["identity"] = tree_digest(state, torch)
    return state


def restore_state(model, optimizer, torch, state, *, verify=True):
    if state.get("identity") != tree_digest({key: value for key, value in state.items() if key != "identity"}, torch):
        raise RuntimeError("In-memory learner snapshot changed after capture.")
    current = {name: value for name, value in model.named_parameters() if value.requires_grad}
    buffers = dict(model.named_buffers())
    if set(current) != set(state["parameters"]) or set(buffers) != set(state["buffers"]):
        raise RuntimeError("Learner parameter/buffer names changed across rollback.")
    with torch.no_grad():
        for names, saved in ((current, state["parameters"]), (buffers, state["buffers"])):
            for name, old in saved.items():
                value = names[name]
                if tuple(value.shape) != tuple(old.shape) or value.dtype != old.dtype:
                    raise RuntimeError("Learner tensor shape/dtype changed: " + name)
                value.copy_(old.to(device=value.device, dtype=value.dtype))
    optimizer.load_state_dict(clone_tree(state["optimizer"], torch))
    for name in ("initialized", "_step_count"):
        if name in state["optimizer_flags"]: setattr(optimizer, name, copy.deepcopy(state["optimizer_flags"][name]))
        elif hasattr(optimizer, name): delattr(optimizer, name)
    optimizer.zero_grad(set_to_none=True)
    student._restore_rng(torch, clone_tree(state["rng"], torch))
    model.train(state["training"])
    if verify and capture_state(model, optimizer, torch, step=state["step"])["identity"] != state["identity"]:
        raise RuntimeError("Rollback failed exact parameters/optimizer/RNG/mode verification.")
    return int(state["step"])


@contextmanager
def temporary_state(model, optimizer, torch, state):
    """Always roll back, including exceptions halfway through an Adam update."""
    restore_state(model, optimizer, torch, state)
    try: yield
    finally: restore_state(model, optimizer, torch, state)


def strict_gradient_window(examples, engine, optimizer, model, torch, cfg, *, step, total_steps):
    """One token-weighted clipped Adam window; never silently drop OOM rows."""
    examples = list(examples)
    if not examples: raise ValueError("An optimizer window needs complete examples.")
    tokens = sum(int(example["supervised_token_count"]) for example in examples)
    if tokens <= 0 or any(int(row["supervised_token_count"]) <= 0 for row in examples):
        raise InvalidMeasurement("Window has no complete supervised token cohort.")
    lr = float(student.learning_rate(step, total_steps, cfg))
    if not math.isfinite(lr) or lr <= 0: raise RuntimeError("Ephemeral update learning rate must be positive.")
    for group in optimizer.param_groups: group["lr"] = lr
    parameters = [value for value in model.parameters() if value.requires_grad]
    model.train(); optimizer.zero_grad(set_to_none=True)
    nll_sum = 0.; started = time.monotonic()
    try:
        for example in examples:
            logps = engine.for_labels(example, True)
            if int(logps.numel()) != int(example["supervised_token_count"]):
                raise InvalidMeasurement("Supervised token count changed during update.")
            contribution = -logps.sum(); value = float(contribution.detach().item())
            if not math.isfinite(value): raise InvalidMeasurement("Nonfinite complete-window loss.")
            nll_sum += value; (contribution / tokens).backward()
            del contribution, logps
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg["max_grad_norm"]).item())
        if not math.isfinite(norm) or norm <= 0: raise InvalidMeasurement("Invalid pre-clipping gradient norm.")
        optimizer.step()
        if any(not bool(torch.isfinite(value).all().item()) for value in parameters):
            raise InvalidMeasurement("Nonfinite trainable weights after optimizer step.")
        return {"updated": True, "task_ids": [row["task_id"] for row in examples], "tokens": tokens,
            "nll_sum": nll_sum, "own_loss_before": nll_sum / tokens, "gradient_norm_before_clip": norm,
            "learning_rate": lr, "step": int(step), "elapsed_seconds": time.monotonic() - started,
            "whole_examples": True, "dropped_examples": [], "truncated": False,
            "sequence_tokens": [len(row["input_ids"]) for row in examples],
            "maximum_successfully_trained_sequence_tokens": max(len(row["input_ids"]) for row in examples)}
    finally: optimizer.zero_grad(set_to_none=True)


def candidate_windows(remaining_ids, utility_rows, *, width=4, expansions=4):
    """Bounded proposals; every proposal is evaluated at its actual parent."""
    scores = {str(row["task_id"]): float(row["before_loss"]) - float(row["after_loss"])
              for row in utility_rows if row.get("status") == "ok"}
    ranked = sorted(remaining_ids, key=lambda ident: (-scores.get(ident, -math.inf), ident))
    return [ranked[index:index + width] for index in range(0, min(len(ranked), width * expansions), width)]


class _Study:
    def __init__(self, cfg, output, store, manifest):
        from v5_gradient_protocol import validate_manifest
        validate_manifest(manifest)
        self.cfg = student.resolve_config(cfg)
        self.output = Path(output).resolve(); self.store = store
        self.manifest = copy.deepcopy(manifest); self.key = str(manifest["protocol_hash"])
        if re.fullmatch(r"[0-9a-f]{64}", self.key) is None:
            raise RuntimeError("Study requires an immutable SHA-256 protocol identity.")
        expected = "gradient_studies/" + self.key
        if manifest.get("study_dir") != expected: raise RuntimeError("Study paths leave owned namespace.")
        self.directory = student._within(self.output, expected); self.directory.mkdir(parents=True, exist_ok=True)
        self.settings = manifest["definition"]["settings"]; self.records = manifest["task_records"]
        if not isinstance(self.records, dict): raise RuntimeError("Task records must map exact IDs to full rows.")
        if manifest["definition"]["parent_campaign_hash"] != self.cfg["campaign_hash"]:
            raise RuntimeError("Study belongs to a different parent campaign.")
        declared = manifest["definition"]["student"]
        settings_map = {"learning_rate": "sft_learning_rate", "sft_min_learning_rate": "sft_min_learning_rate",
            "warmup_ratio": "warmup_ratio", "head_chunk_tokens": "head_chunk_tokens",
            "native_parity_tolerance": "native_parity_tolerance", "weight_decay": "weight_decay",
            "max_grad_norm": "max_grad_norm", "optimizer": "optimizer", "lora_r": "lora_r",
            "lora_alpha": "lora_alpha", "gradient_accumulation_steps": "gradient_accumulation_steps",
            "max_seq_length": "max_seq_length", "max_training_sequence_tokens": "max_training_sequence_tokens"}
        if any(declared.get(name) != self.cfg[key] for name, key in settings_map.items()):
            raise RuntimeError("Actual learner/optimizer/LR configuration differs from the preregistered study.")
        self.reader = VerifiedArtifacts(store, self.output)
        if self.state.get("student_schema") not in (None, SCHEMA):
            raise RuntimeError("Gradient learner schema changed during resume.")

    @property
    def state(self): return self.store.state.get("gradient_studies", {}).get(self.key, {})

    def relative(self, path):
        relative = student._relative(self.output, path)
        if not relative.startswith(self.manifest["study_dir"] + "/"):
            raise RuntimeError("Gradient worker attempted to publish outside its namespace.")
        return relative

    def save(self, paths=(), updates=None, label="progress"):
        for path in paths: self.relative(path)
        return student.verified_receipt(self.store.save(paths, {"gradient_studies": {
            self.key: {"student_schema": SCHEMA, **(updates or {})}}}, "gradient study " + label))

    def json_record(self, path, record, updates=None, label="record"):
        student.write_json(path, record); self.save([path], updates, label)
        return {"path": self.relative(path), "sha256": student.file_sha256(path)}

    def report(self, phase, status, **values):
        report = {"schema": SCHEMA, "protocol_hash": self.key, "phase": phase, "status": status,
            "session_id": self.cfg.get("session_id"), "full_examples_without_truncation": True,
            "context_configured": 262144, "selection_uses_confirmation_test": False, **values}
        path = self.directory / "reports" / (phase + ".json"); student.write_json(path, report)
        self.save([path], {"student_phases": {phase: {"status": status, "path": self.relative(path),
            "sha256": student.file_sha256(path)}}}, phase + " report " + status)
        return report

    def allow(self, seconds=60):
        if not student._time_available(self.cfg, max(60., float(seconds))):
            raise IncompleteBudget("Session reserve reached at a verified study boundary.")

    def task_rows(self, ids):
        if len(ids) != len(set(ids)): raise RuntimeError("Duplicate IDs in a preregistered cohort.")
        return [copy.deepcopy(self.records[ident]) for ident in ids]


def _write_adapter(path, runner):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    for value in getattr(runner.model, "peft_config", {}).values():
        value.base_model_name_or_path = student.BASE_MODEL; value.revision = student.BASE_REVISION
    runner.model.save_pretrained(str(path), safe_serialization=True)
    return student._adapter_digest(path)


def _read_adapter(path, runner):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    values = {}
    for file in sorted(Path(path).glob("adapter*.safetensors")):
        chunk = load_file(str(file), device="cpu")
        if set(values).intersection(chunk): raise RuntimeError("Duplicate adapter tensor keys.")
        values.update(chunk)
    if not values: raise RuntimeError("Persisted adapter has no tensor data.")
    set_peft_model_state_dict(runner.model, values, adapter_name="default")


def _save_checkpoint(study, runner, relative, *, kind, seed, step, order=(), tokens=0, metadata=None):
    """One verified transaction binds adapter, Adam/RNG payload and descriptor."""
    folder = study.directory / relative
    state = capture_state(runner.model, runner.optimizer, runner.torch, step=step)
    adapter = folder / "adapter"; adapter_digest = _write_adapter(adapter, runner)
    # Adapter safetensors contain trainable tensors; do not duplicate them in PT.
    payload = {key: value for key, value in state.items() if key != "parameters"}
    payload.update(schema=CHECKPOINT_SCHEMA, protocol_hash=study.key, seed=int(seed))
    payload_path = folder / "optimizer_rng.pt"; payload_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = payload_path.with_suffix(".tmp"); runner.torch.save(payload, temporary); temporary.replace(payload_path)
    descriptor = {"schema": CHECKPOINT_SCHEMA, "protocol_hash": study.key, "kind": kind,
        "seed": int(seed), "step": int(step), "training_steps": int(step),
        "adapter_path": study.relative(adapter), "adapter_sha256": adapter_digest,
        "state_path": study.relative(payload_path), "state_sha256": student.file_sha256(payload_path),
        "state_identity": state["identity"], "parameter_sha256": state["parameter_sha256"],
        "base_model": student.BASE_MODEL, "base_revision": student.BASE_REVISION,
        "order": list(order), "example_presentations": len(order), "tokens": int(tokens),
        "native_parity": runner.parity, **(metadata or {})}
    path = folder / "checkpoint.json"; student.write_json(path, descriptor)
    descriptor["descriptor_path"] = study.relative(path); descriptor["descriptor_sha256"] = student.file_sha256(path)
    receipt = study.save([folder], label="checkpoint " + kind + " seed " + str(seed) + " step " + str(step))
    descriptor["verified_commit"] = receipt.get("commit_sha")
    return descriptor


def _restore_checkpoint(study, runner, descriptor):
    if descriptor.get("protocol_hash") != study.key or descriptor.get("schema") != CHECKPOINT_SCHEMA:
        raise RuntimeError("Foreign gradient-study checkpoint cannot be restored.")
    if descriptor.get("base_revision") != student.BASE_REVISION: raise RuntimeError("Different checkpoint base revision.")
    record = study.reader.json(descriptor["descriptor_path"], expected_sha256=descriptor["descriptor_sha256"])
    ignored = {"descriptor_path", "descriptor_sha256", "verified_commit"}
    if any(record.get(key) != value for key, value in descriptor.items() if key not in ignored):
        raise RuntimeError("Checkpoint descriptor changed after verified commit.")
    root = student._within(study.output, descriptor["adapter_path"])
    study.reader.file(root / "adapter_config.json")
    for file in sorted(root.glob("adapter*.safetensors")): study.reader.file(file)
    if student._adapter_digest(root) != descriptor["adapter_sha256"]: raise RuntimeError("Checkpoint adapter digest changed.")
    payload_path = study.reader.file(descriptor["state_path"], expected_sha256=descriptor["state_sha256"])
    payload = runner.torch.load(payload_path, map_location="cpu", weights_only=True)
    if (payload.get("schema") != CHECKPOINT_SCHEMA or payload.get("protocol_hash") != study.key or
            payload.get("seed") != descriptor["seed"] or payload.get("identity") != descriptor["state_identity"]):
        raise RuntimeError("Optimizer/RNG payload belongs to different weights or seed.")
    _read_adapter(root, runner)
    parameters = {name: value.detach().cpu().clone() for name, value in runner.model.named_parameters() if value.requires_grad}
    if tree_digest(parameters, runner.torch) != descriptor["parameter_sha256"]:
        raise RuntimeError("PEFT restore did not reproduce exact trainable parameter bytes.")
    state = {key: value for key, value in payload.items() if key not in {"schema", "protocol_hash", "seed"}}
    state["parameters"] = parameters
    restore_state(runner.model, runner.optimizer, runner.torch, state)
    return state


class _Runner:
    def __init__(self, study, seed, task_ids):
        study.allow(180); self.study = study; self.cfg = {**study.cfg, "seed": int(seed)}; self.seed = int(seed)
        self.model = self.processor = self.tokenizer = self.torch = self.optimizer = self.engine = None
        initialization = study.state.get("initializations", {}).get(str(seed))
        if initialization is None:
            initialization = _checkpoint_from_file(study, study.directory / "initializations" / str(seed) / "checkpoint.json")
            if initialization is not None:
                if initialization.get("seed") != seed or initialization.get("step") != 0 or initialization.get("kind") != "same_seed_initialization":
                    raise RuntimeError("Unregistered initialization checkpoint has a different identity.")
                study.save(updates={"initializations": {str(seed): initialization}}, label="adopt verified initialization " + str(seed))
        adapter = student._within(study.output, initialization["adapter_path"]) if initialization else None
        try:
            self.model, self.processor, self.tokenizer, self.torch, self.fast = student._load_student(self.cfg, adapter, True)
            torch = self.torch; random.seed(seed); torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            try:
                import numpy as np
                np.random.seed(seed)
            except ImportError: pass
            rows = study.task_rows(list(dict.fromkeys(task_ids)))
            examples, rejected = student.encode_rows(rows, self.tokenizer, self.cfg)
            admission = {"schema": SCHEMA, "protocol_hash": study.key, "seed": seed,
                "admitted": [{"task_id": e["task_id"], "sequence_tokens": len(e["input_ids"]),
                    "supervised_tokens": e["supervised_token_count"], "messages_sha256": e["messages_sha256"]}
                    for e in examples], "rejected": rejected, "truncated": False}
            # Different phases admit additional rows; bind admission by cohort.
            cohort = student.json_sha256([row["task_id"] for row in examples])
            path = study.directory / "admission" / (str(seed) + "_" + cohort[:16] + ".json")
            study.json_record(path, admission, label="complete admission " + str(seed))
            if rejected or len(examples) != len(rows):
                raise RuntimeError("Preregistered examples failed complete admission; no replacement or truncation applied.")
            self.examples = {example["task_id"]: example for example in examples}
            from v4_training import ChunkedPolicyLogprobs, _tr_optimizer
            self.engine = ChunkedPolicyLogprobs({"model": self.model}, self.cfg["head_chunk_tokens"])
            rng = student._capture_rng(torch)
            self.parity = self.engine.verify_native(examples[0], self.cfg["native_parity_tolerance"])
            student._restore_rng(torch, rng)
            self.optimizer = _tr_optimizer([value for value in self.model.parameters() if value.requires_grad],
                SimpleNamespace(optimizer=self.cfg["optimizer"], weight_decay=self.cfg["weight_decay"]), self.cfg["sft_learning_rate"])
            if initialization: self.initial = _restore_checkpoint(study, self, initialization)
            else:
                initialization = _save_checkpoint(study, self, "initializations/" + str(seed),
                    kind="same_seed_initialization", seed=seed, step=0,
                    metadata={"selection_seed": study.settings["selection_seed"], "zero_updates": True})
                study.save(updates={"initializations": {str(seed): initialization}}, label="register initialization " + str(seed))
                self.initial = _restore_checkpoint(study, self, initialization)
            self.initialization = initialization
            self.runtime = {"torch_version": str(torch.__version__), "cuda_version": str(torch.version.cuda),
                "model_class": type(self.model).__name__, "head_chunk_tokens": self.cfg["head_chunk_tokens"],
                "cuda_device_capability": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None}
            for package in ("unsloth", "transformers", "peft", "bitsandbytes"):
                try: self.runtime[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError: self.runtime[package] = "unavailable"
            previous_runtime = study.state.get("learner_runtimes", {}).get(str(seed))
            if previous_runtime is not None and previous_runtime != self.runtime:
                raise RuntimeError("A seed's learner runtime changed; saved evidence is retained, but mixed-runtime probe rankings are refused.")
            if previous_runtime is None:
                study.save(updates={"learner_runtimes": {str(seed): self.runtime}}, label="register learner runtime " + str(seed))
        except BaseException: self.close(); raise

    def restore_initial(self): restore_state(self.model, self.optimizer, self.torch, self.initial)

    def close(self):
        torch = self.torch
        if torch is not None and self.model is not None: student._clear_memory(torch, self.model, self.optimizer)
        self.engine = self.optimizer = self.model = self.processor = self.tokenizer = None
        gc.collect()
        if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()


def _token_identity(example):
    return {"task_id": example["task_id"], "tokens_sha256": student.json_sha256({
        key: example[key] for key in ("input_ids", "labels", "supervised_token_count")}),
        "messages_sha256": example.get("messages_sha256")}


def _loss(study, runner, examples, *, panel, parameter_sha256=None):
    """Persist complete loss rows; incomplete cohorts never become numbers."""
    torch = runner.torch
    if parameter_sha256 is None:
        parameter_sha256 = tree_digest({name: value for name, value in runner.model.named_parameters()
                                       if value.requires_grad}, torch)
    contract = {"schema": LOSS_SCHEMA, "protocol_hash": study.key, "panel": panel,
        "parameter_sha256": parameter_sha256, "base_revision": student.BASE_REVISION,
        "buffers_sha256": tree_digest(dict(runner.model.named_buffers()), torch),
        "rows": [_token_identity(row) for row in examples], "runtime": runner.runtime,
        "source_hashes": study.manifest["definition"]["source_hashes"],
        "aggregation": "mean of per-task supervised-token-normalized NLL; pooled token NLL is diagnostic"}
    key = student.json_sha256(contract); folder = study.directory / "loss_cache" / key
    path = folder / "contract.json"; old = study.reader.json(path, required=False)
    if old is None: study.json_record(path, contract, label="loss identity " + key[:12])
    elif old != contract: raise RuntimeError("Loss cache differs from actual weights/tokens/runtime.")
    training = runner.model.training; rng = student._capture_rng(torch); rows = []
    runner.model.eval()
    try:
        for index, example in enumerate(examples):
            row_path = folder / (str(index).zfill(4) + ".json")
            record = study.reader.json(row_path, required=False)
            identity = {"schema": LOSS_SCHEMA, "contract_sha256": key, "row_index": index,
                        **contract["rows"][index]}
            if record is None:
                study.allow(max(60., float(study.state.get("last_loss_row_seconds", 0.)) * 1.3))
                started = time.monotonic(); logps = runner.engine.for_labels(example, False)
                count = int(logps.numel()); value = -float(logps.sum().item()); del logps
                if count != example["supervised_token_count"] or count <= 0 or not math.isfinite(value):
                    raise InvalidMeasurement("Complete loss row has invalid tokens/numeric evidence.")
                record = {**identity, "tokens": count, "nll_sum": value, "elapsed_seconds": time.monotonic() - started}
                study.json_record(row_path, record, {"last_loss_row_seconds": max(record["elapsed_seconds"],
                                  float(study.state.get("last_loss_row_seconds", 0.)))},
                                  "loss row " + key[:12] + " " + str(index + 1))
            if (any(record.get(name) != value for name, value in identity.items()) or
                    type(record.get("tokens")) is not int or record["tokens"] != example["supervised_token_count"] or
                    not isinstance(record.get("nll_sum"), (int, float)) or not math.isfinite(record["nll_sum"])):
                raise RuntimeError("Loss cache row failed exact identity/numeric verification.")
            rows.append(record)
        total = sum(row["tokens"] for row in rows)
        if not rows or total <= 0: raise InvalidMeasurement("Fixed loss panel cannot be empty.")
        return {"status": "ok", "nll": sum(row["nll_sum"] / row["tokens"] for row in rows) / len(rows),
            "token_weighted_nll": sum(row["nll_sum"] for row in rows) / total,
            "tokens": total, "examples": len(rows), "contract_sha256": key,
            "parameter_sha256": parameter_sha256, "row_losses": [
                {"task_id": row["task_id"], "nll": row["nll_sum"] / row["tokens"], "tokens": row["tokens"]} for row in rows]}
    finally:
        runner.model.train(training); student._restore_rng(torch, rng)


def _probe_ids(study): return list(study.manifest["candidate_ids"]) + list(study.manifest["control_ids"])
def _loss_ids(study): return list(study.manifest["panels"]["search_loss"]["task_ids"])


def _read_probe_rows(study):
    result = []; references = study.state.get("probe_rows", {}); expected = set(_probe_ids(study))
    if set(references) - expected: raise RuntimeError("Probe index contains a foreign candidate.")
    for ident in _probe_ids(study):
        reference = references.get(ident)
        if reference is None: continue
        value = study.reader.json(reference["path"], expected_sha256=reference["sha256"])
        if value.get("task_id") != ident or value.get("protocol_hash") != study.key:
            raise RuntimeError("Probe record does not match verified index.")
        result.append(value)
    return result


def _selection(study):
    from v5_gradient_protocol import select_gradient_top50
    rows = _read_probe_rows(study)
    selection = select_gradient_top50(study.manifest, rows, seed=study.settings["selection_seed"])
    path = study.directory / "selection.json"; previous = study.reader.json(path, required=False)
    if previous is not None and previous != selection: raise RuntimeError("Completed probe selection changed.")
    if previous is None:
        reference = study.json_record(path, selection, label="selected candidate subset")
        study.save(updates={"selection": reference}, label="register selected subset")
    return selection, rows


def _policy(descriptor, *, policy_id, arm, **metadata):
    return {**descriptor, "policy_id": policy_id, "arm": arm, "method": arm, "immutable_final": True, **metadata}


def _save_probe(study, record):
    path = study.directory / "probes" / (student.json_sha256(record["task_id"]) + ".json")
    student.write_json(path, record)
    reference = {"path": study.relative(path), "sha256": student.file_sha256(path)}
    study.save([path], {"probe_rows": {record["task_id"]: reference}}, "completed probe " + record["task_id"])


def run_probes(cfg, output, store, manifest):
    """Probe 500 candidates plus controls from one verified initialized learner."""
    study = _Study(cfg, output, store, manifest); seed = study.settings["selection_seed"]
    ids = _probe_ids(study); prior = {row["task_id"]: row for row in _read_probe_rows(study)}
    if len(prior) == len(ids) and study.state.get("probe_audits_materialized") is True:
        return study.report("probes", "completed", expected=len(ids), completed=len(prior),
                            resumed_complete=True, selection_seed=seed, compute=_probe_compute(study, list(prior.values())))
    runner = None
    try:
        runner = _Runner(study, seed, ids + _loss_ids(study)); dev = [runner.examples[i] for i in _loss_ids(study)]
        runner.restore_initial()
        base = _loss(study, runner, dev, panel="search_loss", parameter_sha256=runner.initial["parameter_sha256"])
        runner.restore_initial()
        sham = _loss(study, runner, dev, panel="independent_no_update_control", parameter_sha256=runner.initial["parameter_sha256"])
        noise = abs(base["nll"] - sham["nll"])
        study.json_record(study.directory / "no_update_control.json", {
            "schema": SCHEMA, "protocol_hash": study.key, "parameter_sha256": runner.initial["parameter_sha256"],
            "state_identity": runner.initial["identity"], "loss": base, "sham_loss": sham,
            "parameter_restoration_verified": True, "observed_no_update_mean_loss_difference": noise,
            "numeric_noise_repeated_independent_evaluations": True,
            "maximum_per_task_no_update_difference": max(abs(a["nll"] - b["nll"]) for a, b in zip(base["row_losses"], sham["row_losses"])),
        }, label="verified no-update control")
        for index, ident in enumerate(ids):
            if ident in prior:
                if prior[ident].get("parent_state_identity") != runner.initial["identity"]:
                    raise RuntimeError("Cached probe used a different initialized learner.")
                continue
            study.allow(120); started = time.monotonic(); example = runner.examples[ident]
            record = {"schema": SCHEMA, "protocol_hash": study.key, "task_id": ident, "seed": seed,
                "selection_seed": seed, "parent_state_identity": runner.initial["identity"],
                "parent_parameter_sha256": runner.initial["parameter_sha256"],
                "candidate_membership": "top500" if ident in manifest["candidate_ids"] else "control64",
                "before_loss": base["nll"], "after_loss": None, "utility": None,
                "loss_panel": "search_loss", "confirmation_used": False,
                "update_unit": "one complete example; one actual AdamW8bit optimizer update",
                "single_example_probe_differs_from_four_example_production_window": True,
                "candidate_tokens": len(example["input_ids"]), "supervised_tokens": example["supervised_token_count"],
                "parent_initialization": runner.initialization["descriptor_path"]}
            record["learner_runtime"] = runner.runtime
            print("[gradient probe] " + str(index + 1) + "/" + str(len(ids)) + " " + ident, flush=True)
            try:
                with temporary_state(runner.model, runner.optimizer, runner.torch, runner.initial):
                    update = strict_gradient_window([example], runner.engine, runner.optimizer, runner.model,
                        runner.torch, runner.cfg, step=1, total_steps=math.ceil(study.settings["selected_count"] / 4))
                    updated = capture_state(runner.model, runner.optimizer, runner.torch, step=1)
                    record.update(update=update, updated_state_identity=updated["identity"],
                                  updated_parameter_sha256=updated["parameter_sha256"])
                    measured = _loss(study, runner, dev, panel="search_loss", parameter_sha256=updated["parameter_sha256"])
                    own = _loss(study, runner, [example], panel="own_example_diagnostic", parameter_sha256=updated["parameter_sha256"])
                    record.update(status="ok", after_loss=measured["nll"], utility=base["nll"] - measured["nll"],
                        updated_state_identity=updated["identity"], updated_parameter_sha256=updated["parameter_sha256"],
                        update=update, after_measurement=measured, own_loss_after=own["nll"],
                        own_loss_delta_diagnostic=update["own_loss_before"] - own["nll"],
                        observed_no_update_mean_loss_difference=noise,
                        positive_beyond_observed_no_update_difference=(base["nll"] - measured["nll"]) > noise)
            except Exception as exc:
                if isinstance(exc, IncompleteBudget): raise
                if not (isinstance(exc, InvalidMeasurement) or student._is_oom(exc)): raise
                record.update(status="unknown", unknown_reason="invalid_numeric_or_memory_measurement",
                              error={"type": type(exc).__name__, "message": student.safe_error(exc)})
                student._clear_memory(runner.torch, runner.model, runner.optimizer)
            record.update(elapsed_seconds=time.monotonic() - started, rollback_verified=True)
            _save_probe(study, record); prior[ident] = record
        selection, rows = _selection(study)
        from v5_gradient_protocol import visual_audit_ids
        audit_selection = visual_audit_ids(manifest, rows, count=study.settings["visual_audit_count"])
        if isinstance(audit_selection, dict):
            audit_ids = list(audit_selection.get("task_ids", audit_selection.get("selected_ids", [])))
        else: audit_ids = [v["task_id"] if isinstance(v, dict) else v for v in audit_selection]
        if len(audit_ids) != study.settings["visual_audit_count"]:
            raise RuntimeError("Visual audit selection does not contain the preregistered finite-update count.")
        audit_path = study.directory / "visual_audit_selection.json"; old = study.reader.json(audit_path, required=False)
        if old is not None and old != audit_selection: raise RuntimeError("Visual audit membership changed.")
        if old is None: study.json_record(audit_path, audit_selection, label="visual audit membership")
        for ident in audit_ids:
            policy_id = "probe_" + str(seed) + "_" + student.json_sha256(ident)[:16]
            existing = study.state.get("audit_policies", {}).get(policy_id)
            if existing is not None:
                if existing.get("task_id") != ident or existing.get("updated_parameter_sha256") != prior[ident]["updated_parameter_sha256"]:
                    raise RuntimeError("Retained visual-audit adapter differs from its exact probe.")
                continue
            checkpoint_path = study.directory / "audit_adapters" / policy_id / "checkpoint.json"
            committed = _checkpoint_from_file(study, checkpoint_path)
            if committed is not None:
                if (committed.get("task_id") != ident or committed.get("state_identity") != prior[ident]["updated_state_identity"] or
                        committed.get("updated_parameter_sha256") != prior[ident]["updated_parameter_sha256"]):
                    raise RuntimeError("Unregistered audit checkpoint differs from its scored update.")
                _restore_checkpoint(study, runner, committed)
                study.save(updates={"audit_policies": {policy_id: _policy(committed,
                    policy_id=policy_id, arm="single_example_probe", task_id=ident)}}, label="adopt verified audit adapter")
                continue
            study.allow(120)
            with temporary_state(runner.model, runner.optimizer, runner.torch, runner.initial):
                update = strict_gradient_window([runner.examples[ident]], runner.engine, runner.optimizer, runner.model,
                    runner.torch, runner.cfg, step=1, total_steps=math.ceil(study.settings["selected_count"] / 4))
                actual = capture_state(runner.model, runner.optimizer, runner.torch, step=1)
                if actual["identity"] != prior[ident]["updated_state_identity"]:
                    raise RuntimeError("Replayed audit update differs from scored temporary update bytes.")
                descriptor = _save_checkpoint(study, runner, "audit_adapters/" + policy_id,
                    kind="visual_audit_temporary_update", seed=seed, step=1, order=[ident], tokens=update["tokens"],
                    metadata={"task_id": ident, "probe_task_id": ident, "parent_state_identity": runner.initial["identity"],
                        "updated_parameter_sha256": actual["parameter_sha256"], "heldout_loss_delta": prior[ident]["utility"],
                        "materialization_replay_update": update,
                        "materialization_replay_is_additional_discovery_compute": True})
                study.save(updates={"audit_policies": {policy_id: _policy(descriptor,
                    policy_id=policy_id, arm="single_example_probe", task_id=ident)}}, label="register audit adapter")
        study.save(updates={"probe_audits_materialized": True}, label="all probe adapters materialized")
        return study.report("probes", "completed", expected=len(ids), completed=len(prior),
            valid=sum(row["status"] == "ok" for row in prior.values()),
            unknown=sum(row["status"] != "ok" for row in prior.values()), selection_seed=seed,
            selected_ids=selection["selected_ids"], audit_policy_count=len(audit_ids),
            compute=_probe_compute(study, list(prior.values())),
            interpretation="Finite one-example search-panel improvements; visual and confirmation evidence remain separate.")
    except IncompleteBudget:
        return study.report("probes", "partial_time_budget", expected=len(ids), completed=len(_read_probe_rows(study)),
            selection_seed=seed, inflight_update_may_need_replay=True,
            compute=_probe_compute(study, _read_probe_rows(study)),
            completed_loss_rows_reused_only_after_exact_tensor_identity=True)
    finally:
        if runner is not None: runner.close()


def _search_state(study, seed):
    reference = study.state.get("searches", {}).get(str(seed))
    if reference is None: return None
    value = study.reader.json(reference["path"], expected_sha256=reference["sha256"])
    if value.get("protocol_hash") != study.key or value.get("seed") != seed:
        raise RuntimeError("Search state belongs to different protocol or seed.")
    return value


def _persist_search(study, state):
    path = study.directory / "search" / str(state["seed"]) / "search_state.json"
    student.write_json(path, state)
    reference = {"path": study.relative(path), "sha256": student.file_sha256(path), "status": state["status"]}
    study.save([path], {"searches": {str(state["seed"]): reference}},
               "search seed " + str(state["seed"]) + " depth " + str(state["depth"]))


def _search_candidate(study, runner, parent, window, dev, seed):
    total_steps = study.settings["beam_max_depth"]
    identity = {"schema": SCHEMA, "protocol_hash": study.key, "seed": seed,
        "parent_node_id": parent["node_id"], "parent_state_identity": parent["checkpoint"]["state_identity"],
        "window_ids": list(window), "step": parent["step"] + 1, "schedule_total_steps": total_steps}
    key = student.json_sha256(identity)
    path = study.directory / "search" / str(seed) / "candidates" / (key + ".json")
    record = study.reader.json(path, required=False)
    if record is not None:
        if any(record.get(name) != value for name, value in identity.items()):
            raise RuntimeError("Scored branch identity changed after immutable evidence.")
        return record
    study.allow(120); started = time.monotonic()
    parent_state = _restore_checkpoint(study, runner, parent["checkpoint"])
    record = {**identity, "node_id": key, "status": "unknown", "loss": None,
        "order": list(parent["order"]) + list(window), "tokens": parent["tokens"],
        "parent_checkpoint": parent["checkpoint"], "parent_loss": parent["loss"],
        "actual_parent_gradients_recomputed": True, "test_used": False}
    try:
        with temporary_state(runner.model, runner.optimizer, runner.torch, parent_state):
            update = strict_gradient_window([runner.examples[ident] for ident in window], runner.engine,
                runner.optimizer, runner.model, runner.torch, runner.cfg, step=identity["step"], total_steps=total_steps)
            actual = capture_state(runner.model, runner.optimizer, runner.torch, step=identity["step"])
            record.update(update=update, state_identity=actual["identity"],
                          parameter_sha256=actual["parameter_sha256"], tokens=parent["tokens"] + update["tokens"])
            measured = _loss(study, runner, dev, panel="search_loss", parameter_sha256=actual["parameter_sha256"])
            record.update(status="ok", loss=measured["nll"], measurement=measured,
                state_identity=actual["identity"], parameter_sha256=actual["parameter_sha256"],
                update=update, tokens=parent["tokens"] + update["tokens"])
    except Exception as exc:
        if isinstance(exc, IncompleteBudget): raise
        if not (isinstance(exc, InvalidMeasurement) or student._is_oom(exc)): raise
        record.update(error={"type": type(exc).__name__, "message": student.safe_error(exc)},
                      unknown_reason="invalid_numeric_or_memory_measurement")
        student._clear_memory(runner.torch, runner.model, runner.optimizer)
    record["elapsed_seconds"] = time.monotonic() - started
    study.json_record(path, record, label="scored branch " + key[:16])
    return record


def _materialize_node(study, runner, candidate, seed):
    relative = "search/" + str(seed) + "/nodes/" + candidate["node_id"]
    node_path = study.directory / relative / "node.json"
    old = study.reader.json(node_path, required=False)
    if old is not None:
        if (old.get("node_id") != candidate["node_id"] or old.get("order") != candidate["order"] or
                old.get("loss") != candidate["loss"] or
                old.get("checkpoint", {}).get("state_identity") != candidate["state_identity"]):
            raise RuntimeError("Promoted beam node differs from scored candidate.")
        return old
    committed = _checkpoint_from_file(study, study.directory / relative / "checkpoint.json")
    if committed is not None:
        if (committed.get("node_id") != candidate["node_id"] or committed.get("state_identity") != candidate["state_identity"] or
                committed.get("order") != candidate["order"] or committed.get("search_loss") != candidate["loss"]):
            raise RuntimeError("Unregistered beam checkpoint differs from scored update.")
        _restore_checkpoint(study, runner, committed)
        node = {"node_id": candidate["node_id"], "checkpoint": committed, "step": candidate["step"],
            "order": candidate["order"], "tokens": candidate["tokens"], "loss": candidate["loss"]}
        study.json_record(node_path, node, label="adopt verified promoted beam node " + candidate["node_id"][:16])
        return node
    study.allow(120)
    parent_state = _restore_checkpoint(study, runner, candidate["parent_checkpoint"])
    with temporary_state(runner.model, runner.optimizer, runner.torch, parent_state):
        replay_update = strict_gradient_window([runner.examples[ident] for ident in candidate["window_ids"]],
            runner.engine, runner.optimizer, runner.model, runner.torch, runner.cfg,
            step=candidate["step"], total_steps=candidate["schedule_total_steps"])
        actual = capture_state(runner.model, runner.optimizer, runner.torch, step=candidate["step"])
        if actual["identity"] != candidate["state_identity"]:
            raise RuntimeError("Promoted replay differs from scored optimizer/tensor/RNG state.")
        descriptor = _save_checkpoint(study, runner, relative, kind="promoted_beam_node", seed=seed,
            step=candidate["step"], order=candidate["order"], tokens=candidate["tokens"],
            metadata={"search_loss": candidate["loss"], "node_id": candidate["node_id"],
                      "parent_node_id": candidate["parent_node_id"], "schedule_total_steps": candidate["schedule_total_steps"],
                      "materialization_replay_update": replay_update,
                      "materialization_replay_is_additional_discovery_compute": True})
        node = {"node_id": candidate["node_id"], "checkpoint": descriptor, "step": candidate["step"],
            "order": candidate["order"], "tokens": candidate["tokens"], "loss": candidate["loss"]}
        study.json_record(node_path, node, label="promoted beam node " + candidate["node_id"][:16])
        return node


def run_search(cfg, output, store, manifest):
    """Bounded beam search using actual parent-dependent gradients and stop."""
    study = _Study(cfg, output, store, manifest); selection, rows = _selection(study)
    selected = list(selection["selected_ids"]); runner = None
    try:
        for seed in study.settings["seeds"]:
            state = _search_state(study, seed)
            if state is not None and state.get("status") == "completed": continue
            runner = _Runner(study, seed, selected + _loss_ids(study))
            dev = [runner.examples[ident] for ident in _loss_ids(study)]
            if state is None:
                runner.restore_initial()
                base = _loss(study, runner, dev, panel="search_loss", parameter_sha256=runner.initial["parameter_sha256"])
                root = {"node_id": runner.initial["identity"], "checkpoint": runner.initialization,
                        "step": 0, "order": [], "tokens": 0, "loss": base["nll"]}
                state = {"schema": SCHEMA, "protocol_hash": study.key, "seed": seed,
                    "selection_seed": study.settings["selection_seed"], "selection_hash": selection["selection_hash"],
                    "selected_ids": selected, "status": "running", "depth": 0, "bad_depths": 0,
                    "beams": [root], "incumbent": root, "base_loss": base["nll"], "history": [],
                    "proposal_rule": "Four disjoint remaining windows by base probe rank; every update re-scored at its actual parent.",
                    "stop_rule": "Best stopped prefix including zero-update base; patience on best loss improvement.",
                    "schedule_total_steps": study.settings["beam_max_depth"], "test_used": False}
                _persist_search(study, state)
            if state.get("selected_ids") != selected or state.get("selection_hash") != selection["selection_hash"]:
                raise RuntimeError("Search candidate support changed after selection.")
            while state["status"] != "completed":
                if state["depth"] >= study.settings["beam_max_depth"]:
                    state.update(status="completed", stop_reason="registered_depth_budget")
                    _persist_search(study, state); break
                study.allow(120); candidates = []
                print("[backtracking] seed " + str(seed) + " depth " + str(state["depth"] + 1) +
                      "/" + str(study.settings["beam_max_depth"]), flush=True)
                for parent in state["beams"]:
                    remaining = [ident for ident in selected if ident not in set(parent["order"])]
                    for window in candidate_windows(remaining, rows,
                            width=study.settings["gradient_accumulation_steps"],
                            expansions=study.settings["beam_expansions_per_node"]):
                        candidates.append(_search_candidate(study, runner, parent, window, dev, seed))
                if not candidates:
                    state.update(status="completed", stop_reason="selected_support_exhausted")
                    _persist_search(study, state); break
                finite = sorted((row for row in candidates if row["status"] == "ok"),
                                key=lambda row: (row["loss"], row["node_id"]))
                if not finite:
                    raise InvalidMeasurement("All branch measurements are unknown; no valid curriculum comparison.")
                promoted = [_materialize_node(study, runner, row, seed)
                            for row in finite[:study.settings["beam_width"]]]
                improved = promoted[0]["loss"] < state["incumbent"]["loss"] - study.settings["beam_min_delta"]
                if improved: state["incumbent"] = promoted[0]
                state["depth"] += 1; state["beams"] = promoted
                state["bad_depths"] = 0 if improved else state["bad_depths"] + 1
                state["history"].append({"depth": state["depth"], "scored_candidates": len(candidates),
                    "valid_candidates": len(finite), "unknown_candidates": len(candidates) - len(finite),
                    "incumbent_loss": state["incumbent"]["loss"], "improved": improved,
                    "promoted_node_ids": [node["node_id"] for node in promoted],
                    "candidate_record_ids": [row["node_id"] for row in candidates]})
                if state["bad_depths"] >= study.settings["beam_patience"]:
                    state.update(status="completed", stop_reason="registered_early_stop_patience")
                elif all(len(node["order"]) == len(selected) for node in promoted):
                    state.update(status="completed", stop_reason="selected_support_exhausted")
                elif state["depth"] >= study.settings["beam_max_depth"]:
                    state.update(status="completed", stop_reason="registered_depth_budget")
                _persist_search(study, state)
            runner.close(); runner = None
        searches = [_search_state(study, seed) for seed in study.settings["seeds"]]
        return study.report("search", "completed", seeds=study.settings["seeds"],
            compute=_search_compute(study),
            winners=[{"seed": state["seed"], "steps": state["incumbent"]["step"],
                "support_size": len(state["incumbent"]["order"]), "search_loss": state["incumbent"]["loss"],
                "base_loss": state["base_loss"], "stop_reason": state["stop_reason"]} for state in searches],
            conclusion="Conditional bounded search on search-development loss; no confirmation-test selection.")
    except IncompleteBudget:
        return study.report("search", "partial_time_budget", seeds=study.settings["seeds"],
            compute=_search_compute(study),
            finished_seeds=[seed for seed in study.settings["seeds"]
                            if (_search_state(study, seed) or {}).get("status") == "completed"],
            unmaterialized_winning_candidate_may_need_exact_update_replay=True)
    finally:
        if runner is not None: runner.close()


def _checkpoint_from_file(study, path):
    record = study.reader.json(path, required=False)
    if record is None: return None
    return {**record, "descriptor_path": study.relative(path),
            "descriptor_sha256": student.file_sha256(path), "verified_commit": None}


def _arm_state(study, policy_id):
    reference = study.state.get("arm_progress", {}).get(policy_id)
    if reference is None: return None
    value = study.reader.json(reference["path"], expected_sha256=reference["sha256"])
    if value.get("protocol_hash") != study.key or value.get("policy_id") != policy_id:
        raise RuntimeError("Arm progress belongs to a different identity.")
    return value


def _persist_arm(study, state):
    path = study.directory / "arms" / state["policy_id"] / "progress.json"; student.write_json(path, state)
    reference = {"path": study.relative(path), "sha256": student.file_sha256(path), "status": state["status"]}
    study.save([path], {"arm_progress": {state["policy_id"]: reference}},
               "arm " + state["policy_id"] + " verified step " + str(state["step"]))


def _train_arm(study, runner, arm, order, seed, search, selection):
    from v5_gradient_protocol import optimizer_windows
    policy_id = arm + "_seed" + str(seed)
    windows = optimizer_windows(order, study.settings["gradient_accumulation_steps"])
    # Primary arms share the same prefix of the registered13-step LR schedule.
    # Recomputing cosine over an early-stopped n would change training dose.
    schedule_total = len(windows) if arm == "quality500" else study.settings["beam_max_depth"]
    order_hash = student.json_sha256(order); state = _arm_state(study, policy_id)
    if state is None:
        state = {"schema": SCHEMA, "protocol_hash": study.key, "policy_id": policy_id,
            "seed": seed, "arm": arm, "order": order, "order_sha256": order_hash,
            "schedule_total_steps": schedule_total, "selection_hash": selection["selection_hash"],
            "step": 0, "tokens": 0, "cursor": 0, "status": "running", "windows": [],
            "checkpoint": runner.initialization, "initial_state_identity": runner.initial["identity"],
            "comparison_dose": "larger_one_pass_descriptive" if arm == "quality500" else "realized_backtracking_examples_and_steps",
            "primary_arms_token_matched": False, "test_used_for_training": False}
        _persist_arm(study, state)
    if (state.get("order_sha256") != order_hash or state.get("order") != order or
            state.get("schedule_total_steps") != schedule_total or
            state.get("selection_hash") != selection["selection_hash"] or
            state.get("initial_state_identity") != runner.initial["identity"]):
        raise RuntimeError("Arm resume changed order, LR dose, selection or actual initialization.")
    if not 0 <= state["step"] <= len(windows) or state["cursor"] != sum(len(x) for x in windows[:state["step"]]):
        raise RuntimeError("Arm cursor is not a complete optimizer-window boundary.")
    _restore_checkpoint(study, runner, state["checkpoint"])
    while state["step"] < len(windows):
        step = state["step"] + 1; window = windows[step - 1]
        relative = "arms/" + policy_id + "/steps/" + str(step).zfill(5)
        existing = _checkpoint_from_file(study, study.directory / relative / "checkpoint.json")
        # Adopt an already committed exact update if a process died between
        # the weights commit and its cursor commit, instead of training twice.
        if existing is not None:
            if (existing.get("arm") != arm or existing.get("order_sha256") != order_hash or
                    existing.get("parent_state_identity") != state["checkpoint"]["state_identity"] or
                    existing.get("order") != order[:state["cursor"] + len(window)] or
                    existing.get("step") != step or existing.get("schedule_total_steps") != schedule_total):
                raise RuntimeError("Orphan checkpoint differs from pending exact update.")
            _restore_checkpoint(study, runner, existing); update = existing["last_update"]; descriptor = existing
        else:
            study.allow(max(120., float(state.get("last_window_seconds", 0.)) * 1.3))
            # Upload retries and logging may consume Python randomness. Resume
            # each update from the recorded learner state, never from incidental
            # persistence-side RNG state.
            parent = _restore_checkpoint(study, runner, state["checkpoint"])
            print("[gradient arm] " + policy_id + " update " + str(step) + "/" + str(len(windows)), flush=True)
            try:
                update = strict_gradient_window([runner.examples[ident] for ident in window], runner.engine,
                    runner.optimizer, runner.model, runner.torch, runner.cfg, step=step, total_steps=schedule_total)
                descriptor = _save_checkpoint(study, runner, relative, kind="comparison_arm", seed=seed,
                    step=step, order=order[:state["cursor"] + len(window)], tokens=state["tokens"] + update["tokens"],
                    metadata={"arm": arm, "order_sha256": order_hash, "selection_hash": selection["selection_hash"],
                        "parent_state_identity": parent["identity"], "schedule_total_steps": schedule_total, "last_update": update})
            except BaseException:
                restore_state(runner.model, runner.optimizer, runner.torch, parent); raise
        state["step"] = step; state["cursor"] += len(window); state["tokens"] += update["tokens"]
        state["checkpoint"] = descriptor; state["last_window_seconds"] = update["elapsed_seconds"]
        state["windows"].append({"step": step, "task_ids": window, "tokens": update["tokens"],
            "learning_rate": update["learning_rate"], "elapsed_seconds": update["elapsed_seconds"],
            "parameter_sha256": descriptor["parameter_sha256"], "checkpoint_path": descriptor["descriptor_path"]})
        _persist_arm(study, state)
    dev = [runner.examples[ident] for ident in _loss_ids(study)]
    measured = _loss(study, runner, dev, panel="search_loss", parameter_sha256=state["checkpoint"]["parameter_sha256"])
    state.update(status="completed", endpoint_search_loss=measured, no_update_outcome=len(order) == 0)
    _persist_arm(study, state)
    policy = _policy(state["checkpoint"], policy_id=policy_id, arm=arm,
        training_steps=state["step"], example_presentations=len(order), tokens=state["tokens"],
        seed=seed, selection_seed=study.settings["selection_seed"], actual_order=order,
        endpoint_search_loss=measured["nll"], no_update_outcome=len(order) == 0,
        initial_state_identity=runner.initial["identity"], schedule_total_steps=schedule_total,
        comparison_dose=state["comparison_dose"], matched_supervised_tokens=False,
        same_support_as_backtracking=(arm == "gradient50"),
        selection_and_search_compute_included_in_training_steps=False)
    study.save(updates={"policies": {policy_id: policy}}, label="register completed arm " + policy_id)
    return policy


def run_arms(cfg, output, store, manifest):
    """Run matching arms; keep quality500 as an explicitly larger-dose context."""
    from v5_gradient_protocol import arm_orders
    study = _Study(cfg, output, store, manifest); selection, _ = _selection(study); runner = None
    expected = []
    try:
        for seed in study.settings["seeds"]:
            search = _search_state(study, seed)
            if search is None or search.get("status") != "completed":
                raise RuntimeError("All registered seeds need completed searches before comparison dose is set.")
            winner = search["incumbent"]
            orders = arm_orders(manifest, selection, seed=seed, backtracking_order=winner["order"])
            expected.extend(arm + "_seed" + str(seed) for arm in orders)
            policy_id = "backtracking50_seed" + str(seed)
            if policy_id not in study.state.get("policies", {}):
                policy = _policy(winner["checkpoint"], policy_id=policy_id, arm="backtracking50",
                    seed=seed, selection_seed=study.settings["selection_seed"], actual_order=winner["order"],
                    training_steps=winner["step"], example_presentations=len(winner["order"]), tokens=winner["tokens"],
                    endpoint_search_loss=winner["loss"], no_update_outcome=len(winner["order"]) == 0,
                    initial_state_identity=study.state["initializations"][str(seed)]["state_identity"],
                    schedule_total_steps=study.settings["beam_max_depth"],
                    comparison_dose="realized_backtracking_examples_and_steps", matched_supervised_tokens=False,
                    selected_by_search_dev=True, selected_using_confirmation=False,
                    selection_and_search_compute_included_in_training_steps=False)
                study.save(updates={"policies": {policy_id: policy}}, label="register beam-selected arm " + str(seed))
            pending = [arm for arm in orders if arm != "backtracking50" and
                       arm + "_seed" + str(seed) not in study.state.get("policies", {})]
            if not pending: continue
            ids = list(dict.fromkeys([ident for order in orders.values() for ident in order] + _loss_ids(study)))
            runner = _Runner(study, seed, ids)
            for arm in pending: _train_arm(study, runner, arm, orders[arm], seed, search, selection)
            runner.close(); runner = None
        policies = study.state.get("policies", {})
        return study.report("arms", "completed", policy_ids=expected, final_policy_count=len(expected),
            compute=_arm_compute(study),
            no_update_outcomes=[key for key in expected if policies[key].get("no_update_outcome")],
            primary_budget="Same realized example presentations and optimizer steps per seed; same LR prefix; actual token differences reported.",
            quality500_budget="500 complete examples / 125 updates: descriptive larger-dose comparison.",
            discovery_compute_reported_separately=True,
            comparisons=[{"policy_id": key, "steps": policies[key]["training_steps"],
                "example_presentations": policies[key]["example_presentations"], "tokens": policies[key]["tokens"]}
                for key in expected])
    except IncompleteBudget:
        return study.report("arms", "partial_time_budget", registered_policy_ids=sorted(study.state.get("policies", {})),
            every_completed_optimizer_update_saved=True, pending_optimizer_and_rng_restored=True, compute=_arm_compute(study))
    finally:
        if runner is not None: runner.close()


def _tracked_json(study, part, predicate):
    prefix = study.manifest["study_dir"] + "/" + part + "/"
    for name in sorted(study.store.state.get("files", {})):
        if name.startswith(prefix) and predicate(name): yield study.reader.json(name)


def _update_cost(updates):
    updates = [row for row in updates if isinstance(row, dict) and row.get("updated") is True]
    return {"confirmed_optimizer_update_executions": len(updates),
        "supervised_token_presentations": sum(row["tokens"] for row in updates),
        "gradient_window_seconds": sum(row["elapsed_seconds"] for row in updates)}


def _probe_compute(study, rows):
    main = _update_cost(row.get("update") for row in rows)
    checkpoints = list(_tracked_json(study, "audit_adapters", lambda name: name.endswith("/checkpoint.json")))
    replays = _update_cost(row.get("materialization_replay_update") for row in checkpoints)
    return {"terminal_probe_records": len(rows), "scored_probe_updates": main,
        "intentional_audit_materialization_replays": replays,
        "total_confirmed_optimizer_update_executions": main["confirmed_optimizer_update_executions"] + replays["confirmed_optimizer_update_executions"],
        "completed_probe_wall_seconds_including_loss_persistence_rollback": sum(row.get("elapsed_seconds", 0.) for row in rows),
        "attempted_probes_without_confirmed_optimizer_completion": len(rows) - main["confirmed_optimizer_update_executions"],
        "uncommitted_interrupted_work_and_replays_may_be_unobserved": True,
        "base_and_loss_forward_passes_are_separate_from_optimizer_update_counts": True}


def _search_compute(study):
    candidates = list(_tracked_json(study, "search", lambda name: "/candidates/" in name and name.endswith(".json")))
    checkpoints = list(_tracked_json(study, "search", lambda name: "/nodes/" in name and name.endswith("/checkpoint.json")))
    trials = _update_cost(row.get("update") for row in candidates)
    replays = _update_cost(row.get("materialization_replay_update") for row in checkpoints)
    return {"scored_candidate_records": len(candidates), "scored_candidate_updates": trials,
        "intentional_beam_materialization_replays": replays,
        "total_confirmed_optimizer_update_executions": trials["confirmed_optimizer_update_executions"] + replays["confirmed_optimizer_update_executions"],
        "valid_search_measurements": sum(row.get("status") == "ok" for row in candidates),
        "unknown_search_measurements": sum(row.get("status") != "ok" for row in candidates),
        "completed_candidate_wall_seconds_including_loss_persistence_rollback": sum(row.get("elapsed_seconds", 0.) for row in candidates),
        "uncommitted_interrupted_work_and_replays_may_be_unobserved": True,
        "selected_path_training_dose_is_not_total_search_compute": True}


def _arm_compute(study):
    checkpoints = list(_tracked_json(study, "arms", lambda name: "/steps/" in name and name.endswith("/checkpoint.json")))
    updates = _update_cost(row.get("last_update") for row in checkpoints)
    return {"fresh_comparison_arm_training": updates,
        "backtracking_final_checkpoint_reused_from_search": True,
        "backtracking_search_execution_cost_is_in_search_report": True,
        "uncommitted_interrupted_work_and_replays_may_be_unobserved": True}
