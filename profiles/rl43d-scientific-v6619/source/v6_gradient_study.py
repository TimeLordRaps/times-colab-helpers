"""Native full-parameter post-SFT gradient-order study with bounded disk state.

The original groups, actual update objectives, panels, matched arm exposures,
learning-rate prefix, bounded search and paired statistics are preserved.
Native weights/Adam/buffers/RNG use at most two disk snapshot slots. Between
persisted snapshots, frozen execution recipes permit explicit measured replay.
Transient witnesses sample tensors; they are never called all-tensor hashes.
Full native file hashes bind retained checkpoints and evaluation materializations.
All extra replay compute is reported separately from scientific training dose.
The model release remains the ordinary full-parameter SFT selected on dev loss.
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
import v6_full_training as full
import os
import shutil
import uuid
from v6_full_training import artifact_reader as VerifiedArtifacts

SCHEMA = "rl43d-v6-full-parameter-gradient-student.v1"
STATE_FINGERPRINT_KIND = "bounded_tensor_samples_plus_complete_execution_recipe_and_rng"
POLICY_SCHEMA = "rl43d-v6-gradient-policy.v1"
IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOSS_SCHEMA = "rl43d-v6-full-parameter-gradient-loss.v1"
CHECKPOINT_SCHEMA = "rl43d-v6-full-parameter-gradient-checkpoint.v1"


class IncompleteBudget(RuntimeError):
    """A safe boundary was reached before the session reserve was consumed."""


class InvalidMeasurement(RuntimeError):
    """A complete fixed-cohort measurement cannot receive a numeric score."""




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
    recipe_parent = copy.deepcopy(getattr(model, "_v6_execution_recipe", None))
    if recipe_parent is None: raise RuntimeError("Native update has no registered execution recipe.")
    # Invalidate before any forward/backward/optimizer operation. A failure may
    # mutate unsampled values; a bounded fingerprint must never authorize the
    # fast path after an attempted update, including a partial Adam mutation.
    owner = getattr(model, '_v6_runner', None)
    if owner is not None: owner.current_identity = None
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
        before = full._update_evidence_before(model, torch) if not getattr(model, "_v6_first_update_audited", False) else None
        optimizer.step()
        if before is not None:
            evidence = full._update_evidence_after(model, torch, before, cfg, step)
            model._v6_first_update_audited = True
            owner = getattr(model, "_v6_runner", None)
            if owner is not None:
                evidence.update(protocol_hash=owner.study.key, seed=owner.seed,
                                task_ids=[row['task_id'] for row in examples], parent_recipe=recipe_parent)
                reference = owner.study.json_record(owner.study.directory / "native_update_evidence.json",
                    evidence, label="first actual native update proof")
                owner.study.save(updates={'native_update_evidence': reference}, label='register first native update proof')
        model._v6_execution_recipe = {**recipe_parent, "windows": list(recipe_parent["windows"]) + [[row["task_id"] for row in examples]], "schedule_total_steps": total_steps}
        owner = getattr(model, "_v6_runner", None)
        if owner is not None: owner.current_identity = None
        if any(not bool(torch.isfinite(value).all().item()) for value in parameters):
            raise InvalidMeasurement("Nonfinite trainable weights after optimizer step.")
        return {"updated": True, "task_ids": [row["task_id"] for row in examples], "tokens": tokens,
            "nll_sum": nll_sum, "own_loss_before": nll_sum / tokens, "gradient_norm_before_clip": norm,
            "learning_rate": lr, "step": int(step), "elapsed_seconds": time.monotonic() - started,
            "whole_examples": True, "dropped_examples": [], "truncated": False,
            "sequence_tokens": [len(row["input_ids"]) for row in examples],
            "maximum_successfully_trained_sequence_tokens": max(len(row["input_ids"]) for row in examples),
            "training_method": "full_parameter", "adapter_training": False,
            "execution_recipe_sha256": student.json_sha256(model._v6_execution_recipe)}
    finally: optimizer.zero_grad(set_to_none=True)


def candidate_windows(remaining_ids, utility_rows, *, width=4, expansions=4):
    """Bounded proposals; every proposal is evaluated at its actual parent."""
    scores = {str(row["task_id"]): float(row["before_loss"]) - float(row["after_loss"])
              for row in utility_rows if row.get("status") == "ok"}
    ranked = sorted(remaining_ids, key=lambda ident: (-scores.get(ident, -math.inf), ident))
    return [ranked[index:index + width] for index in range(0, min(len(ranked), width * expansions), width)]


class _Study:
    def __init__(self, cfg, output, store, manifest):
        from v6_gradient_protocol import validate_manifest, verify_execution
        validate_manifest(manifest)
        self.cfg = full.resolve_config(cfg)
        verify_execution(self.cfg, manifest['definition'], directory=Path(__file__).resolve().parent)
        assert_fresh_panels_not_exposed(output, store, manifest)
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
            "max_grad_norm": "max_grad_norm", "optimizer": "optimizer", "gradient_accumulation_steps": "gradient_accumulation_steps",
            "max_seq_length": "max_seq_length", "max_training_sequence_tokens": "max_training_sequence_tokens",
            "attention_implementation": "attention_implementation"}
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
        return full._verified_store_save(self.store, paths, {"gradient_studies": {
            self.key: {"student_schema": SCHEMA, **(updates or {})}}}, "gradient study " + label)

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












def _token_identity(example):
    return {"task_id": example["task_id"], "tokens_sha256": student.json_sha256({
        key: example[key] for key in ("input_ids", "labels", "supervised_token_count")}),
        "messages_sha256": example.get("messages_sha256")}


def _loss(study, runner, examples, *, panel, parameter_fingerprint_sha256=None):
    """Persist complete loss rows; incomplete cohorts never become numbers."""
    torch = runner.torch
    if parameter_fingerprint_sha256 is None:
        parameter_fingerprint_sha256 = capture_state(runner.model, runner.optimizer, torch)["parameter_fingerprint_sha256"]
    contract = {"schema": LOSS_SCHEMA, "protocol_hash": study.key, "panel": panel,
        "parameter_fingerprint_sha256": parameter_fingerprint_sha256, "base_revision": student.BASE_REVISION,
        "parameter_fingerprint_kind": "bounded_parameter_samples_not_full_tensor_hash",
        "execution_recipe_sha256": student.json_sha256(runner.model._v6_execution_recipe),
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
            "parameter_fingerprint_sha256": parameter_fingerprint_sha256, "row_losses": [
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
    from v6_gradient_protocol import select_gradient_top50
    rows = _read_probe_rows(study)
    selection = select_gradient_top50(study.manifest, rows, seed=study.settings["selection_seed"])
    path = study.directory / "selection.json"; previous = study.reader.json(path, required=False)
    if previous is not None and previous != selection: raise RuntimeError("Completed probe selection changed.")
    if previous is None:
        reference = study.json_record(path, selection, label="selected candidate subset")
        study.save(updates={"selection": reference}, label="register selected subset")
    return selection, rows


def _policy(descriptor, *, policy_id, arm, **metadata):
    if descriptor.get('step', 0) > 0 and not re.fullmatch(r'[0-9a-f]{64}', str(descriptor.get('weights_sha256', ''))):
        raise RuntimeError('A final native study policy requires actual serialized full-weight hashes.')
    identity = student.json_sha256({'recipe_sha256': descriptor['recipe_sha256'],
        'weights_sha256': descriptor.get('weights_sha256'), 'base_revision': student.BASE_REVISION,
        'step': descriptor['step'], 'method': 'full_parameter'})
    return {**descriptor, "policy_schema": POLICY_SCHEMA, "policy_id": policy_id,
            "arm": arm, "selection_method": arm, "method": "full_parameter",
            "adapter_training": False, "immutable_final": True,
            "native_policy_sha256": identity, **metadata}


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
        base = _loss(study, runner, dev, panel="search_loss", parameter_fingerprint_sha256=runner.initial["parameter_fingerprint_sha256"])
        runner.restore_initial()
        sham = _loss(study, runner, dev, panel="independent_no_update_control", parameter_fingerprint_sha256=runner.initial["parameter_fingerprint_sha256"])
        noise = abs(base["nll"] - sham["nll"])
        study.json_record(study.directory / "no_update_control.json", {
            "schema": SCHEMA, "protocol_hash": study.key, "parameter_fingerprint_sha256": runner.initial["parameter_fingerprint_sha256"],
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
                "parent_parameter_fingerprint_sha256": runner.initial["parameter_fingerprint_sha256"],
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
                                  updated_parameter_fingerprint_sha256=updated["parameter_fingerprint_sha256"])
                    measured = _loss(study, runner, dev, panel="search_loss", parameter_fingerprint_sha256=updated["parameter_fingerprint_sha256"])
                    own = _loss(study, runner, [example], panel="own_example_diagnostic", parameter_fingerprint_sha256=updated["parameter_fingerprint_sha256"])
                    record.update(status="ok", after_loss=measured["nll"], utility=base["nll"] - measured["nll"],
                        updated_state_identity=updated["identity"], updated_parameter_fingerprint_sha256=updated["parameter_fingerprint_sha256"],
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
        from v6_gradient_protocol import visual_audit_ids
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
                if existing.get("task_id") != ident or existing.get("updated_parameter_fingerprint_sha256") != prior[ident]["updated_parameter_fingerprint_sha256"]:
                    raise RuntimeError("Retained visual-audit native policy differs from its exact probe.")
                continue
            checkpoint_path = study.directory / "audit_checkpoints" / policy_id / "checkpoint.json"
            committed = _checkpoint_from_file(study, checkpoint_path)
            if committed is not None:
                if (committed.get("task_id") != ident or committed.get("state_identity") != prior[ident]["updated_state_identity"] or
                        committed.get("updated_parameter_fingerprint_sha256") != prior[ident]["updated_parameter_fingerprint_sha256"]):
                    raise RuntimeError("Unregistered audit checkpoint differs from its scored update.")
                _restore_checkpoint(study, runner, committed)
                study.save(updates={"audit_policies": {policy_id: _policy(committed,
                    policy_id=policy_id, arm="single_example_probe", task_id=ident)}}, label="adopt verified audit native policy")
                continue
            study.allow(120)
            with temporary_state(runner.model, runner.optimizer, runner.torch, runner.initial):
                update = strict_gradient_window([runner.examples[ident]], runner.engine, runner.optimizer, runner.model,
                    runner.torch, runner.cfg, step=1, total_steps=math.ceil(study.settings["selected_count"] / 4))
                actual = capture_state(runner.model, runner.optimizer, runner.torch, step=1)
                if actual["identity"] != prior[ident]["updated_state_identity"]:
                    raise RuntimeError("Replayed audit update differs from its recorded bounded state fingerprint and execution recipe.")
                replay_measurement = _verify_scored_replay(study, runner, prior[ident],
                    measured_key='after_measurement', own_example=runner.examples[ident])
                descriptor = _save_checkpoint(study, runner, "audit_checkpoints/" + policy_id,
                    kind="visual_audit_temporary_update", seed=seed, step=1, order=[ident], tokens=update["tokens"],
                    metadata={"task_id": ident, "probe_task_id": ident, "parent_state_identity": runner.initial["identity"],
                        "updated_parameter_fingerprint_sha256": actual["parameter_fingerprint_sha256"], "heldout_loss_delta": prior[ident]["utility"],
                        "materialization_replay_update": update,
                        "materialization_replay_measurement": replay_measurement,
                        "materialization_replay_is_additional_discovery_compute": True})
                study.save(updates={"audit_policies": {policy_id: _policy(descriptor,
                    policy_id=policy_id, arm="single_example_probe", task_id=ident)}}, label="register audit native policy")
        study.save(updates={"probe_audits_materialized": True}, label="all native probe policies materialized")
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
            completed_loss_rows_bound_to_exact_execution_recipe_and_bounded_state_fingerprint=True)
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
                          parameter_fingerprint_sha256=actual["parameter_fingerprint_sha256"], tokens=parent["tokens"] + update["tokens"])
            measured = _loss(study, runner, dev, panel="search_loss", parameter_fingerprint_sha256=actual["parameter_fingerprint_sha256"])
            record.update(status="ok", loss=measured["nll"], measurement=measured,
                state_identity=actual["identity"], parameter_fingerprint_sha256=actual["parameter_fingerprint_sha256"],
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
            raise RuntimeError("Promoted replay differs from its recorded bounded state fingerprint, optimizer/RNG samples or execution recipe.")
        replay_measurement = _verify_scored_replay(study, runner, candidate, measured_key='measurement')
        descriptor = _save_checkpoint(study, runner, relative, kind="promoted_beam_node", seed=seed,
            step=candidate["step"], order=candidate["order"], tokens=candidate["tokens"],
            metadata={"search_loss": candidate["loss"], "node_id": candidate["node_id"],
                      "parent_node_id": candidate["parent_node_id"], "schedule_total_steps": candidate["schedule_total_steps"],
                      "materialization_replay_update": replay_update,
                      "materialization_replay_measurement": replay_measurement,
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
                base = _loss(study, runner, dev, panel="search_loss", parameter_fingerprint_sha256=runner.initial["parameter_fingerprint_sha256"])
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
    from v6_gradient_protocol import optimizer_windows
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
                        "parent_state_identity": parent["identity"], "schedule_total_steps": schedule_total, "last_update": update,
                        "final_endpoint": state["cursor"] + len(window) == len(order)})
            except BaseException:
                restore_state(runner.model, runner.optimizer, runner.torch, parent); raise
        state["step"] = step; state["cursor"] += len(window); state["tokens"] += update["tokens"]
        state["checkpoint"] = descriptor; state["last_window_seconds"] = update["elapsed_seconds"]
        state["windows"].append({"step": step, "task_ids": window, "tokens": update["tokens"],
            "learning_rate": update["learning_rate"], "elapsed_seconds": update["elapsed_seconds"],
            "parameter_fingerprint_sha256": descriptor["parameter_fingerprint_sha256"], "checkpoint_path": descriptor["descriptor_path"]})
        _persist_arm(study, state)
    dev = [runner.examples[ident] for ident in _loss_ids(study)]
    measured = _loss(study, runner, dev, panel="search_loss", parameter_fingerprint_sha256=state["checkpoint"]["parameter_fingerprint_sha256"])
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
    from v6_gradient_protocol import arm_orders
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
            every_completed_update_has_verified_metadata=True, full_checkpoint_cadence="25 updates or 15 minutes plus endpoint",
            deterministic_replay_may_be_needed_between_native_checkpoints=True, compute=_arm_compute(study))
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
    checkpoints = list(_tracked_json(study, "audit_checkpoints", lambda name: name.endswith("/checkpoint.json")))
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


def _sample_tensor(value, torch, maximum=64):
    """Bounded identity witness; explicitly not an all-tensor byte digest."""
    count = int(value.numel())
    indexes = sorted({(i * (count - 1)) // max(1, min(maximum, count) - 1)
                      for i in range(min(maximum, count))}) if count else []
    if not indexes:
        values = torch.empty(0, dtype=value.dtype)
    elif value.is_contiguous():
        positions = torch.tensor(indexes, device=value.device, dtype=torch.long)
        values = value.detach().view(-1).index_select(0, positions).cpu()
    else:
        coordinates = []
        for axis, size in enumerate(value.shape):
            stride = math.prod(value.shape[axis + 1:])
            coordinates.append(torch.tensor([(i // stride) % size for i in indexes],
                                            device=value.device, dtype=torch.long))
        values = value.detach()[tuple(coordinates)].cpu()
    return {'shape': list(value.shape), 'dtype': str(value.dtype), 'elements': count,
            'indexes': indexes, 'values': values}


def _sample_tree(value, torch):
    if torch.is_tensor(value): return {'sampled_tensor': _sample_tensor(value, torch)}
    if isinstance(value, dict): return {key: _sample_tree(item, torch) for key, item in value.items()}
    if isinstance(value, tuple): return tuple(_sample_tree(item, torch) for item in value)
    if isinstance(value, list): return [_sample_tree(item, torch) for item in value]
    return copy.deepcopy(value)


def capture_state(model, optimizer, torch, *, step=0):
    """Small witness of execution state, not a snapshot of every weight.

    Full rollback bytes live on disk or in the pinned immutable base snapshot.
    Every field that calls this a fingerprint carries its bounded-sample scope.
    """
    parameters = {name: _sample_tensor(value, torch) for name, value in model.named_parameters()}
    state = {'parameter_samples': parameters,
             'buffer_samples': {name: _sample_tensor(value, torch) for name, value in model.named_buffers()},
             'optimizer_samples': _sample_tree(optimizer.state_dict(), torch),
             'optimizer_flags': {name: copy.deepcopy(getattr(optimizer, name)) for name in
                                 ('initialized', '_step_count') if hasattr(optimizer, name)},
             'rng': student._capture_rng(torch), 'training': bool(model.training),
             'step': int(step), 'execution_recipe': copy.deepcopy(model._v6_execution_recipe),
             'fingerprint_kind': STATE_FINGERPRINT_KIND,
             'all_native_tensor_bytes_hashed': False}
    state['parameter_fingerprint_sha256'] = tree_digest(parameters, torch)
    state['identity'] = tree_digest(state, torch)
    return state


def _payload(runner, step):
    return {'schema': CHECKPOINT_SCHEMA, 'protocol_hash': runner.study.key,
            'seed': runner.seed, 'step': int(step),
            'optimizer': runner.optimizer.state_dict(),
            'optimizer_flags': {key: copy.deepcopy(getattr(runner.optimizer, key)) for key in
                                ('initialized', '_step_count') if hasattr(runner.optimizer, key)},
            'buffers': dict(runner.model.named_buffers()),
            'rng': student._capture_rng(runner.torch), 'training': bool(runner.model.training),
            'execution_recipe': copy.deepcopy(runner.model._v6_execution_recipe)}


def _restore_payload(runner, payload):
    if payload.get('schema') != CHECKPOINT_SCHEMA or payload.get('protocol_hash') != runner.study.key or payload.get('seed') != runner.seed:
        raise RuntimeError('Native optimizer/buffer/RNG payload belongs to another experiment.')
    torch = runner.torch
    # Release the old optimizer tensors before the CPU checkpoint is copied to
    # CUDA. No second native model or whole-model CPU clone is constructed.
    runner.optimizer.zero_grad(set_to_none=True)
    runner.optimizer.state.clear()
    gc.collect(); torch.cuda.empty_cache()
    runner.optimizer.load_state_dict(payload['optimizer'])
    for key in ('initialized', '_step_count'):
        if key in payload['optimizer_flags']: setattr(runner.optimizer, key, payload['optimizer_flags'][key])
        elif hasattr(runner.optimizer, key): delattr(runner.optimizer, key)
    buffers = dict(runner.model.named_buffers())
    if set(buffers) != set(payload['buffers']): raise RuntimeError('Native buffer names changed across rollback.')
    with torch.no_grad():
        for name, tensor in buffers.items():
            saved = payload['buffers'][name]
            if tensor.shape != saved.shape or tensor.dtype != saved.dtype:
                raise RuntimeError('Native buffer shape/dtype changed across rollback.')
            tensor.copy_(saved.to(tensor.device))
    runner.model.train(payload['training'])
    runner.model._v6_execution_recipe = copy.deepcopy(payload['execution_recipe'])
    student._restore_rng(torch, payload['rng'])


def _native_snapshot(study, runner, descriptor):
    """At most two local native snapshots, with streaming optimizer payloads.

    Local eviction changes availability, never a scientific descriptor. Its
    complete replay recipe remains in verified evidence. A cache slot is not a
    remote durability claim; the optional publisher owns remote retention.
    """
    from v6_checkpoint_io import SegmentedWriter
    from v5_export import _inventory
    cache = study.directory / 'native_tensor_cache'
    cache.mkdir(parents=True, exist_ok=True)
    protected = getattr(runner, 'protected_cache_slot', None)
    choices = [cache / name for name in ('slot_a', 'slot_b') if str(cache / name) != protected]
    if not choices: raise RuntimeError('No unprotected native snapshot slot is available.')
    folder = min(choices, key=lambda p: p.stat().st_mtime_ns if p.exists() else -1)
    if folder.exists(): shutil.rmtree(folder)
    required = runner.parameter_count * 4 + 8 * 2**30
    if shutil.disk_usage(cache).free < required:
        raise IncompleteBudget('Insufficient local disk for a protected parent plus one full native snapshot.')
    pending = cache / ('.pending_' + uuid.uuid4().hex)
    pending.mkdir()
    torch = runner.torch
    rng = student._capture_rng(torch)
    try:
        runner.model.save_pretrained(pending / 'model', safe_serialization=True, max_shard_size='2GB')
        runner.processor.save_pretrained(pending / 'model')
        with SegmentedWriter(pending / 'optimizer_rng') as sink:
            torch.save(_payload(runner, descriptor['step']), sink)
            stream_index = sink.finish()
        native_files, inventory = _inventory(pending / 'model', runner.parameter_count)
        weights = {name: item for name, item in native_files.items() if name.endswith('.safetensors')}
        files = {'model/' + name: value for name, value in native_files.items()}
        files.update({'optimizer_rng/' + part['file']: {'size': part['size'], 'sha256': part['sha256']}
                      for part in stream_index['parts']})
        index_path = pending / 'optimizer_rng' / 'index.json'
        files['optimizer_rng/index.json'] = {'size': index_path.stat().st_size,
                                            'sha256': student.file_sha256(index_path)}
        manifest = {'schema': CHECKPOINT_SCHEMA, 'protocol_hash': study.key,
                    'state_identity': descriptor['state_identity'],
                    'state_fingerprint_kind': STATE_FINGERPRINT_KIND,
                    'recipe_sha256': descriptor['recipe_sha256'], 'step': descriptor['step'],
                    'files': files, 'native_files': native_files,
                    'weights_sha256': student.json_sha256(weights), 'native_inventory': inventory,
                    'inference_artifact_sha256': student.json_sha256(native_files)}
        manifest['checkpoint_sha256'] = student.json_sha256(manifest)
        student.write_json(pending / 'native_snapshot.json', manifest)
        pending.replace(folder)
        runner.current_cache_slot = str(folder)
        runner.last_native_snapshot_monotonic = time.monotonic()
        return {'cache_path': study.relative(folder), 'checkpoint_sha256': manifest['checkpoint_sha256'],
                'native_files': native_files, 'weights_sha256': manifest['weights_sha256'],
                'inference_artifact_sha256': manifest['inference_artifact_sha256'],
                'native_inventory': inventory, 'local_only': True,
                'availability_policy': 'bounded_local_cache_with_verified_recipe_replay'}
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    finally:
        student._restore_rng(torch, rng)


def _cache_for(study, descriptor):
    root = study.directory / 'native_tensor_cache'
    for folder in (root / 'slot_a', root / 'slot_b'):
        path = folder / 'native_snapshot.json'
        if not path.is_file(): continue
        manifest = json.loads(path.read_text())
        actual = student.json_sha256({k: v for k, v in manifest.items() if k != 'checkpoint_sha256'})
        if actual != manifest.get('checkpoint_sha256'): raise RuntimeError('Native cache manifest changed.')
        if manifest.get('state_identity') == descriptor['state_identity'] and manifest.get('recipe_sha256') == descriptor['recipe_sha256']:
            if descriptor.get('weights_sha256') and manifest['weights_sha256'] != descriptor['weights_sha256']:
                raise RuntimeError('Native cache weights differ from the recorded endpoint.')
            full.validate_files(folder, manifest['files'])
            return folder, manifest
    return None


def _checkpoint_is_materialized(kind, step, final_endpoint, elapsed, cfg):
    return (kind != 'comparison_arm' or bool(final_endpoint) or
            step % int(cfg.get('checkpoint_every_steps', 25)) == 0 or
            elapsed >= float(cfg.get('checkpoint_every_seconds', 900)))


def _save_checkpoint(study, runner, relative, *, kind, seed, step, order=(), tokens=0, metadata=None):
    from v6_checkpoint_io import SegmentedWriter
    metadata = dict(metadata or {})
    sampled = capture_state(runner.model, runner.optimizer, runner.torch, step=step)
    recipe = copy.deepcopy(runner.model._v6_execution_recipe)
    flattened = [ident for window in recipe['windows'] for ident in window]
    if flattened != list(order) or len(recipe['windows']) != step:
        raise RuntimeError('Checkpoint cursor differs from actual executed native update windows.')
    descriptor = {'schema': CHECKPOINT_SCHEMA, 'protocol_hash': study.key, 'kind': kind,
        'method': 'full_parameter', 'adapter_training': False,
        'seed': int(seed), 'step': int(step), 'training_steps': int(step),
        'state_identity': sampled['identity'], 'state_fingerprint_kind': STATE_FINGERPRINT_KIND,
        'parameter_fingerprint_sha256': sampled['parameter_fingerprint_sha256'],
        'all_native_tensor_bytes_hashed_for_this_trial': False,
        'base_model': student.BASE_MODEL, 'base_revision': student.BASE_REVISION,
        'recipe': recipe, 'recipe_sha256': student.json_sha256(recipe),
        'order': list(order), 'example_presentations': len(order), 'tokens': int(tokens),
        'native_parity': runner.parity, **metadata}
    folder = study.directory / relative
    paths = []
    if step == 0:
        # The immutable base weights already exist in the HF download cache.
        # Only empty optimizer/buffers/RNG are written for each seeded initial state.
        with SegmentedWriter(folder / 'initial_runtime') as sink:
            runner.torch.save(_payload(runner, 0), sink)
            sink.finish()
        descriptor['initial_runtime_path'] = study.relative(folder / 'initial_runtime')
        descriptor['initial_runtime_files'] = full._files(folder / 'initial_runtime')
        descriptor['native_weight_source'] = 'pinned_unmodified_base_revision'
        paths.extend(full._record_paths(folder / 'initial_runtime'))
    elif _checkpoint_is_materialized(kind, step, metadata.get('final_endpoint'),
            time.monotonic() - runner.last_native_snapshot_monotonic, runner.cfg):
        descriptor.update(_native_snapshot(study, runner, descriptor))
        # The notebook's store owns its repository-history/retention policy.
        # No local-only checkpoint is misrepresented as remotely recoverable.
        publisher = getattr(study.store, 'publish_native_study_checkpoint', None)
        if callable(publisher) and (kind == 'comparison_arm' or metadata.get('final_endpoint')):
            rng = student._capture_rng(runner.torch)
            try:
                published = publisher(study, descriptor, student._within(study.output, descriptor['cache_path']))
            finally: student._restore_rng(runner.torch, rng)
            if (not isinstance(published, dict) or published.get('verified') is not True or
                not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(published.get('commit_sha', '')))):
                raise RuntimeError('Native checkpoint publisher returned no verified receipt.')
            descriptor['durability_receipt'] = published
    else:
        descriptor['native_weight_source'] = 'verified_execution_recipe_replay_required'
    path = folder / 'checkpoint.json'
    student.write_json(path, descriptor)
    receipt = study.save([*paths, path], label='native checkpoint metadata ' + kind + ' ' + str(step))
    result = {**descriptor, 'descriptor_path': study.relative(path),
              'descriptor_sha256': student.file_sha256(path), 'verified_commit': receipt.get('commit_sha')}
    runner.current_identity = result['state_identity']
    return result


def _read_initial_payload(study, runner, descriptor):
    from v6_checkpoint_io import SegmentedReader
    folder = student._within(study.output, descriptor['initial_runtime_path'])
    for name, item in descriptor['initial_runtime_files'].items():
        study.reader.file(folder / name, expected_sha256=item['sha256'])
    with SegmentedReader(folder) as source:
        return runner.torch.load(source, map_location='cpu', weights_only=True)


def _replay_event(study, runner, descriptor, updates):
    ident = uuid.uuid4().hex
    event = {'schema': SCHEMA, 'protocol_hash': study.key, 'seed': runner.seed,
             'target_state_identity': descriptor['state_identity'],
             'recipe_sha256': descriptor['recipe_sha256'], 'updates': updates,
             'additional_optimizer_executions': len(updates),
             'reason': 'bounded_native_snapshot_cache_or_runtime_recovery',
             'included_in_original_1629_scientific_update_bound': False}
    study.json_record(study.directory / 'replay_compute' / (ident + '.json'), event,
                      label='actual native replay compute')


def _restore_checkpoint(study, runner, descriptor):
    from v6_checkpoint_io import SegmentedReader
    from v6_native_smoke import _copy_native_weights
    if descriptor.get('schema') != CHECKPOINT_SCHEMA or descriptor.get('protocol_hash') != study.key:
        raise RuntimeError('A foreign native gradient checkpoint cannot be restored.')
    if descriptor.get('method') != 'full_parameter' or descriptor.get('adapter_training') is not False:
        raise RuntimeError('A native gradient checkpoint cannot be an adapter.')
    record = study.reader.json(descriptor['descriptor_path'], expected_sha256=descriptor['descriptor_sha256'])
    # A policy may append evaluation labels; the checkpoint's scientific core
    # remains immutable and independently checked.
    for key, value in record.items():
        if descriptor.get(key) != value: raise RuntimeError('Native checkpoint descriptor changed: ' + key)
    if student.json_sha256(descriptor['recipe']) != descriptor['recipe_sha256']:
        raise RuntimeError('Native checkpoint replay recipe changed.')
    if runner.current_identity == descriptor['state_identity']:
        current = capture_state(runner.model, runner.optimizer, runner.torch, step=descriptor['step'])
        if current['identity'] == descriptor['state_identity']:
            return {**current, 'checkpoint': copy.deepcopy(descriptor)}
    runner.current_identity = None
    runner.optimizer.zero_grad(set_to_none=True)
    runner.optimizer.state.clear()
    gc.collect(); runner.torch.cuda.empty_cache()
    cached = _cache_for(study, descriptor) if descriptor['step'] else None
    if descriptor['step'] == 0:
        _copy_native_weights(runner.base_folder, runner.model, runner.torch)
        payload = _read_initial_payload(study, runner, descriptor)
        _restore_payload(runner, payload); del payload
        runner.current_cache_slot = None
    elif cached:
        folder, manifest = cached
        _copy_native_weights(folder / 'model', runner.model, runner.torch)
        with SegmentedReader(folder / 'optimizer_rng') as source:
            payload = runner.torch.load(source, map_location='cpu', weights_only=True)
        _restore_payload(runner, payload); del payload
        runner.current_cache_slot = str(folder)
    else:
        initial = study.state.get('initializations', {}).get(str(runner.seed))
        if initial is None: raise RuntimeError('An evicted native checkpoint has no exact seeded initialization.')
        _restore_checkpoint(study, runner, initial)
        updates = []
        recipe = descriptor['recipe']
        for step, window in enumerate(recipe['windows'], 1):
            study.allow(120)
            rows = runner.ensure_examples(window)
            updates.append(strict_gradient_window(rows, runner.engine, runner.optimizer,
                runner.model, runner.torch, runner.cfg, step=step,
                total_steps=recipe['schedule_total_steps']))
        _replay_event(study, runner, descriptor, updates)
        current = capture_state(runner.model, runner.optimizer, runner.torch, step=descriptor['step'])
        if current['identity'] != descriptor['state_identity']:
            raise RuntimeError('Native replay failed its declared bounded state/RNG/recipe equality; comparison is blocked.')
        # Saving here creates a reusable disk rollback parent. At an endpoint
        # with recorded full files, require exact native serialized weights.
        snapshot = _native_snapshot(study, runner, descriptor)
        if descriptor.get('weights_sha256') and snapshot['weights_sha256'] != descriptor['weights_sha256']:
            raise RuntimeError('Replayed native full weight bytes differ from the retained endpoint.')
    actual = capture_state(runner.model, runner.optimizer, runner.torch, step=descriptor['step'])
    if actual['identity'] != descriptor['state_identity']:
        raise RuntimeError('Disk rollback failed its declared native state/RNG/recipe witness.')
    runner.current_identity = actual['identity']
    return {**actual, 'checkpoint': copy.deepcopy(descriptor)}


def restore_state(model, optimizer, torch, state, *, verify=True):
    runner = getattr(model, '_v6_runner', None)
    if runner is None or 'checkpoint' not in state:
        raise RuntimeError('Full native rollback requires a disk-backed checkpoint descriptor.')
    return _restore_checkpoint(runner.study, runner, state['checkpoint'])['step']


@contextmanager
def temporary_state(model, optimizer, torch, state):
    runner = model._v6_runner
    previous = runner.protected_cache_slot
    restore_state(model, optimizer, torch, state)
    runner.protected_cache_slot = runner.current_cache_slot
    try: yield
    finally:
        try: restore_state(model, optimizer, torch, state)
        finally: runner.protected_cache_slot = previous


class _Runner:
    def __init__(self, study, seed, task_ids):
        study.allow(180)
        self.study, self.seed, self.cfg = study, int(seed), {**study.cfg, 'seed': int(seed)}
        self.model = self.processor = self.tokenizer = self.torch = self.optimizer = self.engine = None
        self.current_identity = self.current_cache_slot = self.protected_cache_slot = None
        self.last_native_snapshot_monotonic = time.monotonic()
        self.examples = {}
        try:
            self.model, self.processor, self.tokenizer, self.torch = full.load_native_model(self.cfg, trainable=True)
            full._seed(self.torch, seed)
            self.model._v6_runner = self
            self.runtime = full._runtime(self.torch)
            self.runtime.update(model_class=type(self.model).__name__, head_chunk_tokens=self.cfg['head_chunk_tokens'])
            previous = study.state.get('learner_runtimes', {}).get(str(seed))
            if previous is not None and previous != self.runtime:
                raise RuntimeError('The native gradient runtime changed across resumed evidence.')
            if previous is None:
                study.save(updates={'learner_runtimes': {str(seed): self.runtime}}, label='native learner runtime')
            self.model._v6_execution_recipe = {'protocol_hash': study.key, 'seed': self.seed,
                'base_revision': student.BASE_REVISION, 'runtime_sha256': student.json_sha256(self.runtime),
                'config_sha256': student.json_sha256(full._scientific_config(self.cfg)),
                'windows': [], 'schedule_total_steps': None}
            from huggingface_hub import snapshot_download
            self.base_folder = Path(snapshot_download(student.BASE_MODEL, revision=student.BASE_REVISION,
                                                       local_files_only=True))
            self.optimizer = full._optimizer(self.model, self.cfg)
            self.parameter_count = full.parameter_audit(self.model, self.optimizer)['native_parameter_count']
            proof = study.state.get('native_update_evidence')
            if proof:
                actual_proof = study.reader.json(proof['path'], expected_sha256=proof['sha256'])
                if (actual_proof.get('method') != 'full_parameter' or actual_proof.get('adapter_training') is not False or
                    actual_proof.get('protocol_hash') != study.key or
                    actual_proof.get('elements_in_changed_native_tensors_with_gradient', 0) <= 0):
                    raise RuntimeError('The registered first native update evidence changed.')
                self.model._v6_first_update_audited = True
            self.ensure_examples(task_ids)
            from v4_training import ChunkedPolicyLogprobs
            self.engine = ChunkedPolicyLogprobs({'model': self.model}, self.cfg['head_chunk_tokens'])
            rng = student._capture_rng(self.torch)
            self.parity = self.engine.verify_native(next(iter(self.examples.values())), self.cfg['native_parity_tolerance'])
            student._restore_rng(self.torch, rng)
            initial = study.state.get('initializations', {}).get(str(seed))
            if initial is None:
                initial = _checkpoint_from_file(study, study.directory / 'initializations' / str(seed) / 'checkpoint.json')
            if initial is None:
                initial = _save_checkpoint(study, self, 'initializations/' + str(seed),
                    kind='same_seed_initialization', seed=seed, step=0,
                    metadata={'selection_seed': study.settings['selection_seed'], 'zero_updates': True})
            study.save(updates={'initializations': {str(seed): initial}}, label='native initialized state')
            self.initialization = initial
            self.initial = _restore_checkpoint(study, self, initial)
        except BaseException:
            self.close(); raise

    def ensure_examples(self, ids):
        ids = list(dict.fromkeys(ids))
        missing = [ident for ident in ids if ident not in self.examples]
        if missing:
            encoded, rejected = student.encode_rows(self.study.task_rows(missing), self.tokenizer, self.cfg)
            admission = {'schema': SCHEMA, 'protocol_hash': self.study.key, 'seed': self.seed,
                'admitted': [{'task_id': e['task_id'], 'sequence_tokens': len(e['input_ids']),
                    'supervised_tokens': e['supervised_token_count'], 'messages_sha256': e['messages_sha256']}
                    for e in encoded], 'rejected': rejected, 'truncated': False}
            cohort = student.json_sha256(missing)
            self.study.json_record(self.study.directory / 'admission' / (str(self.seed) + '_' + cohort + '.json'),
                                   admission, label='complete native study admission')
            if rejected or len(encoded) != len(missing):
                raise RuntimeError('A registered native study example failed complete admission; no substitute is allowed.')
            self.examples.update({e['task_id']: e for e in encoded})
        return [self.examples[ident] for ident in ids]

    def restore_initial(self):
        return restore_state(self.model, self.optimizer, self.torch, self.initial)

    def close(self):
        if self.model is not None: self.model._v6_runner = None
        if self.torch is not None and self.model is not None:
            student._clear_memory(self.torch, self.model, self.optimizer)
        self.engine = self.optimizer = self.model = self.processor = self.tokenizer = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available(): self.torch.cuda.empty_cache()


def read_quality_rows(cfg, output, store):
    """Bind the V6 weighted >90 decision, never the legacy admission flag."""
    from v6_topk import enabled as ranked_enabled, study_rows
    if ranked_enabled(cfg): return study_rows(cfg,output,store)
    reader = VerifiedArtifacts(store, output)
    rows = reader.json('curation/accepted_train.json')
    expected_curation = cfg.get('curation_provenance', {}).get('curation_identity_sha256')
    if not re.fullmatch(r'[0-9a-f]{64}', str(expected_curation or '')):
        raise RuntimeError('The native study requires the immutable V6 weighted curation identity.')
    enriched = []
    for row in rows:
        row = copy.deepcopy(row)
        admission = row.get('quality_admission', {})
        decision = admission.get('decision', {})
        reference = reader.json(admission['record_path'])
        quality = decision.get('quality_100')
        if (reference.get('curation_identity_sha256') != expected_curation or
            reference.get('accepted_target_id') != row.get('task_id') or
            reference.get('decision') != decision or decision.get('accepted') is not True or
            decision.get('fresh_render_verified') is not True or
            decision.get('quality_100_is_weighted') is not True or
            type(quality) not in (float, int) or not math.isfinite(quality) or not 90 < quality <= 100):
            raise RuntimeError('The study target does not establish a current weighted >90 decision.')
        from v5_campaign import verify_render_evidence, verify_judge_evidence
        rendered = reference['admitted_render']
        verify_render_evidence(reader, rendered)
        if rendered.get('success') is not True: raise RuntimeError('Accepted native-study target did not render.')
        judge_path = reference['admitted_judge_path']
        score = verify_judge_evidence(reader, judge_path, admission['judge_fingerprint'])
        row['fresh_quality_score100'] = quality
        row['quality_evidence'] = {'selected_target_id': row['task_id'],
            'curation_identity_sha256': expected_curation, 'reference_path': admission['record_path'],
            'reference_sha256': student.file_sha256(reader.file(admission['record_path'])),
            'judge_path': judge_path, 'judge_sha256': student.file_sha256(reader.file(judge_path)),
            'judge_fingerprint': admission['judge_fingerprint'], 'quality_100': quality,
            'quality_100_is_weighted': True, 'axes': score.get('axes'),
            'frame_paths': list(rendered.get('frame_paths', [])),
            'evidence_kind': 'fresh_executed_selected_target_with_registered_weighted_gate'}
        enriched.append(row)
    return enriched


def core_benchmark_exposure(output, store):
    """Read the committed core cohort, independently of benchmark runtime state.

    A frozen task is treated as exposed even if its generation has not finished.
    Only task identities are consulted; scores and model outputs cannot affect
    the study's fresh panel selection.
    """
    from v6_gradient_protocol import digest, task_identity
    protocol = VerifiedArtifacts(store, output).json('v6_benchmarks/protocol.json')
    if (protocol.get('schema') != 'rl43d-v6-benchmark-protocol.v1' or
        protocol.get('protocol_sha256') != digest({k: v for k, v in protocol.items()
                                                  if k != 'protocol_sha256'})):
        raise RuntimeError('The committed core benchmark cohort identity changed.')
    tasks = protocol.get('threejs_tasks')
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError('The core benchmark does not bind its actual Three.js cohort.')
    for task in tasks: task_identity(task)
    return tasks


def assert_fresh_panels_not_exposed(output, store, manifest):
    """Block later widening of core evaluation into a registered fresh panel."""
    from v6_gradient_protocol import _excluded_keys, _overlaps
    exposed = _excluded_keys(core_benchmark_exposure(output, store))
    for name in ('search_loss', 'search_dev_probe', 'confirm_test'):
        panel = manifest.get('panels', {}).get(name)
        if not isinstance(panel, dict) or not isinstance(panel.get('records'), list):
            raise RuntimeError('The native study does not bind its fresh ' + name + ' panel.')
        if any(_overlaps(record, exposed) for record in panel['records']):
            raise RuntimeError('The core benchmark exposed a registered fresh study panel: ' + name)
    return True


def prepare(cfg, output, store, *, regular_sft, accepted_rows=None, population_tasks=None,
            benchmark_tasks=None, dev_loss_rows=None, evaluated_tasks=()):
    """Register the complete post-SFT study after the core native release.

    regular_sft binds the already verified release commit and inference files.
    No outcome from confirmation may enter this registration or later selection.
    """
    from v6_gradient_protocol import build_protocol, preregister_study, validate_manifest
    output = Path(output).resolve(); cfg = full.resolve_config(cfg)
    required = ('repo_id', 'revision', 'files', 'training_receipt')
    if not isinstance(regular_sft, dict) or any(key not in regular_sft for key in required):
        raise RuntimeError('The study requires the complete published native SFT comparator.')
    if regular_sft['repo_id'] != 'TimeLordRaps/Qwen3.5-9B-3D-AGENT' or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(regular_sft['revision'])):
        raise RuntimeError('The ordinary full SFT comparator must have its correct immutable model commit.')
    full.validate_training_receipt(regular_sft['training_receipt'])
    if regular_sft.get('verified') is not True or regular_sft.get('standalone_reload_verified') is not True:
        raise RuntimeError('The ordinary SFT model has not been independently verified and published.')
    sources = dict(cfg.get('source_hashes', {}))
    for name in ('v6_gradient_study.py', 'v6_gradient_protocol.py', 'v6_gradient_evaluation.py',
                 'v6_full_training.py', 'v6_checkpoint_io.py', 'v6_native_smoke.py'):
        path = Path(__file__).with_name(name)
        if not path.is_file() or sources.get(name) != student.file_sha256(path):
            raise RuntimeError('Actual native study source is absent or differs from registration: ' + name)
    reader = VerifiedArtifacts(store, output)
    accepted_rows = read_quality_rows(cfg, output, store) if accepted_rows is None else list(accepted_rows)
    if regular_sft['training_receipt'].get('corpus_fingerprint') != student.corpus_fingerprint(accepted_rows):
        raise RuntimeError('The published ordinary SFT comparator used a different accepted corpus.')
    from v6_topk import enabled as ranked_enabled, NAME as RANKED_NAME, study_rows
    ranked_mode = ranked_enabled(cfg)
    # Direct callers must use the explicitly registered active admission semantics.
    for row in accepted_rows:
        decision = row.get('quality_admission', {}).get('decision', {})
        value = decision.get('quality_100')
        if (decision.get('accepted') is not True or decision.get('quality_100_is_weighted') is not True or
            type(value) not in (int, float) or not math.isfinite(value) or not (0 <= value <= 100 if ranked_mode else 90 < value <= 100)
            or (ranked_mode and decision.get('selection_policy') != RANKED_NAME)):
            raise RuntimeError('A target lacks the registered active admission policy.')
    if ranked_mode:
        accepted_rows = accepted_rows + study_rows(cfg,output,store,controls=True)
    population_tasks = reader.json('data/tasks.json') if population_tasks is None else list(population_tasks)
    benchmark_tasks = reader.json('data/benchmark_tasks.json') if benchmark_tasks is None else list(benchmark_tasks)
    dev_loss_rows = reader.json('data/dev_loss_rows.json') if dev_loss_rows is None else list(dev_loss_rows)
    exposed_tasks = list(core_benchmark_exposure(output, store)) + list(evaluated_tasks)
    definition = build_protocol(cfg, parent_campaign_hash=cfg['campaign_hash'], source_hashes=sources)
    if ranked_mode:
        definition['selection']['control_universe'] = 'Next64 rankable saved-evidence rows outside the entire regular-SFT top512 corpus.'
        definition['selection']['control_limit'] = 'Rank-selected saved grades, not strict >90 passes; controls exclude all512 regular-SFT rows.'
        definition['ranked_selection'] = copy.deepcopy(cfg['ranked_selection'])
        definition['definition_hash'] = student.json_sha256({k:v for k,v in definition.items() if k != 'definition_hash'})
    definition['regular_sft_baseline'] = {'repo_id': regular_sft['repo_id'], 'revision': regular_sft['revision'],
        'inference_artifact_sha256': student.json_sha256(regular_sft['files']),
        'training_identity_sha256': regular_sft['training_receipt']['training_identity_sha256'],
        'selected_step': regular_sft['training_receipt']['selected_step'],
        'selection': 'original fixed development NLL; no confirmation-test selection'}
    if regular_sft.get('storage_backend') == 'google_drive':
        release = regular_sft.get('release_receipt', {})
        if (release.get('storage_backend') != 'google_drive'
                or release.get('commit_sha') != regular_sft['revision']
                or release.get('files') != regular_sft['files']):
            raise RuntimeError('The Drive SFT comparator has no matching immutable release receipt.')
        definition['regular_sft_baseline'].update(storage_backend='google_drive',
            revision_kind=release.get('revision_kind'),
            drive_manifest_sha256=release.get('drive_manifest_sha256'))
    manifest = preregister_study(definition, accepted_rows, population_tasks, benchmark_tasks,
                                 dev_loss_tasks=dev_loss_rows, excluded_tasks=exposed_tasks)
    assert_fresh_panels_not_exposed(output, store, manifest)
    key = manifest['protocol_hash']
    base = {'policy_schema': POLICY_SCHEMA, 'policy_id': 'base', 'arm': 'untrained_base',
            'method': 'full_parameter', 'adapter_training': False, 'training_steps': 0,
            'base_model': student.BASE_MODEL, 'base_revision': student.BASE_REVISION,
            'source_kind': 'pinned_base', 'native_policy_sha256': student.json_sha256([student.BASE_MODEL, student.BASE_REVISION])}
    baseline = {'policy_schema': POLICY_SCHEMA, 'policy_id': 'regular_sft', 'arm': 'regular_full_sft',
        'method': 'full_parameter', 'adapter_training': False, 'source_kind': 'published_native_model',
        'repo_id': regular_sft['repo_id'], 'revision': regular_sft['revision'], 'files': regular_sft['files'],
        'training_steps': regular_sft['training_receipt']['selected_step'], 'budget_matched_to_short_arms': False,
        'native_policy_sha256': student.json_sha256(regular_sft['files']),
        'weights_sha256': student.json_sha256({k: v for k, v in regular_sft['files'].items() if k.endswith('.safetensors')}),
        'inference_artifact_sha256': student.json_sha256(regular_sft['files']),
        'local_folder': 'v6_full_model', 'training_receipt': regular_sft['training_receipt']}
    if regular_sft.get('storage_backend') == 'google_drive':
        baseline.update(storage_backend='google_drive',
            release_receipt=copy.deepcopy(regular_sft['release_receipt']))
    policies = {'base': base, 'regular_sft': baseline}
    existing = store.state.get('active_gradient_study')
    if existing:
        if existing != key: raise RuntimeError('A different native study is already registered; evidence cannot be mixed.')
        prior = store.state['gradient_studies'][key]
        restored = reader.json(prior['manifest_path'], expected_sha256=prior['manifest_sha256'])
        validate_manifest(restored)
        if restored != manifest or prior.get('baseline_policies') != policies:
            raise RuntimeError('Native study population, definition or published baseline changed.')
        return {'status': 'completed', 'registered': True, 'study_executed': False, 'manifest': restored}
    path = output / manifest['study_dir'] / 'manifest.json'
    student.write_json(path, manifest)
    update = {'protocol_hash': key, 'manifest_path': path.relative_to(output).as_posix(),
        'manifest_sha256': student.file_sha256(path), 'baseline_policies': policies,
        'status': 'registered_pending_execution', 'student_schema': SCHEMA,
        'parent_campaign_hash': cfg['campaign_hash'], 'published_model_is_regular_full_sft': True,
        'study_does_not_replace_published_model_from_test_results': True}
    full._verified_store_save(store, [path], {'active_gradient_study': key, 'gradient_studies': {key: update}},
                              'Register full-parameter post-SFT study and untouched confirmation panel')
    return {'status': 'completed', 'registered': True, 'study_executed': False, 'manifest': manifest}


def load_manifest(cfg, output, store):
    from v6_gradient_protocol import validate_manifest, verify_execution
    key = store.state.get('active_gradient_study')
    if not re.fullmatch(r'[0-9a-f]{64}', str(key or '')): raise RuntimeError('No native post-SFT study is registered.')
    state = store.state['gradient_studies'][key]
    manifest = VerifiedArtifacts(store, output).json(state['manifest_path'], expected_sha256=state['manifest_sha256'])
    validate_manifest(manifest)
    verify_execution(cfg, manifest['definition'], directory=Path(__file__).resolve().parent)
    assert_fresh_panels_not_exposed(output, store, manifest)
    if manifest['definition']['parent_campaign_hash'] != cfg['campaign_hash']:
        raise RuntimeError('Native study belongs to a different parent experiment.')
    return manifest


def _verify_replay_loss(study, runner, descriptor):
    expected = descriptor.get('endpoint_search_loss', descriptor.get('search_loss'))
    if isinstance(expected, dict): expected = expected.get('nll')
    if expected is None and descriptor.get('probe_task_id'):
        row = next((row for row in _read_probe_rows(study) if row['task_id'] == descriptor['probe_task_id']), None)
        if row: expected = row.get('after_loss')
    if expected is None: return {'performed': False, 'reason': 'No endpoint search-loss observation was registered.'}
    dev = runner.ensure_examples(_loss_ids(study))
    result = _loss(study, runner, dev, panel='replay_validation_' + uuid.uuid4().hex)
    if result['nll'] != expected:
        raise RuntimeError('Replayed full native endpoint differs on its complete registered search-loss panel.')
    return {'performed': True, 'verified': True, 'expected_mean_nll': expected,
            'observed_mean_nll': result['nll'], 'loss_measurement': result,
            'scope': 'Complete registered loss panel equality; this is separate from full native file hashes.'}


def _verify_scored_replay(study, runner, reference, *, measured_key, own_example=None):
    expected = reference[measured_key]
    actual = _loss(study, runner, runner.ensure_examples(_loss_ids(study)),
                   panel='selected_replay_validation_' + uuid.uuid4().hex)
    if (actual['nll'] != expected['nll'] or actual['row_losses'] != expected['row_losses']):
        raise RuntimeError('A selected native replay changed its complete registered search-loss observations.')
    result = {'verified': True, 'search_loss': actual, 'additional_verification_forward_examples': len(actual['row_losses']),
              'scope': 'Full registered loss cohort plus bounded state witness; not an all-tensor digest of the original transient trial.'}
    if own_example is not None:
        own = _loss(study, runner, [own_example], panel='own_replay_validation_' + uuid.uuid4().hex)
        if own['nll'] != reference['own_loss_after']:
            raise RuntimeError('A replayed native probe changed its own-example diagnostic.')
        result['own_example'] = own
        result['additional_verification_forward_examples'] += 1
    return result


def _restore_hf_sft_comparator(output, descriptor):
    """Legacy Hub publication route; never used for a Drive release."""
    from huggingface_hub import hf_hub_download
    folder = Path(output) / 'native_gradient_sft_baseline'
    folder.mkdir(exist_ok=True)
    for name, item in descriptor['files'].items():
        destination = student._within(folder, name)
        if destination.is_file() and student.file_sha256(destination) == item['sha256']:
            continue
        cached = Path(hf_hub_download(descriptor['repo_id'], name, revision=descriptor['revision'],
                                     token=os.environ.get('HF_TOKEN'))).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        try:
            os.link(cached, destination)
        except OSError:
            shutil.copy2(cached, destination)
    full.validate_files(folder, descriptor['files'])
    return folder


@contextmanager
def materialize_policy(cfg, output, store, manifest, descriptor):
    """Yield one exact native policy bundle, freeing the learner before yield."""
    output = Path(output).resolve()
    if descriptor.get('method') != 'full_parameter' or descriptor.get('adapter_training') is not False:
        raise RuntimeError('Native study evaluation refuses an adapter policy.')
    if descriptor.get('source_kind') == 'pinned_base' or descriptor.get('no_update_outcome') is True:
        yield {'folder': None, 'source_kind': 'pinned_base', 'files': None,
               'inference_artifact_sha256': student.json_sha256([student.BASE_MODEL, student.BASE_REVISION]),
               'evidence': {'representation': 'pinned_native_base', 'base_revision': student.BASE_REVISION,
                            'no_update_outcome': descriptor.get('no_update_outcome') is True}}
        return
    if descriptor.get('source_kind') == 'published_native_model':
        folder = student._within(output, descriptor['local_folder'])
        files = descriptor['files']
        try: full.validate_files(folder, files)
        except (OSError, RuntimeError):
            if descriptor.get('storage_backend') == 'google_drive':
                from v6_drive_release import hydrate_candidate
                folder = output / 'native_gradient_sft_baseline'
                restored = hydrate_candidate(cfg, output, store, descriptor['release_receipt'], folder)
                if restored['files'] != files or restored['revision'] != descriptor['revision']:
                    raise RuntimeError('Restored Drive comparator differs from the registered study policy.')
                full.validate_files(folder, files)
            else:
                folder = _restore_hf_sft_comparator(output, descriptor)
        yield {'folder': str(folder), 'source_kind': 'native_full_checkpoint', 'files': files,
               'inference_artifact_sha256': student.json_sha256(files),
               'evidence': {'representation': 'published_native_full_parameter_model',
                   'repo_id': descriptor['repo_id'], 'revision': descriptor['revision'],
                   'storage_backend': descriptor.get('storage_backend', 'huggingface'),
                   'inference_files_verified': True, 'weights_sha256': descriptor['weights_sha256']}}
        return
    study = _Study(cfg, output, store, manifest)
    cached = _cache_for(study, descriptor)
    runner = None; replay_verification = None
    try:
        if cached is None:
            runner = _Runner(study, descriptor['seed'], list(descriptor['order']) + _loss_ids(study))
            _restore_checkpoint(study, runner, descriptor)
            replay_verification = _verify_replay_loss(study, runner, descriptor)
            cached = _cache_for(study, descriptor)
            if cached is None: raise RuntimeError('Native policy replay produced no verified native files.')
        folder, native = cached
        if descriptor.get('weights_sha256') and native['weights_sha256'] != descriptor['weights_sha256']:
            raise RuntimeError('Materialized native policy differs from its registered native weights.')
        evidence = {'representation': 'full_native_parameters_from_verified_checkpoint_or_replay',
            'training_method': 'full_parameter', 'adapter_training': False,
            'recipe_sha256': descriptor['recipe_sha256'], 'state_identity': descriptor['state_identity'],
            'state_fingerprint_kind': STATE_FINGERPRINT_KIND,
            'all_native_tensor_bytes_hashed_for_every_transient_trial': False,
            'checkpoint_sha256': native['checkpoint_sha256'],
            'weights_sha256': native['weights_sha256'], 'inference_artifact_sha256': native['inference_artifact_sha256'],
            'inference_files_verified': True, 'replay_loss_verification': replay_verification}
        record = {'schema': SCHEMA, 'policy_id': descriptor['policy_id'], 'evidence': evidence,
                  'files': native['native_files']}
        path = study.directory / 'materializations' / (descriptor['policy_id'] + '.json')
        prior = study.reader.json(path, required=False)
        if prior:
            if prior['files'] != record['files'] or prior['evidence']['weights_sha256'] != evidence['weights_sha256']:
                raise RuntimeError('A resumed evaluation materialized different native policy bytes.')
        else: study.json_record(path, record, label='actual native evaluation materialization')
    finally:
        if runner is not None: runner.close()
    yield {'folder': str(folder / 'model'), 'source_kind': 'native_full_checkpoint',
           'files': native['native_files'], 'evidence': evidence,
           'inference_artifact_sha256': native['inference_artifact_sha256']}


def replay_compute(cfg, output, store, manifest):
    study = _Study(cfg, output, store, manifest)
    records = list(_tracked_json(study, 'replay_compute', lambda name: name.endswith('.json')))
    updates = [update for record in records for update in record['updates']]
    return {'events': len(records), **_update_cost(updates),
            'additional_to_scientific_trial_and_arm_dose': True,
            'uncommitted_interrupted_replay_compute_may_be_unobserved': True}
