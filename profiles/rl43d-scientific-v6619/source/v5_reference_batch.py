"""Bounded true batching for fresh-render judgments, separate from the old rubric.

The immutable V5 judge still owns the model, processor, image preparation, exact
single-row prompt and assessment schema.  This adapter changes execution only:
it pads several independently rendered scenes into one greedy generate call.
The original judge identity is retained; a second, explicit execution identity
records batching, memory limits and fallbacks.  Bitwise equivalence is NOT
claimed.  No model is loaded at import time, and this module writes no Hub data.

The curation coordinator must durably save every returned judgment before
admission.  When a durable cache wraps ``judge.score``, pass its unwrapped,
bound score callable as ``serial_score``: metadata must be complete before the
coordinator commits judge.json, never added after a remote commit.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
import time
import uuid

from v5_judge import (
    JUDGE_REPO, JUDGE_REVISION, JUDGE_SYSTEM_PROMPT, SCHEMA,
    WARMUP_POLICY, _error, _now, _safe, _sha, _write,
    calibration_gate, validate_assessment,
)
from v5_reference_autotune import (resolve_autotune_policy, runtime_binding,
    autotune_reference_batch, raise_if_fatal_cuda, is_cuda_oom)


POLICY_SCHEMA = "rl43d-v5.1.1-reference-batch.v1"
EXECUTION_SCHEMA = "rl43d-v5.1.1-reference-batch-execution.v1"


def _integer(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer from {lower} through {upper}.")
    return value


def resolve_policy(cfg):
    """Resolve explicit execution limits without altering scientific defaults.

    This is a search ceiling, never an inferred GPU capacity. Actual production
    limits require fresh native full-output and ordinary-throughput measurements.
    Longer valid rows retain the original singleton path without truncation.
    """
    if not isinstance(cfg, Mapping):
        raise ValueError("Reference batching requires a configuration mapping.")
    override = cfg.get("reference_batch") or {}
    if not isinstance(override, Mapping):
        raise ValueError("reference_batch must be an execution-policy mapping.")
    autotune = resolve_autotune_policy(cfg)
    maximum = _integer(override.get("maximum_batch_size", autotune["search_maximum_batch_size"]),
                       "maximum_batch_size", 1, autotune["search_maximum_batch_size"])
    input_limit = _integer(cfg.get("judge_max_input_tokens", 16384), "judge_max_input_tokens", 1024, 262143)
    new_tokens = _integer(cfg.get("judge_max_new_tokens", 1024), "judge_max_new_tokens", 128, 4096)
    seconds = cfg.get("judge_max_seconds", 180)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 15 <= seconds <= 600:
        raise ValueError("judge_max_seconds must retain a finite supported original allowance.")
    if input_limit + new_tokens > 262144:
        raise ValueError("The original per-row input and output allowances exceed the context ceiling.")
    input_budget = _integer(override.get("maximum_padded_input_tokens", maximum * input_limit),
                            "maximum_padded_input_tokens", 1024, 256 * 262144)
    total_budget = _integer(override.get("maximum_padded_input_and_completion_tokens", input_budget + maximum * new_tokens),
                            "maximum_padded_input_and_completion_tokens", 1024 + new_tokens, 256 * 262144)
    enabled = override.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("reference_batch.enabled must be boolean.")
    policy = {
        "schema": POLICY_SCHEMA, "enabled": enabled,
        "scope": "fresh_reference_judgments_only",
        "maximum_batch_size": maximum,
        "maximum_padded_input_tokens": input_budget,
        "maximum_padded_input_and_completion_tokens": total_budget,
        "autotune": autotune, "maximum_batch_size_is_search_ceiling": True,
        "runtime_capacity_requires_current_gpu_measurement": True,
        "per_row_input_limit": input_limit,
        "max_new_tokens": new_tokens, "max_generation_seconds": float(seconds),
        "context_ceiling": 262144, "padding_side": "left",
        "do_sample": False, "enable_thinking": False,
        "source_order_preserved": True, "no_input_truncation": True,
        "model_precision_rubric_and_acceptance_thresholds_unchanged": True,
        "legacy_judge_fingerprint_retained": True,
        "separate_execution_fingerprint_required": True,
        "bitwise_equivalence_to_serial_inference_claimed": False,
        "singleton_policy": "original_score_with_complete_original_allowances",
        "batch_failure_policy": "record_bisect_and_try_original_singleton_without_losing_rows",
        "worker_capacity_policy": "select_measured_native_capacity_then_reduce_after_batch_failure",
        "invalid_schema_policy": "one_original_single_row_schema_retry",
        "max_time_scope": "wall_seconds_for_each_actual_generate_call",
        "calibration_policy": "verify_selected_measured_size_with_actual_good_blank_groups",
        "completed_judgments_require_durable_save_before_admission": True,
    }
    unknown = set(override) - set(policy)
    if unknown:
        raise ValueError("Unknown reference-batch execution settings: " + ", ".join(sorted(unknown)))
    mutable = {"enabled", "maximum_batch_size", "maximum_padded_input_tokens", "maximum_padded_input_and_completion_tokens"}
    for key, value in override.items():
        if key not in mutable and value != policy[key]:
            raise ValueError("Reference batching cannot redefine the original scoring contract: " + key)
    return policy


def bounded_groups(lengths, maximum_size, input_budget, total_budget, max_new_tokens):
    """Stable groups bounded by padded input and reserved output, no truncation."""
    groups, current = [], []
    for index, length in enumerate(lengths):
        _integer(length, "prompt length", 1, 262144)
        proposal = current + [index]
        width = max(lengths[item] for item in proposal)
        if current and (len(proposal) > maximum_size or len(proposal) * width > input_budget
                        or len(proposal) * (width + max_new_tokens) > total_budget):
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


class ReferenceBatchJudge:
    """Composition adapter; never mutate ``judge.config`` or ``judge.fingerprint``."""

    def __init__(self, judge, policy=None, *, serial_score=None):
        self.judge = judge
        cfg = copy.deepcopy(judge.cfg)
        if policy is not None:
            cfg["reference_batch"] = copy.deepcopy(policy)
        from v6_parallel_execution import execution_policy
        self.policy = execution_policy(resolve_policy(cfg))
        if not self.policy["enabled"]:
            raise ValueError("A disabled reference-batch policy must not initialize a batched adapter.")
        for policy_key, original_key in (("per_row_input_limit", "input_limit"),
                                         ("max_new_tokens", "max_new_tokens"),
                                         ("max_generation_seconds", "max_generation_seconds")):
            if self.policy[policy_key] != judge.config[original_key]:
                raise ValueError("Reference batching may not change original judge allowances.")
        self.serial_score = serial_score or judge.score
        if not callable(self.serial_score):
            raise ValueError("Reference batching requires an original bound score callable.")
        self.backend_source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.autotuner_source_sha256 = hashlib.sha256(Path(__file__).with_name("v5_reference_autotune.py").read_bytes()).hexdigest()
        self.runtime_nonce = uuid.uuid4().hex
        self.autotune_report = None
        self.autotune_evidence = None
        self._selected_limits_fingerprint = None
        self.runtime_limits = {"maximum_batch_size": 1,
            "maximum_padded_input_tokens": self.policy["per_row_input_limit"],
            "maximum_padded_input_and_completion_tokens": self.policy["per_row_input_limit"] + self.policy["max_new_tokens"],
            "maximum_profile_prompt_tokens": self.policy["per_row_input_limit"],
            "maximum_profile_pixel_patches": None, "maximum_total_input_pixel_patches": None,
            "required_headroom_bytes": None}
        self.execution_fingerprint = _sha({"schema": EXECUTION_SCHEMA,
            "semantic_judge_fingerprint": judge.fingerprint, "policy": self.policy,
            "backend_source_sha256": self.backend_source_sha256,
            "autotuner_source_sha256": self.autotuner_source_sha256, "runtime_nonce": self.runtime_nonce,
            "capacity_status": "unmeasured"})
        self.effective_batch_size = 1
        self.calibration = {"passed": False, "status": "not_run"}

    def autotune(self, requests, output_dir, *, deadline_unix=None):
        self.judge._ready()
        return autotune_reference_batch(self, requests, output_dir, deadline_unix=deadline_unix)

    def _apply_autotune_report(self, report, path):
        """Bind one current-runtime measurement; never accept a saved GPU receipt."""
        self.autotune_report = copy.deepcopy(report)
        self.autotune_evidence = {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "runtime_binding_fingerprint": report.get("runtime_binding_fingerprint"), "status": report.get("status")}
        if report.get("status") != "selected":
            return
        live = runtime_binding(self)
        if not live["device"]["cuda_available"] or report.get("runtime_binding_fingerprint") != _sha(live):
            raise RuntimeError("A selected reference capacity requires this live CUDA model and runtime.")
        limits = copy.deepcopy(report["selected_runtime_limits"])
        maximum = _integer(limits.get("maximum_batch_size"), "selected maximum_batch_size", 1, self.policy["maximum_batch_size"])
        if maximum != report.get("selected_batch_size"):
            raise RuntimeError("Selected capacity and runtime batch size disagree.")
        for key in ("maximum_padded_input_tokens", "maximum_padded_input_and_completion_tokens"):
            limits[key] = min(_integer(limits.get(key), key, 1, 256 * 262144), self.policy[key])
        self.runtime_limits = limits
        self._selected_limits_fingerprint = _sha(limits)
        self.effective_batch_size = maximum
        self.execution_fingerprint = _sha({"schema": EXECUTION_SCHEMA,
            "semantic_judge_fingerprint": self.judge.fingerprint, "policy": self.policy,
            "backend_source_sha256": self.backend_source_sha256, "autotuner_source_sha256": self.autotuner_source_sha256,
            "runtime_nonce": self.runtime_nonce, "runtime_limits": self.runtime_limits,
            "autotune_evidence": self.autotune_evidence})

    def _assert_autotuned(self):
        if not self.autotune_report or self.autotune_report.get("status") != "selected":
            raise RuntimeError("Reference batching requires a selected current-runtime GPU capacity measurement.")
        live = runtime_binding(self)
        if not live["device"]["cuda_available"] or _sha(live) != self.autotune_report.get("runtime_binding_fingerprint"):
            raise RuntimeError("Reference capacity measurements belong to a different model, device, process or source implementation.")
        if _sha(self.runtime_limits) != self._selected_limits_fingerprint or not 1 <= self.effective_batch_size <= self.runtime_limits["maximum_batch_size"]:
            raise RuntimeError("Production execution limits differ from the measured selected envelope.")

    def _execution(self):
        return {"schema": EXECUTION_SCHEMA, "fingerprint": self.execution_fingerprint,
                "semantic_judge_fingerprint": self.judge.fingerprint,
                "backend_source_sha256": self.backend_source_sha256,
                "autotuner_source_sha256": self.autotuner_source_sha256,
                "runtime_nonce": self.runtime_nonce, "runtime_limits": copy.deepcopy(self.runtime_limits),
                "autotune_evidence": copy.deepcopy(self.autotune_evidence),
                "policy": copy.deepcopy(self.policy),
                "effective_maximum_batch_size_at_scoring": self.effective_batch_size}

    def _new_state(self, request, *, controls=False):
        task = request["task"]
        root = Path(request["output_dir"])
        root.mkdir(parents=True, exist_ok=True)
        kind = request.get("evidence_kind", "executed") if controls else "executed"
        render = request.get("render")
        execution = {key: render.get(key) for key in ("status", "success", "reason", "html_path", "frame_paths",
            "renderer_fingerprint", "view_actions", "failure_scope", "failure_category", "retryable", "dependency_requests", "blocked_requests")
            if key in render} if isinstance(render, Mapping) else None
        result = {"schema": SCHEMA, "valid": False, "status": "invalid", "quality_100": None, "confidence": None,
            "evidence_kind": kind, "judge_fingerprint": self.judge.fingerprint,
            "judge_config": copy.deepcopy(self.judge.config), "model_id": JUDGE_REPO, "revision": JUDGE_REVISION,
            "precision": self.judge.config["precision"], "attempts": [], "images": [], "batch_events": [],
            "created_at_utc": _now(), "task_id": task.get("task_id", task.get("id")),
            "runtime_execution_verified": bool(kind == "executed" and isinstance(render, Mapping) and render.get("success") is True),
            "execution_evidence": execution, "unknown_imputed_as_zero": False,
            "reference_execution_fingerprint": self.execution_fingerprint,
            "reference_batch_execution": self._execution()}
        if controls:
            result.update(calibration_control=True, used_for_dataset_admission=False)
        state = {"request": request, "root": root, "result": result, "images": []}
        try:
            if kind not in {"preview", "executed"}:
                raise ValueError("Calibration evidence must retain its actual preview/executed type.")
            if kind == "executed" and (not isinstance(render, dict) or render.get("success") is not True):
                result.update(status="not_scored", reason="successful_execution_required",
                              render_status=render.get("status") if isinstance(render, dict) else None)
                return state
            frames = request["frame_paths"]
            if kind == "executed" and render.get("frame_paths") is not None:
                recorded = {str(Path(path).resolve()) for path in render["frame_paths"]}
                if not frames or any(str(Path(path).resolve()) not in recorded for path in frames):
                    raise ValueError("Supplied executed images must be captures recorded by this rendering result.")
            prompt = task.get("prompt_text", task.get("prompt"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Task requires nonempty prompt_text or prompt.")
            state["images"], result["images"] = self.judge._prepare_images(frames)
            # Keep this observation and its insertion order exactly equal to
            # the immutable ExternalVisualJudge.score first-attempt prompt.
            observation = {"scene_task": prompt, "expected_objects": task.get("expected_objects", []),
                "source_complexity_level": task.get("level", task.get("complexity_level")),
                "evidence_kind": kind,
                "evidence_limit": "Publisher preview; current runtime execution has not been verified." if kind == "preview"
                    else "Captures of one executed document; interaction actions and views are not guaranteed exhaustive or calibrated.",
                "recorded_view_actions": render.get("view_actions", []) if isinstance(render, dict) else []}
            state["observation_text"] = json.dumps(observation, ensure_ascii=False)
            state["messages"] = self._messages(state, state["observation_text"])
            from v6_grading import enabled, ledger, pages, score_messages, source_evidence
            if enabled(self.judge.cfg):
                state['grading_ledger'] = ledger(task)
                state['grading_source'] = source_evidence(render) if kind == 'executed' else None
                state['capacity_page_index'] = int(request.get('capacity_page_index', 0))
                state['messages'] = score_messages(task, pages(state['grading_ledger'])[state['capacity_page_index']], state['images'], state['grading_source'])
        except Exception as exc:
            result.update(reason="judge_execution_failed", error=_error(exc))
        return state

    @staticmethod
    def _messages(state, text):
        return [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content":
            [{"type": "image", "image": image} for image in state["images"]] + [{"type": "text", "text": text}]}]

    def _validate_requests(self, requests, *, controls=False):
        requests = list(requests)
        maximum = max(2, self.policy["maximum_batch_size"]) if controls else self.policy["maximum_batch_size"]
        if not 1 <= len(requests) <= maximum:
            raise ValueError("Reference request count exceeds the declared maximum batch size.")
        for item in requests:
            if not isinstance(item, Mapping) or not isinstance(item.get("task"), Mapping) or any(
                    key not in item for key in ("frame_paths", "output_dir")):
                raise ValueError("Each reference request requires task, frame_paths and output_dir.")
            if not controls and item.get("evidence_kind", "executed") != "executed":
                raise ValueError("Production reference batches accept executed evidence only.")
        paths = [str(Path(item["output_dir"]).resolve()) for item in requests]
        if len(set(paths)) != len(paths):
            raise ValueError("Every reference request requires a distinct evidence directory.")
        return requests

    def _generate_group(self, states, prepared, *, purpose="score"):
        """One model.generate; each row retains exact prompt and image ownership."""
        from transformers import GenerationConfig
        from v5_telemetry import GenerationProgress

        judge, torch = self.judge, self.judge.torch
        if purpose not in {"score", "warmup"}:
            raise ValueError("Reference batching is limited to scoring and bounded warmup.")
        maximum = self.policy["max_new_tokens"] if purpose == "score" else WARMUP_POLICY["max_new_tokens"]
        seconds = self.policy["max_generation_seconds"] if purpose == "score" else WARMUP_POLICY["max_generation_seconds"]
        inputs = prepared["inputs"].to(judge.model.device)
        eos = getattr(judge.model.generation_config, "eos_token_id", None) or judge.tokenizer.eos_token_id
        if eos is None:
            raise RuntimeError("Judge EOS token IDs are undefined.")
        eos_ids = set(int(value) for value in (eos if isinstance(eos, (list, tuple)) else [eos]))
        generation_config = GenerationConfig(max_new_tokens=maximum, max_time=seconds, do_sample=False,
            num_beams=1, use_cache=True, eos_token_id=eos, pad_token_id=judge.tokenizer.pad_token_id,
            return_dict_in_generate=False, output_scores=False, repetition_penalty=1.0)
        batch_id = _sha({"execution_fingerprint": self.execution_fingerprint, "rows": prepared["rows"],
            "purpose": purpose, "max_new_tokens": maximum, "max_generation_seconds": seconds,
            "tasks": [state["result"]["task_id"] for state in states],
            "outputs": [str(state["root"]) for state in states],
            "events": [state["result"]["batch_events"] for state in states]})[:24]
        gpu = bool(torch.cuda.is_available())
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = None
        progress = GenerationProgress("27B reference batch " + purpose + " " + batch_id,
                                      prepared["width"], maximum, batch_size=len(states))
        try:
            with judge._fresh_context(), torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()] if gpu else []):
                torch.manual_seed(int(judge.cfg.get("seed", 3407)))
                output = judge.model.generate(**inputs, generation_config=generation_config, stopping_criteria=[progress])
        finally:
            observed = output.sequences if hasattr(output, "sequences") else output
            progress.finish(tokens=int(observed.shape[-1]) - prepared["width"] if observed is not None else None,
                            status="returned" if output is not None else "raised")
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        sequences = output.sequences if hasattr(output, "sequences") else output
        width = prepared["width"]
        if sequences.ndim != 2 or sequences.shape[0] != len(states) or sequences.shape[1] < width:
            raise RuntimeError("Reference generation returned an unexpected number of sequences.")
        if not torch.equal(sequences[:, :width], inputs["input_ids"]):
            raise RuntimeError("Reference generation changed its exact padded prompt IDs.")
        results = []
        for index, state in enumerate(states):
            returned = [int(value) for value in sequences[index, width:].detach().cpu().tolist()]
            if len(returned) > maximum:
                raise RuntimeError("Reference generation exceeded the original output-token allowance.")
            stop_at = next((i for i, value in enumerate(returned) if value in eos_ids), None)
            ids = returned if stop_at is None else returned[:stop_at + 1]
            stop = "eos" if stop_at is not None else "token_limit" if len(ids) >= maximum else "time_limit" if elapsed >= seconds else "native_return_without_eos"
            metadata = {**prepared["rows"][index], "purpose": purpose, "completion_tokens": len(ids),
                "completion_token_ids_sha256": _sha(ids), "elapsed_seconds": elapsed,
                "elapsed_seconds_scope": "shared_wall_time_of_actual_batch_generate_call",
                "max_generation_seconds": seconds, "max_new_tokens": maximum, "stop_reason": stop,
                "eos_seen": stop_at is not None, "post_eos_padding_discarded": len(returned) - len(ids),
                "tokens_per_second": len(ids) / elapsed if elapsed else None,
                "tokens_per_second_scope": "this_row_tokens_divided_by_shared_batch_wall_time",
                "batch_id": batch_id, "batch_row": index, "actual_batch_size": len(states),
                "batch_padded_input_tokens": prepared["padded_input_tokens"], "batch_input_width": width,
                "batch_reserved_input_and_completion_tokens": len(states) * (width + self.policy["max_new_tokens"]),
                "reference_execution_fingerprint": self.execution_fingerprint,
                "reference_batch_policy": copy.deepcopy(self.policy),
                "reference_runtime_limits": copy.deepcopy(self.runtime_limits),
                "backend": "executed_reference_batch_generate", "no_input_truncation": True,
                "enable_thinking": False, "preserve_thinking": False, "do_sample": False,
                "gpu_execution_performed": gpu, "progress": progress.summary(),
                "allocated_gpu_bytes": int(torch.cuda.memory_allocated(0)) if gpu else 0,
                "reserved_gpu_bytes": int(torch.cuda.memory_reserved(0)) if gpu else 0,
                "peak_allocated_gpu_bytes": int(torch.cuda.max_memory_allocated(0)) if gpu else 0,
                "peak_reserved_gpu_bytes": int(torch.cuda.max_memory_reserved(0)) if gpu else 0}
            results.append((judge.tokenizer.decode(ids, skip_special_tokens=True), metadata))
        total = sum(item[1]["completion_tokens"] for item in results)
        for _, metadata in results:
            metadata.update(batch_completion_tokens=total, batch_tokens_per_second=total / elapsed if elapsed else None,
                            batch_rows_per_second=len(states) / elapsed if elapsed else None)
        judge.runtime_evidence["gpu_execution_performed"] = gpu or judge.runtime_evidence.get("gpu_execution_performed", False)
        print(f"[reference batch {purpose}] size={len(states)} input={prepared['padded_input_tokens']} "
              f"output={total} tokens in {elapsed:.1f}s", flush=True)
        return results

    def _single(self, state):
        """Use the exact original score path; complete metadata before any save."""
        if '_grading_page' in state:
            from v6_parallel_execution import page_response
            page_response(self, state)
            return
        request, previous = state["request"], state["result"]
        result = self.serial_score(request["task"], request["frame_paths"], request["output_dir"],
                                   evidence_kind=previous["evidence_kind"], render=request.get("render"))
        raise_if_fatal_cuda(result.get("error", {}))
        result = copy.deepcopy(result)
        result.update(reference_execution_fingerprint=self.execution_fingerprint,
                      reference_batch_execution=previous["reference_batch_execution"],
                      batch_events=previous["batch_events"])
        if previous.get("calibration_control"):
            result.update(calibration_control=True, used_for_dataset_admission=False)
        batch_id = _sha({"execution_fingerprint": self.execution_fingerprint,
            "task_id": result.get("task_id"), "output": str(state["root"]),
            "events": result["batch_events"], "backend": "original_single_row_score"})[:24]
        for attempt in result.get("attempts", []):
            metadata = attempt["generation"]
            metadata.update(reference_execution_fingerprint=self.execution_fingerprint,
                reference_batch_policy=copy.deepcopy(self.policy), actual_batch_size=1, batch_row=0,
                reference_runtime_limits=copy.deepcopy(self.runtime_limits),
                batch_id=batch_id, backend="original_single_row_score")
            tokens = metadata.get("prompt_tokens", 0)
            metadata.update(batch_padded_input_tokens=tokens,
                batch_reserved_input_and_completion_tokens=tokens + self.policy["max_new_tokens"],
                singleton_over_batch_input_budget=tokens > self.runtime_limits["maximum_padded_input_tokens"] or
                    tokens + self.policy["max_new_tokens"] > self.runtime_limits["maximum_padded_input_and_completion_tokens"])
        state["result"] = result

    def _record_response(self, state, raw, metadata):
        if '_grading_page' in state:
            from v6_parallel_execution import page_response
            page_response(self, state, initial=(raw, metadata))
            return
        result, root = state["result"], state["root"]
        if 'grading_ledger' in state:
            from v6_grading import json_call, validate_page, finish_score
            response = json_call(self.judge, state['messages'], state['images'], root,
                lambda text: validate_page(text, state['grading_ledger'], state.get('grading_source')), purpose_label='source_covered_batch', initial=(raw, metadata))
            result['attempts'].extend(response['attempts'])
            if response['valid']:
                result.update(finish_score(state['request']['task'], state['grading_ledger'], [response['value']], state.get('grading_source')))
                if result.get('valid'): result.pop('reason', None)
            else:
                result.update(status='unknown', valid=False, reason=response.get('reason'), error=response.get('error'), gpu_error=response.get('gpu_error', False))
                raise_if_fatal_cuda(response.get('error', {}))
            return
        for attempt in range(2):
            path = root / f"judge_attempt_{attempt + 1}.txt"
            path.write_text(raw, encoding="utf-8")
            entry = {"raw_path": str(path), "generation": metadata}
            result["attempts"].append(entry)
            try:
                result.update(validate_assessment(raw), status="valid")
                result.pop("reason", None)
                return
            except ValueError as exc:
                entry["validation_error"] = _safe(exc)
                result["reason"] = "schema_invalid_after_retry" if attempt else "schema_invalid"
            if attempt == 0:
                note = "\nYour previous response did not match the required JSON schema. Return a fresh complete JSON object. Validation issue: " + entry["validation_error"][:400]
                raw, metadata = self.judge._generate(self._messages(state, state["observation_text"] + note),
                    state["images"], max_new_tokens=self.policy["max_new_tokens"],
                    max_seconds=self.policy["max_generation_seconds"], purpose="score")
                metadata.update(reference_schema_retry=True, actual_batch_size=1, batch_row=0,
                    originating_batch_id=entry["generation"]["batch_id"],
                    reference_execution_fingerprint=self.execution_fingerprint,
                    reference_batch_policy=copy.deepcopy(self.policy), backend="original_single_row_schema_retry")

    def _reduce_capacity(self, failed_size):
        if failed_size > 1:
            self.effective_batch_size = min(self.effective_batch_size, max(1, failed_size // 2))

    def _run_group(self, states):
        if not states:
            return
        from v6_grading import POLICY
        long_rows = [s for s in states if '_grading_page' not in s and len(s.get('grading_ledger', {}).get('items', [])) > POLICY['items_per_call']]
        if long_rows:
            for state in long_rows: self._single(state)
            self._run_group([s for s in states if s not in long_rows])
            return
        if len(states) == 1:
            self._single(states[0])
            return
        if len(states) > self.effective_batch_size:
            # Snapshot the partition. A recursive first group may reduce the
            # worker's capacity; using the changed size for later slices could
            # otherwise skip rows from this already formed group.
            maximum = self.effective_batch_size
            groups = [states[start:start + maximum] for start in range(0, len(states), maximum)]
            for group in groups:
                self._run_group(group)
            return
        prepared = outputs = split_groups = None
        clear_gpu = False
        try:
            prepared = self.judge._prepare_preview_batch(states)
            admitted = []
            for state, row in zip(states, prepared["rows"]):
                if row["prompt_tokens"] > self.policy["per_row_input_limit"] or row["prompt_tokens"] + self.policy["max_new_tokens"] > 262144:
                    state["result"].update(reason="input_limit_exceeded", input_admission=row)
                else:
                    admitted.append(state)
            if len(admitted) != len(states):
                split_groups = [admitted] if admitted else []
            else:
                groups = bounded_groups([row["prompt_tokens"] for row in prepared["rows"]],
                    self.effective_batch_size, self.runtime_limits["maximum_padded_input_tokens"],
                    self.runtime_limits["maximum_padded_input_and_completion_tokens"], self.policy["max_new_tokens"])
                # A measured profile is not a certificate for arbitrary larger
                # visual inputs. Keep outliers intact on the original serial
                # path and keep surrounding input order stable.
                pixel_limit = self.runtime_limits.get("maximum_profile_pixel_patches")
                total_pixel_limit = self.runtime_limits.get("maximum_total_input_pixel_patches")
                prompt_limit = self.runtime_limits.get("maximum_profile_prompt_tokens")
                patches = [sum(math.prod(grid) for grid in row["image_grid_thw"]) for row in prepared["rows"]]
                outliers = {index for index, row in enumerate(prepared["rows"]) if
                    (pixel_limit is not None and patches[index] > pixel_limit)
                    or (prompt_limit is not None and row["prompt_tokens"] > prompt_limit)}
                if outliers or total_pixel_limit is not None:
                    partition = []
                    for group in groups:
                        current = []
                        for index in group:
                            if index in outliers or total_pixel_limit is not None and patches[index] > total_pixel_limit:
                                if current:
                                    partition.append(current)
                                    current = []
                                partition.append([index])
                            else:
                                if current and total_pixel_limit is not None and sum(patches[item] for item in current) + patches[index] > total_pixel_limit:
                                    partition.append(current)
                                    current = []
                                current.append(index)
                        if current:
                            partition.append(current)
                    groups = partition
                if len(groups) > 1:
                    event = {"event": "batch_split", "reason": "outside_measured_input_profile" if outliers else
                        "measured_pixel_patch_budget" if total_pixel_limit is not None and sum(patches) > total_pixel_limit
                        else "padded_input_and_completion_budget",
                        "requested_size": len(states), "padded_input_tokens": prepared["padded_input_tokens"],
                        "reserved_input_and_completion_tokens": len(states) * (prepared["width"] + self.policy["max_new_tokens"]),
                        "resulting_sizes": [len(group) for group in groups]}
                    for state in states:
                        state["result"]["batch_events"].append(copy.deepcopy(event))
                    split_groups = [[states[index] for index in group] for group in groups]
                else:
                    outputs = self._generate_group(states, prepared)
        except Exception as exc:
            raise_if_fatal_cuda(exc)
            error = _error(exc)
            oom = is_cuda_oom(exc)
            middle = len(states) // 2
            split_groups = [states[:middle], states[middle:]]
            event = {"event": "batch_split", "reason": "cuda_oom" if oom else "processor_failure" if prepared is None else "batch_execution_error",
                "requested_size": len(states), "resulting_sizes": [middle, len(states) - middle], "error": error}
            for state in states:
                state["result"]["batch_events"].append(copy.deepcopy(event))
            self._reduce_capacity(len(states))
            clear_gpu = oom
        # Release tensors and exception tracebacks before trying smaller calls.
        prepared = None
        if clear_gpu:
            gc.collect()
            torch = self.judge.torch
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if split_groups is not None:
            for group in split_groups:
                self._run_group(group)
        elif outputs is not None:
            if len(outputs) != len(states):
                raise RuntimeError("Reference response ownership changed after generation.")
            for state, (raw, metadata) in zip(states, outputs):
                try:
                    self._record_response(state, raw, metadata)
                except Exception as exc:
                    raise_if_fatal_cuda(exc)
                    state["result"].update(reason="judge_execution_failed", error=_error(exc),
                                           valid=False, status="invalid", quality_100=None, confidence=None)

    def _score_many(self, requests, *, controls=False):
        states = []
        try:
            for request in requests:
                states.append(self._new_state(request, controls=controls))
            ready = [state for state in states if 'messages' in state]
            paged = [state for state in ready if 'grading_ledger' in state]
            if paged:
                from v6_parallel_execution import run_pages
                run_pages(self, paged, controls=controls)
            self._run_group([state for state in ready if 'grading_ledger' not in state])
        finally:
            for state in states:
                for image in state["images"]:
                    image.close()
                _write(state["root"] / "judge.json", state["result"])
        return [state["result"] for state in states]

    def score_many(self, requests):
        self.judge._ready()
        requests = self._validate_requests(requests)
        self._assert_autotuned()
        if not self.calibration.get("passed") or self.calibration.get("reference_execution_fingerprint") != self.execution_fingerprint:
            raise RuntimeError("Fresh-reference execution requires current-runtime calibration for its observed batch or serial mode.")
        return self._score_many(requests)

    def _control_requests(self, task, good_frames, blank_frames, root, good_render, size):
        if not isinstance(task, Mapping):
            raise ValueError("Reference calibration requires a known control task.")
        if not good_frames or not blank_frames:
            raise ValueError("Reference calibration requires known scene and blank images.")
        # Use the same number of images as the fresh-render path on both kinds
        # of control. Blank images are controlled stimuli, never executed scenes.
        count = min(self.judge.config["max_images"], len(good_frames))
        blank = [blank_frames[index % len(blank_frames)] for index in range(count)]
        requests = []
        for index in range(size):
            good = index % 2 == 0
            requests.append({"task": dict(task, task_id=f"reference_calibration_{'good' if good else 'blank'}_{index}"),
                "frame_paths": list(good_frames) if good else blank, "output_dir": Path(root) / f"row_{index}",
                "render": good_render if good else None,
                "evidence_kind": "executed" if good and good_render else "preview"})
        return requests

    def warmup(self, task, good_frame_paths, blank_frame_paths, output_dir, *, good_render=None):
        """One requested-size eight-token control call, not a quality judgment."""
        self.judge._ready()
        self._assert_autotuned()
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        size = self.effective_batch_size
        report = {"schema": EXECUTION_SCHEMA, "purpose": "reference_batch_warmup_only", "status": "running",
            "reference_execution_fingerprint": self.execution_fingerprint, "requested_batch_size": size,
            "max_new_tokens": WARMUP_POLICY["max_new_tokens"], "max_generation_seconds": WARMUP_POLICY["max_generation_seconds"],
            "quality_assessment_performed": False, "used_for_dataset_admission": False,
            "calibration_performed": False, "performance_benchmark": False, "retry_count": 0, "responses": []}
        states = []
        prepared = outputs = None
        start = time.perf_counter()
        try:
            requests = self._control_requests(task, good_frame_paths, blank_frame_paths, root, good_render, size)
            states = [self._new_state(request, controls=True) for request in requests]
            if any("messages" not in state for state in states):
                raise RuntimeError("Reference warmup control inputs failed validation.")
            prepared = self.judge._prepare_preview_batch(states)
            if any(row["prompt_tokens"] > self.policy["per_row_input_limit"] for row in prepared["rows"]):
                raise RuntimeError("Reference warmup controls exceed the original input limit.")
            if prepared["padded_input_tokens"] > self.runtime_limits["maximum_padded_input_tokens"] or size * (prepared["width"] + self.policy["max_new_tokens"]) > self.runtime_limits["maximum_padded_input_and_completion_tokens"]:
                raise RuntimeError("Reference warmup controls exceed the declared full-score batch budget.")
            outputs = self._generate_group(states, prepared, purpose="warmup")
            for state, (raw, metadata) in zip(states, outputs):
                path = state["root"] / "warmup_response.txt"
                path.write_text(raw, encoding="utf-8")
                report["responses"].append({"task_id": state["result"]["task_id"], "raw_path": str(path),
                    "generation": metadata, "images": state["result"]["images"]})
            report["status"] = "completed"
        except Exception as exc:
            raise_if_fatal_cuda(exc)
            report.update(status="completed_with_error", error=_error(exc))
        finally:
            for state in states:
                for image in state["images"]:
                    image.close()
            states = []
            prepared = outputs = None
        if report["status"] != "completed":
            gc.collect()
            if self.judge.torch is not None and self.judge.torch.cuda.is_available():
                self.judge.torch.cuda.empty_cache()
        report["elapsed_seconds"] = time.perf_counter() - start
        _write(root / "warmup.json", report)
        return report

    def calibrate(self, task, good_frame_paths, blank_frame_paths, output_dir, *, good_render=None):
        """Attempt requested batching; retain verified original serial fallback.

        A batch is certified only by actual multi-row image ownership and
        good/blank separation. If it cannot run but *all* controls return via
        the original single-row path with the required separation, execution
        may continue explicitly at size one. That never certifies a batch.
        """
        self.judge._ready()
        self._assert_autotuned()
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        size = self.effective_batch_size
        requests = self._validate_requests(self._control_requests(task, good_frame_paths, blank_frame_paths,
            root, good_render, max(2, size)), controls=True)
        results = self._score_many(requests, controls=True)
        groups = {}
        ownership = True
        serial_observed = True
        for index, result in enumerate(results):
            attempts = result.get("attempts", [])
            metadata = attempts[0].get("generation", {}) if len(attempts) == 1 else {}
            actual = metadata.get("actual_batch_size", 0)
            exact_images = [image["presented_png_sha256"] for image in result.get("images", [])]
            valid = bool(result.get("valid") and actual >= 2 and metadata.get("backend") == "executed_reference_batch_generate"
                and metadata.get("reference_execution_fingerprint") == self.execution_fingerprint
                and metadata.get("presented_image_sha256") == exact_images
                and metadata.get("image_count") == len(exact_images)
                and metadata.get("image_token_count") == metadata.get("expected_image_token_count")
                and metadata.get("image_token_count", 0) > 0)
            ownership = ownership and valid
            serial_observed = bool(serial_observed and 1 <= len(attempts) <= 2 and all(
                attempt.get("generation", {}).get("actual_batch_size") == 1
                and attempt.get("generation", {}).get("backend") == "original_single_row_score"
                and attempt.get("generation", {}).get("reference_execution_fingerprint") == self.execution_fingerprint
                for attempt in attempts))
            groups.setdefault(metadata.get("batch_id", "invalid_" + str(index)), []).append((index, result, metadata))
        checks = []
        for batch_id, group in groups.items():
            good = [result for index, result, _ in group if index % 2 == 0]
            blank = [result for index, result, _ in group if index % 2 == 1]
            actual = group[0][2].get("actual_batch_size", 0)
            rows = [metadata.get("batch_row") for _, _, metadata in group]
            complete_group = actual == len(group) and set(rows) == set(range(actual))
            gates = self._separation_gates(good, blank)
            checks.append({"batch_id": batch_id, "actual_batch_size": actual,
                "complete_row_ownership": complete_group,
                "passed": bool(complete_group and good and blank and all(gate["passed"] for gate in gates)),
                "good_count": len(good), "blank_count": len(blank), "quality_separation": gates})
        batch_passed = bool(ownership and checks and all(check["passed"] for check in checks))
        serial_gates = self._separation_gates(results[::2], results[1::2]) if serial_observed else []
        serial_passed = bool(serial_observed and serial_gates and all(gate["passed"] for gate in serial_gates))
        if serial_passed:
            self.effective_batch_size = 1
        passed = batch_passed or serial_passed
        actual_sizes = sorted({check["actual_batch_size"] for check in checks})
        report = {"passed": passed, "status": "serial_fallback" if serial_passed else "passed" if batch_passed else "failed",
            "requested_batch_size": size, "actual_batch_sizes": actual_sizes,
            "requested_batch_size_succeeded": batch_passed and actual_sizes == [size],
            "effective_batch_size": self.effective_batch_size,
            "actual_batch_calibration_performed": bool(ownership),
            "serial_calibration_performed": serial_observed, "serial_quality_separation": serial_gates,
            "checks": checks, "results": results, "used_for_dataset_admission": False,
            "blank_is_controlled_visual_stimulus": True,
            "interpretation": "Known-scene/blank separation and observed execution mode. Only actual multi-row groups certify batching; a verified original-singleton fallback remains explicitly serial. This is not a throughput benchmark or a general reliability certificate."}
        report.update(schema=EXECUTION_SCHEMA, reference_execution_fingerprint=self.execution_fingerprint,
                      judge_fingerprint=self.judge.fingerprint, policy=copy.deepcopy(self.policy))
        self.calibration = report
        _write(root / "batch_calibration.json", report)
        return report

    @staticmethod
    def _separation_gates(good, blank):
        """Exact worst-case bounds for all pairs without a quadratic report."""
        if not good or not blank:
            return []
        if not all(row.get("valid") for row in good + blank):
            return [{"passed": False, "valid_assessment_pair": False, "reason": "invalid_control"}]
        worst_good = dict(good[0], quality_100=min(row["quality_100"] for row in good),
            axes={"prompt_adherence": min(row["axes"]["prompt_adherence"] for row in good)},
            confidence=min(row["confidence"] for row in good))
        worst_blank = dict(blank[0], quality_100=max(row["quality_100"] for row in blank),
            axes={"prompt_adherence": max(row["axes"]["prompt_adherence"] for row in blank)},
            confidence=min(row["confidence"] for row in blank))
        return [{**calibration_gate(worst_good, worst_blank), "scope": "exact_extrema_of_all_good_blank_pairs",
                 "good_control_count": len(good), "blank_control_count": len(blank)}]
