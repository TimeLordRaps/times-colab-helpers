"""Current-runtime GPU capacity and useful-throughput measurements for the judge.

Probe outputs are diagnostics only.  They never become judge.json admissions.
Short forced decoding, full-budget forced decoding and ordinary EOS scoring are
separate measurements.  A short success is not a full KV-cache capacity proof.
The selected configuration is fastest among the eligible configurations actually
measured during this bounded search, not a claimed device or global optimum.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from v5_judge import _error, _now, _safe, _sha, _write, validate_assessment


AUTOTUNE_SCHEMA = "rl43d-v5.1.1-reference-autotune.v1"
PROBE_SCHEMA = "rl43d-v5.1.1-reference-capacity-probe.v1"


class FatalCudaExecutionError(RuntimeError):
    """An unhealthy CUDA context must leave the worker, not try smaller batches."""


def is_cuda_oom(error):
    text = str(error.get("message", error)) if isinstance(error, dict) else str(error)
    name = error.get("type", "") if isinstance(error, dict) else type(error).__name__
    return name in {"OutOfMemoryError", "CudaOutOfMemoryError"} or "cuda out of memory" in text.lower()


def is_fatal_cuda_error(error):
    if isinstance(error, FatalCudaExecutionError):
        return True
    if is_cuda_oom(error):
        return False
    text = (str(error.get("message", error)) if isinstance(error, dict) else str(error)).lower()
    return any(item in text for item in (
        "device-side assert", "illegal memory access", "misaligned address", "unspecified launch failure",
        "illegal instruction", "unrecoverable ecc", "device lost", "context is destroyed",
        "cuda context has been destroyed", "cublas_status_execution_failed", "cuda error: launch failure",
    ))


def raise_if_fatal_cuda(error):
    if is_fatal_cuda_error(error):
        text = error.get("message", error) if isinstance(error, dict) else str(error)
        raise FatalCudaExecutionError("CUDA context failed; stop this worker rather than retrying: " + _safe(text))


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    return value


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and between {low} and {high}.")
    return float(value)


def resolve_autotune_policy(cfg):
    """Declared search limits; no hardware capacity is inferred from its name."""
    override = cfg.get("reference_autotune") or {}
    if not isinstance(override, dict):
        raise ValueError("reference_autotune must be a mapping.")
    policy = {
        "schema": AUTOTUNE_SCHEMA, "enabled": True,
        "search_maximum_batch_size": 256,
        "representative_unique_limit": 8, "representative_lookahead": 32,
        "short_probe_tokens": 32, "short_probe_max_seconds": 90.0,
        "full_probe_max_seconds": 300.0, "maximum_tuning_seconds": 1200.0,
        "maximum_short_probes": 24, "maximum_full_probes": 8,
        "throughput_finalists": 3, "ordinary_probe_repetitions": 2,
        "minimum_throughput_valid_fraction": 0.80,
        "memory_headroom_fraction": 0.10, "minimum_free_bytes": 3 * 1024**3,
        "checkpoint_reserve_seconds": float(cfg.get("checkpoint_reserve_seconds", 600)),
        "representative_order": "descending_actual_prompt_tokens_then_pixel_patches",
        "repeated_representatives_are_explicit": True,
        "full_output_budget_must_be_observed": True,
        "forced_probe_min_new_tokens_equals_max_new_tokens": True,
        "probe_outputs_used_for_dataset_admission": False,
        "ordinary_probe_schema_retries": 0,
        "production_schema_retries_unchanged": True,
        "production_scoring_allowances_unchanged": True,
        "selection_metric": "valid_rows_per_gpu_generation_second",
        "selection_scope": "fastest_among_measured_full_stress_verified_candidates",
        "end_to_end_speedup_measured": False,
        "fresh_runtime_measurement_required": True,
        "maximum_capacity_claimed": False,
        "max_time_is_checked_between_generation_steps_not_a_hard_interrupt": True,
    }
    integers = {
        "search_maximum_batch_size": (2, 256), "representative_unique_limit": (1, 32),
        "representative_lookahead": (1, 128), "short_probe_tokens": (8, 128),
        "maximum_short_probes": (2, 32), "maximum_full_probes": (1, 16),
        "throughput_finalists": (1, 8), "ordinary_probe_repetitions": (1, 3),
        "minimum_free_bytes": (256 * 1024**2, 32 * 1024**3),
    }
    numbers = {
        "short_probe_max_seconds": (15, 180), "full_probe_max_seconds": (60, 900),
        "maximum_tuning_seconds": (120, 3600), "minimum_throughput_valid_fraction": (0.5, 1),
        "memory_headroom_fraction": (0.02, 0.5), "checkpoint_reserve_seconds": (0, 3600),
    }
    for key, value in override.items():
        if key in integers:
            policy[key] = _integer(value, key, *integers[key])
        elif key in numbers:
            policy[key] = _number(value, key, *numbers[key])
        elif key not in policy or value != policy[key]:
            raise ValueError("Unsupported or altered reference-autotune contract: " + str(key))
    if policy["representative_unique_limit"] > policy["representative_lookahead"]:
        raise ValueError("The unique representative limit exceeds its candidate lookahead.")
    if policy["short_probe_tokens"] > int(cfg.get("judge_max_new_tokens", 1024)):
        raise ValueError("The short diagnostic cannot exceed the original full completion budget.")
    return policy


def _cuda_memory(torch):
    if torch is None or not torch.cuda.is_available():
        return {"available": False}
    device = int(torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    return {"available": True, "device_index": device, "free_bytes": int(free), "total_bytes": int(total),
        "allocated_bytes": int(torch.cuda.memory_allocated(device)), "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}


def measured_headroom(before, after, policy):
    """Allocator peaks plus other allocations/free-before/after, not model size."""
    if not before.get("available") or not after.get("available") or before.get("total_bytes") != after.get("total_bytes"):
        return {"measured": False, "passes": False, "reason": "complete_cuda_memory_telemetry_required"}
    total = int(after["total_bytes"])
    other = max(0, total - before["free_bytes"] - before["reserved_bytes"],
                total - after["free_bytes"] - after["reserved_bytes"])
    growth = max(0, after["peak_reserved_bytes"] - before["reserved_bytes"])
    free = max(0, min(after["free_bytes"], before["free_bytes"] - growth,
                      total - after["peak_reserved_bytes"] - other))
    required = max(int(policy["minimum_free_bytes"]), math.ceil(total * policy["memory_headroom_fraction"]))
    return {"measured": True, "passes": free >= required, "required_free_bytes": required,
        "conservative_observed_free_bytes": free, "other_allocation_bytes_bound": other,
        "allocator_reserved_growth_bytes": growth,
        "scope": "CUDA allocator peaks and free-memory observations before/after this call; transient external allocations are not continuously sampled"}


def runtime_binding(backend):
    judge, torch = backend.judge, backend.judge.torch
    cuda = bool(torch is not None and torch.cuda.is_available())
    device = {"cuda_available": cuda}
    if cuda:
        index = int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(index)
        device.update(index=index, name=str(props.name), total_bytes=int(props.total_memory),
            capability=[int(props.major), int(props.minor)], uuid=str(getattr(props, "uuid", "unavailable")))
    config = getattr(judge.model, "config", None)
    native_hash = judge.runtime_evidence.get("loaded_model_config_sha256")
    if callable(getattr(config, "to_dict", None)):
        native_hash = _sha(config.to_dict())
    source_hashes = copy.deepcopy(judge.cfg.get("source_hashes", {}))
    actual_sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                      for name in ("v5_reference_batch.py", "v5_reference_autotune.py", "v6_capacity_search.py", "v6_grading.py", "v6_parallel_execution.py")}
    for name, digest in actual_sources.items():
        declared = source_hashes.get(name)
        if declared is not None and declared != digest:
            raise RuntimeError("Autotune source differs from the active execution manifest: " + name)
        source_hashes[name] = digest
    if _sha(judge.config) != judge.fingerprint:
        raise RuntimeError("The loaded judge scoring contract changed before autotuning.")
    return {"schema": AUTOTUNE_SCHEMA, "runtime_nonce": backend.runtime_nonce,
        "process_id": os.getpid(), "session_id": judge.cfg.get("session_id"),
        "execution_hash": judge.cfg.get("execution_hash"), "requested_policy_fingerprint": _sha(backend.policy),
        "model_object_identity": id(judge.model), "processor_object_identity": id(judge.processor),
        "tokenizer_object_identity": id(judge.tokenizer), "device": device,
        "semantic_judge_fingerprint": judge.fingerprint, "loaded_model_config_sha256": native_hash,
        "model_class": type(judge.model).__module__ + "." + type(judge.model).__qualname__,
        "precision": judge.config["precision"], "torch_version": str(getattr(torch, "__version__", "unavailable")),
        "cuda_version": str(getattr(getattr(torch, "version", None), "cuda", "unavailable")),
        "active_source_hashes": source_hashes,
        "use_cache": True, "native_cache_implementation": getattr(getattr(judge.model, "generation_config", None), "cache_implementation", None)}


def profile_requests(backend, requests, root):
    """Observe actual CPU-serialized shapes without truncating or grading rows."""
    profiles, exclusions = [], []
    for index, item in enumerate(requests):
        request = copy.deepcopy(item)
        request["output_dir"] = Path(root) / f"profile_{index:03d}"
        state = prepared = None
        try:
            state = backend._new_state(request)
            if "messages" not in state:
                raise ValueError("Representative lacks verified executed images and a valid task: " + str(state["result"].get("reason")))
            page_index = 0
            if 'grading_ledger' in state:
                from v6_grading import pages, score_messages
                measured = []
                for pi, page in enumerate(pages(state['grading_ledger'])):
                    state['messages'] = score_messages(request['task'], page, state['images'], state.get('grading_source'))
                    observed = backend.judge._prepare_preview_batch([state])
                    measured.append((observed['rows'][0]['prompt_tokens'], pi, observed['rows'][0]))
                    observed = None
                _, page_index, row = max(measured, key=lambda x: x[0])
            else:
                prepared = backend.judge._prepare_preview_batch([state])
                row = prepared['rows'][0]
            if row["prompt_tokens"] > backend.policy["per_row_input_limit"]:
                raise ValueError("Representative exceeds the original per-example input allowance; it was not truncated.")
            identity = {"task": request["task"], "render": request.get("render"),
                "images": state["result"]["images"], "serialized_prompt_sha256": row["serialized_prompt_sha256"]}
            profiles.append({"source_index": index, "capacity_page_index": page_index, "task_id": state["result"]["task_id"],
                "source_request_fingerprint": _sha(identity), **copy.deepcopy(row),
                "pixel_patches": sum(math.prod(grid) for grid in row["image_grid_thw"]),
                "images": copy.deepcopy(state["result"]["images"])})
        except Exception as exc:
            raise_if_fatal_cuda(exc)
            exclusions.append({"source_index": index, "task_id": request.get("task", {}).get("task_id"), "error": _error(exc)})
        finally:
            if state is not None:
                for image in state["images"]:
                    image.close()
            prepared = state = None
    profiles.sort(key=lambda row: (-row["prompt_tokens"], -row["pixel_patches"], -row["image_count"], row["source_index"]))
    return profiles, exclusions


def validate_probe_response(raw, state, generation):
    """Validate the exact first-page prompt and evidence used by this probe.

    Capacity diagnostics use the same versioned page validator as production.
    They must pass its per-row executed-source evidence, not just the rubric.
    No retry, score imputation, admission or cross-row evidence substitution is
    performed here. Forced-output stress calls deliberately do not use this.
    """
    if 'grading_ledger' in state:
        from v6_grading import require_termination, validate_page, pages
        require_termination(generation)
        return validate_page(raw, pages(state['grading_ledger'])[state.get('capacity_page_index', 0)],
                             source=state.get('grading_source'))
    return validate_assessment(raw)


def capacity_failure_summary(report):
    """Bounded, secret-safe actual reasons; does not change any eligibility."""
    from collections import Counter
    counts = Counter()
    for candidate in report.get('candidates', []):
        if candidate.get('eligible_for_selection') is not True:
            counts['candidate:' + str(candidate.get('reason', 'unknown'))] += 1
    for probe in report.get('probes', []):
        if probe.get('status') != 'completed':
            counts['probe:' + str(probe.get('status', 'unknown'))] += 1
        for row in probe.get('rows', []):
            if row.get('validation_error'):
                counts[_safe(row['validation_error'])[:240]] += 1
        if probe.get('error'):
            counts[_safe(probe['error'])[:240]] += 1
    return '; '.join(str(n) + 'x ' + reason for reason, n in counts.most_common(6)) or _safe(report.get('reason', report.get('status', 'no complete evidence')))


def probe_validation_selfcheck():
    """CPU-only exact evidence-reference wiring regression; not a GPU receipt."""
    from v6_grading import ledger,pages,score_messages,_catalog,digest
    task={'prompt_text':'Use inline JavaScript. A red cube on a gray floor.',
          'expected_objects':['red cube','floor']}
    rubric=ledger(task)
    html='<!doctype html><html><body><script>const color = "red";</script></body></html>'
    source={'sha256':hashlib.sha256(html.encode()).hexdigest(),
            'excerpts':[{'start':0,'end':len(html),'text':html}]}
    source['source_fragments']=_catalog(source)
    source['source_fragments_sha256']=digest(source['source_fragments'])
    state={'grading_ledger':rubric,'grading_source':source}
    page=pages(rubric)[0]
    rows=[{'id':x['id'],'status':'met','evidence':'Synthetic source binding.',
           'source_refs':['S1']} for x in page['items']]
    value={'axes':{a:9.5 for a in ('prompt_adherence','geometry','spatial_coherence','materials_lighting','composition')},
           'confidence':.95,'severe_defects':[],'visible_evidence':'Synthetic cube and floor.',
           'temporal_observation':'Static fixture only.','requirements':rows}
    raw=json.dumps(value);eos={'stop_reason':'eos','eos_seen':True}
    supplied=json.loads(score_messages(task,page,[],source)[-1]['content'][-1]['text'])
    if supplied['source_evidence']['source_fragments_sha256']!=source['source_fragments_sha256']:
        raise RuntimeError('Capacity prompt/validator source binding differs.')
    validate_probe_response(raw,state,eos)
    def reject(text,context,meta):
        try:validate_probe_response(text,context,meta)
        except (ValueError,TypeError,KeyError):return
        raise RuntimeError('Capacity evidence selfcheck accepted invalid input.')
    reject(raw,{**state,'grading_source':None},eos)
    wrong=copy.deepcopy(value);wrong['requirements'][0]['source_refs']=['S999999']
    reject(json.dumps(wrong),state,eos)
    reject(raw,state,{'stop_reason':'token_limit','eos_seen':False})
    return {'status':'passed','scope':'synthetic_cpu_validator_wiring_only',
            'checks':4,'gpu_capacity_measured':False,'dataset_admissions':0}


def probe_reference_batch(backend, requests, output_dir, *, phase, output_tokens, max_seconds,
                          allow_cpu_validation=False, deadline_unix=None):
    """One native generate call with synchronized memory/timing observations.

    Forced probes preserve original EOS IDs and use min_new_tokens==max_new_tokens
    so native logits processing prevents early EOS. Actual returned lengths are
    verified independently. A CPU structural check can exercise this function,
    but it can never certify GPU capacity or enter runtime selection.
    """
    from transformers import GenerationConfig
    from v5_telemetry import GenerationProgress

    if phase not in {"short_stress", "full_stress", "ordinary"}:
        raise ValueError("Unknown reference capacity probe phase.")
    forced = phase != "ordinary"
    _integer(output_tokens, "probe output tokens", 1, backend.policy["max_new_tokens"])
    _number(max_seconds, "probe maximum seconds", 1, 3600)
    if phase in {"full_stress", "ordinary"} and output_tokens != backend.policy["max_new_tokens"]:
        raise ValueError("Full and ordinary probes must retain the entire original completion allowance.")
    if phase == "ordinary" and float(max_seconds) != backend.policy["max_generation_seconds"]:
        raise ValueError("Ordinary throughput probes must retain the original scoring time allowance.")
    judge, torch = backend.judge, backend.judge.torch
    judge._ready()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    gpu = bool(torch is not None and torch.cuda.is_available())
    if not gpu and not allow_cpu_validation:
        raise RuntimeError("Live CUDA measurements are required for reference batch autotuning.")
    policy = backend.policy["autotune"]
    record = {"schema": PROBE_SCHEMA, "phase": phase, "status": "running", "requested_batch_size": len(requests),
        "requested_output_tokens_per_row": output_tokens, "max_generation_seconds": float(max_seconds),
        "forced_completion": forced, "min_new_tokens": output_tokens if forced else 0,
        "quality_judgments_used_for_admission": False, "probe_schema_retries": 0,
        "gpu_execution_performed": gpu, "cpu_validation_only": not gpu,
        "eligible_for_capacity_selection": False, "full_output_budget_exercised": False,
        "created_at_utc": _now(), "rows": [], "no_input_truncation": True,
        "input_limit": backend.policy["per_row_input_limit"], "use_cache": True}
    states = []
    prepared = inputs = output = sequences = None
    fatal = None
    before = after = {"available": False}
    wall_start = time.perf_counter()
    generation_start = None
    try:
        if not 1 <= len(requests) <= policy["search_maximum_batch_size"]:
            raise ValueError("Probe batch size exceeds its explicit search bound.")
        for index, item in enumerate(requests):
            request = copy.deepcopy(item)
            request["output_dir"] = root / f"row_{index:03d}"
            state = backend._new_state(request)
            states.append(state)
            if "messages" not in state:
                raise ValueError("Invalid executed input in capacity probe.")
        prepared = judge._prepare_preview_batch(states)
        if any(row["prompt_tokens"] > backend.policy["per_row_input_limit"] or
               row["prompt_tokens"] + backend.policy["max_new_tokens"] > 262144 for row in prepared["rows"]):
            raise ValueError("Capacity probe exceeds the original per-row context allowance; no truncation applied.")
        record.update(actual_batch_size=len(states), padded_input_tokens=prepared["padded_input_tokens"],
                      input_width=prepared["width"], total_input_pixel_patches=sum(
                          math.prod(grid) for row in prepared["rows"] for grid in row["image_grid_thw"]))
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
        before = _cuda_memory(torch)
        transfer_start = time.perf_counter()
        inputs = prepared["inputs"].to(judge.model.device)
        if gpu:
            torch.cuda.synchronize()
        record["input_transfer_seconds"] = time.perf_counter() - transfer_start
        eos = getattr(judge.model.generation_config, "eos_token_id", None) or judge.tokenizer.eos_token_id
        if eos is None:
            raise RuntimeError("Judge EOS IDs are not defined.")
        eos_ids = set(int(value) for value in (eos if isinstance(eos, (list, tuple)) else [eos]))
        config = GenerationConfig(max_new_tokens=output_tokens, min_new_tokens=output_tokens if forced else 0,
            max_time=float(max_seconds), do_sample=False, num_beams=1, use_cache=True,
            eos_token_id=eos, pad_token_id=judge.tokenizer.pad_token_id,
            return_dict_in_generate=False, output_scores=False, repetition_penalty=1.0)
        progress = GenerationProgress("27B capacity " + phase + " size=" + str(len(states)),
                                      prepared["width"], output_tokens, batch_size=len(states))
        generation_start = time.perf_counter()
        try:
            with judge._fresh_context(), torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()] if gpu else []):
                torch.manual_seed(int(judge.cfg.get("seed", 3407)))
                output = judge.model.generate(**inputs, generation_config=config, stopping_criteria=[progress])
        finally:
            observed = output.sequences if hasattr(output, "sequences") else output
            progress.finish(tokens=int(observed.shape[-1]) - prepared["width"] if observed is not None else None,
                            status="returned" if output is not None else "raised")
            observed = None
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - generation_start
        after = _cuda_memory(torch)
        record["generation_seconds"] = elapsed
        record["first_token_seconds"] = (progress.first-progress.started) if progress.first is not None else None
        sequences = output.sequences if hasattr(output, "sequences") else output
        width = prepared["width"]
        if sequences.ndim != 2 or sequences.shape[0] != len(states) or sequences.shape[1] < width or not torch.equal(sequences[:, :width], inputs["input_ids"]):
            raise RuntimeError("Capacity probe changed row ownership or padded prompt IDs.")
        for index, state in enumerate(states):
            returned = [int(value) for value in sequences[index, width:].detach().cpu().tolist()]
            if len(returned) > output_tokens:
                raise RuntimeError("Capacity probe exceeded its declared output allowance.")
            first_eos = next((position for position, token in enumerate(returned) if token in eos_ids), None)
            ids = returned if forced or first_eos is None else returned[:first_eos + 1]
            raw = judge.tokenizer.decode(ids, skip_special_tokens=True)
            path = state["root"] / "probe_response.txt"
            path.write_text(raw, encoding="utf-8")
            row = {**copy.deepcopy(prepared["rows"][index]), "batch_row": index,
                "task_id": state["result"]["task_id"],
                "source_request_fingerprint": requests[index].get("autotune_source_request_fingerprint") or _sha({
                    "task": requests[index]["task"], "render": requests[index].get("render"),
                    "images": state["result"]["images"], "serialized_prompt_sha256": prepared["rows"][index]["serialized_prompt_sha256"]}),
                "raw_path": str(path), "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "returned_output_positions": len(returned), "completion_tokens": len(ids),
                "completion_token_ids_sha256": _sha(ids), "first_eos_position": first_eos,
                "stop_reason": "eos" if not forced and first_eos is not None else "token_limit" if len(returned) >= output_tokens
                    else "time_limit" if elapsed >= max_seconds else "native_return_without_complete_budget",
                "valid_json_assessment": None, "assessment": None,
                "probe_only": True, "used_for_dataset_admission": False}
            if 'grading_ledger' in state:
                from v6_grading import pages
                page = pages(state['grading_ledger'])[state.get('capacity_page_index', 0)]
                source = state.get('grading_source')
                row.update(grading_implementation_revision=page.get('implementation_revision'),
                    graded_requirement_ids=[item['id'] for item in page['items']],
                    supplied_source_evidence_sha256=source.get('sha256') if source else None,
                    validation_source_evidence_sha256=source.get('sha256') if source else None)
            if not forced:
                try:
                    row["assessment"] = validate_probe_response(raw, state,
                        {'stop_reason': row['stop_reason'], 'eos_seen': first_eos is not None})
                    row["valid_json_assessment"] = True
                except (ValueError, TypeError, KeyError) as exc:
                    row.update(valid_json_assessment=False, validation_error=_safe(exc)[:1000],
                               validation_error_type=type(exc).__name__)
            record["rows"].append(row)
        record["full_output_budget_exercised"] = bool(phase == "full_stress" and all(
            row["returned_output_positions"] == backend.policy["max_new_tokens"]
            and (row["first_eos_position"] is None or row["first_eos_position"] == backend.policy["max_new_tokens"] - 1)
            for row in record["rows"]))
        forced_completed = not forced or all(row["returned_output_positions"] == output_tokens and
            (row["first_eos_position"] is None or row["first_eos_position"] == output_tokens - 1) for row in record["rows"])
        record['initial_generation_seconds']=elapsed
        record['initial_valid_json_rows']=sum(row.get('valid_json_assessment') is True for row in record['rows']) if not forced else None
        if not forced and policy.get('ordinary_probe_schema_retries') == 1:
            from v6_grading import json_call
            repair_start=time.perf_counter()
            for index,(row,state) in enumerate(zip(record['rows'],states)):
                if row.get('valid_json_assessment') is True or 'grading_ledger' not in state: continue
                # Same single bounded repair as production. Never repair a score
                # locally or substitute a value; the model must return valid raw JSON.
                from v6_grading import POLICY as grading_policy
                if deadline_unix is not None and time.time()+grading_policy['retry_seconds']+5>deadline_unix:
                    row['repair_skipped_reason']='declared_search_time_budget'
                    record['schema_retry_budget_exhausted']=True
                    continue
                raw=Path(row['raw_path']).read_text(encoding='utf-8')
                initial_meta={'stop_reason':row['stop_reason'],'eos_seen':row['first_eos_position'] is not None}
                response=json_call(judge,state['messages'],state['images'],root/f'repair_{index:03d}',
                    lambda text,state=state: validate_probe_response(text,state,{'stop_reason':'eos','eos_seen':True}),
                    purpose_label='capacity_matched_panel_repair',initial=(raw,initial_meta))
                row['initial_valid_json_assessment']=False
                row['repair_attempts']=response['attempts']
                row['valid_json_assessment']=response['valid'] is True
                if response['valid']:
                    row['assessment']=response['value']
                else:
                    raise_if_fatal_cuda(response.get('error',{}))
            repair_seconds=time.perf_counter()-repair_start
            record['validation_and_schema_retry_seconds']=repair_seconds
            elapsed+=repair_seconds
            record['generation_seconds']=elapsed
            record['probe_schema_retries']=1
            if gpu: after=_cuda_memory(torch)
        headroom = measured_headroom(before, after, policy)
        record["headroom"] = headroom
        valid = sum(row["valid_json_assessment"] is True for row in record["rows"])
        record.update(valid_json_rows=valid if not forced else None,
            invalid_json_rows=len(states) - valid if not forced else None,
            valid_json_fraction=valid / len(states) if not forced else None,
            valid_rows_per_gpu_generation_second=valid / elapsed if not forced and gpu and elapsed > 0 else None,
            output_tokens_per_generation_second=sum(row["completion_tokens"] for row in record["rows"]) / elapsed if elapsed > 0 else None,
            throughput_scope="GPU generation plus recorded bounded schema-repair wall time; rendering and Hub commits excluded")
        if not forced_completed:
            record["status"] = "inconclusive_incomplete_generation"
        elif not gpu:
            record["status"] = "completed_cpu_validation"
        elif not headroom.get("measured"):
            record["status"] = "inconclusive_memory_telemetry"
        elif not headroom["passes"]:
            record["status"] = "insufficient_headroom"
        else:
            record["status"] = "completed"
            record["eligible_for_capacity_selection"] = True
    except Exception as exc:
        if generation_start is not None:
            record["generation_seconds_until_error"] = time.perf_counter() - generation_start
        record["error"] = _error(exc)
        if is_fatal_cuda_error(exc):
            fatal = _safe(exc)
            record["status"] = "fatal_cuda_error"
        elif is_cuda_oom(exc):
            record["status"] = "cuda_oom"
        else:
            record["status"] = "inconclusive_execution_error"
        try:
            after = _cuda_memory(torch)
        except Exception as memory_exc:
            record["memory_observation_error"] = _error(memory_exc)
            if is_fatal_cuda_error(memory_exc):
                fatal = _safe(memory_exc)
    finally:
        for state in states:
            for image in state["images"]:
                image.close()
        states = []
        prepared = inputs = output = sequences = None
    # Exception references and native cache tensors are out of scope before
    # empty_cache. A known fatal CUDA context is never touched again here.
    gc.collect()
    if gpu and fatal is None:
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            record["memory_after_cleanup"] = _cuda_memory(torch)
        except Exception as exc:
            fatal = _safe(exc)
            record.update(status="fatal_cuda_cleanup_error", cleanup_error=_error(exc))
    record.update(memory_before=before, memory_after=after, wall_seconds=time.perf_counter() - wall_start)
    _write(root / "probe.json", record)
    if fatal is not None:
        raise FatalCudaExecutionError("Capacity probe left an unhealthy CUDA context: " + fatal)
    return record


class _Autotuner:
    def __init__(self, backend, requests, output_dir, deadline_unix=None):
        self.backend = backend
        self.policy = copy.deepcopy(backend.policy["autotune"])
        self.requests = list(requests)
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.deadline = self.started + self.policy["maximum_tuning_seconds"]
        if deadline_unix is not None:
            self.deadline = min(self.deadline, float(deadline_unix) - self.policy["checkpoint_reserve_seconds"])
        self.binding = runtime_binding(backend)
        self.profiles = []
        self.probes = []
        self.full_safe = {}
        self.candidates = {}
        self.full_count = 0
        self.short_count = 0
        self.time_limited = False
        self.report = {"schema": AUTOTUNE_SCHEMA, "status": "running", "policy": copy.deepcopy(self.policy),
            "runtime_binding": self.binding, "runtime_binding_fingerprint": _sha(self.binding),
            "created_at_utc": _now(), "probes": [], "candidates": [],
            "probe_outputs_used_for_dataset_admission": False,
            "maximum_capacity_established": False, "global_throughput_optimum_claimed": False,
            "end_to_end_throughput_measured": False}

    def _save(self):
        self.report.update(probes=copy.deepcopy(self.probes), candidates=copy.deepcopy(list(self.candidates.values())),
            elapsed_seconds=time.time() - self.started, time_budget_reached=self.time_limited,
            full_output_verified_batch_sizes=sorted(self.full_safe))
        _write(self.root / "autotune_report.json", self.report)

    def _remaining(self):
        return self.deadline - time.time()

    def _request_group(self, size):
        group = []
        for index in range(size):
            profile = self.profiles[index % len(self.profiles)]
            request = copy.deepcopy(self.requests[profile["source_index"]])
            request["autotune_source_request_fingerprint"] = profile["source_request_fingerprint"]
            request["capacity_page_index"] = profile.get("capacity_page_index", 0)
            group.append(request)
        return group

    def _probe(self, phase, size):
        seconds = self.policy["short_probe_max_seconds"] if phase == "short_stress" else self.policy["full_probe_max_seconds"] if phase == "full_stress" else self.backend.policy["max_generation_seconds"]
        if self._remaining() < seconds + 5:
            self.time_limited = True
            return None
        if _sha(runtime_binding(self.backend)) != self.report["runtime_binding_fingerprint"]:
            raise RuntimeError("Loaded model, device, process or source identity changed during autotuning.")
        tokens = self.policy["short_probe_tokens"] if phase == "short_stress" else self.backend.policy["max_new_tokens"]
        root = self.root / "probes" / f"{len(self.probes):03d}_{phase}_b{size}"
        requests = self._request_group(size)
        ids = [request["autotune_source_request_fingerprint"] for request in requests]
        print(f"[reference autotune] {phase} batch={size}, output allowance={tokens}; "
              f"{len(set(ids))} unique inputs, {len(ids) - len(set(ids))} repeated rows", flush=True)
        try:
            record = probe_reference_batch(self.backend, requests, root, phase=phase,
                output_tokens=tokens, max_seconds=seconds)
        except FatalCudaExecutionError:
            path = root / "probe.json"
            if path.is_file():
                record = json.loads(path.read_text())
                record.update(probe_path=str(path), probe_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                self.probes.append(record)
            self.report.update(status="fatal_cuda_error")
            self._save()
            raise
        record.update(probe_path=str(root / "probe.json"),
            probe_sha256=hashlib.sha256((root / "probe.json").read_bytes()).hexdigest(),
            unique_representative_count=len(set(ids)), repeated_representative_rows=len(ids) - len(set(ids)))
        self.probes.append(record)
        headroom = record.get('headroom', {})
        print('[reference autotune result] ' + phase + ' batch=' + str(size) +
              ' status=' + str(record.get('status')) +
              ' full_budget=' + str(record.get('full_output_budget_exercised')) +
              ' headroom_pass=' + str(headroom.get('passes')) +
              ' schema_valid=' + str(record.get('valid_json_rows')) + '/' + str(record.get('actual_batch_size')),
              flush=True)
        errors = [row for row in record.get('rows', []) if row.get('validation_error')]
        if errors or record.get('error'):
            print('[reference autotune validation] ' + capacity_failure_summary({'probes': [record]}) +
                  '; evidence=' + str(root / 'probe.json'), flush=True)
        if phase == "short_stress":
            self.short_count += 1
        elif phase == "full_stress":
            self.full_count += 1
        self._save()
        return record

    @staticmethod
    def _safe(record):
        return bool(record and record.get("status") == "completed" and record.get("eligible_for_capacity_selection") is True
                    and record.get("gpu_execution_performed") is True and record.get("headroom", {}).get("passes") is True)

    @staticmethod
    def _unsafe(record):
        return bool(record and record.get("status") in {"cuda_oom", "insufficient_headroom"})

    def _full_and_normal(self, size):
        if size in self.candidates:
            return self.full_safe.get(size)
        if size not in self.full_safe:
            if self.full_count >= self.policy["maximum_full_probes"]:
                return None
            full = self._probe("full_stress", size)
            if not self._safe(full) or not full.get("full_output_budget_exercised"):
                return full
            self.full_safe[size] = full
        else:
            full = self.full_safe[size]
        ordinary = []
        for _ in range(self.policy["ordinary_probe_repetitions"]):
            record = self._probe("ordinary", size)
            if record is None:
                break
            ordinary.append(record)
        elapsed = sum(item.get("generation_seconds", 0.0) for item in ordinary)
        valid = sum(item.get("valid_json_rows") or 0 for item in ordinary)
        total = sum(item.get("actual_batch_size") or 0 for item in ordinary)
        fraction = valid / total if total else 0
        all_normal = len(ordinary) == self.policy["ordinary_probe_repetitions"] and all(self._safe(item) for item in ordinary)
        fraction_ok = bool(ordinary and fraction >= self.policy["minimum_throughput_valid_fraction"] and all(
            (item.get("valid_json_fraction") or 0) >= self.policy["minimum_throughput_valid_fraction"] for item in ordinary))
        eligible = bool(all_normal and fraction_ok and valid >= 1 and elapsed > 0)
        self.candidates[size] = {"batch_size": size, "memory_safe_at_full_output_budget": True,
            "eligible_for_selection": eligible, "valid_json_rows": valid, "total_rows": total,
            "valid_json_fraction": fraction, "ordinary_repetitions_observed": len(ordinary),
            "valid_rows_per_gpu_generation_second": valid / elapsed if elapsed > 0 else None,
            "generation_seconds": elapsed,
            "full_probe_path": full["probe_path"], "ordinary_probe_paths": [item["probe_path"] for item in ordinary],
            "full_peak_allocated_bytes": full["memory_after"]["peak_allocated_bytes"],
            "full_peak_reserved_bytes": full["memory_after"]["peak_reserved_bytes"],
            "observed_free_bytes_bound": full["headroom"]["conservative_observed_free_bytes"],
            "required_headroom_bytes": full["headroom"]["required_free_bytes"],
            "reason": "eligible" if eligible else "incomplete_or_failed_normal_probes" if not all_normal else "normal_json_validity_below_policy",
            "production_schema_retry_cost_included": False,
            "throughput_scope": "GPU generation only; not rendering, Hub persistence or end-to-end work"}
        self._save()
        return full

    def run(self):
        if self.binding["device"]["cuda_available"] is not True:
            self.report.update(status="inconclusive_no_safe_configuration", reason="live_cuda_required")
            self._save()
            return self.report
        self.profiles, exclusions = profile_requests(self.backend, self.requests, self.root / "representatives")
        self.report.update(representative_profiles=self.profiles, representative_exclusions=exclusions,
            unique_representative_count=len({row["source_request_fingerprint"] for row in self.profiles}),
            representative_selection_uses_quality_scores=False)
        if not self.profiles:
            self.report.update(status="inconclusive_no_safe_configuration", reason="no_eligible_executed_representatives")
            self._save()
            return self.report
        self._save()
        first = self._probe("short_stress", 1)
        short_safe = [1] if self._safe(first) else []
        short_unsafe = 1 if self._unsafe(first) else None
        if short_safe:
            # Protect a measured baseline before spending the budget at large
            # sizes. A requested max_new_tokens alone is never enough.
            self._full_and_normal(1)
        cap = min(self.policy["search_maximum_batch_size"], self.backend.policy["maximum_batch_size"])
        next_size = 2
        stop = 'baseline_not_verified' if not short_safe else None
        best_rate = max((x.get('valid_rows_per_gpu_generation_second') or 0 for x in self.candidates.values()
                         if x.get('eligible_for_selection')), default=0.)
        non_improving = 0
        # The old scheduler reserved full + TWO worst-case ordinary timeouts
        # before even trying B=2. With a 1200s budget that selected B=1 almost
        # deterministically. Each probe now owns its own bounded deadline.
        while short_safe and next_size <= cap and self.full_count < self.policy['maximum_full_probes']:
            if self.short_count >= self.policy['maximum_short_probes']:
                stop = 'short_probe_limit'; break
            # Enough time to test this shape and actually stress its full cache.
            if self._remaining() < self.policy['short_probe_max_seconds'] + self.policy['full_probe_max_seconds'] + 10:
                self.time_limited = True; stop = 'bounded_search_budget'; break
            short = self._probe('short_stress', next_size)
            if not self._safe(short):
                short_unsafe = next_size if self._unsafe(short) else None
                stop = 'measured_memory_boundary' if short_unsafe else 'inconclusive_short_probe'
                break
            short_safe.append(next_size)
            full = self._full_and_normal(next_size)
            candidate = self.candidates.get(next_size, {})
            if self._unsafe(full):
                short_unsafe = next_size; stop = 'full_output_memory_boundary'; break
            if not self._safe(full) or not full.get('full_output_budget_exercised'):
                stop = 'full_output_probe_incomplete'; break
            if candidate.get('eligible_for_selection'):
                rate = candidate['valid_rows_per_gpu_generation_second']
                non_improving = 0 if rate > best_rate * 1.03 else non_improving + 1
                best_rate = max(best_rate, rate)
                if non_improving >= 2:
                    stop = 'measured_throughput_plateau'; break
            elif candidate.get('reason') == 'incomplete_or_failed_normal_probes':
                stop = 'ordinary_measurement_incomplete'; break
            if next_size == cap:
                stop = 'declared_search_ceiling'; break
            next_size = min(cap, next_size * 2)
        self.report['short_scan'] = {'safe_tested_batch_sizes': sorted(set(short_safe)),
            'largest_safe_tested_batch_size': max(short_safe) if short_safe else None,
            'smallest_observed_unsafe_upper_bound': short_unsafe,
            'stop_reason': stop or 'full_probe_limit', 'maximum_capacity_established': False}
        self.report['search_schedule_revision'] = 'incremental_complete_candidates_v668'
        eligible = [row for row in self.candidates.values() if row["eligible_for_selection"]]
        self.report.update(largest_full_output_verified_batch_size=max(self.full_safe) if self.full_safe else None,
            largest_throughput_eligible_batch_size=max((row["batch_size"] for row in eligible), default=None))
        if not eligible:
            # A complete, invalid ordinary singleton is NOT a timebox-only
            # failure. Repeating the same greedy response cannot repair schema
            # validation and must not trigger another full-output baseline.
            singleton = self.candidates.get(1, {})
            schema_failed = (singleton.get('reason') == 'normal_json_validity_below_policy'
                and singleton.get('ordinary_repetitions_observed') == self.policy['ordinary_probe_repetitions'])
            self.report.update(status='inconclusive_schema_validation' if schema_failed else
                "time_budget" if self.time_limited else "inconclusive_no_safe_configuration",
                reason="No configuration completed full-output memory validation and the declared useful-throughput probes.")
            self.report['failure_summary'] = capacity_failure_summary(self.report)
        else:
            chosen = min(eligible, key=lambda row: (-row["valid_rows_per_gpu_generation_second"],
                                                   row["full_peak_reserved_bytes"], row["batch_size"]))
            full = self.full_safe[chosen["batch_size"]]
            width = full["input_width"]
            self.report.update(status="selected", selected_batch_size=chosen["batch_size"],
                selected_candidate=copy.deepcopy(chosen),
                selected_runtime_limits={"maximum_batch_size": chosen["batch_size"],
                    "maximum_padded_input_tokens": chosen["batch_size"] * width,
                    "maximum_padded_input_and_completion_tokens": chosen["batch_size"] * (width + self.backend.policy["max_new_tokens"]),
                    "maximum_profile_prompt_tokens": width,
                    "maximum_profile_pixel_patches": max(row["pixel_patches"] for row in self.profiles),
                    "maximum_total_input_pixel_patches": full["total_input_pixel_patches"],
                    "required_headroom_bytes": chosen["required_headroom_bytes"]},
                selected_full_probe_sha256=full["probe_sha256"],
                selection_interpretation="Fastest valid rows per GPU generation second among measured, full-output-stress-verified candidates. Not a device maximum or end-to-end speedup; production still performs selected-size visual calibration and may split longer shapes/OOM batches.")
        self._save()
        return self.report


def autotune_reference_batch(backend, requests, output_dir, *, deadline_unix=None):
    """Measure this live model/runtime; an old receipt never authorizes a new one."""
    if backend.autotune_report is not None:
        if backend.autotune_report.get("runtime_binding_fingerprint") != _sha(runtime_binding(backend)):
            raise RuntimeError("A previous autotune receipt belongs to a different live runtime.")
        return copy.deepcopy(backend.autotune_report)
    if backend.policy['autotune'].get('batch_aware_capacity_search'):
        from v6_capacity_search import MatchedPanelAutotuner
        tuner = MatchedPanelAutotuner(backend, requests, output_dir, deadline_unix)
    else:
        tuner = _Autotuner(backend, requests, output_dir, deadline_unix)
    try:
        report = tuner.run()
    except Exception as exc:
        if tuner.report.get("status") == "running":
            tuner.report.update(status="failed_with_diagnostics", error=_error(exc))
            tuner._save()
        backend._apply_autotune_report(tuner.report, Path(output_dir) / "autotune_report.json")
        raise
    backend._apply_autotune_report(report, Path(output_dir) / "autotune_report.json")
    return copy.deepcopy(report)
