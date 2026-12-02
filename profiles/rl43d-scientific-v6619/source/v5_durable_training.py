"""Execution-only durability for the existing V5 learner and epoch observer.

The original student module remains unchanged. This extension delegates its
model, encoding, gradient, optimizer, checkpoint, RNG and selection operations
to that module. It changes admission of new work: each completed update is
verified remotely, and a pending fixed-cohort evaluation is completed before
another update. Each completed development-loss row has independently verified
evidence. Unfinished computation or a write that never reached durable storage
can still need replay after abrupt runtime loss.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import random
import threading
import time
import traceback

import v5_student as student
from v5_campaign import VerifiedArtifacts


SCHEMA = "rl43d-v5.1.1-durable-training.v1"
LOSS_SCHEMA = "rl43d-v5.1.1-durable-fixed-dev-loss.v1"
_INSTALL_LOCK = threading.Lock()
POLICY = {
    "schema": SCHEMA,
    "checkpoint_every_completed_optimizer_update": True,
    "checkpoint_quarantine_and_cursor_progress": True,
    "verify_before_next_optimizer_update": True,
    "resume_pending_scheduled_dev_before_training": True,
    "persist_each_completed_dev_loss_row": True,
    "pause_between_dev_loss_rows_when_time_budget_is_low": True,
    "dev_loss_rng_neutral": True,
    "objective_and_selection_rule_changed": False,
    "checkpoint_transfer_overhead_increased": True,
    "inflight_or_unverified_work_can_need_replay": True,
}


@contextmanager
def install():
    """Temporarily install this trainer in one isolated stage-training worker."""
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise RuntimeError("Durable training requires one isolated worker.")
    previous = student.run_training
    try:
        student.run_training = run_training
        yield
    finally:
        student.run_training = previous
        _INSTALL_LOCK.release()


def _source_hashes(cfg):
    hashes = {}
    for name in ("v5_student.py", "v4_training.py", "v5_durable_training.py"):
        actual = student.file_sha256(Path(__file__).with_name(name))
        declared = cfg.get("source_hashes", {}).get(name)
        if declared is not None and declared != actual:
            raise RuntimeError("Durable loss source differs from current execution: " + name)
        hashes[name] = actual
    return hashes


def _token_rows(examples):
    return [{"task_id": example["task_id"], "tokens_sha256": student.json_sha256({
        key: example.get(key) for key in ("input_ids", "attention_mask", "labels", "supervised_token_count")}),
        "messages_sha256": example.get("messages_sha256")}
        for example in examples]


def _loss_contract(cfg, output, training, examples, torch, store):
    reader = VerifiedArtifacts(store, output)
    adapter = student._within(output, training["latest_adapter_path"])
    config_path = reader.file(adapter / "adapter_config.json")
    for path in adapter.glob("adapter*.safetensors"):
        reader.file(path)
    digest = student._adapter_digest(adapter)
    if digest != training.get("latest_adapter_sha256"):
        raise RuntimeError("Development loss requires the exact verified current adapter.")
    rows = _token_rows(examples)
    return {
        "schema": LOSS_SCHEMA, "base_model": student.BASE_MODEL,
        "base_revision": student.BASE_REVISION, "adapter_sha256": digest,
        "adapter_config_sha256": student.file_sha256(config_path),
        "config_fingerprint": training["config_fingerprint"],
        "dev_fingerprint": training["dev_fingerprint"],
        "cohort_sha256": student.json_sha256([row["task_id"] for row in rows]),
        "rows": rows, "source_hashes": _source_hashes(cfg),
        "torch_version": str(getattr(torch, "__version__", "test-double")),
        "cuda_version": str(getattr(getattr(torch, "version", None), "cuda", None)),
        "head_chunk_tokens": cfg["head_chunk_tokens"],
        "aggregation": "original ordered sum of negative token log probabilities divided by token count",
        "rng_neutral": True,
    }


def evaluate_loss(cfg, output, state, model, engine, examples, torch, store):
    """Reuse only receipt-bound loss rows for identical weights and token inputs."""
    output = Path(output).resolve()
    contract = _loss_contract(cfg, output, state, examples, torch, store)
    key = student.json_sha256(contract)
    folder = output / "training_durability" / "dev_loss" / key
    prior = store.state.get("training_durability", {}).get("loss_cohorts", {}).get(key)
    reader = VerifiedArtifacts(store, output)
    if prior is None:
        if reader.file(folder / "contract.json", required=False) is not None:
            raise RuntimeError("Durable loss contract has no matching verified state entry.")
        student.write_json(folder / "contract.json", contract)
        student.verified_receipt(store.save([folder / "contract.json"], {
            "training_durability": {"schema": SCHEMA, "policy": POLICY,
                "loss_cohorts": {key: {"contract": contract, "rows": {}}}}},
            "durable dev loss contract " + key[:16]))
        prior = store.state["training_durability"]["loss_cohorts"][key]
    if not isinstance(prior, dict) or prior.get("contract") != contract:
        raise RuntimeError("Durable development-loss contract changed.")
    if reader.json(folder / "contract.json") != contract:
        raise RuntimeError("Durable loss contract differs from its verified file.")
    records = copy.deepcopy(prior.get("rows", {}))
    expected_keys = {str(i) for i in range(len(examples))}
    if not isinstance(records, dict) or set(records) - expected_keys:
        raise RuntimeError("Durable loss cache has foreign row indices.")
    was_training = model.training
    rng = student._capture_rng(torch)
    model.eval()
    nll = 0.0
    tokens = 0
    previous_seconds = float(state.get("last_dev_row_seconds", 0.0))
    try:
        for index, example in enumerate(examples):
            row_key = str(index)
            identity = {"schema": LOSS_SCHEMA, "contract_sha256": key, "row_index": index,
                        **contract["rows"][index]}
            if row_key in records:
                reference = records[row_key]
                record = reader.json(reference["path"], expected_sha256=reference["sha256"])
                if any(record.get(name) != value for name, value in identity.items()):
                    raise RuntimeError("Cached development loss changed weights, cohort, or token identity.")
                if (type(record.get("tokens")) is not int or record["tokens"] <= 0 or
                        record["tokens"] != example["supervised_token_count"] or
                        type(record.get("nll_sum")) not in (int, float) or not math.isfinite(record["nll_sum"])):
                    raise RuntimeError("Cached development loss has invalid numeric evidence.")
                print("[dev loss] restored verified row " + str(index + 1) + "/" + str(len(examples)), flush=True)
            else:
                if not student._time_available(cfg, max(60.0, previous_seconds * 1.2)):
                    return {"status": "partial_time_budget", "nll": None,
                            "completed_rows": index, "total_rows": len(examples),
                            "reason": "Pending fixed-cohort rows remain durable; no training update was admitted."}
                started = time.monotonic()
                try:
                    logps = engine.for_labels(example, False)
                    contribution, count = -float(logps.sum().item()), int(logps.numel())
                    del logps
                except Exception as exc:
                    if not student._is_oom(exc):
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    return {"status": "invalid_memory", "task_id": example["task_id"],
                            "error": student.safe_error(exc), "nll": None,
                            "reason": "Fixed dev cohort was not completed; no partial loss is comparable."}
                if count != example["supervised_token_count"] or count <= 0 or not math.isfinite(contribution):
                    raise RuntimeError("Development loss returned invalid token counts or nonfinite evidence.")
                previous_seconds = time.monotonic() - started
                record = {**identity, "nll_sum": contribution, "tokens": count,
                          "elapsed_seconds": previous_seconds}
                path = folder / (str(index).zfill(4) + ".json")
                student.write_json(path, record)
                reference = {"path": path.relative_to(output).as_posix(), "sha256": student.file_sha256(path)}
                student.verified_receipt(store.save([path], {"training_durability": {
                    "loss_cohorts": {key: {"rows": {row_key: reference}}}}},
                    "durable dev loss row " + key[:16] + " " + str(index)))
                records[row_key] = reference
                print("[dev loss] saved verified row " + str(index + 1) + "/" + str(len(examples)), flush=True)
            nll += record["nll_sum"]
            tokens += record["tokens"]
            previous_seconds = max(previous_seconds, float(record.get("elapsed_seconds", 0.0)))
            state["last_dev_row_seconds"] = previous_seconds
        if not tokens:
            return {"status": "invalid_empty", "nll": None}
        result = {"status": "valid", "nll": nll / tokens, "tokens": tokens,
                  "examples": len(examples), "cohort_sha256": contract["cohort_sha256"]}
        if not math.isfinite(result["nll"]):
            raise RuntimeError("Non-finite development NLL.")
        return result
    finally:
        model.train(was_training)
        student._restore_rng(torch, rng)


def _validate_position(state, examples):
    order = state["order"]
    if sorted(order) != list(range(len(examples))) or not 0 <= state["cursor"] <= len(order):
        raise RuntimeError("Invalid saved epoch order/cursor.")


def _pending_scheduled_eval(state, cfg):
    step = state["global_step"]
    pending = state.get("pending_dev_loss_step")
    scheduled = step > state.get("last_eval_step", 0) and (
        step % cfg["sft_eval_every_steps"] == 0 or state["cursor"] == len(state["order"]))
    return (type(pending) is int and pending == step) or scheduled


def run_training(cfg,output,train_rows,dev_rows,store):
    """Original learner mathematics with every-update durability and pending-eval recovery."""
    cfg=student.resolve_config(cfg)
    cfg["checkpoint_every_steps"] = 1
    output=Path(output).resolve();directory=output/"training_resume";directory.mkdir(parents=True,exist_ok=True)
    train_rows=list(train_rows);dev_rows=list(dev_rows)
    fingerprints=(student.corpus_fingerprint(train_rows),student.training_config_fingerprint(cfg),student.corpus_fingerprint(dev_rows))
    stored=copy.deepcopy(store.state.get("training",{}));resuming=bool(stored)
    if resuming:student.verify_resume(stored,*fingerprints)
    if stored.get("status") in {"completed","completed_with_quarantines","early_stopped"}:
        previous=json.loads(student._within(output,stored["report_path"]).read_text(encoding="utf-8"))
        student._final_selected(cfg,output,stored,previous,store);return previous
    if not train_rows or not dev_rows:raise RuntimeError("Training and held-out development rows are both required.")
    train_ids={student.row_id(row,i) for i,row in enumerate(train_rows)};dev_ids={student.row_id(row,i) for i,row in enumerate(dev_rows)}
    if len(train_ids)!=len(train_rows) or len(dev_ids)!=len(dev_rows):raise RuntimeError("Duplicate row IDs in SFT or development corpus.")
    if train_ids&dev_ids:raise RuntimeError("Training and held-out development task IDs overlap.")
    train_components={x["component_id"] for x in train_rows if x.get("component_id")}
    dev_components={x["component_id"] for x in dev_rows if x.get("component_id")}
    if train_components&dev_components:raise RuntimeError("Training and development duplicate components overlap.")
    if any(x.get("source_split") not in (None,"train") for x in train_rows):raise RuntimeError("Only official training-source rows may receive SFT updates.")
    if any(x.get("source_split") not in (None,"validation") for x in dev_rows):raise RuntimeError("Development loss must use official validation-source rows.")
    adapter=student._within(output,stored["latest_adapter_path"]) if resuming else None
    if resuming and student._adapter_digest(adapter)!=stored["latest_adapter_sha256"]:raise RuntimeError("Restored latest adapter digest does not match verified resume metadata.")
    model=processor=tokenizer=torch=optimizer=engine=None
    report={"schema":student.SCHEMA,"stage":"quality_selected_sft","status":"starting","model_id":student.BASE_MODEL,
        "model_revision":student.BASE_REVISION,"vision_encoder_frozen":True,"pixel_conditioned_sft":False,
        "enable_thinking":True,"context_configured":262144,"training_sequence_admission":cfg["max_training_sequence_tokens"],
        "truncation_applied":False,"resumed":resuming,"dev_history":[],"oom_events":[],"warnings":[]}
    if resuming:
        previous_path=student._within(output,stored["report_path"])
        if previous_path.is_file():report.update(json.loads(previous_path.read_text(encoding="utf-8")))
        report["resumed"]=True
    state=None
    try:
        model,processor,tokenizer,torch,fast=student._load_student(cfg,adapter,True)
        random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"]);torch.cuda.manual_seed_all(cfg["seed"])
        examples,rejected=student.encode_rows(train_rows,tokenizer,cfg);dev_all,dev_rejected=student.encode_rows(dev_rows,tokenizer,cfg)
        if not examples:raise RuntimeError("No complete quality-selected training examples passed sequence admission.")
        if len(examples)<int(cfg.get("minimum_train_examples",1)):
            student.write_json(directory/"data_admission.json",{"train_count":len(examples),"train_rejected":rejected,"dev_rejected":dev_rejected,"no_truncation":True})
            raise RuntimeError("Complete-example token admission left fewer than the fixed minimum training examples.")
        if not dev_all:raise RuntimeError("No complete development examples passed sequence admission.")
        if cfg.get("require_complete_preregistered_dev") and len(dev_all)!=len(dev_rows):
            student.write_json(directory/"data_admission.json",{"train_count":len(examples),"train_rejected":rejected,"dev_rejected":dev_rejected,"no_truncation":True})
            raise RuntimeError("A preregistered development-loss example failed admission; the cohort was not silently replaced.")
        dev_order=student.balanced_order(dev_all,0,cfg["seed"]+871)
        cohort=[dev_all[i] for i in dev_order[:cfg["dev_loss_samples"]]] if cfg["dev_loss_samples"] is not None else [dev_all[i] for i in dev_order]
        admitted_fingerprint=student.json_sha256([{key:x.get(key) for key in ("task_id","messages_sha256","reasoning_sha256")} for x in examples])
        cohort_hash=student.json_sha256([x["task_id"] for x in cohort])
        token_fingerprints = {"durable_train_tokens_sha256": student.json_sha256(_token_rows(examples)),
                              "durable_dev_tokens_sha256": student.json_sha256(_token_rows(cohort))}
        admission={"train_count":len(examples),"train_rejected":rejected,"dev_available":len(dev_all),"dev_rejected":dev_rejected,
            "dev_cohort_ids":[x["task_id"] for x in cohort],"dev_cohort_sha256":cohort_hash,"admitted_fingerprint":admitted_fingerprint,
            "sequence_tokens":[{"task_id":x["task_id"],"total":len(x["input_ids"]),"supervised":x["supervised_token_count"]} for x in examples],
            "no_truncation":True,"max_training_sequence_tokens":cfg["max_training_sequence_tokens"]}
        student.write_json(directory/"data_admission.json",admission)
        from types import SimpleNamespace
        from v4_training import ChunkedPolicyLogprobs,_tr_optimizer
        engine=ChunkedPolicyLogprobs({"model":model},cfg["head_chunk_tokens"])
        parity=engine.verify_native(examples[0],cfg["native_parity_tolerance"])
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=_tr_optimizer(parameters,SimpleNamespace(optimizer=cfg["optimizer"],weight_decay=cfg["weight_decay"]),cfg["sft_learning_rate"])
        if resuming:
            state=stored
            if state["admitted_fingerprint"]!=admitted_fingerprint or state["dev_cohort_sha256"]!=cohort_hash:
                raise RuntimeError("Admitted examples or fixed development cohort changed across resume.")
            if any(state.get(key, value) != value for key, value in token_fingerprints.items()):
                raise RuntimeError("Exact tokenized training or development inputs changed across resume.")
            student._restore_training_payload(student._within(output,state["resume_state_path"]),state,optimizer,torch)
            state.update(token_fingerprints)
            state["status"]="running"
        else:
            state={"schema":student.SCHEMA,"corpus_fingerprint":fingerprints[0],"config_fingerprint":fingerprints[1],"dev_fingerprint":fingerprints[2],
                "admitted_fingerprint":admitted_fingerprint,"dev_cohort_sha256":cohort_hash,"epoch":0,"order":student.balanced_order(examples,0,cfg["seed"]),
                "cursor":0,"global_step":0,"attempted_windows":0,"supervised_token_presentations":0,"unique_example_ids_seen":[],
                "quarantined_ids":[],"best_dev_nll":None,"best_step":0,"bad_evaluations":0,"status":"running",
                "planned_steps":cfg["sft_epochs"]*math.ceil(len(examples)/cfg["gradient_accumulation_steps"]),
                "planned_epochs":cfg["sft_epochs"],"admitted_examples":len(examples),"dev_examples":len(cohort),
                "selection_type":"best_trained_fixed_dev_nll","baseline_step":0,
                "maximum_admitted_sequence_tokens":max(len(x["input_ids"]) for x in examples),
                "maximum_attempted_training_sequence_tokens":0,"maximum_successfully_trained_sequence_tokens":0,"native_parity":parity,
                "latest_adapter_path":"training_resume/latest_adapter","best_adapter_path":"training_resume/best_adapter",
                "resume_state_path":"training_resume/state.pt","report_path":"training_resume/training_report.json",
                **token_fingerprints}
            # Preserve the initialized adapter/RNG before a long baseline loss.
            # A reset during baseline scoring then reuses both these weights
            # and the already verified loss rows.
            student._checkpoint_training(cfg, output, state, report, model, processor,
                optimizer, torch, store, best_changed=True, label="initialized_before_dev", publish=False)

        report.update(data_admission=admission, native_parity=parity, durability_policy=copy.deepcopy(POLICY))
        state["durability_schema"] = SCHEMA
        dev_deferred = False

        def checkpoint(label, *, best_changed=False):
            return student._checkpoint_training(cfg, output, state, report, model, processor,
                optimizer, torch, store, best_changed=best_changed, label=label,
                publish=state["global_step"] > 0)

        def dev_evaluation(*, check_early_stop=True):
            nonlocal dev_deferred
            result = evaluate_loss(cfg, output, state, model, engine, cohort, torch, store)
            if result["status"] == "partial_time_budget":
                dev_deferred = True
                state["status"] = "partial_time_budget"
                state["pending_dev_loss_step"] = state["global_step"]
                report.setdefault("dev_loss_pauses", []).append({"step": state["global_step"], **result})
                checkpoint("development_evaluation_partial")
                return False
            report["dev_history"].append({"step": state["global_step"], **result})
            if result["status"] != "valid":
                dev_deferred = True
                state["status"] = "blocked_dev_memory"
                state["pending_dev_loss_step"] = state["global_step"]
                checkpoint("development_evaluation_blocked")
                return False
            state["last_eval_step"] = state["global_step"]
            state["pending_dev_loss_step"] = None
            changed = student._record_dev(state, result, cfg["early_stopping_min_delta"])
            if check_early_stop and state["bad_evaluations"] >= cfg["early_stopping_patience"]:
                state["status"] = "early_stopped"
            # Selection and its counters become durable even when NLL did not
            # improve. There can be no next optimizer update before this save.
            checkpoint("development_evaluation_complete", best_changed=changed)
            print(f"[SFT] fixed dev NLL={result['nll']:.6f}; best step={state['best_step']}; verified", flush=True)
            return True

        if state.get("initial_dev_nll") is None:
            if state["global_step"] != 0:
                raise RuntimeError("A trained checkpoint is missing its fixed-cohort baseline.")
            initial = evaluate_loss(cfg, output, state, model, engine, cohort, torch, store)
            if initial["status"] == "partial_time_budget":
                state["status"] = "partial_time_budget"
                report.setdefault("dev_loss_pauses", []).append({"step": 0, **initial})
                report["selected_beats_initial_dev_loss"] = False
                checkpoint("baseline_development_partial")
                return report
            if initial["status"] != "valid":
                raise RuntimeError("Initial fixed-cohort dev loss could not be evaluated: " + json.dumps(initial))
            report["dev_history"].append({"step": 0, **initial})
            state["initial_dev_nll"] = initial["nll"]
            state["last_eval_step"] = 0
            student._record_dev(state, initial, cfg["early_stopping_min_delta"])
            checkpoint("initialized", best_changed=True)

        _validate_position(state, examples)
        # The original loop saved periodic checkpoints before dev loss. Its
        # old resume path could otherwise skip that loss and immediately take
        # another update. Complete it at the exact restored weights first.
        if _pending_scheduled_eval(state, cfg):
            if student._time_available(cfg):
                dev_evaluation()
            else:
                state["status"] = "partial_time_budget"
        if (state["status"] == "early_stopped" and state["cursor"] == len(state["order"])
                and state["epoch"] < cfg["sft_epochs"]):
            state["epoch"] += 1
            state["cursor"] = 0
            state["order"] = student.balanced_order(examples, state["epoch"], cfg["seed"])
            checkpoint("completed_epoch_at_recovered_early_stop")

        print(f"[SFT] {len(examples)} complete examples; {state['planned_steps']} planned updates across {cfg['sft_epochs']} epochs; fixed dev={len(cohort)}; every update verified", flush=True)
        last_window_seconds = state.get("last_window_seconds", 0.0)
        while state["status"] == "running" and state["epoch"] < cfg["sft_epochs"]:
            _validate_position(state, examples)
            if state["cursor"] == len(state["order"]):
                state["epoch"] += 1
                state["cursor"] = 0
                state["order"] = student.balanced_order(examples, state["epoch"], cfg["seed"])
                checkpoint("completed_epoch")
                continue
            if not student._time_available(cfg, max(60.0, last_window_seconds * 1.15)):
                state["status"] = "partial_time_budget"
                break
            order = state["order"]
            cursor = state["cursor"]
            window = []
            quarantined = set(state["quarantined_ids"])
            while cursor < len(order) and len(window) < cfg["gradient_accumulation_steps"]:
                example = examples[order[cursor]]
                cursor += 1
                if example["task_id"] not in quarantined:
                    window.append(example)
            if window:
                step = state["global_step"] + 1
                lr = student.learning_rate(step, state["planned_steps"], cfg)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                state["maximum_attempted_training_sequence_tokens"] = max(
                    state.get("maximum_attempted_training_sequence_tokens", 0),
                    max(len(x["input_ids"]) for x in window))
                started = time.monotonic()
                result = student._run_gradient_window(window, engine, optimizer, model, parameters, torch, cfg)
                last_window_seconds = time.monotonic() - started
                state["last_window_seconds"] = last_window_seconds
                state["attempted_windows"] += 1
                for event in result["oom_events"]:
                    state["quarantined_ids"].append(event["offending_task_id"])
                    report["oom_events"].append({"step_before": state["global_step"], **event})
                if result["updated"]:
                    state["global_step"] += 1
                    state["supervised_token_presentations"] += result["tokens"]
                    successful = set(result["task_ids"])
                    state["maximum_successfully_trained_sequence_tokens"] = max(
                        state.get("maximum_successfully_trained_sequence_tokens", 0),
                        max(len(x["input_ids"]) for x in window if x["task_id"] in successful))
                    state["unique_example_ids_seen"] = sorted(set(state["unique_example_ids_seen"]) | successful)
                student._append_event(directory / "steps.jsonl", {
                    "type": "accumulation_window", "epoch": state["epoch"], "cursor_start": state["cursor"],
                    "cursor_end": cursor, "global_step": state["global_step"], "learning_rate": lr,
                    "seconds": last_window_seconds, **result})
                print(f"[SFT] step={state['global_step']}/{state['planned_steps']} epoch={state['epoch']+1} cursor={cursor}/{len(order)} tokens={result['tokens']} quarantines={len(state['quarantined_ids'])}", flush=True)
            state["cursor"] = cursor
            checkpoint("completed_optimizer_window")
            if _pending_scheduled_eval(state, cfg):
                if not dev_evaluation():
                    break
            if len(state["quarantined_ids"]) >= cfg["max_oom_quarantines"]:
                state["status"] = "blocked_excessive_oom"
            elif len(state["quarantined_ids"]) == len(examples):
                state["status"] = "blocked_all_examples_oom"
            # Match the original epoch metadata even if its last dev check
            # causes an early stop. The epoch was fully consumed at this point.
            if state["cursor"] == len(state["order"]):
                state["epoch"] += 1
                state["cursor"] = 0
                state["order"] = student.balanced_order(examples, state["epoch"], cfg["seed"])
                checkpoint("completed_epoch")

        if state["status"] == "running":
            state["status"] = "completed_with_quarantines" if state["quarantined_ids"] else "completed"
        if state["global_step"] == 0 and state["status"] != "partial_time_budget":
            state["status"] = "blocked_no_updates"
        if not dev_deferred and state["global_step"] > state.get("last_eval_step", 0) and student._time_available(cfg):
            # Preserve the original final-dev check on a graceful time pause.
            dev_evaluation(check_early_stop=False)
        report["selected_beats_initial_dev_loss"] = bool(
            state.get("best_step", 0) > 0 and state["best_dev_nll"] < state["initial_dev_nll"])
        checkpoint("final")
        if state["status"] in {"completed", "completed_with_quarantines", "early_stopped"}:
            student._final_selected(cfg, output, state, report, store)
        return report
    except Exception as exc:
        report.update(status="failed_with_diagnostics", fatal_error={
            "type": type(exc).__name__, "message": student.safe_error(exc),
            "traceback": student.safe_error(traceback.format_exc())})
        if state is not None:
            report["uncommitted_training_state"] = copy.deepcopy(state)
        failure = directory / "training_failure.json"
        student.write_json(failure, report)
        try:
            student.verified_receipt(store.save([failure], {"training_failure": {
                "path": student._relative(output, failure), "error": report["fatal_error"]["message"]}},
                "SFT failure diagnostics"))
        except Exception as persistence:
            report["diagnostics_upload_error"] = student.safe_error(persistence)
        raise RuntimeError("SFT worker failed; verified prior state is retained. " + student.safe_error(exc)) from exc
    finally:
        if torch is not None and model is not None:
            student._clear_memory(torch, model, optimizer)
        del engine, optimizer, tokenizer, processor, model
        gc.collect()
