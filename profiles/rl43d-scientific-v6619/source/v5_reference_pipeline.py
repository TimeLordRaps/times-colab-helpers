"""Durable batching around the original, ordered reference-admission loop.

This extension changes how independent fresh-render judgments execute, not
their rubric, input text, acceptance rules, candidate order, or teacher-repair
rules.  The original campaign function still makes every admission decision.
Completed batch rows enter the ordinary, verified per-row operation cache in
one publication before the original loop receives its first result.  A later
session may therefore use a different batch capacity without repeating a
previously verified judgment.

The batch backend records its execution policy on each judgment.  Keeping the
original semantic judge fingerprint does not claim bitwise equivalence between
serial and batched GPU arithmetic.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from pathlib import Path
import re
import time
from types import SimpleNamespace
import uuid

import v5_campaign as campaign
from v5_storage import atomic_json, sha256


SCHEMA = "rl43d-v5.1.1-reference-batch-pipeline.v1"
JOURNAL_ROOT = "curation/reference_batches/v1"
AUTOTUNE_INPUT_SCHEMA = "rl43d-v5.1.1-reference-autotune-inputs.v1"
_ACTIVE = False


class ReferenceBatchBudgetPause(RuntimeError):
    """An orderly, verified pause before starting another expensive substep."""


def _batch_api():
    # Imports remain CPU-only; the existing worker owns model initialization.
    import v5_reference_batch
    return v5_reference_batch


def _verified_save(store, paths, updates, label):
    receipt = store.save(paths, updates, label)
    if not isinstance(receipt, dict) or receipt.get("verified") is not True:
        raise RuntimeError("Reference-batch publication was not verified.")
    return receipt


class _ReferencePrefetch:
    def __init__(self, cfg, output, store, cache, judge, tasks, engine,
                 original_render, original_score, policy):
        self.cfg, self.output, self.store, self.cache = cfg, Path(output).resolve(), store, cache
        self.judge, self.engine = judge, engine
        self.original_render, self.original_score = original_render, original_score
        self.task_map = campaign.eligible_training_map(tasks)
        self.tasks = tasks
        self.reader = campaign.VerifiedArtifacts(store, self.output)
        self.policy = copy.deepcopy(policy)
        self.source_sha256 = sha256(Path(__file__))
        declared = cfg.get("source_hashes", {}).get("v5_reference_pipeline.py")
        if declared is not None and declared != self.source_sha256:
            raise RuntimeError("Reference pipeline source differs from this execution's verified source manifest.")
        self.backend = _batch_api().ReferenceBatchJudge(
            judge, self.policy,
            serial_score=lambda task, frames, folder, **kwargs: original_score(
                judge, task, frames, folder, **kwargs))
        self.runtime_nonce = getattr(self.backend, "runtime_nonce", uuid.uuid4().hex)
        if not isinstance(self.runtime_nonce, str) or re.fullmatch(r"[0-9a-f]{32}", self.runtime_nonce) is None:
            raise RuntimeError("Reference batching requires a valid unique runtime binding for evidence paths.")
        self.prepared = {}
        self.timings = {name: 0.0 for name in (
            "render_and_verified_render_cache_seconds", "autotune_seconds",
            "judge_seconds", "verified_batch_publication_seconds")}
        self.autotune_binding = None

    def _autotune_enabled(self):
        return self.policy.get("autotune", {}).get("enabled") is True

    def _render_saved(self, engine, html, ident):
        started = time.perf_counter()
        try:
            return self.original_render(engine, html, ident)
        finally:
            self.timings["render_and_verified_render_cache_seconds"] += time.perf_counter() - started

    def _score_inputs(self, ident, rendered):
        task = campaign._small_task(self.task_map[ident])
        folder = self.output / "curation/references" / ident / "judge"
        frames = list(rendered.get("frame_paths", []))
        inputs = self.cache._judge_inputs(self.judge, task, frames, folder, "executed", rendered)
        identity, operation_path = self.cache._record("score", inputs)
        request = {"task": task, "frame_paths": frames, "output_dir": folder,
                   "render": copy.deepcopy(rendered)}
        return {"id": ident, "request": request, "inputs": inputs,
                "identity": identity, "operation_path": operation_path}

    def _validate_result(self, row, result):
        self.cache._validate_score(result, row["request"]["output_dir"],
            row["inputs"]["judge_fingerprint"], row["request"]["task"], row["inputs"]["frames"])
        if result.get("evidence_kind") != "executed":
            raise RuntimeError("A publisher preview cannot stand in for a fresh-reference judgment.")
        execution = result.get("execution_evidence")
        rendered = row["request"]["render"]
        if not isinstance(execution, dict):
            raise RuntimeError("Reference-batch judgment is missing its execution binding.")
        # The original judge deliberately stores a bounded projection of the
        # rendering record.  Every stored field must match the actual request.
        for key, value in execution.items():
            if key not in rendered or rendered[key] != value:
                raise RuntimeError("Reference-batch judgment refers to different execution evidence.")
        if execution.get("success") != rendered.get("success") or execution.get("status") != rendered.get("status"):
            raise RuntimeError("Reference-batch judgment omitted its execution outcome.")
        if result.get("runtime_execution_verified") is not (rendered.get("success") is True):
            raise RuntimeError("Reference-batch judgment has a different runtime-verification status.")

    def _cached_score(self, row):
        record = self.reader.json(row["operation_path"], None, required=False)
        if record is None:
            self.cache._destination_free(row["request"]["output_dir"] / "judge.json")
            return None
        if not isinstance(record, dict) or record.get("identity") != row["identity"] or "result" not in record:
            raise RuntimeError("Verified reference score has a different exact operation identity.")
        self._validate_result(row, record["result"])
        # This may be a legacy singleton, or a result from a different supported
        # batch capacity.  Its own provenance remains intact; it is not relabeled
        # as an inference made under this session's execution policy.
        return copy.deepcopy(record["result"])

    def _pending_candidates(self, ident):
        candidates = self.reader.json("curation/candidates.json")
        manifest = self.reader.json("curation/reference_index.json", {}, required=False)
        accepted = self.reader.json("curation/accepted_train.json", [], required=False)
        pending = [item for item in candidates["ids"] if item not in manifest]
        if not pending or pending[0] != ident:
            raise RuntimeError("Reference batch did not begin at the next committed candidate position.")
        remaining_target = int(self.cfg.get("train_target", 2048)) - len(accepted)
        return candidates, pending, remaining_target

    @staticmethod
    def _can_probe(row):
        request = row["request"]
        return request["render"].get("success") is True and bool(request["frame_paths"])

    def _representatives(self, ident, known_rows, destination):
        """Collect only ungraded, real pending inputs; keep admission order fixed.

        Prompt-byte length ranks a bounded window before rendering.  It is
        explicitly a proxy, not a tokenizer measurement.  The tuner measures
        actual processed token/image shapes and stresses its largest profiles.
        All renders pass through the ordinary verified render cache, including
        inputs prepared here that the original admission loop reaches later.
        """
        settings = self.policy["autotune"]
        maximum = int(settings["representative_unique_limit"])
        lookahead = int(settings["representative_lookahead"])
        if not 1 <= maximum <= lookahead <= 256:
            raise RuntimeError("Invalid bounded autotune representative limits.")
        candidates, pending, remaining_target = self._pending_candidates(ident)
        window = pending[:min(lookahead, remaining_target)]
        if not window:
            raise RuntimeError("No pending training candidate can authorize a capacity probe.")
        positions = {item: index for index, item in enumerate(candidates["ids"])}
        byte_lengths = {item: len(self.task_map[item].get("prompt_text", "").encode("utf-8")) for item in window}
        largest = sorted(window, key=lambda item: (-byte_lengths[item], positions[item]))
        # Include the immediate prefix plus long and middle-sized pending
        # prompts.  These are representative probe inputs, not selected data.
        priority = list(dict.fromkeys([
            window[0], largest[0], largest[min(1, len(largest) - 1)],
            window[len(window) // 2], window[min(1, len(window) - 1)],
            largest[len(largest) // 2], window[-1], window[min(2, len(window) - 1)],
            *largest, *window]))
        selected, skipped, rows = [], [], dict(known_rows)
        for item in priority:
            if len(selected) >= maximum:
                break
            if not campaign.enough_time(self.cfg, 300):
                raise ReferenceBatchBudgetPause("Autotune input renders are saved; the remaining representative collection needs another session.")
            row = rows.get(item)
            if row is None:
                source = self.task_map[item]
                rendered = self._render_saved(self.engine, source["reference_html"], item)
                row = self._score_inputs(item, rendered)
                rows[item] = row
            if self._cached_score(row) is not None:
                skipped.append({"task_id": item, "reason": "exact_judgment_already_verified"})
                continue
            if not self._can_probe(row):
                skipped.append({"task_id": item, "reason": "no_successful_fresh_image_input"})
                continue
            selected.append(row)
        selected.sort(key=lambda row: positions[row["id"]])
        requests, records = [], []
        for row in selected:
            request = copy.deepcopy(row["request"])
            # Capacity probes may never write to the actual judgment destination
            # or its ordinary per-row operation cache.
            request["output_dir"] = destination / "representative_inputs" / row["id"]
            requests.append(request)
            records.append({
                "task_id": row["id"], "candidate_position": positions[row["id"]],
                "prompt_utf8_bytes_proxy": byte_lengths[row["id"]],
                "task": copy.deepcopy(request["task"]),
                "frames": copy.deepcopy(row["inputs"]["frames"]),
                "frame_count": len(request["frame_paths"]),
                "render": copy.deepcopy(request["render"]),
                "probe_output_directory": campaign.relative(self.output, request["output_dir"]),
            })
        manifest = {
            "schema": AUTOTUNE_INPUT_SCHEMA, "campaign_hash": self.cfg["campaign_hash"],
            "campaign_execution_hash": self.cfg.get("execution_hash"), "session_id": self.cfg.get("session_id"),
            "runtime_nonce": self.runtime_nonce,
            "pipeline_source_sha256": self.source_sha256,
            "semantic_judge_fingerprint": self.judge.fingerprint,
            "candidate_file_sha256": self.store.state["files"]["curation/candidates.json"]["sha256"],
            "remaining_accepted_target": remaining_target,
            "candidate_window_ids": window, "candidate_window_size": len(window),
            "representative_unique_limit": maximum, "unique_representative_count": len(records),
            "selection": "source-prefix and prompt-byte-length mix within the next target-capped candidate window",
            "selection_uses_prompt_length_proxy": True,
            "actual_processed_token_and_image_shapes_measured_by_tuner": True,
            "representative_set_is_not_global_worst_case": True,
            "larger_probe_sizes_may_repeat_representatives": True,
            "repeated_probe_rows_are_not_new_dataset_examples": True,
            "original_admission_order_unchanged": True,
            "completed_judgments_reused_not_regraded": True,
            "probe_outputs_used_for_admission": False,
            "records": records, "skipped": skipped,
        }
        return requests, manifest

    def _ensure_calibrated(self, ident, known_rows):
        tuned = getattr(self.backend, "autotune_report", None)
        if self.backend.calibration.get("passed") is True and (
                not self._autotune_enabled() or isinstance(tuned, dict) and tuned.get("status") == "selected"):
            return
        if self._autotune_enabled() and tuned is not None and (
                not isinstance(tuned, dict) or tuned.get("status") != "selected"):
            if isinstance(tuned, dict) and tuned.get("status") == "time_budget":
                raise ReferenceBatchBudgetPause("The current runtime's saved capacity test paused before selecting a safe configuration.")
            raise RuntimeError("The current runtime has no successful capacity selection; its previous diagnostics must not authorize batching.")
        session_id = self.cfg.get("session_id")
        expected = "calibration/curation_" + str(session_id) + "/calibration.json"
        current = self.store.state.get("judge", {}).get("calibration", {})
        if current.get("passed") is not True or current.get("path") != expected:
            raise RuntimeError("Reference batching requires the current runtime's verified original visual calibration.")
        record = self.reader.json(expected)
        if record.get("passed") is not True or record.get("judge_fingerprint") != self.judge.fingerprint:
            raise RuntimeError("Reference batching found an invalid original calibration binding.")
        folder = self.output / Path(expected).parent
        good = campaign.verify_judge_evidence(self.reader, folder / "good/judge.json", self.judge.fingerprint)
        blank = campaign.verify_judge_evidence(self.reader, folder / "blank/judge.json", self.judge.fingerprint)
        if record.get("good") != good or record.get("blank") != blank:
            raise RuntimeError("Original calibration control judgments differ from their verified files.")
        good_render = good.get("execution_evidence")
        if not isinstance(good_render, dict) or good_render.get("success") is not True:
            raise RuntimeError("Reference batch calibration lacks a verified executed good control.")
        good_frames = [item["path"] for item in good.get("images", [])]
        blank_frames = [item["path"] for item in blank.get("images", [])]
        if not good_frames or not blank_frames:
            raise RuntimeError("Reference batch calibration control images are missing.")
        task = {
            "task_id": "known_red_cube",
            "prompt_text": "Show one clearly visible solid red cube resting on a flat light gray floor. Use a three-quarter camera view and clear lighting.",
            "expected_objects": ["red cube", "floor"], "level": 1,
        }
        destination = folder / "reference_batch" / ("runtime_" + self.runtime_nonce)
        if self._autotune_enabled() and tuned is None:
            tuning_root = destination / "autotune"
            requests, input_manifest = self._representatives(ident, known_rows, tuning_root)
            if not requests:
                raise RuntimeError("No ungraded successful reference images were available for honest capacity measurement.")
            input_path = tuning_root / "representative_inputs.json"
            atomic_json(input_path, input_manifest)
            deadline = self.cfg.get("session_deadline_unix")
            if deadline is not None:
                # Leave time for the original bounded warmup, a full visual
                # control call/retry, the next source batch and its safe save.
                # The tuner subtracts its checkpoint reserve itself.
                calibration_reserve = 600.0 + 2.0 * float(self.policy.get("max_generation_seconds", 120))
                deadline = float(deadline) - calibration_reserve - 300.0
            started = time.perf_counter()
            error = None
            try:
                tuned = self.backend.autotune(requests, tuning_root, deadline_unix=deadline)
            except Exception as exc:
                error = exc
                tuned = copy.deepcopy(getattr(self.backend, "autotune_report", None))
                if not isinstance(tuned, dict):
                    tuned = {"status": "failed", "error": {"type": type(exc).__name__, "message": campaign.safe_error(exc)}}
            finally:
                elapsed = time.perf_counter() - started
                self.timings["autotune_seconds"] += elapsed
            coordination = {
                "schema": AUTOTUNE_INPUT_SCHEMA, "campaign_hash": self.cfg["campaign_hash"],
                "campaign_execution_hash": self.cfg.get("execution_hash"), "session_id": session_id,
                "runtime_nonce": self.runtime_nonce,
                "pipeline_source_sha256": self.source_sha256,
                "semantic_judge_fingerprint": self.judge.fingerprint,
                "hardware": copy.deepcopy(self.cfg.get("hardware", {})),
                "requested_policy": copy.deepcopy(self.policy),
                "input_manifest_path": campaign.relative(self.output, input_path),
                "input_manifest_sha256": sha256(input_path),
                "elapsed_seconds": elapsed, "autotune_report": copy.deepcopy(tuned),
                "coordinator_status": "failed" if error is not None else (
                    tuned.get("status", "invalid_report") if isinstance(tuned, dict) else "invalid_report"),
                "coordinator_error": {"type": type(error).__name__, "message": campaign.safe_error(error)} if error is not None else None,
                "runtime_limits": copy.deepcopy(getattr(self.backend, "runtime_limits", None)),
                "reference_execution_fingerprint": self.backend.execution_fingerprint,
                "probe_outputs_used_for_admission": False,
                "throughput_scope": "Capacity probes time judge execution only; renderer and Hub publication time are separate.",
            }
            report_path = tuning_root / "coordinator_report.json"
            atomic_json(report_path, coordination)
            receipt = _verified_save(self.store, [tuning_root], {"judge": {"reference_autotune": {
                "session_id": session_id, "status": coordination["coordinator_status"],
                "path": campaign.relative(self.output, report_path),
                "execution_fingerprint": self.backend.execution_fingerprint,
            }}}, "reference startup capacity tuning report")
            if self.reader.json(report_path) != coordination or self.reader.json(input_path) != input_manifest:
                raise RuntimeError("Saved reference capacity evidence differs from the measured startup result.")
            self.autotune_binding = {
                "path": campaign.relative(self.output, report_path), "sha256": sha256(report_path),
                "commit_sha": receipt.get("commit_sha"), "session_id": session_id,
                "runtime_nonce": self.runtime_nonce,
            }
            print("[reference capacity] startup measurement and representative-input evidence verified; "
                  "judge probe time=" + f"{elapsed:.1f}s" + "; status=" + str(coordination["coordinator_status"]), flush=True)
            if error is not None:
                raise error
            if not isinstance(tuned, dict) or tuned.get("status") != "selected":
                if isinstance(tuned, dict) and tuned.get("status") == "time_budget":
                    raise ReferenceBatchBudgetPause("Capacity tuning diagnostics and rendered inputs were saved; another session is required before new judgments.")
                raise RuntimeError("Startup capacity measurements did not establish a safe configuration; diagnostics were saved before new judgments.")
            limits = getattr(self.backend, "runtime_limits", None)
            if (not isinstance(limits, dict) or not isinstance(limits.get("maximum_batch_size"), int)
                    or not 1 <= limits["maximum_batch_size"] <= int(self.policy["maximum_batch_size"])
                    or int(self.backend.effective_batch_size) != limits["maximum_batch_size"]):
                raise RuntimeError("Startup capacity tuner returned invalid selected runtime limits.")
        if self._autotune_enabled() and not campaign.enough_time(
                self.cfg, 600.0 + 2.0 * float(self.policy.get("max_generation_seconds", 120))):
            raise ReferenceBatchBudgetPause("Capacity measurements were saved; the current session cannot safely finish visual calibration.")
        self.backend.warmup(task, good_frames, blank_frames, destination / "warmup", good_render=good_render)
        result = self.backend.calibrate(task, good_frames, blank_frames, destination, good_render=good_render)
        summary = {
            "schema": SCHEMA, "session_id": session_id,
            "runtime_nonce": self.runtime_nonce,
            "campaign_execution_hash": self.cfg.get("execution_hash"),
            "pipeline_source_sha256": self.source_sha256,
            "semantic_judge_fingerprint": self.judge.fingerprint,
            "reference_execution_fingerprint": self.backend.execution_fingerprint,
            "policy": copy.deepcopy(self.backend.policy),
            "selected_runtime_limits": copy.deepcopy(getattr(self.backend, "runtime_limits", None)),
            "autotune_evidence": copy.deepcopy(self.autotune_binding),
            "effective_batch_size_after_calibration": self.backend.effective_batch_size,
            "passed": result.get("passed") is True,
            "calibration_result": copy.deepcopy(result),
            "bitwise_equivalence_to_serial_judging_claimed": False,
        }
        report = destination / "execution_policy.json"
        atomic_json(report, summary)
        _verified_save(self.store, [destination], {"judge": {"reference_batch_execution": {
            "session_id": session_id, "passed": summary["passed"],
            "path": campaign.relative(self.output, report),
            "execution_fingerprint": self.backend.execution_fingerprint,
        }}}, "reference batch current-runtime calibration")
        if self.reader.json(report) != summary:
            raise RuntimeError("Saved reference batch calibration differs from the current result.")
        if not summary["passed"]:
            raise RuntimeError("Reference batch visual calibration did not pass; no new batch judgments were admitted.")

    def _commit_batch(self, rows, results):
        if not isinstance(results, list) or len(results) != len(rows):
            raise RuntimeError("Reference batch returned a different number of ordered rows.")
        for result in results:
            execution = result.get("reference_batch_execution") if isinstance(result, dict) else None
            if (not isinstance(execution, dict)
                    or execution.get("fingerprint") != self.backend.execution_fingerprint
                    or execution.get("semantic_judge_fingerprint") != self.judge.fingerprint
                    or execution.get("policy") != self.backend.policy
                    or result.get("reference_execution_fingerprint") != self.backend.execution_fingerprint):
                raise RuntimeError("New reference-batch judgment lacks its exact execution-policy provenance.")
        evidence = [row["request"]["output_dir"] for row in rows]
        files = dict(self.store.state.get("files", {}))
        for folder in evidence:
            for file in Path(folder).rglob("*"):
                if not file.is_file():
                    continue
                name = self.cache._relative(file)
                descriptor = {"size": file.stat().st_size, "sha256": sha256(file)}
                prior = files.get(name)
                if prior is not None and any(prior.get(key) != descriptor[key] for key in descriptor):
                    raise RuntimeError("Reference batch would overwrite previously verified judgment evidence.")
                files[name] = descriptor
        previous_reader = self.cache.reader
        try:
            # Local evidence validation is not a cache-hit authorization.  Only
            # the subsequent verified commit authorizes the original loop to
            # consume these completed rows without generation.
            self.cache.reader = campaign.VerifiedArtifacts(SimpleNamespace(state={"files": files}), self.output)
            for row, result in zip(rows, results):
                self._validate_result(row, result)
        finally:
            self.cache.reader = previous_reader
        records = []
        for row, result in zip(rows, results):
            record = {"identity": copy.deepcopy(row["identity"]), "result": copy.deepcopy(result)}
            # Exact operations are absent here.  The same output destination
            # cannot be repurposed if a committed operation already exists.
            if self.reader.json(row["operation_path"], None, required=False) is not None:
                raise RuntimeError("A reference score was concurrently committed while its batch was running.")
            atomic_json(row["operation_path"], record)
            records.append(record)
        journal_identity = {
            "schema": SCHEMA, "campaign_hash": self.cfg["campaign_hash"],
            "runtime_nonce": self.runtime_nonce,
            "campaign_execution_hash": self.cfg.get("execution_hash"),
            "pipeline_source_sha256": self.source_sha256,
            "semantic_judge_fingerprint": self.judge.fingerprint,
            "reference_execution_fingerprint": self.backend.execution_fingerprint,
            "ordered_score_identities": [record["identity"] for record in records],
        }
        journal = {
            "identity": journal_identity, "policy": copy.deepcopy(self.backend.policy),
            "selected_runtime_limits": copy.deepcopy(getattr(self.backend, "runtime_limits", None)),
            "autotune_evidence": copy.deepcopy(self.autotune_binding),
            "coordinator_elapsed_seconds_before_this_publication": copy.deepcopy(self.timings),
            "publication_role": "All completed scores are durable before the first ordered admission.",
            "completed_judgments_are_admission_decisions": False,
            "rows": [{
                "task_id": row["id"],
                "score_operation_path": campaign.relative(self.output, row["operation_path"]),
                "score_operation_sha256": sha256(row["operation_path"]),
                "judge_path": campaign.relative(self.output, row["request"]["output_dir"] / "judge.json"),
                "judge_sha256": sha256(row["request"]["output_dir"] / "judge.json"),
            } for row in rows],
        }
        journal_path = self.output / JOURNAL_ROOT / (campaign.digest(journal_identity) + ".json")
        atomic_json(journal_path, journal)
        paths = [journal_path, *[row["operation_path"] for row in rows], *evidence]
        started = time.perf_counter()
        _verified_save(self.store, paths, {}, "reference batch completed judgments " + str(len(rows)))
        elapsed = time.perf_counter() - started
        self.timings["verified_batch_publication_seconds"] += elapsed
        print("[reference timing] completed-score publication=" + f"{elapsed:.1f}s" +
              "; cumulative render/cache=" + f"{self.timings['render_and_verified_render_cache_seconds']:.1f}s" +
              "; cumulative judge=" + f"{self.timings['judge_seconds']:.1f}s" +
              "; per-admission verified saves remain separate", flush=True)
        if self.reader.json(journal_path) != journal:
            raise RuntimeError("Committed reference batch journal differs from its completed results.")
        for row, record in zip(rows, records):
            if self.reader.json(row["operation_path"]) != record:
                raise RuntimeError("Committed reference batch row differs from its exact operation record.")
            self._validate_result(row, record["result"])
        self.cache.saved["score"] += len(rows)

    def _next_ids(self, ident):
        _, pending, remaining_target = self._pending_candidates(ident)
        limit = int(self.backend.effective_batch_size)
        if self._autotune_enabled() and getattr(self.backend, "autotune_report", None) is None:
            # Do not pre-render the entire search ceiling before measuring it.
            limit = int(self.policy["autotune"]["representative_unique_limit"])
        capacity = min(limit, remaining_target, len(pending))
        while capacity and not campaign.enough_time(self.cfg, 300 * capacity):
            capacity -= 1
        if capacity <= 0:
            raise ReferenceBatchBudgetPause("Insufficient session budget for the next bounded reference batch.")
        return pending[:capacity]

    def render(self, engine, html, ident):
        # Teacher repairs, calibration renders and other output roots retain
        # their original single-reference path and exact repair semantics.
        if engine is not self.engine or ident not in self.task_map:
            return self.original_render(engine, html, ident)
        if html != self.task_map[ident].get("reference_html"):
            raise RuntimeError("Reference prefetch received HTML different from its fixed source task.")
        if ident in self.prepared:
            # Re-entering the durable render cache verifies its full evidence,
            # including file digests, before the original loop consumes it.
            return self._render_saved(engine, html, ident)
        ids = self._next_ids(ident)
        rows = []
        known_rows = {}
        rendered_rows = {}
        for position, item in enumerate(ids):
            if not campaign.enough_time(self.cfg, 300 * (len(ids) - position)):
                raise ReferenceBatchBudgetPause("Saved reference renders are retained; the remaining batch needs another session.")
            task = self.task_map[item]
            rendered = self._render_saved(engine, task["reference_html"], item)
            rendered_rows[item] = copy.deepcopy(rendered)
            row = self._score_inputs(item, rendered)
            known_rows[item] = row
            if self._cached_score(row) is None:
                rows.append(row)
        if rows:
            # A newly started batch and all schema retries retain the original
            # per-row allowances.  Conservatively reserve the legacy 300s per
            # pending candidate in addition to the configured checkpoint reserve.
            if not campaign.enough_time(self.cfg, 300 * len(rows)):
                raise ReferenceBatchBudgetPause("Reference images were saved; insufficient budget remains for batch judging.")
            if self._autotune_enabled() and not any(self._can_probe(row) for row in rows):
                # Invalid renders have no visual GPU work to size.  Let the
                # original single-row path record those outcomes, and delay
                # capacity testing until a genuinely ungraded image is pending.
                self.prepared.update(rendered_rows)
                return copy.deepcopy(rendered_rows[ident])
            first_tuning = self._autotune_enabled() and getattr(self.backend, "autotune_report", None) is None
            self._ensure_calibrated(ident, known_rows)
            if first_tuning:
                # Expand (or shrink) the actual first production prefetch to the
                # observed safe capacity.  Extra representative renders remain
                # cached but are not marked as already-judged/prefetched rows.
                ids = self._next_ids(ident)
                rows, rendered_rows = [], {}
                for position, item in enumerate(ids):
                    if not campaign.enough_time(self.cfg, 300 * (len(ids) - position)):
                        raise ReferenceBatchBudgetPause("Capacity was measured and renders saved; the selected-size production batch needs another session.")
                    row = known_rows.get(item)
                    if row is None:
                        source = self.task_map[item]
                        rendered = self._render_saved(engine, source["reference_html"], item)
                        row = self._score_inputs(item, rendered)
                        known_rows[item] = row
                    rendered_rows[item] = copy.deepcopy(row["request"]["render"])
                    if self._cached_score(row) is None:
                        rows.append(row)
            if not campaign.enough_time(self.cfg, 300 * len(rows)):
                raise ReferenceBatchBudgetPause("Reference batch calibration was saved; resume before judging the pending rows.")
            # Calibration or a previous OOM can reduce capacity.  Commit every
            # completed subgroup before attempting the next; all original row
            # cache entries continue to be independently addressable.
            start = 0
            while start < len(rows):
                actual_limit = int(self.backend.effective_batch_size)
                if not 1 <= actual_limit <= int(self.policy["maximum_batch_size"]):
                    raise RuntimeError("Reference backend returned an invalid adaptive batch capacity.")
                group = rows[start:start + actual_limit]
                if not campaign.enough_time(self.cfg, 300 * len(group)):
                    raise ReferenceBatchBudgetPause("Completed batch rows are saved; the next subgroup needs another session.")
                print("[reference batch] requested=" + str(len(group)) +
                      " capacity=" + str(self.backend.effective_batch_size) +
                      " ordered fresh-render judgments; prior completed rows are reused", flush=True)
                started = time.perf_counter()
                results = self.backend.score_many([row["request"] for row in group])
                self.timings["judge_seconds"] += time.perf_counter() - started
                self._commit_batch(group, results)
                start += len(group)
        self.prepared.update(rendered_rows)
        return copy.deepcopy(rendered_rows[ident])

    def pause(self, reason):
        # The original loop is interrupted only at the start of a new render,
        # after earlier per-decision saves.  Reconstruct its pause report from
        # verified state, never from in-memory admissions or uncommitted files.
        candidates = self.reader.json("curation/candidates.json")
        index = self.reader.json("curation/preview_index.json")
        manifest = self.reader.json("curation/reference_index.json", {}, required=False)
        accepted = self.reader.json("curation/accepted_train.json", [], required=False)
        repair_used = int(self.store.state.get("curation", {}).get("repair_attempts", 0))
        summary = {
            "status": "partial_time_budget", "accepted": len(accepted),
            "target": int(self.cfg.get("train_target", 2048)),
            "minimum_required": int(self.cfg.get("minimum_train_examples", 512)),
            "references_attempted": len(manifest), "candidate_count": len(candidates["ids"]),
            "repair_attempts": repair_used, "repair_accepted": sum(bool(t.get("repair_lineage")) for t in accepted),
            "observed_outcomes": dict(campaign.Counter(x["decision"]["status"] for x in manifest.values())),
            "coverage": campaign.coverage(accepted), "preview_screened_all": len(index) == len(self.tasks),
            "preview_pass_count": candidates["preview_pass_count"],
            "minimum_thresholds_never_relaxed": True,
            "reference_batch_pause": {"schema": SCHEMA, "reason": str(reason),
                "verified_pending_renders_and_judgments_retained": True},
        }
        manifest_path = self.output / "curation/reference_index.json"
        accepted_path = self.output / "curation/accepted_train.json"
        report_path = self.output / "curation/curation_report.json"
        atomic_json(manifest_path, manifest)
        atomic_json(accepted_path, accepted)
        atomic_json(report_path, summary)
        _verified_save(self.store, [manifest_path, accepted_path, report_path],
                       {"curation": {"reference": summary, "repair_attempts": repair_used}},
                       "reference batch verified time-budget pause")
        return summary


@contextmanager
def install_reference_batches(cfg, output, store, *, cache, original_score):
    """Install only inside this worker's active durable curation-cache context.

``original_score`` is captured from ExternalVisualJudge before that outer cache
context patches it.  The batch backend may annotate singleton fallback output
before it is published; it must not modify an already committed score file.
    """
    global _ACTIVE
    policy = _batch_api().resolve_policy(cfg)
    if policy.get("enabled") is not True:
        yield None
        return
    if _ACTIVE:
        raise RuntimeError("Reference batching is already active in this worker.")
    if not callable(original_score):
        raise TypeError("Reference batching requires the unwrapped original score method.")
    if (getattr(cache, "active", False) is not True or getattr(cache, "phase", None) != "curate"
            or cache.store is not store or Path(cache.output).resolve() != Path(output).resolve()):
        raise RuntimeError("Reference batching requires the matching active durable curation cache.")
    if int(cfg.get("reference_commit_every", 1)) != 1:
        raise RuntimeError("Reference batching requires a verified admission save after every candidate.")
    original = campaign.curate_references
    installed = {"policy": copy.deepcopy(policy), "runners": []}

    def curate(config, directory, current_store, judge, tasks, engine):
        if config is not cfg or current_store is not store or Path(directory).resolve() != Path(output).resolve():
            raise RuntimeError("Reference batch context was applied to a different campaign invocation.")
        original_render = campaign.render_checked
        runner = _ReferencePrefetch(cfg, output, store, cache, judge, tasks, engine,
                                    original_render, original_score, policy)
        installed["runners"].append(runner)
        campaign.render_checked = runner.render
        try:
            return original(config, directory, current_store, judge, tasks, engine)
        except ReferenceBatchBudgetPause as exc:
            return runner.pause(exc)
        finally:
            campaign.render_checked = original_render

    _ACTIVE = True
    campaign.curate_references = curate
    try:
        yield installed
    finally:
        campaign.curate_references = original
        _ACTIVE = False
