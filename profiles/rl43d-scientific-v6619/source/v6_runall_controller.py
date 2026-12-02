"""A single-invocation supervisor for the V6 full-parameter experiment.

This module owns scheduling and honest terminal status, not training or Hub
publication. An operation must verify its own artifacts. Recoverable waits stay
inside the original Run-all invocation; every retry first reconciles verified
remote state. An uncertain write is never blindly replayed. Deterministic
failures stop with their original evidence, rather than looking like a planned
successful pause.

The controller does not recreate Colab runtimes, send keepalive traffic, or
disable platform limits. With ``maximum_wall_seconds=None`` it adds no arbitrary
21-hour handoff. Explicit user budgets, bounded retry counts and wait limits
remain enforceable. Individual operations must also have finite I/O and worker
timeouts; a synchronous Python callback cannot be preempted by this supervisor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Mapping
import uuid


SCHEMA = "rl43d-v6-single-invocation-controller.v1"
_COMMITS = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_TRANSIENT_REASONS = frozenset({
    "server_rate_limit", "server_retry_after", "persisted_server_cooldown",
    "transient_http_status", "http_transport_failure", "request_deadline",
    "recovery batch time limit", "bounded_work_chunk_completed",
})


def _safe(value):
    """Keep credentials and expiring URL query strings out of controller logs."""
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            lower = str(key).lower()
            if (lower in {"token", "hf_token", "hugging_face_hub_token", "access_token",
                          "refresh_token", "bearer_token", "password", "authorization",
                          "secret", "api_key", "cookie", "cookies"}
                    or lower.endswith("_secret")):
                result[str(key)] = "[REDACTED]"
            else:
                result[str(key)] = _safe(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    text = str(value)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"\bhf_[A-Za-z0-9]{8,}\b", "[REDACTED]", text)
    return re.sub(r"(https?://[^\s\"'<>?\\]+)\?[^\s\"'<>\\]+", r"\1?[REDACTED_QUERY]", text)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(_safe(value), indent=2, sort_keys=True,
                                        allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


class RunAllBlocked(RuntimeError):
    """An honest incomplete result that cannot be fixed by a blind rerun."""
    def __init__(self, reason, evidence=None):
        self.reason = str(reason)
        self.evidence = _safe(evidence or {})
        super().__init__(self.reason)


class RetryableStepError(Exception):
    """An explicitly classified recoverable boundary, not an arbitrary error.

    ``record`` uses the existing HubTransportPause record fields. A caller may
    also use reason="bounded_work_chunk_completed" with meaningful progress
    evidence to yield a long CPU/GPU phase without ending the notebook.
    """
    def __init__(self, record):
        if not isinstance(record, Mapping):
            raise TypeError("A recoverable boundary needs structured evidence.")
        self.record = dict(record)
        super().__init__(str(record.get("reason", "unclassified recoverable boundary")))


@dataclass(frozen=True)
class RunAllPolicy:
    maximum_wall_seconds: float | None = None
    maximum_step_attempts: int = 64
    maximum_no_progress_retries: int = 4
    maximum_total_wait_seconds: float = 3600.0
    initial_backoff_seconds: float = 15.0
    maximum_backoff_seconds: float = 120.0
    heartbeat_seconds: float = 15.0

    def validate(self):
        for key in ("maximum_step_attempts", "maximum_no_progress_retries"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(key + " must be a positive integer.")
        for key in ("maximum_total_wait_seconds", "initial_backoff_seconds",
                    "maximum_backoff_seconds", "heartbeat_seconds"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(key + " must be finite and positive.")
        if self.heartbeat_seconds > 60:
            raise ValueError("Heartbeat waits must remain at most 60 seconds.")
        if self.maximum_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("The maximum backoff must cover the initial backoff.")
        if self.maximum_wall_seconds is not None:
            value = self.maximum_wall_seconds
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("An explicit wall-time budget must be finite and positive.")
        return self


@dataclass(frozen=True)
class ReleaseContract:
    model_repo_id: str
    base_model_id: str
    base_model_revision: str
    dataset_repo_id: str
    source_dataset_id: str
    source_dataset_revision: str
    required_benchmark_suites: tuple[str, ...]


def _object(value, label):
    if not isinstance(value, Mapping):
        raise RunAllBlocked("Release evidence is missing: " + label)
    return value


def _true(value, label):
    if value is not True:
        raise RunAllBlocked("Release verification did not establish " + label)


def _commit(value, label):
    if not isinstance(value, str) or _COMMITS.fullmatch(value) is None:
        raise RunAllBlocked("Release evidence has no immutable " + label + " commit.")
    return value


def _sha256(value, label):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise RunAllBlocked("Release evidence has no SHA-256 for " + label + ".")
    return value


def validate_release_manifest(manifest, contract):
    """Fail closed unless both releases and the requested evidence are verified.

    The verifier callback must perform real remote/readback and weight-loading
    checks before setting these fields. This validator checks evidence bindings;
    it does not turn a local manifest into independent remote verification.
    See ``CONTROLLER_INTEGRATION.md`` for the exact receipt schema.
    """
    if not isinstance(contract, ReleaseContract):
        raise TypeError("finish() requires an explicit ReleaseContract.")
    for key in ("model_repo_id", "base_model_id", "dataset_repo_id", "source_dataset_id"):
        repo = getattr(contract, key)
        if not isinstance(repo, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo) is None:
            raise ValueError("The release contract needs an explicit repository ID: " + key)
    if (not isinstance(contract.required_benchmark_suites, (tuple, list))
            or not contract.required_benchmark_suites
            or any(not isinstance(name, str) or not name for name in contract.required_benchmark_suites)
            or len(set(contract.required_benchmark_suites)) != len(contract.required_benchmark_suites)):
        raise RunAllBlocked("The release contract must name its required benchmark suites exactly once.")
    result = _object(manifest, "release manifest")
    _true(result.get("verified"), "the overall release")
    if result.get("status") != "completed":
        raise RunAllBlocked("The release verifier has not completed.")
    training = _object(result.get("training"), "training")
    _true(training.get("verified"), "training evidence")
    if training.get("method") != "full_parameter" or training.get("adapter_training") is not False:
        raise RunAllBlocked("A merged adapter does not satisfy full-parameter fine-tuning.")
    steps = training.get("optimizer_steps")
    if type(steps) is not int or steps <= 0:
        raise RunAllBlocked("No completed optimizer update has been verified.")
    _sha256(training.get("parameter_update_evidence_sha256"), "parameter-update evidence")

    model = _object(result.get("model"), "model publication")
    dataset = _object(result.get("dataset"), "dataset publication")
    benchmarks = _object(result.get("benchmarks"), "benchmark publication")
    _true(model.get("verified"), "the model publication")
    _true(model.get("full_weight_files_verified"), "complete model weight files")
    _true(model.get("standalone_reload_verified"), "standalone model reload")
    _true(model.get("card_verified"), "the model card")
    if model.get("repo_id") != contract.model_repo_id:
        raise RunAllBlocked("The model was published to a different repository.")
    model_commit = _commit(model.get("commit_sha"), "model")
    if (model.get("base_model") != contract.base_model_id
            or model.get("base_model_relation") != "finetune"
            or model.get("base_model_revision") != contract.base_model_revision):
        raise RunAllBlocked("Model provenance does not match the pinned upstream model.")
    _commit(contract.base_model_revision, "base-model source")

    _true(dataset.get("verified"), "the dataset publication")
    _true(dataset.get("files_verified"), "dataset artifact files")
    _true(dataset.get("card_verified"), "the dataset card")
    if dataset.get("repo_id") != contract.dataset_repo_id:
        raise RunAllBlocked("The dataset was published to a different repository.")
    _commit(dataset.get("commit_sha"), "dataset")
    sources = dataset.get("source_datasets")
    if (not isinstance(sources, (tuple, list)) or any(not isinstance(item, str) for item in sources)
            or contract.source_dataset_id not in sources):
        raise RunAllBlocked("Dataset metadata does not link its source dataset.")
    if dataset.get("source_revision") != contract.source_dataset_revision:
        raise RunAllBlocked("Dataset evidence does not pin the specified source revision.")
    _commit(contract.source_dataset_revision, "dataset source")

    _true(benchmarks.get("verified"), "the benchmark artifacts")
    _true(benchmarks.get("held_out_test_verified"), "held-out test separation")
    if benchmarks.get("status") != "completed":
        raise RunAllBlocked("Required benchmarks are still incomplete.")
    _sha256(benchmarks.get("protocol_sha256"), "benchmark protocol")
    _commit(benchmarks.get("results_commit_sha"), "benchmark results")
    if (benchmarks.get("base_model_id") != contract.base_model_id
            or benchmarks.get("base_model_revision") != contract.base_model_revision
            or benchmarks.get("candidate_repo_id") != contract.model_repo_id):
        raise RunAllBlocked("Benchmarks are not bound to the released model and pinned baseline.")
    benchmark_commit = _commit(benchmarks.get("candidate_commit_sha"), "benchmarked model")
    if benchmark_commit != model_commit:
        # Publishing the finished README/results can create a newer commit with
        # byte-identical inference artifacts. Preserve the actually benchmarked
        # commit and require verified equality of the complete inference bundle.
        release_digest = _sha256(model.get("inference_artifact_sha256"), "released inference artifacts")
        observed_digest = _sha256(benchmarks.get("candidate_inference_artifact_sha256"), "benchmarked inference artifacts")
        if (release_digest != observed_digest
                or benchmarks.get("candidate_artifact_matches_release_verified") is not True):
            raise RunAllBlocked("Benchmarks are not bound to the released model's exact inference artifacts.")
    suites = _object(benchmarks.get("suites"), "benchmark suites")
    for name in contract.required_benchmark_suites:
        suite = _object(suites.get(name), "benchmark suite " + name)
        if suite.get("status") != "completed" or type(suite.get("n")) is not int or suite["n"] <= 0:
            raise RunAllBlocked("Required benchmark suite has no completed observations: " + name)
        _sha256(suite.get("artifact_sha256"), "benchmark suite " + name)
    return dict(result)


class RunAllController:
    """Run sequential operations to a verified release without manual handoffs."""
    def __init__(self, output_dir, workflow_id, *, policy=None, clock=time.time,
                 monotonic=time.monotonic, sleep=time.sleep, emit=print):
        if not isinstance(workflow_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", workflow_id) is None:
            raise ValueError("A stable, non-secret workflow identity is required.")
        self.output = Path(output_dir).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.workflow_id = workflow_id
        self.policy = (policy or RunAllPolicy()).validate()
        self.clock, self.monotonic, self.sleep, self.emit = clock, monotonic, sleep, emit
        self.started = monotonic()
        self.instance_id = uuid.uuid4().hex
        self.waited = 0.0
        self.active_step = None
        self.events = self.output / ("runall_events_" + self.instance_id + ".jsonl")
        self.state = {"schema": SCHEMA, "workflow_id": workflow_id, "instance_id": self.instance_id,
                      "status": "running", "started_at_utc": _utc(clock()),
                      "policy": asdict(self.policy), "steps": [], "safe_to_disconnect": False,
                      "platform_runtime_recreation": False, "anti_idle_activity": False}
        self._event("started")

    def _event(self, kind, **detail):
        self.state["updated_at_utc"] = _utc(self.clock())
        event = {"schema": SCHEMA, "kind": kind, "workflow_id": self.workflow_id,
                 "instance_id": self.instance_id, "at_utc": self.state["updated_at_utc"], **_safe(detail)}
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        _atomic_json(self.output / "runall_state.json", self.state)

    def _budget(self, additional_wait=0.0):
        elapsed = self.monotonic() - self.started
        if (self.policy.maximum_wall_seconds is not None
                and elapsed + additional_wait >= self.policy.maximum_wall_seconds):
            raise RunAllBlocked("The explicitly configured wall-time budget is exhausted.",
                                {"elapsed_seconds": elapsed, "requested_wait_seconds": additional_wait})
        if self.waited + additional_wait > self.policy.maximum_total_wait_seconds:
            raise RunAllBlocked("The bounded automatic-recovery wait budget is exhausted.",
                                {"waited_seconds": self.waited, "requested_wait_seconds": additional_wait})

    def _wait(self, seconds, reason, step):
        self._budget(seconds)
        if seconds <= 0:
            return
        until = self.monotonic() + seconds
        self.state.update(status="waiting_to_resume", waiting_reason=reason,
                          retry_not_before_utc=_utc(self.clock() + seconds))
        self._event("waiting", step=step, seconds=seconds, reason=reason)
        while self.monotonic() < until:
            remaining = until - self.monotonic()
            self.emit("[run all] " + step + ": automatic recovery in %.0fs; reason=%s. " % (remaining, reason)
                      + "This invocation remains active; no additional Run all is needed.", flush=True)
            delay = min(self.policy.heartbeat_seconds, remaining)
            before = self.monotonic()
            self.sleep(delay)
            self.waited += max(0.0, self.monotonic() - before)
            self._budget()
        self.state.update(status="running", waiting_reason=None, retry_not_before_utc=None)

    def _pause(self, value):
        if isinstance(value, BaseException):
            record = getattr(value, "record", None)
            if record is None:
                record = {"reason": getattr(value, "reason", None), "message": str(value)}
        else:
            value = dict(value)
            record = value.get("hub_transport_pause") or value.get("recovery_pause") or value
        record = dict(_object(record, "recoverable boundary"))
        if record.get("reason") not in _TRANSIENT_REASONS:
            raise RunAllBlocked("The operation stopped for a non-retryable reason: " + str(record.get("reason")), record)
        method = str(record.get("request_method", "")).upper()
        if "mutation_outcome_unknown" not in record:
            local_boundary = record["reason"] in {"recovery batch time limit", "bounded_work_chunk_completed"}
            record["mutation_outcome_unknown"] = not local_boundary and method not in _READ_METHODS
        elif type(record["mutation_outcome_unknown"]) is not bool:
            raise RunAllBlocked("The transport evidence does not classify its write outcome.", record)
        return record

    def _delay(self, pause, retries):
        delay = min(self.policy.maximum_backoff_seconds,
                    self.policy.initial_backoff_seconds * 2 ** min(retries, 16))
        until = pause.get("retry_not_before_unix")
        if until is None and pause.get("retry_not_before_utc"):
            try:
                parsed = datetime.fromisoformat(str(pause["retry_not_before_utc"]).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    raise ValueError("A server cooldown must include its timezone.")
                until = parsed.timestamp()
            except ValueError as exc:
                raise RunAllBlocked("The server cooldown timestamp is invalid.", pause) from exc
        if until is not None:
            if isinstance(until, bool) or not isinstance(until, (int, float)) or not math.isfinite(until):
                raise RunAllBlocked("The server cooldown deadline is invalid.", pause)
            delay = max(delay, float(until) - self.clock())
        return max(0.0, delay)

    def run_step(self, name, operation, *, reconcile=None, pause_exceptions=(),
                 accepted_statuses=("completed",), resume_after_unknown_mutation=False):
        """Execute a phase, continuing bounded recoverable boundaries in place.

        ``operation(context)`` returns a mapping with an explicit status.
        ``reconcile(context, pause)`` performs a fresh READ-ONLY remote lookup and
        returns ``verified``, ``no_remote_writes``, ``retry_safe`` (all True),
        ``source_commit`` and ``progress_token``. The latter must represent real
        work (decisions, optimizer cursor, completed benchmark IDs), not changing
        timestamps or report-upload sequences. For an uncertain mutation it must
        additionally declare ``mutation_resolution='resume_from_authoritative_state'``
        and ``replay_original_request=False``. A fresh operation then resumes from
        that state; it does not replay the failed HTTP request.

        Local completed-step logs are never used to skip work. Artifact reuse
        requires fresh verification inside the operation/reconciliation callback.
        """
        if self.active_step is not None:
            raise RuntimeError("This controller owns one sequential step at a time.")
        if self.state["status"] in {"completed", "blocked", "interrupted"}:
            raise RunAllBlocked("This controller already has a terminal status.")
        if not isinstance(name, str) or not name:
            raise ValueError("A named operation is required.")
        if (not isinstance(accepted_statuses, (tuple, list)) or not accepted_statuses
                or any(not isinstance(status, str) for status in accepted_statuses)
                or any(status.startswith(("failed", "blocked", "partial", "running", "retry"))
                       for status in accepted_statuses)):
            raise ValueError("Incomplete/failure statuses cannot be accepted as step completion.")
        catches = (RetryableStepError,) + tuple(pause_exceptions)
        if any(not isinstance(item, type) or not issubclass(item, BaseException) for item in catches):
            raise TypeError("pause_exceptions must contain explicit exception classes.")
        if any(item in (BaseException, Exception, KeyboardInterrupt, SystemExit) for item in catches):
            raise ValueError("Broad exceptions and user interruptions cannot be classified as retryable.")
        self.active_step = name
        step = {"name": name, "status": "running", "attempts": 0, "recovery_cycles": 0}
        self.state["steps"].append(step)
        self.state["active_step"] = name
        self._event("step_started", step=name)
        pending = None
        last_progress = None
        no_progress = 0
        try:
            for cycle in range(self.policy.maximum_step_attempts):
                self._budget()
                context = {"workflow_id": self.workflow_id, "instance_id": self.instance_id,
                           "step": name, "attempt": step["attempts"] + 1,
                           "attempt_id": self.instance_id + ":" + name + ":" + str(cycle + 1),
                           "output_dir": str(self.output), "recovery_cycle": step["recovery_cycles"]}
                if pending is not None:
                    if reconcile is None:
                        raise RunAllBlocked("Automatic continuation requires a verified state reconciler.", pending)
                    self._wait(self._delay(pending, no_progress), pending["reason"], name)
                    step["recovery_cycles"] += 1
                    try:
                        proof = _object(reconcile(context, dict(pending)), "read-only recovery proof")
                    except catches as exc:
                        pending = self._pause(exc)
                        no_progress += 1
                        if no_progress > self.policy.maximum_no_progress_retries:
                            raise RunAllBlocked("Remote recovery repeatedly failed without verified progress.", pending) from exc
                        self._event("reconciliation_wait", step=name, pause=pending)
                        continue
                    for key in ("verified", "no_remote_writes", "retry_safe"):
                        if proof.get(key) is not True:
                            raise RunAllBlocked("Read-only recovery did not establish " + key + ".", proof)
                    _commit(proof.get("source_commit"), "recovery-state")
                    if pending.get("mutation_outcome_unknown"):
                        if (not resume_after_unknown_mutation
                                or proof.get("mutation_resolution") != "resume_from_authoritative_state"
                                or proof.get("replay_original_request") is not False):
                            raise RunAllBlocked("A write may have succeeded; its outcome has not been safely reconciled.",
                                                {"pause": pending, "reconciliation": proof})
                    token = proof.get("progress_token")
                    progress = _digest(token) if token is not None else None
                    if progress is None or progress == last_progress:
                        no_progress += 1
                    else:
                        last_progress, no_progress = progress, 0
                    if no_progress > self.policy.maximum_no_progress_retries:
                        raise RunAllBlocked("Automatic recovery made no meaningful progress; refusing a rerun loop.", proof)
                    context["reconciliation"] = dict(proof)
                    self._event("reconciled", step=name, proof=proof)
                step["attempts"] += 1
                try:
                    result = _object(operation(context), "operation result")
                except catches as exc:
                    pending = self._pause(exc)
                    self._event("recoverable_boundary", step=name, pause=pending)
                    continue
                status = result.get("status")
                if status in accepted_statuses:
                    if status == "skipped_verified" and result.get("verified") is not True:
                        raise RunAllBlocked("A reused operation has no verified completion receipt.", result)
                    step.update(status=status, result_digest=_digest(_safe(result)))
                    self._event("step_completed", step=name, status=status)
                    return dict(result)
                if status in {"paused_hub_transport", "partial_time_budget", "retryable", "yielded_checkpoint"}:
                    pending = self._pause(result)
                    self._event("recoverable_boundary", step=name, pause=pending)
                    continue
                raise RunAllBlocked("The operation did not satisfy its required gates: " + str(status), result)
            raise RunAllBlocked("The bounded automatic-recovery attempt limit was reached.",
                                {"step": name, "attempts": step["attempts"], "last_pause": pending})
        except (KeyboardInterrupt, SystemExit):
            self.state.update(status="interrupted", safe_to_disconnect=False)
            step["status"] = "interrupted"
            self._event("interrupted", step=name)
            raise
        except BaseException as exc:
            step["status"] = "blocked"
            self.state.update(status="blocked", safe_to_disconnect=False,
                              error={"type": type(exc).__name__, "message": _safe(str(exc)),
                                     "evidence": _safe(getattr(exc, "evidence", {}))})
            self._event("blocked", step=name, error=self.state["error"])
            self.emit("[run all] BLOCKED in " + name + ": " + _safe(str(exc))
                      + ". The requested releases are not complete.", flush=True)
            raise
        finally:
            self.active_step = None
            self.state["active_step"] = None
            _atomic_json(self.output / "runall_state.json", self.state)

    def finish(self, verifier, contract, *, reconcile=None, pause_exceptions=(),
               resume_after_unknown_mutation=False):
        """Only verified required publications can end the workflow as complete."""
        def verify(context):
            candidate = verifier(context)
            if (isinstance(candidate, Mapping)
                    and candidate.get("status") in {"paused_hub_transport", "partial_time_budget",
                                                    "retryable", "yielded_checkpoint"}):
                return candidate
            return validate_release_manifest(candidate, contract)
        result = self.run_step("verify_complete_release", verify, reconcile=reconcile,
                               pause_exceptions=pause_exceptions,
                               resume_after_unknown_mutation=resume_after_unknown_mutation)
        manifest = {**result, "controller_schema": SCHEMA, "workflow_id": self.workflow_id,
                    "controller_instance_id": self.instance_id,
                    "verified_at_utc": _utc(self.clock())}
        _atomic_json(self.output / "verified_release_manifest.json", manifest)
        self.state.update(status="completed", safe_to_disconnect=True,
                          completed_at_utc=_utc(self.clock()),
                          release_manifest_sha256=_digest(_safe(manifest)))
        self._event("completed", model_commit=result["model"]["commit_sha"],
                    dataset_commit=result["dataset"]["commit_sha"])
        self.emit("COMPLETE: full-parameter training, required benchmarks, the standalone model, "
                  "the filtered dataset and both cards are verified. Safe to disconnect.", flush=True)
        return manifest
