"""Visible, bounded Python HTTP requests without changing verified persistence.

The Hub's public client factory and HTTPX hooks prevent hidden Retry-After
sleeps and enforce finite timeouts even when a Hub method passes timeout=None.
Pauses deliberately inherit BaseException: legacy retry/auth/publication code
must not retry or reinterpret a pause, especially after an uncertain mutation.
The workflow catches HubTransportPause explicitly and retains the last verified
state. This module never uploads, replays a mutation, or claims local files are
durable. Native hf_xet traffic does not use these Python HTTP hooks.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import uuid

from v5_hub import _json_bytes, _read_json


SCHEMA = "rl43d-v5.1.1-hub-transport.v1"
_ACTIVE = None
_INSTALL_LOCK = threading.RLock()
_REQUEST_KEY = "rl43d_hub_transport"
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_OWNER_MARKER = "rl43d_hub_transport_controller.v1"


def _atomic_json(path, value):
    """Parent/worker heartbeats must never share a fixed temporary filename."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(_json_bytes(value))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _cooldown_lock(directory):
    # Colab is Linux. The OS releases this lock if either process exits; no
    # network request or waiting for a server occurs while it is held.
    import fcntl
    with (Path(directory) / "transport_cooldown.lock").open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class HubTransportPause(BaseException):
    """Explicit workflow control, never a retryable or authentication error."""
    def __init__(self, record):
        self.record = copy.deepcopy(record)
        message = "Hub transport paused: " + str(record.get("reason", "unknown"))
        if record.get("retry_not_before_utc"):
            message += "; retry no earlier than " + record["retry_not_before_utc"]
        super().__init__(message + ". Previously verified state remains the recovery authority.")


def resolve_transport_policy(cfg):
    policy = {
        "schema": SCHEMA, "enabled": True,
        "connect_timeout_seconds": 15.0, "read_timeout_seconds": 30.0,
        "write_timeout_seconds": 60.0, "pool_timeout_seconds": 15.0,
        "request_deadline_seconds": 300.0, "shutdown_reserve_seconds": 10.0,
        "status_interval_seconds": 15.0, "missing_retry_delay_seconds": 60.0,
        "server_reset_safety_seconds": 1.0,
        "rate_limit_action": "pause_immediately_with_persisted_not_before",
        "transport_error_action": "pause_without_automatic_replay",
        "automatic_mutation_replay": False,
        "deadline_scope": "cooperative_HTTP_request_and_stream_checks_plus_finite_inactivity_timeouts",
        "hard_wall_clock_interrupt_claimed": False,
        "native_xet_requests_observed": False, "native_xet_deadlines_enforced": False,
        "existing_integrity_and_visibility_checks_unchanged": True,
        "latest_verified_state_is_recovery_authority": True,
        "local_pending_work_reported_as_remotely_verified": False,
        "diagnostics_include_credentials_or_signed_urls": False,
    }
    limits = {"connect_timeout_seconds": (1, 60), "read_timeout_seconds": (1, 180),
        "write_timeout_seconds": (1, 300), "pool_timeout_seconds": (1, 60),
        "request_deadline_seconds": (15, 1800), "shutdown_reserve_seconds": (0, 120),
        "status_interval_seconds": (1, 60), "missing_retry_delay_seconds": (1, 3600),
        "server_reset_safety_seconds": (0, 5)}
    override = cfg.get("hub_transport") or {}
    if not isinstance(override, dict):
        raise ValueError("hub_transport must be a policy mapping.")
    for key, value in override.items():
        if key in limits:
            low, high = limits[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError("Invalid bounded Hub transport setting: " + key)
            policy[key] = float(value)
        elif key not in policy or value != policy[key] or isinstance(policy[key], bool) and type(value) is not bool:
            raise ValueError("Unsupported Hub transport setting: " + str(key))
    return policy


def request_category(method, url):
    """Only a small enum leaves this function; URLs and query strings do not."""
    method = str(method).upper()
    try:
        path = urlsplit(str(url)).path.lower()
    except (ValueError, TypeError):
        return "other_http"
    if path.endswith("/api/whoami-v2"):
        return "authentication"
    if "auth-check" in path:
        return "authorization"
    if "/commit/" in path and method not in _READ_METHODS:
        return "commit"
    if "/preupload/" in path:
        return "upload_preparation"
    if "/xet-read-token" in path or "/xet-write-token" in path:
        return "xet_token"
    if "/info/lfs/objects/batch" in path:
        return "lfs_batch"
    if "/resolve/" in path:
        return "artifact_metadata" if method == "HEAD" else "artifact_download"
    if path.startswith("/api/"):
        return "metadata" if method in _READ_METHODS else "other_api_mutation"
    return "artifact_download" if method in _READ_METHODS else "artifact_upload"


def _utc(epoch):
    try:
        return datetime.fromtimestamp(epoch, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def retry_delay(headers, now, policy):
    """Honor both valid Retry-After forms and an exhausted Hub rate bucket."""
    import httpx
    from huggingface_hub.utils import parse_ratelimit_headers
    headers = httpx.Headers(headers)
    candidates, sources = [], []
    value = headers.get("retry-after", "").strip()
    if len(value) <= 128:
        if re.fullmatch(r"[0-9]{1,18}", value):
            candidates.append(float(int(value))); sources.append("retry_after_seconds")
        elif value:
            try:
                target = parsedate_to_datetime(value)
                if target.tzinfo is None:
                    raise ValueError("Retry-After HTTP date requires a timezone.")
                origin = now
                if headers.get("date"):
                    server = parsedate_to_datetime(headers["date"])
                    if server.tzinfo is not None:
                        origin = server.timestamp()
                candidates.append(max(0.0, math.ceil(target.timestamp() - origin)))
                sources.append("retry_after_http_date")
            except (ValueError, TypeError, OverflowError):
                pass
    rate = parse_ratelimit_headers(headers)
    bucket = None
    if rate is not None and rate.remaining == 0:
        candidates.append(float(rate.reset_in_seconds)); sources.append("exhausted_ratelimit_reset")
        if re.fullmatch(r"[A-Za-z0-9_]{1,64}", rate.resource_type):
            bucket = rate.resource_type
    if not candidates:
        candidates = [policy["missing_retry_delay_seconds"]]
        sources = ["conservative_fallback_no_valid_server_delay"]
    return {"delay_seconds": max(candidates) + policy["server_reset_safety_seconds"],
            "delay_sources": sources, "rate_limit_bucket": bucket,
            "server_delay_observed": sources != ["conservative_fallback_no_valid_server_delay"]}


def _deadline_stream(original, controller, metadata, *, complete=True):
    """Lazy subclass: START imports this module before AUTH installs HTTPX."""
    import httpx
    class DeadlineStream(httpx.SyncByteStream):
        def __iter__(self):
            try:
                iterator = iter(original)
                while True:
                    controller._check(metadata)
                    try:
                        chunk = next(iterator)
                    except StopIteration:
                        break
                    controller._check(metadata)
                    yield chunk
                if complete:
                    controller._complete(metadata, successful=True)
            except httpx.TransportError as exc:
                controller.transport_failure(metadata, exc)

        def close(self):
            try:
                original.close()
            except httpx.TransportError as exc:
                controller.transport_failure(metadata, exc)
            finally:
                if complete:
                    controller._complete(metadata, successful=False)
    return DeadlineStream()


class HubTransportController:
    _rl43d_hub_transport_marker = _OWNER_MARKER

    def __init__(self, cfg, output):
        self.cfg = copy.deepcopy(cfg)
        self.policy = resolve_transport_policy(cfg)
        self.output = Path(output).resolve()
        self.directory = self.output / "hub"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.runtime_nonce = uuid.uuid4().hex
        self.store = None
        self.lock = threading.RLock()
        self.paused = None
        self.inflight = {}
        self.counts = {}
        self.completed = 0
        self.last_category = None
        self.last_emit = 0.0
        self.stop = threading.Event()
        self.thread = None
        self.cooldown_path = self.directory / "transport_cooldown.json"
        self.status_path = self.directory / "transport_status.json"
        self.runtime_status_path = self.directory / ("transport_status_" + str(os.getpid()) + "_" + self.runtime_nonce + ".json")
        self.cooldown = self._load_cooldown()
        self.cooldown_mono_until = time.monotonic()+max(0, self.cooldown["retry_not_before_unix"]-time.time()) if self.cooldown else 0
        self.cooldown_signature = None
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def _load_cooldown(self):
        if not self.cooldown_path.exists():
            return None
        value = _read_json(self.cooldown_path)
        until = value.get("retry_not_before_unix") if isinstance(value, dict) else None
        if (not isinstance(value, dict) or value.get("schema") != SCHEMA
                or value.get("owner") != self.cfg.get("hf_owner", "TimeLordRaps")
                or isinstance(until, bool) or not isinstance(until, (int, float)) or not math.isfinite(until)):
            raise ValueError("Invalid saved Hub transport cooldown; refusing an unsafe retry.")
        return value if until > time.time() else None

    def bind_store(self, store):
        if Path(store.output).resolve() != self.output:
            raise ValueError("Transport receipt binding belongs to another output directory.")
        self.store = store
        return self

    def _verified_snapshot(self):
        path = self.directory / "campaign_receipt.json"
        try:
            receipt = _read_json(path) if path.exists() else {}
        except (OSError, ValueError, RuntimeError):
            receipt = {}
        repository = self.cfg.get("hf_cache_repo_id") or self.cfg.get("hf_repo_id")
        valid = isinstance(receipt, dict) and receipt.get("verified") is True
        valid = bool(valid and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(receipt.get("commit_sha", ""))))
        if repository is not None:
            valid = valid and receipt.get("repo_id") == repository
        if valid and self.store is not None:
            valid = receipt.get("sequence") == self.store.state.get("sequence")
        return {"latest_previously_verified_campaign_receipt": {key: copy.deepcopy(receipt.get(key))
                for key in ("status", "verified", "repo_id", "commit_sha", "sequence")} if valid else None,
            "verification_scope": "saved prior receipt, not a new remote verification",
            "local_pending_artifacts_may_exist": True, "new_pending_artifacts_remote_verification_claimed": False}

    def snapshot(self):
        with self.lock:
            return {"schema": SCHEMA, "session_id": self.cfg.get("session_id"),
                "workflow_call_id": self.cfg.get("workflow_call_id"), "runtime_nonce": self.runtime_nonce,
                "process_id": os.getpid(), "source_sha256": self.source_sha256,
                "execution_hash": self.cfg.get("execution_hash"), "policy": copy.deepcopy(self.policy),
                "status": "paused_hub_transport" if self.paused else "http_active" if self.inflight else "ready",
                "http_requests_started": sum(self.counts.values()), "http_requests_completed": self.completed,
                "request_counts_by_category": copy.deepcopy(self.counts), "last_request_category": self.last_category,
                "inflight": [{"request_id": value["id"], "category": value["category"],
                    "method": value["method"], "seconds_elapsed": round(time.monotonic()-value["started"], 3),
                    "deadline_seconds_remaining": round(value["deadline"]-time.monotonic(), 3)}
                    for value in self.inflight.values()], "pause": copy.deepcopy(self.paused),
                "native_xet_traffic_observed": False, "updated_at_utc": _utc(time.time())}

    def pause_record(self):
        with self.lock:
            return copy.deepcopy(self.paused)

    def _emit(self, *, force=False):
        if not self.directory.is_dir():
            self.stop.set()
            return
        now = time.monotonic()
        if not force and now-self.last_emit < self.policy["status_interval_seconds"]:
            return
        self.last_emit = now
        snapshot = self.snapshot()
        try:
            _atomic_json(self.runtime_status_path, snapshot)
            _atomic_json(self.status_path, snapshot)
        except FileNotFoundError:
            if not self.directory.is_dir():
                self.stop.set()
                return
            raise
        if self.paused:
            record = self.paused
            print("[Hub] PAUSED category=" + str(record.get("request_category")) +
                "; reason=" + str(record["reason"]) +
                "; retry not before=" + str(record.get("retry_not_before_utc") or "fresh verified resume") +
                "; latest verified sequence=" + str((record.get("latest_previously_verified_campaign_receipt") or {}).get("sequence")) +
                "; new local work is not claimed uploaded", flush=True)
        elif self.inflight:
            print("[Hub] HTTP active: " + ", ".join(sorted({value["category"] for value in self.inflight.values()})) +
                "; requests=" + str(sum(self.counts.values())) + "; completed=" + str(self.completed) +
                "; native Xet traffic is outside this HTTP monitor", flush=True)

    def _pause(self, reason, metadata=None, **detail):
        with self.lock:
            if self.paused is None:
                metadata = metadata or {}
                self.paused = {"schema": SCHEMA, "status": "paused_hub_transport", "reason": reason,
                    "session_id": self.cfg.get("session_id"), "workflow_call_id": self.cfg.get("workflow_call_id"),
                    "runtime_nonce": self.runtime_nonce, "request_category": metadata.get("category", "unknown"),
                    "request_method": metadata.get("method"), "created_at_utc": _utc(time.time()),
                    "automatic_mutation_replay_performed": False, "latest_verified_state_unchanged_by_guard": True,
                    "safe_to_disconnect": False, **self._verified_snapshot(), **detail}
                _atomic_json(self.directory / "transport_pause.json", self.paused)
                self._emit(force=True)
            raise HubTransportPause(self.paused)

    def _check(self, metadata=None):
        if self.paused is not None:
            raise HubTransportPause(self.paused)
        # Main notebook and worker are separate processes. A fresh response
        # cooldown written by either must fence the other's next request too.
        if self.cooldown_path.exists():
            info = self.cooldown_path.stat()
            signature = (info.st_mtime_ns, info.st_size)
            if signature != self.cooldown_signature:
                new = self._load_cooldown()
                if new is not None:
                    self.cooldown = new
                    self.cooldown_mono_until = max(self.cooldown_mono_until,
                        time.monotonic()+max(0, new["retry_not_before_unix"]-time.time()))
                self.cooldown_signature = signature
        if self.cooldown is not None and (time.time() < self.cooldown["retry_not_before_unix"] or time.monotonic() < self.cooldown_mono_until):
            self._pause("persisted_server_cooldown", metadata, **{key: self.cooldown.get(key) for key in (
                "retry_not_before_unix", "retry_not_before_utc", "delay_sources", "rate_limit_bucket")})
        if metadata and "deadline" in metadata and time.monotonic() >= metadata["deadline"]:
            self._pause("request_deadline", metadata,
                mutation_outcome_unknown=metadata.get("method") not in _READ_METHODS)
        deadline = self.cfg.get("session_deadline_unix")
        if deadline is not None and time.time() >= float(deadline)-self.policy["shutdown_reserve_seconds"]:
            self._pause("session_deadline", metadata,
                mutation_outcome_unknown=bool(metadata and metadata.get("method") not in _READ_METHODS))

    def before_request(self, method, url, timeouts=None):
        """Public lightweight boundary for a non-SDK HTTP client as well."""
        metadata = {"category": request_category(method, url), "method": str(method).upper()}
        self._check(metadata)
        remaining = self.policy["request_deadline_seconds"]
        if self.cfg.get("session_deadline_unix") is not None:
            remaining = min(remaining, float(self.cfg["session_deadline_unix"])-time.time()-self.policy["shutdown_reserve_seconds"])
        result = {}
        for key in ("connect", "read", "write", "pool"):
            value = (timeouts or {}).get(key)
            cap = min(self.policy[key+"_timeout_seconds"], max(.01, remaining))
            result[key] = min(value, cap) if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0 else cap
        return result

    def _request_hook(self, request):
        request.extensions["timeout"] = self.before_request(request.method, request.url, request.extensions.get("timeout"))
        started = time.monotonic()
        remaining = self.policy["request_deadline_seconds"]
        if self.cfg.get("session_deadline_unix") is not None:
            remaining = min(remaining, float(self.cfg["session_deadline_unix"])-time.time()-self.policy["shutdown_reserve_seconds"])
        metadata = {"id": uuid.uuid4().hex, "category": request_category(request.method, request.url),
                    "method": request.method, "started": started, "deadline": started+remaining}
        request.extensions[_REQUEST_KEY] = metadata
        request.stream = _deadline_stream(request.stream, self, metadata, complete=False)
        with self.lock:
            self.inflight[metadata["id"]] = metadata
            self.counts[metadata["category"]] = self.counts.get(metadata["category"], 0)+1
            self.last_category = metadata["category"]
            self._emit()

    def observe_response(self, method, url, status, headers, *, metadata=None):
        import httpx
        metadata = metadata or {"method": str(method).upper(), "category": request_category(method, url)}
        if status == 429 or status == 503 and httpx.Headers(headers).get("retry-after"):
            delay = retry_delay(headers, time.time(), self.policy)
            until = time.time()+delay["delay_seconds"]
            cooldown = {"schema": SCHEMA, "owner": self.cfg.get("hf_owner", "TimeLordRaps"),
                "retry_not_before_unix": until, "retry_not_before_utc": _utc(until), **delay}
            with self.lock:
                with _cooldown_lock(self.directory):
                    existing = self._load_cooldown()
                    if existing is not None and existing["retry_not_before_unix"] > cooldown["retry_not_before_unix"]:
                        cooldown = existing
                    _atomic_json(self.cooldown_path, cooldown)
                self.cooldown = cooldown
                self.cooldown_mono_until = max(self.cooldown_mono_until, time.monotonic()+delay["delay_seconds"])
            self._pause("server_rate_limit" if status == 429 else "server_retry_after", metadata,
                http_status=int(status), mutation_outcome_unknown=metadata["method"] not in _READ_METHODS,
                **{key: value for key, value in cooldown.items() if key not in {"schema", "owner"}})
        self._check(metadata)
        if status == 408 or status in {500, 502, 503, 504}:
            self._pause("transient_http_status", metadata, http_status=int(status),
                mutation_outcome_unknown=metadata["method"] not in _READ_METHODS)

    def _response_hook(self, response):
        metadata = response.request.extensions.get(_REQUEST_KEY, {})
        self.observe_response(response.request.method, response.request.url, response.status_code,
                              response.headers, metadata=metadata)
        if metadata:
            if response.is_stream_consumed:
                self._complete(metadata, successful=True)
            else:
                response.stream = _deadline_stream(response.stream, self, metadata)

    def _complete(self, metadata, *, successful):
        with self.lock:
            if self.inflight.pop(metadata.get("id"), None) is not None:
                self.completed += bool(successful)

    def transport_failure(self, metadata, error):
        self._pause("http_transport_failure", metadata, error_type=type(error).__name__,
            mutation_outcome_unknown=metadata.get("method") not in _READ_METHODS)

    def attach_client(self, client):
        """Attach to independently-created range clients; preserve their hooks."""
        import httpx
        if getattr(client, "_rl43d_transport_owner", None) == self.runtime_nonce:
            return client
        if getattr(client, "_rl43d_transport_owner", None) is not None:
            raise RuntimeError("HTTP client already belongs to a different transport controller.")
        client.event_hooks = {"request": [self._request_hook, *client.event_hooks.get("request", [])],
                              "response": [self._response_hook, *client.event_hooks.get("response", [])]}
        original_send = client.send
        def bounded_send(request, **kwargs):
            try:
                return original_send(request, **kwargs)
            except httpx.TransportError as exc:
                self.transport_failure(request.extensions.get(_REQUEST_KEY, {}), exc)
        client.send = bounded_send
        client._rl43d_transport_owner = self.runtime_nonce
        client._rl43d_transport_controller = self
        return client

    def start(self):
        def heartbeat():
            while not self.stop.wait(self.policy["status_interval_seconds"]):
                with self.lock:
                    if self.inflight and self.paused is None:
                        self._emit(force=True)
        self.thread = threading.Thread(target=heartbeat, name="hub-http-status", daemon=True)
        self.thread.start()
        self._emit(force=True)
        return self

    def close(self):
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1)
        self._emit(force=True)


def get_controller():
    return _ACTIVE


def install_hub_transport(cfg, output):
    """Install before Hub preflight in each process; no model or network load."""
    global _ACTIVE
    import httpx
    from huggingface_hub import get_session, set_client_factory
    with _INSTALL_LOCK:
        if _ACTIVE is not None:
            if (_ACTIVE.output == Path(output).resolve() and _ACTIVE.cfg.get("session_id") == cfg.get("session_id")
                    and _ACTIVE.cfg.get("workflow_call_id") == cfg.get("workflow_call_id")
                    and _ACTIVE.policy == resolve_transport_policy(cfg)):
                return _ACTIVE
            _ACTIVE.close()
        original = get_session()
        # Keep SDK request-ID/download/offline hooks. Repeated installation
        # removes only hooks owned by an earlier instance of this extension.
        def owned(owner):
            return getattr(owner, "_rl43d_hub_transport_marker", None) == _OWNER_MARKER
        previous = {id(owner): owner for owner in [getattr(original, "_rl43d_transport_controller", None)] +
                    [getattr(hook, "__self__", None) for group in original.event_hooks.values() for hook in group]
                    if owned(owner)}
        hooks = {kind: [hook for hook in original.event_hooks.get(kind, [])
                       if not owned(getattr(hook, "__self__", None))] for kind in ("request", "response")}
        for owner in previous.values():
            owner.close()
        controller = HubTransportController(cfg, output)
        def factory():
            client = httpx.Client(follow_redirects=True,
                timeout=httpx.Timeout(connect=controller.policy["connect_timeout_seconds"],
                    read=controller.policy["read_timeout_seconds"], write=controller.policy["write_timeout_seconds"],
                    pool=controller.policy["pool_timeout_seconds"]), event_hooks=hooks)
            return controller.attach_client(client)
        set_client_factory(factory)
        _ACTIVE = controller.start()
        return controller
