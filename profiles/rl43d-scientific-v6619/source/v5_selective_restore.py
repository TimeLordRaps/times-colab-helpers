"""Manifest-first recovery with verified, demand-driven ZIP member reads.

All historical files remain indexed remotely. Only requested members are read
at immutable commits and checked against their trusted size/SHA-256. This does
not claim that unrequested archive bytes were downloaded or re-hashed.
"""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile
import v5_hub as hub
import v5_storage as storage

SCHEMA = "rl43d-v5.1.1-selective-restore.v1"
MAX_READ_BYTES = 16 * 1024**2
RANGE_REQUEST_BYTES = 4 * 1024**2
RANGE_CACHE_BYTES = 32 * 1024**2
RANGE_READAHEAD_BYTES = 64 * 1024
REQUEST_SECONDS = 60
SOCKET_SECONDS = 15
RECOVERY_BATCH_SECONDS = 2 * 60 * 60
ARCHIVE_WORKERS = 4
MIN_READER_FILES = 64
PROGRESS_SECONDS = 15
TINY_OBJECT_BYTES = 64 * 1024
BOOTSTRAP_FILES = ("hub/checkpoint_receipts.json", "hub/latest_checkpoint_receipt.json")
_LOCK = threading.RLock()
_FINALIZATION = threading.local()
_ORIGINALS = {}
_INSTALLED = False

class SelectiveRestoreError(RuntimeError):
    """Requested recovery bytes could not be proved; bulk fallback is forbidden."""

class _TransientRangeError(ConnectionError):
    """Sanitized transport-only failure recognized by the existing retry gate."""

class RecoveryBudgetExceeded(SelectiveRestoreError):
    """A bounded recovery session paused with individually verified work retained."""

@contextmanager
def finalization_scope():
    """Let nested report stores use the reserve, without changing campaign config."""
    previous = getattr(_FINALIZATION, "active", False)
    _FINALIZATION.active = True
    try: yield
    finally: _FINALIZATION.active = previous

def _add_stat(statistics, name, amount=1):
    with _LOCK: statistics[name] = statistics.get(name, 0) + amount

class _Budget:
    def __init__(self, config, finalizing=False):
        self.started = time.monotonic()
        seconds = float(config.get("selective_restore", {}).get("batch_seconds", RECOVERY_BATCH_SECONDS))
        if not 1 <= seconds <= 4*3600: raise SelectiveRestoreError("Invalid bounded recovery batch duration.")
        self.deadline, self.reason = self.started+seconds, "recovery batch time limit"
        session = config.get("session_deadline_unix")
        if session is not None:
            reserve = 0 if finalizing else float(config.get("checkpoint_reserve_seconds", 600))
            available = float(session)-time.time()-reserve
            if self.started+available < self.deadline:
                self.deadline = self.started+available
                self.reason = "absolute session deadline" if finalizing else "session checkpoint reserve"
        self.cancelled = threading.Event()
    def check(self):
        if self.cancelled.is_set(): raise SelectiveRestoreError("Recovery stopped after another archive failed; verified files were retained.")
        if time.monotonic() >= self.deadline:
            error = RecoveryBudgetExceeded("Recovery paused at its " + self.reason + "; verified files were retained for resume.")
            error.reason = self.reason
            raise error

def enabled(store):
    return store.config.get("selective_restore", {}).get("schema") == SCHEMA

def _commit(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is None:
        raise SelectiveRestoreError("Selective recovery requires an immutable verified commit.")
    return value

def _names(names):
    if isinstance(names, (str, Path)): names = [names]
    result, seen = [], set()
    for name in names:
        name = name.as_posix() if isinstance(name, Path) else name
        if not storage.safe_member(name): raise SelectiveRestoreError("Invalid requested recovery path: " + str(name))
        if name not in seen: result.append(name); seen.add(name)
    return result

def _matches(root, name, item):
    path = storage._owned_path(root, name)
    return path.is_file() and path.stat().st_size == item["size"] and storage.sha256(path) == item["sha256"]

def _local_matches(store, root, name, item):
    path = storage._owned_path(root, name)
    if not path.is_file() or path.stat().st_size != item["size"]: return False
    info = path.stat(); signature = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, item["sha256"])
    checked = getattr(store, "_selective_local_signatures", {})
    if checked.get(str(path)) != signature and storage.sha256(path) != item["sha256"]: return False
    checked[str(path)] = signature; store._selective_local_signatures = checked
    return True

def _validate_state_once(store, state):
    if not isinstance(state, dict) or state.get("schema") != storage.SCHEMA or state.get("campaign_hash") != store.semantic_hash:
        store._validate_state(state)
    signature = (state.get("sequence"), id(state.get("files")), id(state.get("chunks")),
                 len(state.get("files", {})), len(state.get("chunks", {})))
    if getattr(store, "_selective_validated_state", None) is not state or getattr(store, "_selective_validated_signature", None) != signature:
        store._validate_state(state)
        store._selective_validated_state = state; store._selective_validated_signature = signature

def _required_item(state, name):
    item = state["files"].get(name)
    if not isinstance(item, dict) or not isinstance(item.get("chunk"), str) or item["chunk"] not in state["chunks"]:
        raise SelectiveRestoreError("Requested artifact is absent or invalid in verified state: " + name)
    storage._size_digest(item)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", item["chunk"]) is None:
        raise SelectiveRestoreError("Invalid requested archive identifier.")
    chunk = state["chunks"][item["chunk"]]
    storage._size_digest(chunk, allow_empty=False, maximum=storage.MAX_ARCHIVE_BYTES)
    if chunk.get("path") != "campaign/chunks/" + item["chunk"] + ".zip":
        raise SelectiveRestoreError("Invalid requested archive path.")
    return item

def _stats():
    return {"schema": SCHEMA, "verification": "immutable_manifest_and_requested_member_sha256",
        "requested_files": 0, "requested_bytes": 0, "reused_local_files": 0, "reused_local_bytes": 0,
        "materialized_files": 0, "materialized_bytes": 0, "archives_opened": 0, "range_requests": 0,
        "archive_transfer_bytes": 0, "cached_archive_read_bytes": 0, "range_cache_bytes": 0,
        "whole_archive_downloads": 0, "adopted_staged_files": 0, "adopted_staged_bytes": 0,
        "archives_completed": 0, "http_redirects": 0, "elapsed_seconds": 0,
        "reader_groups_total": 0, "reader_groups_started": 0, "reader_groups_completed": 0,
        "readers_active": 0, "readers_peak": 0, "member_span_prefetch_ranges": 0,
        "large_member_read_ahead_ranges": 0, "large_member_read_ahead_bytes": 0}

class _RangeCache:
    def __init__(self): self.values, self.size, self.lock = OrderedDict(), 0, threading.RLock()
    def get(self, key):
        with self.lock:
            value = self.values.get(key)
            if value is not None: self.values.move_to_end(key); return value
            identity, start, end = key
            for candidate in reversed(self.values):
                if candidate[0] == identity and candidate[1] <= start and end <= candidate[2]:
                    value = self.values[candidate][start-candidate[1]:end-candidate[1]]
                    self.values.move_to_end(candidate); return value
        return None
    def put(self, key, value):
        if len(value) > RANGE_CACHE_BYTES: return
        with self.lock:
            old = self.values.pop(key, None)
            if old is not None: self.size -= len(old)
            self.values[key] = value; self.size += len(value)
            while self.size > RANGE_CACHE_BYTES:
                _, value = self.values.popitem(last=False); self.size -= len(value)

def _cache(store):
    with _LOCK:
        if not hasattr(store, "_selective_range_cache"): store._selective_range_cache = _RangeCache()
    return store._selective_range_cache

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): return None

class _HTTPXResponse:
    """Expose bounded raw reads without waiting for a large body buffer to fill."""
    def __init__(self, response):
        self.response, self.headers = response, response.headers
        self.parts, self.pending = response.iter_raw(), b""
    def getcode(self): return self.response.status_code
    def read(self, size):
        if not self.pending:
            try: self.pending = next(self.parts)
            except StopIteration: return b""
        data, self.pending = self.pending[:size], self.pending[size:]
        return data
    def close(self): self.response.close()

class _HTTPClient:
    """Reuse HTTPS connections when the Hub's httpx dependency is installed."""
    def __init__(self):
        self.redirects, self.request_deadline = {}, None
        try:
            import httpx
            self.http = httpx.Client(follow_redirects=False, timeout=SOCKET_SECONDS,
                                    limits=httpx.Limits(max_connections=4, max_keepalive_connections=4))
            from v5_hub_transport import get_controller
            transport = get_controller()
            if transport is not None:
                transport.attach_client(self.http)
        except ImportError: self.http = None
        self.opener = build_opener(_NoRedirect()) if self.http is None else None
    def get(self, url, headers):
        try:
            timeout = SOCKET_SECONDS
            if self.request_deadline is not None:
                timeout = min(timeout, max(.05, self.request_deadline-time.monotonic()))
            if self.http is not None:
                request = self.http.build_request("GET", url, headers=headers, timeout=timeout)
                return _HTTPXResponse(self.http.send(request, stream=True))
            try: response = self.opener.open(Request(url, headers=headers, method="GET"), timeout=timeout)
            except HTTPError as response_error: response = response_error
            return response
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise _TransientRangeError("Recovery range transport interrupted (" + type(exc).__name__ + ").") from None
        except Exception as exc:
            if type(exc).__module__.startswith(("httpx", "httpcore")):
                raise _TransientRangeError("Recovery range transport interrupted (" + type(exc).__name__ + ").") from None
            raise SelectiveRestoreError("Recovery range transport failed (" + type(exc).__name__ + ").") from None
    def close(self):
        if self.http is not None: self.http.close()

def _response_range(client, url, headers, start, end, total, statistics=None, budget=None):
    """Check status/range/size before reading any response body."""
    if not (type(start) is int and type(end) is int and 0 <= start < end <= total) or end-start > RANGE_REQUEST_BYTES:
        raise SelectiveRestoreError("Invalid bounded archive byte range.")
    origin = urlsplit(url)
    if origin.scheme != "https" or origin.hostname != "huggingface.co":
        raise SelectiveRestoreError("Recovery ranges require the official HTTPS Hub endpoint.")
    deadline = time.monotonic()+REQUEST_SECONDS
    if budget is not None: deadline = min(deadline, budget.deadline)
    def check():
        if budget is not None: budget.check()
        if time.monotonic() >= deadline:
            raise _TransientRangeError("Recovery range request exceeded its wall-clock deadline.")
    redirects = getattr(client, "redirects", None)
    if redirects is None: client.redirects = redirects = {}
    current = redirects.get(url, url)
    used_cached_target = current != url
    def forget_cached_target():
        with _LOCK:
            if redirects.get(url) == current: redirects.pop(url, None)
    for _ in range(8):
        check(); client.request_deadline = deadline
        parsed = urlsplit(current)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise SelectiveRestoreError("Recovery range redirect is not an HTTPS resource.")
        outgoing = dict(headers) if (parsed.scheme, parsed.netloc) == (origin.scheme, origin.netloc) else {}
        outgoing.update({"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"})
        response = client.get(current, outgoing)
        try:
            check()
            status = response.getcode()
            if status in {401, 403, 404, 410, 416} and used_cached_target:
                forget_cached_target(); current = url; used_cached_target = False
                continue  # Retry even if a sibling reader already invalidated this cached target.
            if status in {408, 429} or 500 <= status <= 599:
                raise _TransientRangeError("Recovery range service returned transient HTTP " + str(status) + ".")
            if status in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                if not isinstance(location, str) or not location:
                    raise SelectiveRestoreError("Recovery range redirect omitted its destination.")
                current = urljoin(current, location)
                if statistics is not None: _add_stat(statistics, "http_redirects")
                continue
            tiny_full = status == 200 and total <= TINY_OBJECT_BYTES
            expected = total if tiny_full else end-start
            if status != 206 and not tiny_full:
                raise SelectiveRestoreError("Hub archive range returned HTTP " + str(status) +
                    "; refusing a whole-archive fallback. Verified work is retained.")
            if not tiny_full:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if match is None or tuple(map(int, match.groups())) != (start, end-1, total):
                    if used_cached_target:
                        forget_cached_target(); current = url; used_cached_target = False
                        continue  # Some signed targets authorize only the first requested range.
                    raise SelectiveRestoreError("Hub archive returned a different or unbounded Content-Range.")
            length = response.headers.get("Content-Length")
            if tiny_full and length is None:
                raise SelectiveRestoreError("Tiny full-object response requires its exact Content-Length.")
            if length is not None and (not str(length).isdigit() or int(length) != expected):
                raise SelectiveRestoreError("Hub archive range Content-Length differs from its verified bound.")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise SelectiveRestoreError("Encoded archive range responses are not supported.")
            data = bytearray(); remaining = expected
            while remaining:
                check()
                try:
                    reader = getattr(response, "read1", response.read)
                    block = reader(min(64*1024, remaining))
                except (TimeoutError, ConnectionError, OSError) as exc:
                    raise _TransientRangeError("Recovery range stream interrupted (" + type(exc).__name__ + ").") from None
                except Exception as exc:
                    if type(exc).__module__.startswith(("httpx", "httpcore")):
                        raise _TransientRangeError("Recovery range stream interrupted (" + type(exc).__name__ + ").") from None
                    raise
                check()
                if block == b"": raise _TransientRangeError("Recovery range stream ended before its declared bytes.")
                if not isinstance(block, bytes) or not block or len(block) > remaining:
                    raise SelectiveRestoreError("Hub archive range ended early or exceeded its byte bound.")
                data.extend(block); remaining -= len(block)
            check()
            if response.read(1): raise SelectiveRestoreError("Hub archive exceeded its declared byte length.")
            check()
            if current != url: redirects[url] = current
            if statistics is not None:
                _add_stat(statistics, "archive_transfer_bytes", len(data)); _add_stat(statistics, "range_requests")
                if tiny_full: _add_stat(statistics, "tiny_full_object_responses")
            return bytes(data[start:end] if tiny_full else data)
        finally: response.close()
    raise SelectiveRestoreError("Hub archive range exceeded its redirect bound.")

class _SeekableRanges(io.RawIOBase):
    def __init__(self, size, fetch, identity, cache, statistics, transport_counted=False, network=True):
        super().__init__(); self.size, self.fetch, self.identity = size, fetch, identity
        self.cache, self.statistics, self.network, self.position = cache, statistics, network, 0
        self.transport_counted = transport_counted
        self._active_member_window = None
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def _fetch(self, start, end):
        data = self.fetch(start, end)
        if not isinstance(data, bytes) or len(data) != end-start:
            raise SelectiveRestoreError("Archive range source returned the wrong length.")
        if not self.transport_counted:
            _add_stat(self.statistics, "range_requests", int(self.network))
            _add_stat(self.statistics, "archive_transfer_bytes" if self.network else "cached_archive_read_bytes", len(data))
        self.cache.put((self.identity, start, end), data)
        return data
    def prefetch(self, start, end):
        """Cache one exact requested-member span without moving the ZIP cursor."""
        if not (type(start) is int and type(end) is int and 0 <= start < end <= self.size) or end-start > RANGE_REQUEST_BYTES:
            raise SelectiveRestoreError("Invalid bounded requested-member span.")
        if self.cache.get((self.identity, start, end)) is None:
            self._fetch(start, end)
            _add_stat(self.statistics, "member_span_prefetch_ranges")
    @contextmanager
    def member_window(self, start, end):
        """Read ahead only inside one already-validated selected ZIP payload."""
        if not (type(start) is int and type(end) is int and 0 <= start < end <= self.size):
            raise SelectiveRestoreError("Invalid selected compressed-member window.")
        if self._active_member_window is not None:
            raise SelectiveRestoreError("Nested compressed-member read-ahead is not supported.")
        self._active_member_window = (start, end)
        try: yield
        finally: self._active_member_window = None
    def seek(self, offset, whence=io.SEEK_SET):
        if type(offset) is not int or whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            raise SelectiveRestoreError("Invalid archive seek.")
        position = offset if whence == io.SEEK_SET else self.position+offset if whence == io.SEEK_CUR else self.size+offset
        if not 0 <= position <= self.size: raise SelectiveRestoreError("Archive seek leaves its verified byte bounds.")
        self.position = position; return position
    def read(self, size=-1):
        if self.closed: raise ValueError("read of closed archive")
        if type(size) is not int or size < -1: raise SelectiveRestoreError("Invalid archive read length.")
        length = self.size-self.position if size == -1 else min(size, self.size-self.position)
        if length > MAX_READ_BYTES: raise SelectiveRestoreError("Archive read exceeds the bounded ZIP metadata/member window.")
        blocks, stop = [], self.position+length
        window = self._active_member_window
        if window is not None and not window[0] <= self.position <= stop <= window[1]:
            raise SelectiveRestoreError("Archive read leaves the selected compressed-member window.")
        while self.position < stop:
            end = min(stop, self.position+RANGE_REQUEST_BYTES)
            if window is not None:
                # Align relative to this payload, never to the whole archive:
                # a neighbouring checkpoint can start immediately afterward.
                start = window[0]+(self.position-window[0])//RANGE_REQUEST_BYTES*RANGE_REQUEST_BYTES
                fetch_end = min(window[1], start+RANGE_REQUEST_BYTES)
                end = min(end, fetch_end)
            key = (self.identity, self.position, end)
            data = self.cache.get(key)
            if data is None:
                if window is None:
                    start = self.position if end-self.position >= RANGE_READAHEAD_BYTES else self.position//RANGE_READAHEAD_BYTES*RANGE_READAHEAD_BYTES
                    fetch_end = min(self.size, max(end, start+RANGE_READAHEAD_BYTES))
                fetched = self._fetch(start, fetch_end)
                if window is not None:
                    _add_stat(self.statistics, "large_member_read_ahead_ranges")
                    _add_stat(self.statistics, "large_member_read_ahead_bytes", len(fetched))
                data = fetched[self.position-start:end-start]
            else: _add_stat(self.statistics, "range_cache_bytes", len(data))
            blocks.append(data); self.position = end
        return b"".join(blocks)

def _cached_archive(store, descriptor, revision, remote_item):
    """Find exact SDK snapshot or content-addressed blobs without scanning."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError: return None
    candidates = []
    value = try_to_load_from_cache(store.publisher.repo_id, descriptor["path"], revision=revision, repo_type="model")
    if isinstance(value, str): candidates.append(Path(value))
    folder = Path(HF_HUB_CACHE) / ("models--" + store.publisher.repo_id.replace("/", "--")) / "blobs"
    for digest in (descriptor["sha256"], hub._field(remote_item, "blob_id")):
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", digest): candidates.append(folder/digest)
    with _LOCK:
        if not hasattr(store, "_selective_cached_archive_lock"):
            store._selective_cached_archive_lock = threading.Lock()
    for path in candidates:
        if not path.is_file() or path.stat().st_size != descriptor["size"]: continue
        with store._selective_cached_archive_lock:
            signatures = getattr(store, "_selective_cached_archive_signatures", {})
            info = path.stat(); signature = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, descriptor["sha256"])
            if signatures.get(str(path)) != signature and storage.sha256(path) != descriptor["sha256"]: continue
            signatures[str(path)] = signature; store._selective_cached_archive_signatures = signatures
            return path
    return None

@contextmanager
def _archive(store, descriptor, revision, statistics, remote_item, client=None, budget=None):
    name, size = descriptor["path"], descriptor["size"]
    identity = (store.publisher.repo_id, name, descriptor["sha256"], size)
    injected = getattr(store.publisher, "open_archive", None)
    cached = None if callable(injected) else _cached_archive(store, descriptor, revision, remote_item)
    if callable(injected) or cached is not None:
        source = injected(repo_id=store.publisher.repo_id, filename=name, revision=revision, repo_type="model") \
            if callable(injected) else cached.open("rb")
        try:
            source.seek(0, io.SEEK_END)
            if source.tell() != size: raise SelectiveRestoreError("Range archive size differs from the verified manifest.")
            def fetch(start, end):
                if budget is not None: budget.check()
                source.seek(start); return source.read(end-start)
            with _SeekableRanges(size, fetch, identity, _cache(store), statistics, network=cached is None) as stream:
                yield stream
        finally: source.close()
        return
    try:
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers
    except ImportError as exc:
        raise SelectiveRestoreError("Hub range client is unavailable; refusing bulk archive downloads.") from exc
    headers = build_hf_headers(token=getattr(store.publisher.api, "token", None))
    url = hf_hub_url(store.publisher.repo_id, name, repo_type="model", revision=revision, endpoint="https://huggingface.co")
    owned_client = client is None
    if owned_client: client = _HTTPClient()
    def fetch(start, end):
        if budget is not None: budget.check()
        return hub._retry(lambda: _response_range(client, url, headers, start, end, size, statistics, budget))
    try:
        with _SeekableRanges(size, fetch, identity, _cache(store), statistics, transport_counted=True) as stream:
            yield stream
    finally:
        if owned_client: client.close()

def _archive_members(archive, required):
    infos = archive.infolist()
    if len(infos) > storage.MAX_ARCHIVE_MEMBERS or sum(item.file_size for item in infos) > storage.MAX_UNCOMPRESSED_BYTES:
        raise SelectiveRestoreError("Resume archive exceeds its member or expanded-size bounds.")
    names = {item.filename: item for item in infos}
    if len(names) != len(infos): raise SelectiveRestoreError("Duplicate members in resume archive.")
    for item in infos:
        kind = stat.S_IFMT(item.external_attr >> 16)
        if not storage.safe_member(item.filename) or item.orig_filename != item.filename or item.is_dir() \
                or kind not in (0, stat.S_IFREG) or item.flag_bits & 1:
            raise SelectiveRestoreError("Unsafe or encrypted resume archive member.")
        if item.file_size < 0 or item.compress_size < 0 or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise SelectiveRestoreError("Unsupported resume archive member encoding.")
    for name, item in required.items():
        storage._size_digest(item)
        if name not in names or names[name].file_size != item["size"]:
            raise SelectiveRestoreError("Required resume member is missing or has a different size: " + name)
    return names

def _member_windows(archive, index, names, archive_size, maximum=RANGE_REQUEST_BYTES):
    """Coalesce adjacent requested entries, ending before unrequested members."""
    end = archive.start_dir
    if type(end) is not int or not 0 <= end <= archive_size:
        raise SelectiveRestoreError("Invalid ZIP directory boundary for requested-member ranges.")
    if type(maximum) is not int or not 1 <= maximum <= RANGE_REQUEST_BYTES:
        raise SelectiveRestoreError("Invalid requested-member prefetch bound.")
    spans = {}
    for info in sorted(index.values(), key=lambda value: value.header_offset, reverse=True):
        start = info.header_offset
        if type(start) is not int or not 0 <= start < end or end-start < zipfile.sizeFileHeader+info.compress_size:
            raise SelectiveRestoreError("Invalid or overlapping ZIP member offsets.")
        spans[info.filename] = (start, end); end = start
    pending, first, last = [], None, None
    for name in sorted(names, key=lambda value: spans[value][0]):
        start, end = spans[name]
        if end-start > maximum:
            if pending: yield (first, last), tuple(pending)
            pending, first, last = [], None, None
            yield None, (name,)
        elif pending and start == last and end-first <= maximum:
            pending.append(name); last = end
        else:
            if pending: yield (first, last), tuple(pending)
            pending, first, last = [name], start, end
    if pending: yield (first, last), tuple(pending)

@contextmanager
def _large_member_read_ahead(source, archive, info, index):
    """Called immediately after zipfile.open validates this member's header.

    Each recovery reader owns a separate ZipFile/source. For the supported
    unencrypted stored/deflated members, opening it consumes the local header,
    name and extras and leaves this source cursor at its compressed payload.
    Cross-check that exact start against the validated central-directory size
    and the next member header. Header/tiny reads keep the old64KiB policy.
    """
    if info.compress_size <= RANGE_REQUEST_BYTES:
        yield
        return
    start, end = source.tell(), source.tell()+info.compress_size
    boundary = min([archive.start_dir] + [other.header_offset for other in index.values()
                                         if other.header_offset > info.header_offset])
    if (type(start) is not int or type(info.header_offset) is not int
            or info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or not 0 <= info.header_offset+zipfile.sizeFileHeader <= start < end <= boundary <= source.size):
        raise SelectiveRestoreError("Large selected ZIP member has an invalid compressed payload span.")
    with source.member_window(start, end):
        yield

def _adopt_staged(store, state, names, root, statistics, budget):
    """Copy and re-hash exact indexed bytes left by an interrupted older reader."""
    pending = {name for name in names if not _local_matches(store, root, name, state["files"][name])}
    for staging in root.glob("selective_restore_*"):
        if not pending: break
        if staging.is_symlink() or not staging.is_dir(): continue
        for name in tuple(pending):
            budget.check(); expected = state["files"][name]
            try:
                source = storage._owned_path(staging, name)
                if not source.is_file() or source.stat().st_size != expected["size"] or storage.sha256(source) != expected["sha256"]: continue
            except (OSError, RuntimeError): continue
            target = storage._owned_path(root, name, create_parents=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(prefix="recovered_", dir=target.parent, delete=False) as output:
                    temporary = Path(output.name)
                    with source.open("rb") as incoming:
                        while True:
                            budget.check(); block = incoming.read(1024*1024)
                            if not block: break
                            output.write(block)
                if temporary.stat().st_size != expected["size"] or storage.sha256(temporary) != expected["sha256"]: continue
                temporary.replace(storage._owned_path(root, name)); pending.remove(name)
                _add_stat(statistics, "adopted_staged_files"); _add_stat(statistics, "adopted_staged_bytes", expected["size"])
            finally:
                if temporary is not None: temporary.unlink(missing_ok=True)

class _Progress:
    def __init__(self, statistics, needed, workers, requested_names=None):
        self.statistics, self.needed, self.workers = statistics, needed, workers
        self.requested_names = tuple(str(name)[:160] for name in (requested_names or ())) if len(requested_names or ()) <= 3 else ()
        self.started, self.last_verified = time.monotonic(), time.monotonic()
        self.stop = threading.Event(); self.thread = None
    def verified(self):
        with _LOCK: self.last_verified = time.monotonic()
    def emit(self):
        with _LOCK:
            elapsed = time.monotonic()-self.started; self.statistics["elapsed_seconds"] = round(elapsed, 3)
            count = self.statistics["materialized_files"]+self.statistics["reused_local_files"]
            print("[resume] recovery " + str(count) + "/" + str(self.statistics["requested_files"]) +
                  " files verified; archives " + str(self.statistics["archives_completed"]) + "/" + str(self.needed) +
                  "; network " + str(round(self.statistics["archive_transfer_bytes"]/1024**2, 2)) +
                  " MiB in " + str(self.statistics["range_requests"]) + " bounded ranges; elapsed " +
                  str(round(elapsed, 1)) + "s; last verified file " + str(round(time.monotonic()-self.last_verified, 1)) +
                  "s ago; readers " + str(self.statistics["readers_active"]) + "/" + str(self.workers) +
                  " active (peak " + str(self.statistics["readers_peak"]) + ")" +
                  ("; requested " + ", ".join(self.requested_names) if self.requested_names else ""), flush=True)
    def __enter__(self):
        self.emit()
        def heartbeat():
            while not self.stop.wait(PROGRESS_SECONDS): self.emit()
        self.thread = threading.Thread(target=heartbeat, name="recovery-progress", daemon=True); self.thread.start()
        return self
    def __exit__(self, *_):
        self.stop.set(); self.thread.join(timeout=1); self.emit()

def _extract(store, state, remote_files, revision, names, destination, validate=None, incremental=False):
    revision = _commit(revision); _validate_state_once(store, state)
    root, names = storage._owned_root(destination), _names(names)
    if incremental and validate is not None: raise SelectiveRestoreError("A transactional validator cannot use incremental promotion.")
    finalizing = getattr(store, "_selective_finalizing", False) is True or getattr(_FINALIZATION, "active", False)
    statistics, needed, budget = _stats(), {}, _Budget(store.config, finalizing=finalizing)
    for name in names: _required_item(state, name)
    budget.check()
    if incremental: _adopt_staged(store, state, names, root, statistics, budget)
    for name in names:
        item = _required_item(state, name)
        statistics["requested_files"] += 1; statistics["requested_bytes"] += item["size"]
        if _local_matches(store, root, name, item):
            statistics["reused_local_files"] += 1; statistics["reused_local_bytes"] += item["size"]; continue
        needed.setdefault(item["chunk"], {})[name] = item
    requested_workers = store.config.get("selective_restore", {}).get("archive_workers", ARCHIVE_WORKERS)
    if type(requested_workers) is not int or not 1 <= requested_workers <= 8:
        raise SelectiveRestoreError("Recovery archive workers must be between one and eight.")
    limit = requested_workers if incremental else 1
    jobs, groups_left, partitions, opened = [], {}, {}, set()
    for chunk_id, members in needed.items():
        count = min(limit, max(1, (len(members)+MIN_READER_FILES-1)//MIN_READER_FILES))
        groups_left[chunk_id] = count
        jobs.extend((chunk_id, members, number, count) for number in range(count))
    workers = min(limit, max(1, len(jobs)))
    prefetch_limit = min(RANGE_REQUEST_BYTES, RANGE_CACHE_BYTES//(2*workers))
    statistics["reader_groups_total"] = len(jobs)
    clients, context = [], threading.local()
    store._selective_last_materialization = statistics
    with tempfile.TemporaryDirectory(prefix="selective_restore_", dir=root) as temporary, _Progress(statistics, len(needed), workers, names) as progress:
        staging = Path(temporary)
        def extract_group(chunk_id, members, group_number, group_count):
            budget.check()
            with _LOCK:
                statistics["readers_active"] += 1
                statistics["readers_peak"] = max(statistics["readers_peak"], statistics["readers_active"])
                statistics["reader_groups_started"] += 1
                if chunk_id not in opened:
                    opened.add(chunk_id); statistics["archives_opened"] += 1
            try:
                descriptor = state["chunks"][chunk_id]; remote = remote_files.get(descriptor["path"])
                size = hub._field(remote, "size") if remote is not None else None
                if type(size) is not int or size != descriptor["size"]:
                    raise SelectiveRestoreError("Remote archive size metadata differs from the verified state index.")
                if not hasattr(context, "client") and not callable(getattr(store.publisher, "open_archive", None)):
                    context.client = _HTTPClient()
                    with _LOCK:
                        if not hasattr(store, "_selective_redirects"): store._selective_redirects = {}
                        context.client.redirects = store._selective_redirects
                        clients.append(context.client)
                with _archive(store, descriptor, revision, statistics, remote, getattr(context, "client", None), budget) as source, zipfile.ZipFile(source) as archive:
                    index = _archive_members(archive, members)
                    with _LOCK:
                        if chunk_id not in partitions:
                            ordered = sorted(members, key=lambda value: index[value].header_offset)
                            partitions[chunk_id] = tuple(tuple(ordered[len(ordered)*number//group_count:
                                len(ordered)*(number+1)//group_count]) for number in range(group_count))
                        assigned = partitions[chunk_id][group_number]
                    for window, window_names in _member_windows(archive, index, assigned, source.size, prefetch_limit):
                        budget.check()
                        if window is not None: source.prefetch(*window)
                        for name in window_names:
                            budget.check(); expected = members[name]
                            with _LOCK: target = storage._owned_path(staging, name, create_parents=True)
                            digest, count = hashlib.sha256(), 0
                            with archive.open(index[name]) as member, _large_member_read_ahead(source, archive, index[name], index), target.open("wb") as output:
                                while True:
                                    budget.check()
                                    data = member.read(1024*1024)
                                    if not data: break
                                    count += len(data)
                                    if count > expected["size"]: raise SelectiveRestoreError("Resume member exceeded its indexed size: " + name)
                                    output.write(data); digest.update(data)
                            if count != expected["size"] or digest.hexdigest() != expected["sha256"]:
                                raise SelectiveRestoreError("Resume member checksum mismatch: " + name)
                            if incremental:
                                with _LOCK: target.replace(storage._owned_path(root, name, create_parents=True))
                            _add_stat(statistics, "materialized_files"); _add_stat(statistics, "materialized_bytes", count)
                            progress.verified()
                with _LOCK:
                    statistics["reader_groups_completed"] += 1; groups_left[chunk_id] -= 1
                    if groups_left[chunk_id] == 0: statistics["archives_completed"] += 1
            finally:
                with _LOCK: statistics["readers_active"] -= 1
        try:
            if workers == 1:
                for job in jobs: extract_group(*job)
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="verified-archive") as executor:
                    futures = [executor.submit(extract_group, *job) for job in jobs]
                    try:
                        for future in as_completed(futures): future.result()
                    except BaseException:
                        budget.cancelled.set()
                        for future in futures: future.cancel()
                        raise
            if validate is not None: validate(lambda name: staging/name if (staging/name).is_file() else root/name)
            if not incremental:
                for members in needed.values():
                    for name in members: storage._owned_path(root, name)
                for members in needed.values():
                    for name in members: (staging/name).replace(storage._owned_path(root, name, create_parents=True))
        except (zipfile.BadZipFile, EOFError, NotImplementedError) as exc:
            raise SelectiveRestoreError("Invalid or corrupt selective recovery archive.") from exc
        finally:
            for client in clients: client.close()
    return statistics

def extract_at_state(store, state, remote_files, revision, names, destination):
    """Read explicit immutable-state members without changing store state."""
    return _extract(store, state, remote_files, revision, names, destination)

def _remote_files(info):
    return {hub._field(item, "rfilename"): item for item in (hub._field(info, "siblings") or [])}

def _bind(store, revision, files=None):
    store._selective_revision = _commit(revision)
    store._selective_state_object = store.state
    store._selective_sequence = store.state["sequence"]
    store._selective_remote_files = files

def _binding(store):
    if getattr(store, "_selective_state_object", None) is not store.state \
            or getattr(store, "_selective_sequence", None) != store.state["sequence"]:
        info = store.publisher._latest()
        files, revision = _remote_files(info), _commit(hub._field(info, "sha"))
        if storage.STATE_REMOTE not in files: raise SelectiveRestoreError("Established recovery state is missing on the Hub.")
        remote, _ = hub._read_remote_json(store.publisher.download, store.publisher.repo_id,
            storage.STATE_REMOTE, revision, files[storage.STATE_REMOTE], limit=storage.MAX_STATE_BYTES)
        store._validate_state(remote)
        if remote != store.state:
            raise SelectiveRestoreError("Local recovery state differs from latest verified state; restore before reading artifacts.")
        _bind(store, revision, files)
    if store._selective_remote_files is None:
        method = getattr(store.publisher.api, "repo_info", None)
        if callable(method):
            info = hub._retry(lambda: method(repo_id=store.publisher.repo_id, repo_type="model",
                                            revision=store._selective_revision, files_metadata=True))
        else: info = store.publisher._latest()
        if hub._field(info, "sha") != store._selective_revision:
            raise SelectiveRestoreError("Recovery metadata did not return the pinned state commit.")
        store._selective_remote_files = _remote_files(info)
    return store._selective_revision, store._selective_remote_files

def ensure_files(store, names):
    """Fetch only named verified files; intact local files need no artifact IO."""
    names = _names(names); _validate_state_once(store, store.state)
    for name in names:
        _required_item(store.state, name)
    if names and (getattr(store, "_selective_state_object", None) is not store.state or
                  getattr(store, "_selective_sequence", None) != store.state["sequence"]):
        _binding(store)
    if all(_local_matches(store, store.output, name, store.state["files"][name]) for name in names):
        statistics = _stats(); total = sum(store.state["files"][name]["size"] for name in names)
        statistics.update(requested_files=len(names), requested_bytes=total,
                          reused_local_files=len(names), reused_local_bytes=total)
        return statistics
    revision, files = _binding(store)
    statistics = _extract(store, store.state, files, revision, names, store.output, incremental=True)
    store._selective_last_materialization = statistics
    print("[resume] verified " + str(statistics["materialized_files"]) + " required file(s), " +
          str(statistics["materialized_bytes"]) + " logical bytes; transferred " +
          str(statistics["archive_transfer_bytes"]) + " archive-range bytes; reused " +
          str(statistics["reused_local_files"]) + " local file(s)", flush=True)
    return statistics

def ensure_prefix(store, prefix):
    prefix = prefix.as_posix() if isinstance(prefix, Path) else prefix
    if not isinstance(prefix, str) or not storage.safe_member(prefix.rstrip("/")):
        raise SelectiveRestoreError("Invalid recovery directory prefix.")
    prefix = prefix.rstrip("/") + "/"
    names = [name for name in store.state["files"] if name.startswith(prefix)]
    if not names: raise SelectiveRestoreError("Recovery directory is absent from verified state: " + prefix)
    return ensure_files(store, names)

def _restore(store):
    if not enabled(store): return _ORIGINALS["restore"](store)
    info = store.publisher._latest()
    files, revision = _remote_files(info), _commit(hub._field(info, "sha"))
    if storage.STATE_REMOTE not in files:
        storage.atomic_json(store.local_state, store.state); _bind(store, revision, files)
        return store.state
    state, _ = hub._read_remote_json(store.publisher.download, store.publisher.repo_id,
        storage.STATE_REMOTE, revision, files[storage.STATE_REMOTE], limit=storage.MAX_STATE_BYTES)
    store._validate_state(state)
    bootstrap = [name for name in BOOTSTRAP_FILES if name in state["files"]]
    for name in bootstrap:
        if state["files"][name]["size"] > storage.MAX_STATE_BYTES:
            raise SelectiveRestoreError("Checkpoint receipt metadata exceeds its read bound.")
    receipts = []
    def validate(paths):
        nonlocal receipts
        if BOOTSTRAP_FILES[0] in bootstrap:
            receipts = json.loads(paths(BOOTSTRAP_FILES[0]).read_text(encoding="utf-8"), object_pairs_hook=hub._unique_json_pairs)
            if not isinstance(receipts, list): raise SelectiveRestoreError("Invalid restored checkpoint receipt index.")
            for receipt in receipts:
                if not isinstance(receipt, dict) or receipt.get("verified") is not True or receipt.get("repo_id") != store.publisher.repo_id:
                    raise SelectiveRestoreError("Invalid restored checkpoint receipt index.")
                _commit(receipt.get("commit_sha"))
        if BOOTSTRAP_FILES[1] in bootstrap:
            latest = json.loads(paths(BOOTSTRAP_FILES[1]).read_text(encoding="utf-8"), object_pairs_hook=hub._unique_json_pairs)
            if not isinstance(latest, dict) or latest.get("verified") is not True or latest.get("repo_id") != store.publisher.repo_id:
                raise SelectiveRestoreError("Invalid latest checkpoint receipt.")
            _commit(latest.get("commit_sha"))
            if BOOTSTRAP_FILES[0] in bootstrap and latest not in receipts:
                raise SelectiveRestoreError("Latest checkpoint receipt is absent from its verified ledger.")
    statistics = _extract(store, state, files, revision, bootstrap, store.output, validate)
    storage.atomic_json(store.local_state, state); store.state = state
    store.publisher.receipts = receipts; store.model_publisher.receipts = receipts
    _bind(store, revision, files)
    receipt = {"schema": SCHEMA, "verified": True, "repo_id": store.publisher.repo_id,
        "commit_sha": revision, "state_sequence": state["sequence"], "current_files": len(state["files"]),
        "scope": "verified manifest and checkpoint receipt bootstrap; other artifacts materialize on demand",
        "all_artifacts_materialized": False, "initially_required_files": bootstrap,
        "deferred_artifact_count": len(state["files"])-len(bootstrap), "historical_artifacts_retained_remotely": True,
        **statistics}
    storage.atomic_json(store.output/"hub/campaign_restore_receipt.json", receipt)
    print("[resume] verified state " + str(state["sequence"]) + "; manifest and " + str(len(bootstrap)) +
          " checkpoint receipt file(s) ready; " + str(receipt["deferred_artifact_count"]) +
          " artifact(s) retained remotely for on-demand verified access; no bulk archive restore", flush=True)
    return store.state

def _save(store, *args, **kwargs):
    receipt = _ORIGINALS["save"](store, *args, **kwargs)
    if enabled(store):
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise SelectiveRestoreError("Campaign save did not return a verified state receipt.")
        _bind(store, receipt.get("commit_sha"))
    return receipt

def _download_checkpoint(store, receipt, destination):
    if not enabled(store): return _ORIGINALS["download_checkpoint"](store, receipt, destination)
    if not isinstance(receipt, dict) or receipt.get("verified") is not True or receipt.get("repo_id") != store.publisher.repo_id:
        raise SelectiveRestoreError("A verified checkpoint receipt for this campaign is required.")
    revision, files = _commit(receipt.get("commit_sha")), receipt.get("files")
    if not isinstance(files, dict) or not {"adapter_config.json", "adapter_model.safetensors"} <= files.keys():
        raise SelectiveRestoreError("Verified receipt lacks adapter configuration and weights.")
    allowed = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "processor_config.json", "preprocessor_config.json", "generation_contract.json",
        "experiment_config.json", "training_metadata.json"}
    selected = {}
    for name, item in files.items():
        if not storage.safe_member(name): raise SelectiveRestoreError("Invalid checkpoint artifact path.")
        if name in allowed: storage._size_digest(item, allow_empty=False); selected[name] = item
    root = storage._owned_root(destination)
    missing = {name: item for name, item in selected.items() if not _matches(root, name, item)}
    with tempfile.TemporaryDirectory(prefix="selective_checkpoint_", dir=root) as temporary:
        staging = Path(temporary)
        for name, item in missing.items():
            source = Path(hub._retry(lambda name=name: store.publisher.download(repo_id=store.publisher.repo_id,
                filename=name, revision=revision, repo_type="model")))
            if not source.is_file() or source.stat().st_size != item["size"] or storage.sha256(source) != item["sha256"]:
                raise SelectiveRestoreError("Pinned checkpoint bytes failed verification: " + name)
            shutil.copyfile(source, staging/name)
            if not _matches(staging, name, item): raise SelectiveRestoreError("Checkpoint changed while copying: " + name)
        for name in missing: storage._owned_path(root, name)
        for name in missing: (staging/name).replace(storage._owned_path(root, name))
    return root

class _Installation:
    def __init__(self, owns): self.owns = owns
    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def close(self):
        global _INSTALLED
        if not self.owns: return
        with _LOCK:
            for name, method in _ORIGINALS.items():
                if method is None: delattr(storage.CampaignStore, name)
                else: setattr(storage.CampaignStore, name, method)
            _ORIGINALS.clear(); _INSTALLED = False; self.owns = False

def install():
    """Install immediately and idempotently; return an optional cleanup handle."""
    global _INSTALLED
    with _LOCK:
        if _INSTALLED: return _Installation(False)
        methods = {"restore": _restore, "save": _save, "download_checkpoint": _download_checkpoint,
                   "ensure_files": ensure_files, "ensure_prefix": ensure_prefix}
        for name, method in methods.items():
            _ORIGINALS[name] = getattr(storage.CampaignStore, name, None)
            setattr(storage.CampaignStore, name, method)
        _INSTALLED = True
        return _Installation(True)
