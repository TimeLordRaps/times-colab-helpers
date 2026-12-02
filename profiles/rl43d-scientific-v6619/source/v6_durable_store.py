"""Verified direct-file V6 persistence and immutable, selective V5 reads.

Model checkpoints remain ordinary native Hub files, never bundled archives.
Small curation/lineage evidence uses bounded verified tar packs when needed. Payload uploads may be bounded; only the final parent-conditional
commit publishes the new state and its transaction receipt. Readers therefore
cannot observe a checkpoint/curation pointer to a partially uploaded batch.

An ambiguous commit response is read back by immutable transaction identity
before retry. A retry still uses the same parent commit, so two accepted copies
cannot both advance the branch. Unrelated concurrent state changes fail closed.
No history squash, release-repository adoption, or legacy mutation is provided.

The SDK commit API is documented at:
https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api
No Hub client or network operation is created at import time.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Mapping

import v5_hub as hub


SCHEMA = "rl43d-v6-direct-durable-store.v1"
STATE_REMOTE = "v6/state.json"
MARKER_REMOTE = "v6/store_binding.json"
OBJECT_PREFIX = "artifacts/sha256/"
INTERNAL_LOCAL = ".v6_store"
MAX_FILE_BYTES = 2 * 1024**3
MAX_STATE_BYTES = 64 * 1024**2
DEFAULT_BATCH_BYTES = 7 * 1024**3
DEFAULT_BATCH_FILES = 400
_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


class StoreIntegrityError(RuntimeError):
    """Identity, ownership, byte integrity, or pointer completeness failed."""


class StoreConflictError(RuntimeError):
    """The remote state changed independently; no stale state was published."""


class StoreTransportError(ConnectionError):
    """A bounded transport recovery ended with its durable intent retained."""


def _json_bytes(value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    token = os.environ.get("HF_TOKEN")
    if token and len(token) > 8 and token.encode() in raw:
        raise StoreIntegrityError("Store control metadata contains the runtime credential.")
    return raw


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _bytes_hash(value):
    return hashlib.sha256(value).hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _json_bytes(value)
    temporary = path.with_name(path.name + ".new")
    with temporary.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path


def _read_local_json(path, limit=MAX_STATE_BYTES):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise StoreIntegrityError("Invalid or oversized local control metadata: " + path.name)
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=hub._unique_json_pairs)


def _name(value):
    if isinstance(value, Path):
        value = value.as_posix()
    if (not isinstance(value, str) or not value or len(value) > 2048 or value.startswith("/")
            or "\\" in value or any(ord(c) < 32 for c in value)
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise StoreIntegrityError("A store path must be canonical and relative.")
    return value


def _owned(root, relative, *, directory=False):
    relative = _name(relative)
    root = Path(root).resolve()
    path = root / relative
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            raise StoreIntegrityError("Symlink in owned artifact path: " + relative)
    path.resolve().relative_to(root)
    if path.exists() and not path.is_file() and not (directory and path.is_dir()):
        raise StoreIntegrityError("Artifact is not a regular file: " + relative)
    return path


def _relative(root, value):
    path = Path(value)
    if path.is_absolute():
        try:
            value = path.relative_to(Path(root).resolve()).as_posix()
        except ValueError as exc:
            raise StoreIntegrityError("Artifact path leaves its owned output directory.") from exc
    else:
        value = path.as_posix()
    _owned(root, value, directory=True)
    return _name(value)


def _inventory_file(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise StoreIntegrityError("Upload source must be a regular owned file.")
    before = path.stat()
    if before.st_size > MAX_FILE_BYTES:
        raise StoreIntegrityError("Individual native file exceeds 2 GiB; split it before durable publication: " + path.name)
    sha = hashlib.sha256()
    git = hashlib.sha1(("blob " + str(before.st_size) + "\0").encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
            git.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise StoreIntegrityError("Upload source changed while it was hashed: " + path.name)
    return {"size": after.st_size, "sha256": sha.hexdigest(), "git_blob_sha1": git.hexdigest()}


def _object_name(logical, descriptor):
    return OBJECT_PREFIX + descriptor["sha256"][:2] + "/" + descriptor["sha256"] + "/" + PurePosixPath(logical).name


def _merge(old, updates):
    result = copy.deepcopy(old)
    for key, value in (updates or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _files(info):
    return {hub._field(item, "rfilename"): item for item in (hub._field(info, "siblings") or [])}


def _commit_id(value, *, empty=False):
    if empty and value is None:
        return None
    if not isinstance(value, str) or not _COMMIT.fullmatch(value):
        raise StoreIntegrityError("An immutable Hub commit identifier is required.")
    return value


def _descriptor(value):
    if (not isinstance(value, Mapping) or type(value.get("size")) is not int
            or not 0 <= value["size"] <= MAX_FILE_BYTES or not _SHA256.fullmatch(str(value.get("sha256", "")))
            or not re.fullmatch(r"[0-9a-f]{40}", str(value.get("git_blob_sha1", "")))):
        raise StoreIntegrityError("Invalid native artifact descriptor.")


def _remote_matches(item, expected, name):
    if item is None or hub._field(item, "size") != expected["size"]:
        return False
    lfs = hub._field(item, "lfs")
    if lfs:
        return hub._field(lfs, "size") == expected["size"] and hub._field(lfs, "sha256") == expected["sha256"]
    if name.endswith(".safetensors") or expected["size"] > MAX_STATE_BYTES:
        return False
    return hub._field(item, "blob_id") == expected["git_blob_sha1"]


def _retry_after(error):
    response = getattr(error, "response", None)
    headers = hub._field(response, "headers", {}) or {}
    value = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return max(0., float(value)) if value is not None else None
    except (TypeError, ValueError):
        if isinstance(value, str):
            from email.utils import parsedate_to_datetime
            try:
                return max(0., parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
        return None


class CompleteInventoryApi:
    """Use the paginated tree at a pinned commit for every file inventory.

    Repository summaries can omit files. Their identity and privacy fields
    remain authoritative, while list_repo_tree supplies the complete inventory.
    No partial iterator result is returned or cached after a failed page.
    """
    def __init__(self, api):
        self._api = api
        self._inventories = OrderedDict()

    def __getattr__(self, name):
        return getattr(self._api, name)

    def invalidate_inventory(self, repo_id, revision, repo_type="model"):
        self._inventories.pop((repo_id, repo_type or "model", revision), None)

    def repo_info(self, repo_id, *, repo_type=None, revision=None, files_metadata=False, **kwargs):
        info = self._api.repo_info(repo_id=repo_id, repo_type=repo_type,
            revision=revision, files_metadata=False, **kwargs)
        if not files_metadata:
            return info
        pinned = _commit_id(hub._field(info, "sha"))
        if revision is not None and _COMMIT.fullmatch(str(revision)) and revision != pinned:
            raise StoreIntegrityError("Repository summary returned a different immutable commit.")
        key = (repo_id, repo_type or "model", pinned)
        if revision is None and key in self._inventories:
            # Only immutable file descriptors are reused. Identity, branch head
            # and privacy above are observed afresh on every call. Explicit
            # immutable-revision verification always enumerates a fresh tree.
            siblings = copy.deepcopy(self._inventories[key])
            self._inventories.move_to_end(key)
            complete = copy.copy(info)
            if isinstance(complete, dict): complete["siblings"] = siblings
            else: complete.siblings = siblings
            return complete
        siblings, seen = [], set()
        for item in self._api.list_repo_tree(repo_id=repo_id, repo_type=repo_type,
                revision=pinned, recursive=True, expand=False):
            # RepoFolder has no size; zero-byte RepoFile remains a file.
            size = hub._field(item, "size")
            if size is None:
                continue
            name = _name(hub._field(item, "path"))
            if name in seen or type(size) is not int or size < 0:
                raise StoreIntegrityError("Invalid or duplicate paginated inventory entry: " + name)
            seen.add(name)
            siblings.append(SimpleNamespace(rfilename=name, size=size,
                blob_id=hub._field(item, "blob_id"), lfs=hub._field(item, "lfs")))
        # Cache only after the entire iterator completed successfully. A failed
        # page never installs a partial inventory. Keep memory bounded.
        self._inventories[key] = copy.deepcopy(siblings)
        while len(self._inventories) > 8:
            self._inventories.popitem(last=False)
        complete = copy.copy(info)
        if isinstance(complete, dict):
            complete["siblings"] = siblings
        else:
            complete.siblings = siblings
        return complete


class _ReadOnlySourceApi:
    """Expose source reads only, even when the supplied token could write."""
    _ALLOWED = frozenset({'whoami', 'repo_info', 'model_info', 'dataset_info',
                         'list_repo_tree', 'get_paths_info', 'file_exists',
                         'auth_check', 'invalidate_inventory'})

    def __init__(self, api):
        self._source_api = api

    def __getattr__(self, name):
        if name not in self._ALLOWED:
            raise PermissionError('The source-only Hugging Face transport does not allow: ' + name)
        return getattr(self._source_api, name)


class _Publisher:
    """Authenticated transport only; no LoRA publishing operation is invoked."""
    def __init__(self, cfg, output, *, read_only=False):
        scoped = hub.cache_config(cfg)
        owner, _, self.repo_id = hub._validate_config(scoped, output)
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise PermissionError("HF_TOKEN must already be supplied by the authorized runtime setup.")
        from huggingface_hub import HfApi, hf_hub_download
        self.read_only = bool(read_only or cfg.get('drive_storage', {}).get('enabled'))
        self.api = CompleteInventoryApi(HfApi(endpoint="https://huggingface.co", token=token))
        if self.read_only:
            self.api = _ReadOnlySourceApi(self.api)
        # Preserve the actual transport exception after bounded read retries;
        # do not mislabel an unavailable identity endpoint as bad credentials.
        identity = hub._retry(lambda: self.api.whoami())
        if str(identity.get("name", "")).casefold() != owner.casefold():
            raise PermissionError("The runtime token does not belong to the exact configured cache owner.")
        if ((((identity.get("auth") or {}).get("accessToken") or {}).get("role")) == "read"
                and not self.read_only):
            raise PermissionError("The authorized workflow requires a write-enabled runtime token.")
        self.download = lambda **kwargs: hf_hub_download(endpoint="https://huggingface.co", token=token, **kwargs)
        self.config = scoped


class ArtifactReader:
    def __init__(self, store):
        self.store, self.output = store, store.output
        self._checked = {}

    def relative(self, path):
        return _relative(self.output, path)

    def file(self, path, *, required=True, expected_sha256=None):
        name = self.relative(path)
        entry = self.store.state.get("files", {}).get(name)
        if entry is None:
            if required:
                raise StoreIntegrityError("Artifact is absent from verified child state: " + name)
            return None
        if expected_sha256 is not None and entry["sha256"] != expected_sha256:
            raise StoreIntegrityError("Artifact reference digest differs from child state: " + name)
        target = _owned(self.output, name)
        matches = False
        if target.is_file() and target.stat().st_size == entry["size"]:
            current = target.stat()
            signature = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns, entry["sha256"])
            matches = self._checked.get(name) == signature or hub._sha256(target) == entry["sha256"]
            if matches:
                self._checked[name] = signature
        if not matches:
            self.store._hydrate(name, entry, target)
            current = target.stat()
            self._checked[name] = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns, entry["sha256"])
        return target

    def json(self, path, default=None, *, required=True, expected_sha256=None):
        target = self.file(path, required=required, expected_sha256=expected_sha256)
        if target is None:
            return copy.deepcopy(default)
        return _read_local_json(target, limit=MAX_FILE_BYTES)

    def ensure_files(self, names):
        return [self.file(name) for name in names]

    def ensure_prefix(self, prefix):
        prefix = self.relative(prefix).rstrip("/") + "/"
        names = sorted(name for name in self.store.state["files"] if name.startswith(prefix))
        if not names:
            raise StoreIntegrityError("No verified artifacts under required prefix: " + prefix)
        return self.ensure_files(names)


class Store:
    """Independent private child store; restore is metadata-only and verified."""
    def __init__(self, output, cfg, *, publisher=None, restore=True, sleep=time.sleep, emit=print):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        if Path(output).is_symlink():
            raise StoreIntegrityError("Store output must not be a symlink.")
        self.config = copy.deepcopy(dict(cfg))
        self.repo_id = str(cfg.get("hf_cache_repo_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.repo_id):
            raise StoreIntegrityError("An exact private hf_cache_repo_id is required.")
        if self.repo_id == cfg.get("hf_repo_id") or self.repo_id in {
                "TimeLordRaps/Qwen3.5-9B-3D-AGENT", "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2"}:
            raise StoreIntegrityError("The independent V6 cache cannot be a release or the immutable V5 source repository.")
        self.semantic_hash = str(cfg.get("campaign_hash", ""))
        if not _SHA256.fullmatch(self.semantic_hash):
            raise StoreIntegrityError("V6 storage requires a complete independent campaign SHA-256.")
        self.publisher = publisher or _Publisher(cfg, self.output)
        if self.publisher.repo_id != self.repo_id:
            raise StoreIntegrityError("Publisher does not target the exact configured private child cache.")
        # Local transactional metadata must be campaign-specific. Notebook/source
        # repairs intentionally change the V6 campaign hash; reusing one .v6_store
        # journal across those identities can replay a pending transaction from an
        # older campaign against a new cache repository. Keep scientific output in
        # the shared output tree, but isolate control state by exact campaign hash.
        self.internal = self.output / INTERNAL_LOCAL / self.semantic_hash[:16]
        self.internal.mkdir(parents=True, exist_ok=True)
        self.local_state = self.internal / "state.json"
        self.journal_path = self.internal / "pending_transaction.json"
        self.marker = {"schema": SCHEMA, "repo_id": self.repo_id, "campaign_hash": self.semantic_hash,
            "storage": "content_addressed_native_files", "legacy_source_is_read_only": True}
        self.state = self._empty_state()
        self.state_sha256 = None
        self.head = None
        self._info = None
        self._sleep, self._emit = sleep, emit
        self._hash_cache = {}
        self._manifest_cache = {}
        self.last_receipt = None
        self.maximum_attempts = int(cfg.get("store_maximum_transport_attempts", 8))
        self.maximum_wait_seconds = float(cfg.get("store_maximum_transport_wait_seconds", 3600))
        self.batch_bytes = int(cfg.get("store_maximum_batch_bytes", DEFAULT_BATCH_BYTES))
        self.batch_files = int(cfg.get("store_maximum_batch_files", DEFAULT_BATCH_FILES))
        if not 1 <= self.maximum_attempts <= 32 or not 0 <= self.maximum_wait_seconds <= 86400:
            raise ValueError("Invalid bounded store transport recovery policy.")
        if not 1 <= self.batch_files <= 500 or not 1 <= self.batch_bytes <= DEFAULT_BATCH_BYTES:
            raise ValueError("Invalid bounded direct-file upload policy.")
        with _LOCKS_GUARD:
            self._lock = _LOCKS.setdefault(str(self.output), threading.RLock())
        self.reader = ArtifactReader(self)
        if restore:
            self.restore()

    def _empty_state(self):
        return {"schema": SCHEMA, "repo_id": self.repo_id, "campaign_hash": self.semantic_hash,
            "sequence": 0, "files": {}, "phase_statuses": {}, "transaction_id": None}

    @contextmanager
    def _exclusive(self):
        with self._lock:
            path = self.internal / "writer.lock"
            with path.open("a+b") as handle:
                try:
                    import fcntl
                except ImportError:
                    fcntl = None
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _wait(self, seconds, message):
        seconds = float(seconds)
        if seconds < 0:
            raise ValueError("Recovery wait cannot be negative.")
        long_wait = seconds >= 300.
        suffix = "; provider-requested cooldown, no mutation replayed" if long_wait else ""
        self._emit("[V6 durable store] " + message + f"; recovery wait {seconds:.1f}s in this invocation" + suffix, flush=True)
        remaining = seconds
        heartbeat = 300. if long_wait else 15.
        while remaining > 0:
            interval = min(heartbeat, remaining)
            self._sleep(interval)
            remaining -= interval
            if remaining > 0:
                self._emit("[V6 durable store] recovery wait continues; " + f"{remaining:.0f}s remaining; authoritative state and transaction intent retained", flush=True)

    def _read_retry(self, operation, label):
        waited = 0.
        for attempt in range(self.maximum_attempts):
            try:
                return operation()
            except Exception as error:
                if not hub._is_transient_transport_error(error) or attempt + 1 >= self.maximum_attempts:
                    raise
                delay = max(_retry_after(error) or 0., min(30., 2. ** attempt))
                if waited + delay > self.maximum_wait_seconds:
                    raise StoreTransportError("Bounded read recovery ended: " + label) from error
                self._wait(delay, label)
                waited += delay

    def _repo_info(self, revision=None, *, allow_create=False):
        def read():
            kwargs = {"repo_id": self.repo_id, "repo_type": "model", "files_metadata": True}
            if revision is not None:
                kwargs["revision"] = revision
            return self.publisher.api.repo_info(**kwargs)
        try:
            info = self._read_retry(read, "read private cache metadata")
        except Exception as error:
            if not allow_create or revision is not None or not hub._is_not_found(error):
                raise
            # Exact-name create is idempotent; visibility is checked afterwards.
            self._read_retry(lambda: self.publisher.api.create_repo(repo_id=self.repo_id,
                repo_type="model", private=True, exist_ok=True), "create exact private child cache")
            info = self._read_retry(read, "verify new private cache")
        if hub._field(info, "private") is not True or hub._field(info, "id", self.repo_id) != self.repo_id:
            raise StoreIntegrityError("The exact child cache must remain private and owned by its configured repository.")
        actual = _commit_id(hub._field(info, "sha"), empty=revision is None)
        if revision is not None and actual != revision:
            raise StoreIntegrityError("Hub metadata returned a different immutable revision.")
        return info

    def _remote_json(self, info, name, *, required=True):
        item = _files(info).get(name)
        if item is None:
            if required:
                raise StoreIntegrityError("Required authoritative metadata is absent: " + name)
            return None, None
        return self._read_retry(lambda: hub._read_remote_json(self.publisher.download, self.repo_id,
            name, _commit_id(hub._field(info, "sha")), item, limit=MAX_STATE_BYTES), "read verified " + name)

    def _validate_state(self, value):
        if (not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("repo_id") != self.repo_id
                or value.get("campaign_hash") != self.semantic_hash or type(value.get("sequence")) is not int
                or value["sequence"] < 0 or not isinstance(value.get("files"), dict)
                or not isinstance(value.get("phase_statuses"), dict)):
            raise StoreIntegrityError("Remote state does not match this independent V6 campaign.")
        for name, item in value["files"].items():
            _name(name)
            _descriptor(item)
            if item.get("remote_path") != _object_name(name, item):
                raise StoreIntegrityError("Artifact object name does not bind its exact bytes and native filename.")
        if value["sequence"] > 0 and not _SHA256.fullmatch(str(value.get("transaction_id", ""))):
            raise StoreIntegrityError("Committed state lacks its transaction identity.")
        return value

    def _read_state(self, info, *, allow_empty=False):
        marker, _ = self._remote_json(info, MARKER_REMOTE, required=False)
        value, evidence = self._remote_json(info, STATE_REMOTE, required=False)
        if marker is None and value is None and allow_empty:
            extras = set(_files(info)) - {".gitattributes"}
            if extras:
                raise StoreIntegrityError("An existing repository without the V6 marker cannot be adopted.")
            return self._empty_state(), None
        if marker != self.marker or value is None:
            raise StoreIntegrityError("The private cache lacks the exact V6 binding/state pair.")
        self._validate_state(value)
        remote = _files(info)
        import v6_evidence_packs as evidence_packs
        packed = evidence_packs.load_index(self, info)
        for name, descriptor in value["files"].items():
            if not evidence_packs.matches_inventory(remote, packed, descriptor["remote_path"], descriptor, name):
                raise StoreIntegrityError("State references missing or mismatched native content: " + name)
        return value, evidence["content_sha256"]

    def _adopt(self, state, info, state_hash):
        self._validate_state(state)
        self.state = copy.deepcopy(state)
        self.state_sha256 = state_hash
        self.head = _commit_id(hub._field(info, "sha"), empty=state_hash is None)
        self._info = info
        _write_json(self.local_state, self.state)
        _write_json(self.internal / "restore_receipt.json", {"verified": True, "repo_id": self.repo_id,
            "commit_sha": self.head, "state_sha256": state_hash, "sequence": state["sequence"],
            "artifact_count": len(state["files"]), "payloads_eagerly_downloaded": False})

    def restore(self):
        with self._exclusive():
            info = self._repo_info(allow_create=True)
            state, state_hash = self._read_state(info, allow_empty=True)
            self._adopt(state, info, state_hash)
            if self.journal_path.is_file():
                self._finish_plan(_read_local_json(self.journal_path))
            elif state_hash is None:
                self._save_locked((), None, "Initialize verified independent V6 direct-file store")
            self._checkpoint_inventory(self.state)
            if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
                import v6_checkpoint_retention as retention
                retention.finish_pending(self)
            return self.state

    def assert_current_remote_state(self, info=None):
        info = info or self._repo_info()
        current, current_hash = self._read_state(info, allow_empty=self.state_sha256 is None)
        if current_hash != self.state_sha256 or current != self.state:
            raise StoreConflictError("Authoritative child state changed; refresh its exact snapshot before another mutation.")
        self.head, self._info = hub._field(info, "sha"), info
        return info

    def _hydrate(self, name, entry, target):
        import v6_evidence_packs as evidence_packs
        if evidence_packs.hydrate(self, self._info, entry, target):
            return
        revision = _commit_id(self.head)
        source = Path(self._read_retry(lambda: self.publisher.download(repo_id=self.repo_id, repo_type="model",
            filename=entry["remote_path"], revision=revision), "download native artifact " + name))
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".hydrate")
        sha, count = hashlib.sha256(), 0
        try:
            # SDK snapshot symlinks are permitted only as download sources; the
            # opened target must still be a regular file with the exact digest.
            with source.open("rb") as stream, temporary.open("wb") as destination:
                metadata = os.fstat(stream.fileno())
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != entry["size"]:
                    raise StoreIntegrityError("Downloaded artifact is not a regular file of the committed size.")
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    count += len(block)
                    if count > entry["size"]:
                        raise StoreIntegrityError("Downloaded native file exceeded its descriptor.")
                    sha.update(block)
                    destination.write(block)
            if count != entry["size"] or sha.hexdigest() != entry["sha256"]:
                raise StoreIntegrityError("Downloaded native artifact failed SHA-256 verification: " + name)
            temporary.replace(target)
        finally:
            if temporary.exists():
                temporary.unlink()

    def ensure_files(self, names):
        return self.reader.ensure_files(names)

    def ensure_prefix(self, prefix):
        return self.reader.ensure_prefix(prefix)

    def _selected(self, paths):
        result = {}
        for requested in paths or ():
            name = _relative(self.output, requested)
            source = _owned(self.output, name, directory=True)
            if not source.exists():
                raise StoreIntegrityError("A requested durable artifact is missing: " + name)
            for path in sorted(source.rglob("*")) if source.is_dir() else [source]:
                relative = _relative(self.output, path)
                if relative == INTERNAL_LOCAL or relative.startswith(INTERNAL_LOCAL + "/"):
                    raise StoreIntegrityError("Internal transaction files cannot become user artifacts.")
                if path.is_symlink():
                    raise StoreIntegrityError("Upload trees may not contain symlinks.")
                if not path.is_file():
                    continue
                metadata = path.stat()
                signature = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)
                cached = self._hash_cache.get(relative)
                descriptor = copy.deepcopy(cached[1]) if cached and cached[0] == signature else _inventory_file(path)
                self._hash_cache[relative] = (signature, copy.deepcopy(descriptor))
                descriptor["remote_path"] = _object_name(relative, descriptor)
                result[relative] = {"path": str(path), "descriptor": descriptor}
        return result

    def _checkpoint_inventory(self, proposed):
        training = proposed.get("full_parameter_training") or {}
        if not isinstance(training, Mapping):
            raise StoreIntegrityError("Invalid native training state.")
        descriptors = [training.get(key) for key in ("latest_checkpoint", "selected_checkpoint", "best_checkpoint")]
        receipt = training.get("receipt")
        if isinstance(receipt, Mapping) and receipt.get("checkpoint_path"):
            descriptors.append({"path": receipt["checkpoint_path"], "checkpoint_sha256": receipt.get("checkpoint_sha256")})
        protected = set()
        for descriptor in descriptors:
            if not descriptor:
                continue
            if not isinstance(descriptor, Mapping) or not descriptor.get("path"):
                raise StoreIntegrityError("Native checkpoint pointer is malformed.")
            root = _name(descriptor["path"])
            if not re.fullmatch(r"v6_training/checkpoints/slot_[abc]", root):
                raise StoreIntegrityError("Native checkpoint pointer leaves the declared rolling slots.")
            manifest_name = root + "/checkpoint_manifest.json"
            entry = proposed["files"].get(manifest_name)
            if entry is None:
                raise StoreIntegrityError("Checkpoint pointer has no durable manifest: " + root)
            key = (manifest_name, entry["sha256"])
            manifest = self._manifest_cache.get(key)
            if manifest is None:
                path = _owned(self.output, manifest_name)
                if not path.is_file() or path.stat().st_size != entry["size"] or hub._sha256(path) != entry["sha256"]:
                    current = self.state.get("files", {}).get(manifest_name)
                    if current != entry:
                        raise StoreIntegrityError("A new checkpoint pointer lacks its exact local manifest.")
                    path = self.reader.file(manifest_name)
                manifest = _read_local_json(path)
                self._manifest_cache[key] = manifest
            canonical = _json_hash({key: value for key, value in manifest.items() if key != "checkpoint_sha256"})
            if (manifest.get("method") != "full_parameter" or manifest.get("adapter_training") is not False
                    or manifest.get("checkpoint_sha256") != canonical
                    or descriptor.get("checkpoint_sha256") != canonical or not isinstance(manifest.get("files"), dict)
                    or not manifest["files"]):
                raise StoreIntegrityError("Native checkpoint manifest/pointer identity is inconsistent.")
            if "step" in descriptor and manifest.get("cursor", {}).get("global_step") != descriptor["step"]:
                raise StoreIntegrityError("Native checkpoint cursor disagrees with its pointer step.")
            protected.add(manifest_name)
            for relative, expected in manifest["files"].items():
                name = root + "/" + _name(relative)
                actual = proposed["files"].get(name)
                if actual is None or any(actual.get(k) != expected.get(k) for k in ("size", "sha256")):
                    raise StoreIntegrityError("Checkpoint pointer would expose an incomplete native payload: " + name)
                protected.add(name)
        return protected

    def _make_plan(self, selected, updates, label, *, removed=()):
        reserved = {"schema", "repo_id", "campaign_hash", "sequence", "files", "transaction_id", "predecessor"}
        if updates is not None and (not isinstance(updates, Mapping) or reserved & set(updates)):
            raise StoreIntegrityError("Caller state updates cannot rewrite store ownership, inventory or sequence.")
        protected = self._checkpoint_inventory(self.state)
        next_state = _merge(self.state, updates)
        for name in removed:
            if name in protected:
                raise StoreIntegrityError("Cannot remove a file referenced by the authoritative latest/selected checkpoint: " + name)
            next_state["files"].pop(name, None)
        for name, value in selected.items():
            previous = self.state["files"].get(name)
            if name in protected and previous != value["descriptor"]:
                raise StoreIntegrityError("Cannot overwrite an authoritative checkpoint before its pointer moves: " + name)
            next_state["files"][name] = value["descriptor"]
        self._checkpoint_inventory(next_state)
        if next_state == self.state and self.state_sha256 is not None:
            return None
        changed = {name: value for name, value in selected.items() if self.state["files"].get(name) != value["descriptor"]}
        identity = {"schema": SCHEMA, "repo_id": self.repo_id, "campaign_hash": self.semantic_hash,
            "base_state_sha256": self.state_sha256, "base_sequence": self.state["sequence"],
            "base_head": self.head,
            "selected": {name: value["descriptor"] for name, value in changed.items()},
            "removed": sorted(removed), "updates": copy.deepcopy(updates or {}), "label": str(label)[:240]}
        transaction = _json_hash(identity)
        next_state.update(sequence=self.state["sequence"] + 1, transaction_id=transaction,
            predecessor={"state_sha256": self.state_sha256, "sequence": self.state["sequence"], "observed_commit": self.head})
        self._validate_state(next_state)
        next_bytes = _json_bytes(next_state)
        if len(next_bytes) > MAX_STATE_BYTES:
            raise StoreIntegrityError("Child manifest exceeds its bounded metadata size.")
        old_objects = {entry["remote_path"] for entry in self.state["files"].values()}
        new_objects = {entry["remote_path"] for entry in next_state["files"].values()}
        return {**identity, "transaction_id": transaction, "base_head": self.head,
            "next_state": next_state, "next_state_sha256": _bytes_hash(next_bytes),
            "payloads": changed, "delete_objects": sorted(old_objects - new_objects),
            "status": "pending", "created_at_unix": time.time()}

    def _commit_operations(self, additions, deletes, parent, message):
        injected = getattr(self.publisher, "commit", None)
        if callable(injected):
            return injected(additions=additions, delete_names=list(deletes), parent_commit=parent, message=message)
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in additions.items()]
        operations.extend(CommitOperationDelete(path_in_repo=name, is_folder=False) for name in deletes)
        kwargs = {"repo_id": self.repo_id, "repo_type": "model", "revision": "main", "operations": operations,
            "commit_message": str(message).splitlines()[0][:240], "num_threads": 2}
        if parent is not None:
            kwargs["parent_commit"] = parent
        # Fresh SDK operation instances are built for every conditional attempt.
        return self.publisher.api.create_commit(**kwargs)

    def _verify_commit(self, revision, expected, deleted, allowed_extras):
        # A successful commit response can precede visibility of its complete
        # inventory. Poll ONLY that immutable commit; never repeat the write.
        # All original size/hash/privacy/extras checks remain mandatory.
        waited = 0.
        for attempt in range(self.maximum_attempts):
            try:
                info = self._read_retry(lambda: hub._verify_files(self.publisher.api, self.publisher.download,
                    self.repo_id, revision, expected, allowed_extras=allowed_extras, repo_type="model", require_private=True),
                    "verify immutable transaction commit")
                if set(deleted) & set(_files(info)):
                    raise StoreIntegrityError("A declared obsolete object was not removed from the verified commit.")
                return info
            except (hub.HubPersistenceError, StoreIntegrityError) as error:
                # Only incomplete inventory visibility is eligible. A digest,
                # privacy or identity violation is still an immediate failure.
                if not (str(error).startswith("Remote file missing or size mismatch:")
                        or str(error) == "Remote repository contains unexpected files."
                        or str(error) == "A declared obsolete object was not removed from the verified commit."):
                    raise
                invalidate = getattr(self.publisher.api, "invalidate_inventory", None)
                if callable(invalidate): invalidate(self.repo_id, revision, "model")
                delay = min(30., 2. ** attempt)
                if attempt + 1 >= self.maximum_attempts or waited + delay > self.maximum_wait_seconds:
                    raise StoreIntegrityError("Immutable commit inventory did not converge; commit=" + revision
                        + "; " + hub.safe_error(error) + "; pending intent retained; no write replayed.") from error
                self._wait(delay, "wait for exact committed inventory " + revision)
                waited += delay

    def _mutate(self, additions, deletes, *, proof_name, proof_value, message, parent_info):
        parent = _commit_id(hub._field(parent_info, "sha"), empty=True)
        previous_names = set(_files(parent_info))
        deletes = sorted(set(deletes))
        if not set(deletes) <= previous_names or set(deletes) & set(additions):
            raise StoreIntegrityError("Deletion is not grounded in the observed parent commit.")
        expected = {name: _inventory_file(path) for name, path in additions.items()}
        allowed_extras = previous_names - set(deletes)
        waited = 0.
        for attempt in range(self.maximum_attempts):
            try:
                result = self._commit_operations(additions, deletes, parent, message)
                revision = _commit_id(hub._field(result, "oid", hub._field(result, "commit_sha")))
            except Exception as error:
                # Even deterministic HTTP conflicts can mean our preceding
                # request committed and only its response was lost.
                try:
                    latest = self._repo_info()
                    actual, _ = self._remote_json(latest, proof_name, required=False)
                    if actual == proof_value:
                        return self._verify_commit(_commit_id(hub._field(latest, "sha")), expected, deletes, allowed_extras)
                    if hub._field(latest, "sha") != parent:
                        raise StoreConflictError("Hub branch advanced without this transaction's exact receipt; no original mutation was replayed.")
                except StoreConflictError:
                    raise
                except Exception as read_error:
                    if not hub._is_transient_transport_error(read_error):
                        raise StoreIntegrityError("Mutation outcome could not be verified: " + hub.safe_error(read_error)) from error
                    # Unknown outcome is retained on disk; a fresh read is
                    # mandatory before any subsequent conditional retry.
                    if attempt + 1 >= self.maximum_attempts:
                        raise StoreTransportError("Commit outcome remains unknown; its pending transaction was retained.") from error
                    delay = max(_retry_after(read_error) or 0., min(30., 2. ** attempt))
                    if waited + delay > self.maximum_wait_seconds:
                        raise StoreTransportError("Bounded commit reconciliation ended; intent was retained.") from error
                    self._wait(delay, "read-only commit reconciliation")
                    waited += delay
                    # Do not reach the next mutation attempt until a successful
                    # read proves the parent stayed unchanged or proves success.
                    latest = self._read_retry(lambda: self._repo_info(), "resolve pending commit outcome")
                    actual, _ = self._remote_json(latest, proof_name, required=False)
                    if actual == proof_value:
                        return self._verify_commit(_commit_id(hub._field(latest, "sha")), expected, deletes, allowed_extras)
                    if hub._field(latest, "sha") != parent:
                        raise StoreConflictError("A different head appeared during commit reconciliation.") from error
                if not hub._is_transient_transport_error(error):
                    raise StoreIntegrityError("Required mutation was rejected without a transient transport condition: " + hub.safe_error(error)) from error
                if attempt + 1 >= self.maximum_attempts:
                    raise StoreTransportError("Required mutation did not complete; its exact pending intent was retained: " + hub.safe_error(error)) from error
                delay = max(_retry_after(error) or 0., min(30., 2. ** attempt))
                if waited + delay > self.maximum_wait_seconds:
                    raise StoreTransportError("Bounded conditional-commit recovery ended; intent was retained.") from error
                self._wait(delay, "retry unchanged-parent conditional transaction")
                waited += delay
            else:
                # The mutation is known to have returned a commit. Verification
                # failure must not be reclassified as a branch conflict or send
                # another mutation. Preserve the exact evidence and journal.
                return self._verify_commit(revision, expected, deletes, allowed_extras)
        raise StoreTransportError("Conditional transaction did not finish.")

    def _finish_plan(self, plan):
        if (not isinstance(plan, dict) or plan.get("schema") != SCHEMA or plan.get("repo_id") != self.repo_id
                or plan.get("campaign_hash") != self.semantic_hash or not _SHA256.fullmatch(str(plan.get("transaction_id", "")))):
            raise StoreIntegrityError("Pending transaction belongs to a different child store.")
        identity = {key: plan[key] for key in ("schema", "repo_id", "campaign_hash", "base_state_sha256",
            "base_sequence", "base_head", "selected", "removed", "updates", "label")}
        if _json_hash(identity) != plan["transaction_id"] or _bytes_hash(_json_bytes(plan["next_state"])) != plan["next_state_sha256"]:
            raise StoreIntegrityError("Pending transaction identity or state bytes changed.")
        self._validate_state(plan["next_state"])
        latest = self._repo_info()
        current, current_hash = self._read_state(latest, allow_empty=plan["base_state_sha256"] is None)
        receipt_name = "v6/receipts/" + plan["transaction_id"] + ".json"
        if current_hash == plan["next_state_sha256"] and current.get("transaction_id") == plan["transaction_id"]:
            receipt, _ = self._remote_json(latest, receipt_name)
            if receipt.get("transaction_id") != plan["transaction_id"] or receipt.get("state_sha256") != current_hash:
                raise StoreIntegrityError("Committed state has no matching immutable transaction receipt.")
            self._adopt(current, latest, current_hash)
            return self._finish_receipt(plan, latest, reconciled=True)
        if current_hash != plan["base_state_sha256"] or current["sequence"] != plan["base_sequence"]:
            raise StoreConflictError("Pending transaction's authoritative base changed; no stale plan was replayed.")
        self._adopt(current, latest, current_hash)
        self._checkpoint_inventory(plan["next_state"])
        import v6_evidence_packs as evidence_packs
        for logical, item in plan['payloads'].items():
            if plan['selected'].get(logical) != item['descriptor']:
                raise StoreIntegrityError('Pending payload differs from its transaction identity.')
        latest = evidence_packs.ensure_capacity(self, latest, plan)
        packed = evidence_packs.load_index(self, latest)
        self._adopt(current, latest, current_hash)
        root = self.internal / ("transaction_" + plan["transaction_id"])
        root.mkdir(exist_ok=True)
        unique = {}
        for logical, item in plan["payloads"].items():
            descriptor = item["descriptor"]
            if plan["selected"].get(logical) != descriptor:
                raise StoreIntegrityError("Pending payload differs from its transaction identity.")
            remote_name = descriptor["remote_path"]
            existing = _files(latest).get(remote_name)
            if existing is not None or (remote_name in packed['objects'] and evidence_packs.eligible(logical, descriptor)):
                if not evidence_packs.matches_inventory(_files(latest), packed, remote_name, descriptor, logical):
                    raise StoreIntegrityError("An immutable content-addressed object has different bytes.")
                continue
            path = _owned(self.output, logical)
            observed = _inventory_file(path)
            if any(observed[key] != descriptor[key] for key in ("size", "sha256", "git_blob_sha1")):
                raise StoreIntegrityError("Pending native source bytes changed before upload: " + logical)
            unique[remote_name] = {"path": path, "descriptor": descriptor}
        groups, current_group, size = [], {}, 0
        for name, item in sorted(unique.items()):
            if current_group and (len(current_group) >= self.batch_files or size + item["descriptor"]["size"] > self.batch_bytes):
                groups.append(current_group)
                current_group, size = {}, 0
            current_group[name] = item
            size += item["descriptor"]["size"]
        if current_group:
            groups.append(current_group)
        batch_proofs = []
        for index, group in enumerate(groups):
            # This content fingerprint is stable even if some objects were
            # uploaded before an interruption and regrouping now differs.
            group_id = _json_hash({name: item["descriptor"] for name, item in group.items()})
            proof_name = "v6/pending/" + plan["transaction_id"] + "/" + group_id + ".json"
            proof = {"schema": SCHEMA, "transaction_id": plan["transaction_id"], "group_id": group_id,
                "base_state_sha256": plan["base_state_sha256"],
                "objects": {name: item["descriptor"] for name, item in group.items()}, "state_pointer_advanced": False}
            proof_path = _write_json(root / (group_id + ".json"), proof)
            additions = {name: item["path"] for name, item in group.items()}
            additions[proof_name] = proof_path
            latest = self._mutate(additions, (), proof_name=proof_name, proof_value=proof,
                message="V6 verified native payload " + str(index + 1) + "/" + str(len(groups)), parent_info=latest)
            batch_proofs.append(proof_name)
            self._emit("[V6 durable store] native payload batch verified; authoritative workflow pointer unchanged", flush=True)
        # Verify all objects from the proposed state at this observed parent,
        # including unchanged prior payloads and objects from earlier attempts.
        current, current_hash = self._read_state(latest, allow_empty=plan["base_state_sha256"] is None)
        if current_hash != plan["base_state_sha256"]:
            raise StoreConflictError("State changed while native payloads were staged.")
        remote = _files(latest)
        packed = evidence_packs.load_index(self, latest)
        for logical, entry in plan["next_state"]["files"].items():
            if not evidence_packs.matches_inventory(remote, packed, entry["remote_path"], entry, logical):
                raise StoreIntegrityError("Cannot publish pointer before all native files verify: " + logical)
        state_path = _write_json(root / "state.json", plan["next_state"])
        marker_path = _write_json(root / "store_binding.json", self.marker)
        receipt = {"schema": SCHEMA, "transaction_id": plan["transaction_id"], "repo_id": self.repo_id,
            "campaign_hash": self.semantic_hash, "state_sha256": plan["next_state_sha256"],
            "state_sequence": plan["next_state"]["sequence"], "base_state_sha256": plan["base_state_sha256"],
            "label": plan["label"], "files": plan["selected"], "removed_logical_paths": plan["removed"],
            "removed_obsolete_objects": plan["delete_objects"], "payloads_are_native_files": not bool(packed['objects']),
            "model_checkpoints_are_native_files": True, "small_evidence_packs": bool(packed['objects']),
            "state_and_receipt_committed_atomically": True}
        receipt_path = _write_json(root / "receipt.json", receipt)
        old_proofs = {name for name in remote if name.startswith("v6/pending/" + plan["transaction_id"] + "/")}
        # Packed historical evidence remains in immutable packs and older Git commits.
        if not (set(plan['delete_objects']) - set(remote)) <= set(packed['objects']):
            raise StoreIntegrityError('An obsolete native object disappeared without verified packing.')
        deleted = (set(plan["delete_objects"]) & set(remote)) | old_proofs
        if not deleted <= set(remote):
            raise StoreIntegrityError("Planned obsolete objects disappeared before the atomic state commit.")
        latest = self._mutate({STATE_REMOTE: state_path, MARKER_REMOTE: marker_path, receipt_name: receipt_path}, deleted,
            proof_name=receipt_name, proof_value=receipt, message=plan["label"], parent_info=latest)
        verified, actual_hash = self._read_state(latest)
        if verified != plan["next_state"] or actual_hash != plan["next_state_sha256"]:
            raise StoreIntegrityError("Authoritative readback differs from the exact requested state.")
        self._adopt(verified, latest, actual_hash)
        return self._finish_receipt(plan, latest, reconciled=False)

    def _finish_receipt(self, plan, info, *, reconciled):
        import v6_evidence_packs as evidence_packs
        receipt = {"schema": SCHEMA, "status": "V6_STATE_VERIFIED", "verified": True, "remote_verified": True,
            "repo_id": self.repo_id, "commit_sha": _commit_id(hub._field(info, "sha")),
            "state_sha256": plan["next_state_sha256"], "sequence": plan["next_state"]["sequence"],
            "transaction_id": plan["transaction_id"], "files": copy.deepcopy(plan["selected"]),
            "removed_logical_paths": list(plan["removed"]), "ambiguous_commit_reconciled": reconciled,
            "native_payloads": not bool(evidence_packs.load_index(self, info)['objects']),
            "model_checkpoints_are_native_files": True, "history_rewritten": False}
        _write_json(self.internal / "latest_receipt.json", receipt)
        self.last_receipt = receipt
        if self.journal_path.is_file():
            journal = _read_local_json(self.journal_path)
            if journal.get("transaction_id") != plan["transaction_id"]:
                raise StoreIntegrityError("Writer journal changed before verified completion.")
            self.journal_path.unlink()
        shutil.rmtree(self.internal / ("transaction_" + plan["transaction_id"]), ignore_errors=True)
        self._emit("[V6 durable store] STATE_VERIFIED sequence=" + str(receipt["sequence"]) + " @ " + receipt["commit_sha"], flush=True)
        return receipt

    def _noop(self, selected=()):
        if self.state_sha256 is None or self.head is None:
            raise StoreIntegrityError("An uninitialized store cannot report a verified no-op.")
        return {"schema": SCHEMA, "status": "V6_STATE_VERIFIED", "verified": True, "remote_verified": True,
            "repo_id": self.repo_id, "commit_sha": self.head, "state_sha256": self.state_sha256,
            "sequence": self.state["sequence"], "transaction_id": self.state["transaction_id"], "no_changes": True,
            "files": {name: copy.deepcopy(self.state["files"][name]) for name in selected}, "history_rewritten": False}

    def _save_locked(self, paths, updates, label):
        self.assert_current_remote_state()
        if self.journal_path.is_file():
            self._finish_plan(_read_local_json(self.journal_path))
            self.assert_current_remote_state()
        selected = self._selected(paths)
        if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
            import v6_checkpoint_retention as retention
            retention.guard_upload(self, selected)
        plan = self._make_plan(selected, updates, label)
        if plan is None:
            return self._noop(selected)
        _write_json(self.journal_path, plan)
        return self._finish_plan(plan)

    def save(self, paths=(), state_updates=None, label="V6 campaign progress"):
        if self._info is None:
            self.restore()
        with self._exclusive():
            return self._save_locked(paths, state_updates, label)

    def remove(self, paths, label="Prune unreferenced native checkpoint files"):
        """Prune obsolete slots and, if configured, retire exact native payloads.

        Scientific metadata and durable irreversible-operation intent are saved
        before the main pointer removal. Physical cleanup never rewrites Git.
        """
        if self._info is None:
            self.restore()
        with self._exclusive():
            self.assert_current_remote_state()
            if self.journal_path.is_file():
                self._finish_plan(_read_local_json(self.journal_path))
                self.assert_current_remote_state()
            removed = set()
            for value in paths:
                name = self.reader.relative(value)
                if not name.startswith("v6_training/checkpoints/"):
                    raise StoreIntegrityError("Retention removes checkpoint payloads only; scientific evidence is retained.")
                if name in self.state["files"]:
                    removed.add(name)
                else:
                    removed.update(item for item in self.state["files"] if item.startswith(name.rstrip("/") + "/"))
            if not removed:
                if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
                    import v6_checkpoint_retention as retention
                    retention.finish_pending(self)
                return self._noop()
            if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
                import v6_checkpoint_retention as retention
                retention.prepare_removal(self, removed)
            plan = self._make_plan({}, None, label, removed=sorted(removed))
            _write_json(self.journal_path, plan)
            receipt = self._finish_plan(plan)
            if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
                receipt["physical_retirement"] = retention.finish_pending(self)
            return receipt

    def retire_obsolete_checkpoints(self):
        """Resume only already committed exact-object retirement intents."""
        if self._info is None:
            self.restore()
        with self._exclusive():
            import v6_checkpoint_retention as retention
            return retention.finish_pending(self)

    def storage_preflight(self, required_additional_bytes=0, *, phase="native checkpoint upload", enforce=True):
        """Read-only capacity planning; no visibility, billing, or quota change."""
        if self._info is None:
            self.restore()
        with self._exclusive():
            import v6_checkpoint_retention as retention
            return retention.capacity_preflight(self, required_additional_bytes, phase=phase, enforce=enforce)

    def reconcile(self):
        """Read-only controller proof; no pending mutation is replayed here."""
        info = self._repo_info()
        state, state_hash = self._read_state(info)
        pending = _read_local_json(self.journal_path) if self.journal_path.is_file() else None
        if pending and state_hash not in {pending["base_state_sha256"], pending["next_state_sha256"]}:
            raise StoreConflictError("Pending write cannot reconcile against a different authoritative state.")
        self._adopt(state, info, state_hash)
        proof = {"verified": True, "no_remote_writes": True, "retry_safe": True,
            "source_commit": self.head, "state_sha256": state_hash,
            "progress_token": {"sequence": state["sequence"], "files": len(state["files"]),
                "training_step": state.get("full_parameter_training", {}).get("global_step", 0)}}
        if pending:
            proof.update(mutation_resolution="resume_from_authoritative_state", replay_original_request=False,
                transaction_id=pending["transaction_id"])
        if self.config.get("native_checkpoint_retention", {}).get("enabled") is True:
            import v6_checkpoint_retention as retention
            recovery = retention.reconciliation(self)
            if recovery:
                proof.update(recovery)
                proof["progress_token"]["native_retirements"] = recovery["retirements"]
        return proof


class _PinnedPublisher:
    def __init__(self, publisher, info):
        self._publisher, self._info = publisher, info
        self.repo_id, self.api, self.download = publisher.repo_id, publisher.api, publisher.download

    def __getattr__(self, name):
        return getattr(self._publisher, name)

    def _latest(self):
        return self._info


class _LegacyView:
    def _validate_state(self, state):
        import v5_storage as storage
        import v5_incremental_storage as incremental
        if not isinstance(state, dict) or state.get("schema") not in {storage.SCHEMA, incremental.STATE_SCHEMA}:
            raise StoreIntegrityError("Unknown immutable legacy state schema.")
        original = incremental._ORIGINALS.get("_validate_state", storage.CampaignStore._validate_state)
        original(self, {**state, "schema": storage.SCHEMA})
        incremental.referenced_chunks(state)
        return state


class LegacyReader:
    """Exact source snapshot; verified range/block hydration, never a write."""
    def __init__(self, output, cfg, *, commit_sha, state_sha256, state=None, publisher=None, info=None):
        import v5_storage as storage
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = copy.deepcopy(dict(cfg))
        self.commit_sha = _commit_id(commit_sha)
        if not _SHA256.fullmatch(str(state_sha256)):
            raise StoreIntegrityError("Legacy reader requires its verified state SHA-256.")
        self.state_sha256 = state_sha256
        self.publisher = publisher or _Publisher(cfg, self.output, read_only=True)
        if self.publisher.repo_id != cfg.get("hf_cache_repo_id"):
            raise StoreIntegrityError("Legacy reader publisher targets another source repository.")
        info = info or hub._retry(lambda: self.publisher.api.repo_info(repo_id=self.publisher.repo_id,
            repo_type="model", revision=self.commit_sha, files_metadata=True))
        if hub._field(info, "sha") != self.commit_sha or hub._field(info, "private") is not True:
            raise StoreIntegrityError("Legacy metadata did not return the private pinned snapshot.")
        self.remote_files = _files(info)
        remote_state, evidence = hub._read_remote_json(self.publisher.download, self.publisher.repo_id,
            storage.STATE_REMOTE, self.commit_sha, self.remote_files.get(storage.STATE_REMOTE), limit=storage.MAX_STATE_BYTES)
        if evidence["content_sha256"] != state_sha256 or (state is not None and state != remote_state):
            raise StoreIntegrityError("Legacy in-memory state or digest differs from the pinned authenticated snapshot.")
        self.state = remote_state
        transport_cfg = copy.deepcopy(dict(cfg))
        # These are new read-only transfer deadlines, not a continuation of an
        # expired V5 runtime's absolute wall clock or a changed scientific rule.
        transport_cfg.pop("session_deadline_unix", None)
        if cfg.get("v6_session_deadline_unix") is not None:
            transport_cfg["session_deadline_unix"] = cfg["v6_session_deadline_unix"]
        self.view = _LegacyView()
        self.view.output, self.view.config, self.view.state = self.output, transport_cfg, self.state
        self.view.semantic_hash = str(cfg["campaign_hash"])
        self.view.publisher = _PinnedPublisher(self.publisher, info)
        self.view.model_publisher = self.view.publisher
        self.view._validate_state(self.state)
        self.view.ensure_files, self.view.ensure_prefix = self.ensure_files, self.ensure_prefix
        self._checked = {}
        self.inventory = None
        self.binding = {"repo_id": self.publisher.repo_id, "commit_sha": self.commit_sha,
            "state_sha256": state_sha256, "campaign_hash": self.state["campaign_hash"],
            "judge_fingerprint": self.state.get("judge", {}).get("fingerprint")}
        self._lock = threading.RLock()

    def relative(self, path):
        return _relative(self.output, path)

    def _local(self, name):
        target = _owned(self.output, name)
        entry = self.state["files"][name]
        if not target.is_file() or target.stat().st_size != entry["size"]:
            return None
        metadata = target.stat()
        signature = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns, entry["sha256"])
        if self._checked.get(name) != signature and hub._sha256(target) != entry["sha256"]:
            return None
        self._checked[name] = signature
        return target

    def ensure_files(self, names):
        import v5_storage as storage
        import v5_selective_restore as selective
        import v5_incremental_storage as incremental
        names = list(dict.fromkeys(self.relative(name) for name in names))
        if any(name not in self.state["files"] for name in names):
            raise StoreIntegrityError("Requested source artifact is absent from the pinned legacy state.")
        with self._lock:
            missing = [name for name in names if self._local(name) is None]
            if not missing:
                return {"verified": True, "requested_files": len(names), "materialized_files": 0, "no_remote_writes": True}
            extract = incremental._ORIGINALS.get("extract", selective._extract)
            ordinary = [name for name in missing if not incremental.entry_is_recipe(self.state["files"][name])]
            recipes = [name for name in missing if incremental.entry_is_recipe(self.state["files"][name])]
            if ordinary:
                extract(self.view, self.state, self.remote_files, self.commit_sha, ordinary, self.output, incremental=True)
            if recipes:
                parts = {}
                for name in recipes:
                    for part in incremental._recipe_parts(self.state["files"][name], self.state["chunks"]):
                        parts[part["member"]] = {key: part[key] for key in ("size", "sha256", "chunk")}
                block_state = {"schema": storage.SCHEMA, "campaign_hash": self.state["campaign_hash"],
                    "sequence": self.state["sequence"], "phase_statuses": {}, "files": parts, "chunks": self.state["chunks"]}
                cache = _owned(self.output, "hub/v6_readonly_block_cache", directory=True)
                cache.mkdir(parents=True, exist_ok=True)
                extract(self.view, block_state, self.remote_files, self.commit_sha, list(parts), cache, incremental=True)
                budget = selective._Budget(self.view.config)
                for name in recipes:
                    target = _owned(self.output, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + ".v6_hydrate")
                    try:
                        incremental._restore_recipe(self.view, self.state["files"][name], cache, temporary, budget)
                        temporary.replace(target)
                    finally:
                        if temporary.exists():
                            temporary.unlink()
            for name in missing:
                if self._local(name) is None:
                    raise StoreIntegrityError("Selectively restored source artifact failed its descriptor: " + name)
            return {"verified": True, "requested_files": len(names), "materialized_files": len(missing), "no_remote_writes": True,
                "source_commit": self.commit_sha, "bulk_restore_performed": False}

    def ensure_prefix(self, prefix):
        prefix = self.relative(prefix).rstrip("/") + "/"
        names = [name for name in self.state["files"] if name.startswith(prefix)]
        if not names:
            raise StoreIntegrityError("Source prefix has no pinned artifacts: " + prefix)
        return self.ensure_files(names)

    def file(self, path, *, required=True, expected_sha256=None):
        name = self.relative(path)
        entry = self.state["files"].get(name)
        if entry is None:
            if required:
                raise StoreIntegrityError("Source artifact is absent from the pinned legacy state: " + name)
            return None
        if expected_sha256 is not None and entry["sha256"] != expected_sha256:
            raise StoreIntegrityError("Source evidence digest disagrees with pinned legacy state: " + name)
        if self._local(name) is None:
            self.ensure_files([name])
        return _owned(self.output, name)

    def json(self, path, default=None, *, required=True, expected_sha256=None):
        target = self.file(path, required=required, expected_sha256=expected_sha256)
        if target is None:
            return copy.deepcopy(default)
        return _read_local_json(target, limit=MAX_FILE_BYTES)


def freeze_legacy_source(output, cfg, *, publisher=None):
    """Freeze current source head, run the existing anchored guard, return reader.

    Only the existing legacy selective-access and incremental transport hooks
    are temporarily installed. The anchored guard and scientific comparisons
    remain unchanged. No CampaignStore constructor/save, archive rebuild,
    receipt publication, cleanup, or repository mutation is called.
    """
    import v5_storage as storage
    import v5_selective_access as access
    import v5_incremental_storage as incremental
    import v5_resume_guard as guard
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "hub").mkdir(exist_ok=True)
    publisher = publisher or _Publisher(cfg, output, read_only=True)
    if cfg.get("campaign_hash") != guard.CAMPAIGN_HASH or publisher.repo_id != guard.CACHE_REPO:
        raise StoreIntegrityError("Freeze must target the exact known V5 scientific source campaign.")
    info = hub._retry(lambda: publisher.api.repo_info(repo_id=publisher.repo_id, repo_type="model", files_metadata=True))
    revision = _commit_id(hub._field(info, "sha"))
    if hub._field(info, "private") is not True:
        raise StoreIntegrityError("Known source cache must remain private.")
    state, evidence = hub._read_remote_json(publisher.download, publisher.repo_id, storage.STATE_REMOTE,
        revision, _files(info).get(storage.STATE_REMOTE), limit=storage.MAX_STATE_BYTES)
    reader = LegacyReader(output, cfg, commit_sha=revision, state_sha256=evidence["content_sha256"],
        state=state, publisher=publisher, info=info)
    owned_access = access._INSTALLED is None or getattr(access._INSTALLED, "closed", True)
    access_handle = access.install() if owned_access else None
    incremental_handle = incremental.install() if not incremental._INSTALLED else None
    try:
        reader.inventory = guard.verified_resume_inventory(cfg, output, reader.view)
    finally:
        if incremental_handle is not None:
            incremental_handle.close()
        if access_handle is not None:
            access_handle.close()
    if reader.inventory.get("verified") is not True:
        raise StoreIntegrityError("The original anchored source guard did not verify retained evidence.")
    reader.inventory["snapshot_semantics"] = "authenticated source HEAD captured at freeze; all following reads pin this immutable commit"
    if not reader.binding.get("judge_fingerprint"):
        raise StoreIntegrityError("Verified source state has no raw judge identity.")
    return reader
