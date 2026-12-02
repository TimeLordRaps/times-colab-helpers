"""Owned checkpoint transactions for a mounted Google Drive or local directory.

Every committed checkpoint has a complete byte inventory and readback receipt.
Readback verifies the mounted filesystem; it is not an independent Google Drive
API durability or account-quota attestation. Model/optimizer serialization is
left to the caller, so this module has no Torch or cloud SDK dependency.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import (
    _child,
    _relative_name,
    _root,
    _sync_directory,
    atomic_write_json,
    build_manifest,
    canonical_json,
    hash_file,
    verify_manifest,
)
from .exceptions import CapacityError, IntegrityError, StorageError, UnsafePathError

_STORE_SCHEMA = "times-colab-helpers.checkpoint-store.v1"
_CHECKPOINT_SCHEMA = "times-colab-helpers.checkpoint.v1"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_CHECKPOINT_NAME = re.compile(r"step-[0-9]{12}-[0-9a-f]{12}\Z")
_SIDECARS = ("checkpoint_manifest.json", ".complete.json", ".owner.json")
_BLOCK_SIZE = 8 * 1024 * 1024
_IS_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class CheckpointProgress:
    """Observed work, without an estimated percentage or invented throughput."""

    stage: str
    files: int
    bytes: int
    elapsed_seconds: float


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    step: int
    manifest_sha256: str
    total_bytes: int
    file_count: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _process_is_running(pid: int) -> bool:
    """Query process liveness without delivering any Windows signal.

    Windows ``os.kill(pid, 0)`` is not a POSIX existence probe. Use a handle
    opened with query-only rights there; access denial or an ambiguous error
    must preserve the writer lock.
    """
    if not _IS_WINDOWS:
        try:
            os.kill(pid, 0)
        except OSError as error:
            if error.errno == errno.ESRCH:
                return False
            raise
        return True

    import ctypes
    from ctypes import wintypes

    if not 0 < pid <= 0xFFFFFFFF:
        raise OSError(errno.EINVAL, "PID is outside the Windows process-ID range")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    api.GetExitCodeProcess.restype = wintypes.BOOL
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    handle = api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: no process with this positive PID.
            return False
        raise OSError(error, "Windows process liveness query was denied or failed")
    try:
        exit_code = wintypes.DWORD()
        if not api.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            raise OSError(ctypes.get_last_error(), "Windows process exit-status query failed")
        # An exited process that deliberately used code 259 is conservatively
        # retained as active; this never authorizes deleting a live writer lock.
        return exit_code.value == 259  # STILL_ACTIVE
    finally:
        api.CloseHandle(handle)


def mount_google_drive(
    mountpoint: str | os.PathLike[str] = "/content/drive", *, force_remount: bool = False
) -> Path:
    """Explicitly request Colab's Drive mount and return the mounted directory.

    Google authentication, when required, is handled by Colab. Nothing mounts
    during package import or checkpoint-store construction.
    """
    try:
        from google.colab import drive
    except ImportError as error:
        raise StorageError(
            "mount_google_drive requires Google Colab; outside Colab pass an existing filesystem directory"
        ) from error
    path = Path(mountpoint)
    drive.mount(str(path), force_remount=force_remount)
    if not path.is_dir() or not (path / "MyDrive").is_dir():
        raise StorageError(f"Drive mount did not expose MyDrive at {path}")
    return path


def storage_capacity(
    path: str | os.PathLike[str], *, required_bytes: int = 0, safety_margin_bytes: int = 0
) -> dict[str, Any]:
    """Plan one write against observed filesystem free space, not account quota."""
    for name, value in (("required_bytes", required_bytes), ("safety_margin_bytes", safety_margin_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    usage = shutil.disk_usage(path)
    needed = required_bytes + safety_margin_bytes
    return {
        "path": str(Path(path).absolute()),
        "scope": "mounted_filesystem",
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "required_bytes": required_bytes,
        "safety_margin_bytes": safety_margin_bytes,
        "sufficient": usage.free >= needed,
        "shortfall_bytes": max(0, needed - usage.free),
        "remote_account_quota": "unknown",
    }


class DriveCheckpointStore:
    """Persist checkpoints beneath one explicitly owned run directory.

    ``root/run_id`` must be empty or already owned by this class. At least two
    complete checkpoints are retained: the current checkpoint and its verified
    predecessor. Retention runs only after the new checkpoint and latest pointer
    pass readback. Unrecognized directories, corrupted checkpoints, and other
    runs are never deleted automatically.

    Writes are serialized using an exclusive ownership file. A hard runtime
    crash can leave this file behind; ``recover_abandoned_lock()`` removes it
    only when the recorded writer belongs to this host and its PID is absent.
    A writer on another host requires explicit operator investigation.
    """

    def __init__(self, root: str | os.PathLike[str], run_id: str, *, keep: int = 2) -> None:
        if not isinstance(run_id, str) or not _NAME.fullmatch(run_id) or run_id in (".", ".."):
            raise ValueError(
                "run_id must be 1–128 portable letters, numbers, dots, hyphens, or underscores, starting with a letter or number"
            )
        if type(keep) is not int or keep < 2:
            raise ValueError("keep must be at least 2 to retain the current and previous checkpoint")
        base = _root(root, create=True)
        self.root = _child(base, run_id)
        if self.root.exists() and not self.root.is_dir():
            raise StorageError(f"Run path is not a directory: {self.root}")
        self.root.mkdir(exist_ok=True)
        self.run_id = run_id
        self.keep = keep
        self._thread_lock = threading.RLock()
        owner_path = _child(self.root, ".store-owner.json")
        if owner_path.exists():
            self._owner = self._read_owner(owner_path)
        else:
            if any(self.root.iterdir()):
                raise StorageError(f"Refusing to claim a nonempty unowned directory: {self.root}")
            owner = {"schema": _STORE_SCHEMA, "run_id": run_id, "store_id": uuid.uuid4().hex}
            try:
                with owner_path.open("xb") as stream:
                    stream.write(canonical_json(owner))
                    stream.flush()
                    os.fsync(stream.fileno())
            except FileExistsError:
                pass
            self._owner = self._read_owner(owner_path)
            _sync_directory(self.root)

    def _read_owner(self, path: Path) -> dict[str, str]:
        if path.is_symlink() or not path.is_file():
            raise UnsafePathError("Store ownership marker is not an ordinary file")
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            value.get("schema") != _STORE_SCHEMA
            or value.get("run_id") != self.run_id
            or not isinstance(value.get("store_id"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", value["store_id"])
        ):
            raise StorageError("Existing checkpoint store has a different or invalid owner")
        return value

    def _assert_owner(self) -> None:
        if self.root.is_symlink() or self._read_owner(_child(self.root, ".store-owner.json")) != self._owner:
            raise StorageError("Checkpoint-store ownership changed")

    @contextmanager
    def _writer(self) -> Iterator[None]:
        with self._thread_lock:
            self._assert_owner()
            lock_path = _child(self.root, ".checkpoint-write.lock")
            lock_id = uuid.uuid4().hex
            lock = {
                **self._owner,
                "lock_id": lock_id,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_at_utc": _utc_now(),
            }
            try:
                with lock_path.open("xb") as stream:
                    stream.write(canonical_json(lock))
                    stream.flush()
                    os.fsync(stream.fileno())
            except FileExistsError as error:
                raise StorageError(
                    "Another checkpoint writer or an abandoned writer lock exists; no checkpoint was changed"
                ) from error
            try:
                yield
            finally:
                # Do not remove a replacement lock owned by another transaction.
                if not lock_path.is_symlink() and lock_path.is_file():
                    try:
                        current = json.loads(lock_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        current = {}
                    if (
                        current.get("lock_id") == lock_id
                        and current.get("store_id") == self._owner["store_id"]
                    ):
                        lock_path.unlink()

    def recover_abandoned_lock(self) -> bool:
        """Remove only this store's same-host lock after its writer PID is gone."""
        with self._thread_lock:
            self._assert_owner()
            path = _child(self.root, ".checkpoint-write.lock")
            if not path.exists():
                return False
            lock = json.loads(path.read_text(encoding="utf-8"))
            if any(lock.get(key) != value for key, value in self._owner.items()):
                raise StorageError("Writer lock ownership differs")
            if (
                lock.get("host") != socket.gethostname()
                or type(lock.get("pid")) is not int
                or lock["pid"] <= 0
            ):
                raise StorageError("Cannot verify that this writer is absent; its lock was preserved")
            try:
                running = _process_is_running(lock["pid"])
            except OSError as error:
                raise StorageError(
                    "Writer liveness could not be established; its lock was preserved"
                ) from error
            if running:
                raise StorageError("The recorded writer PID is still alive; its lock was preserved")
            if json.loads(path.read_text(encoding="utf-8")) != lock:
                raise StorageError("Writer lock changed during inspection")
            path.unlink()
            return True

    def save_json(self, relative: str, value: Any) -> Path:
        """Write a run-owned report; checkpoint internals cannot be overwritten."""
        self._assert_owner()
        _relative_name(relative)
        if relative.split("/", 1)[0] in {
            "checkpoints",
            ".store-owner.json",
            ".checkpoint-write.lock",
            "latest.json",
        }:
            raise UnsafePathError("Use the checkpoint API for reserved store paths")
        return atomic_write_json(_child(self.root, relative), value)

    def capacity(self, required_bytes: int, *, safety_margin_bytes: int = 0) -> dict[str, Any]:
        self._assert_owner()
        return storage_capacity(
            self.root, required_bytes=required_bytes, safety_margin_bytes=safety_margin_bytes
        )

    def _verify_checkpoint(
        self, directory: Path, *, verify_bytes: bool = True
    ) -> tuple[Checkpoint, dict[str, Any]]:
        self._assert_owner()
        if directory.is_symlink() or directory.parent != self.root / "checkpoints" or not directory.is_dir():
            raise UnsafePathError("Checkpoint is outside its owned directory")
        owner_path = _child(directory, ".owner.json")
        if json.loads(owner_path.read_text(encoding="utf-8")) != self._owner:
            raise StorageError("Checkpoint ownership differs")
        manifest_path = _child(directory, "checkpoint_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        completion = json.loads(_child(directory, ".complete.json").read_text(encoding="utf-8"))
        if (
            manifest.get("schema") != _CHECKPOINT_SCHEMA
            or manifest.get("run_id") != self.run_id
            or manifest.get("store_id") != self._owner["store_id"]
            or type(manifest.get("step")) is not int
            or manifest["step"] < 0
            or completion.get("store_id") != self._owner["store_id"]
            or completion.get("manifest_sha256") != hash_file(manifest_path)
        ):
            raise IntegrityError("Checkpoint identity or completion marker differs")
        if not manifest.get("files"):
            raise IntegrityError("Checkpoint has no data files")
        if verify_bytes:
            files = verify_manifest(directory, manifest, excluded=_SIDECARS)
        else:
            # This is only a metadata lookup. A restore should always use the
            # default full hash verification.
            from .artifacts import _file_names, _manifest_files

            files = _manifest_files(manifest)
            actual = _file_names(directory, frozenset(_SIDECARS))
            if actual != set(files) or any(
                _child(directory, name).stat().st_size != record["size"] for name, record in files.items()
            ):
                raise IntegrityError("Checkpoint file paths or sizes differ")
        return Checkpoint(
            directory,
            manifest["step"],
            hash_file(manifest_path),
            sum(record["size"] for record in files.values()),
            len(files),
        ), manifest

    def latest(self, *, verify_bytes: bool = True) -> Checkpoint | None:
        """Return the committed checkpoint, rehashing all data by default."""
        self._assert_owner()
        pointer_path = _child(self.root, "latest.json")
        if not pointer_path.exists():
            return None
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        name = pointer.get("checkpoint_name")
        if not isinstance(name, str) or not _CHECKPOINT_NAME.fullmatch(name):
            raise IntegrityError("Latest pointer contains an unsafe checkpoint name")
        checkpoint, _ = self._verify_checkpoint(
            _child(self.root, f"checkpoints/{name}"), verify_bytes=verify_bytes
        )
        if (
            pointer.get("manifest_sha256") != checkpoint.manifest_sha256
            or pointer.get("step") != checkpoint.step
            or pointer.get("store_id") != self._owner["store_id"]
        ):
            raise IntegrityError("Latest pointer and checkpoint differ")
        return checkpoint

    def commit_directory(
        self,
        source: str | os.PathLike[str],
        *,
        step: int,
        safety_margin_bytes: int = 0,
        callback: Callable[[CheckpointProgress], None] | None = None,
        heartbeat_seconds: float = 15,
    ) -> Checkpoint:
        """Copy a complete model/optimizer directory and commit it after readback.

        The source should already contain every file needed for a real resume,
        including optimizer/RNG state when relevant. This generic store verifies
        the supplied bytes; it cannot infer whether an optimizer was serialized.
        A source mutation, write failure, or cancellation preserves the previous
        latest pointer and all previous complete checkpoints.
        """
        if type(step) is not int or not 0 <= step < 10**12:
            raise ValueError("step must be an integer between 0 and 999999999999")
        if (
            not isinstance(heartbeat_seconds, (int, float))
            or isinstance(heartbeat_seconds, bool)
            or heartbeat_seconds <= 0
            or heartbeat_seconds != heartbeat_seconds
            or heartbeat_seconds == float("inf")
        ):
            raise ValueError("heartbeat_seconds must be finite and positive")
        source = _root(source)
        if self.root.resolve().is_relative_to(source.resolve()):
            raise UnsafePathError("Checkpoint source cannot contain its destination store")
        started = time.monotonic()
        last_progress = 0.0
        copied_bytes = copied_files = 0

        def progress(stage: str, *, force: bool = False) -> None:
            nonlocal last_progress
            now = time.monotonic()
            if not force and now - last_progress < heartbeat_seconds:
                return
            last_progress = now
            event = CheckpointProgress(stage, copied_files, copied_bytes, now - started)
            if callback is not None:
                callback(event)
            else:
                print(
                    f"[times-colab-helpers] Checkpoint {stage}: {event.bytes / 1e9:.2f} GB, {event.files} files, {event.elapsed_seconds:.0f} s",
                    flush=True,
                )

        with self._writer():
            previous = self.latest(verify_bytes=False)
            if previous is not None and step < previous.step:
                raise StorageError("Refusing to move the latest checkpoint backwards to an earlier step")
            progress("hashing source", force=True)
            source_manifest = build_manifest(source)
            if not source_manifest["files"]:
                raise StorageError("Cannot commit an empty checkpoint directory")
            if set(source_manifest["files"]) & set(_SIDECARS):
                raise StorageError("Checkpoint source uses a reserved metadata filename")
            total = sum(record["size"] for record in source_manifest["files"].values())
            capacity = self.capacity(total, safety_margin_bytes=safety_margin_bytes)
            if not capacity["sufficient"]:
                raise CapacityError(
                    f"Mounted filesystem is short by {capacity['shortfall_bytes']} bytes; remote account quota remains unknown"
                )
            checkpoints = _child(self.root, "checkpoints")
            checkpoints.mkdir(exist_ok=True)
            transaction_id = uuid.uuid4().hex
            pending = _child(self.root, f"checkpoints/.pending-{transaction_id}")
            pending.mkdir()
            atomic_write_json(pending / ".owner.json", self._owner)
            committed = None
            try:
                for name, record in source_manifest["files"].items():
                    target = _child(pending, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copied_digest = hashlib.sha256()
                    with _child(source, name).open("rb") as input_stream, target.open("xb") as output:
                        while block := input_stream.read(_BLOCK_SIZE):
                            output.write(block)
                            copied_digest.update(block)
                            copied_bytes += len(block)
                            progress("copying")
                        output.flush()
                        os.fsync(output.fileno())
                    if (
                        target.stat().st_size != record["size"]
                        or copied_digest.hexdigest() != record["sha256"]
                    ):
                        raise IntegrityError(f"Checkpoint copied bytes differ: {name}")
                    copied_files += 1
                manifest = {
                    "schema": _CHECKPOINT_SCHEMA,
                    "run_id": self.run_id,
                    "store_id": self._owner["store_id"],
                    "step": step,
                    "created_at_utc": _utc_now(),
                    "verification": "mounted_filesystem_sha256_readback",
                    "independent_drive_api_attestation": False,
                    "files": source_manifest["files"],
                }
                atomic_write_json(pending / "checkpoint_manifest.json", manifest)
                digest = hash_file(pending / "checkpoint_manifest.json")
                atomic_write_json(
                    pending / ".complete.json",
                    {"store_id": self._owner["store_id"], "manifest_sha256": digest},
                )
                progress("verifying readback", force=True)
                self._verify_checkpoint(pending)
                name = f"step-{step:012d}-{transaction_id[:12]}"
                committed = _child(self.root, f"checkpoints/{name}")
                pending.rename(committed)
                _sync_directory(checkpoints)
                checkpoint, _ = self._verify_checkpoint(committed, verify_bytes=False)
                pointer = {
                    "store_id": self._owner["store_id"],
                    "checkpoint_name": name,
                    "step": step,
                    "manifest_sha256": digest,
                }
                atomic_write_json(_child(self.root, "latest.json"), pointer)
                if self.latest(verify_bytes=False) != checkpoint:
                    raise IntegrityError("Latest checkpoint readback differs after commit")
                progress("committed", force=True)
            except BaseException:
                # Incomplete bytes are retained for diagnosis, never advertised
                # as complete. No earlier checkpoint is deleted on this path.
                raise
            # Only a fully committed transaction may trigger retention.
            self._prune(keep_name=checkpoint.path.name)
            return checkpoint

    def _prune(self, *, keep_name: str) -> None:
        self._assert_owner()
        root = _child(self.root, "checkpoints")
        complete = []
        for directory in root.iterdir():
            if (
                directory.is_symlink()
                or not directory.is_dir()
                or not _CHECKPOINT_NAME.fullmatch(directory.name)
            ):
                continue
            try:
                checkpoint, manifest = self._verify_checkpoint(directory, verify_bytes=False)
            except (OSError, ValueError, IntegrityError, StorageError):
                continue
            complete.append((checkpoint.step, manifest.get("created_at_utc", ""), directory.name, directory))
        complete.sort(reverse=True)
        retained = {keep_name}
        for _, _, name, _ in complete:
            if len(retained) >= self.keep:
                break
            retained.add(name)
        for _, _, name, directory in complete:
            if name in retained:
                continue
            self._assert_owner()
            # A changed latest pointer means another transaction has intervened.
            latest = self.latest(verify_bytes=False)
            if latest is None or latest.path.name != keep_name:
                raise StorageError(
                    "Latest pointer changed before retention; older checkpoints were preserved"
                )
            try:
                self._verify_checkpoint(directory)
            except (OSError, ValueError, IntegrityError, StorageError):
                # A corrupt old checkpoint is evidence to inspect, not an
                # automatically deletable retention candidate.
                continue
            if directory.is_symlink() or directory.parent != root:
                raise UnsafePathError("Refusing to remove a checkpoint outside its owned directory")
            shutil.rmtree(directory)
