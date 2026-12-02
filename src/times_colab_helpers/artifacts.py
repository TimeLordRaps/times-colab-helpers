"""Readable manifests, streamed hashing, and atomic artifact materialization.

This module performs no downloads and does not execute source files. A manifest
describes bytes; it is not by itself proof of an artifact author's identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .exceptions import IntegrityError, UnsafePathError

MANIFEST_SCHEMA = "times-colab-helpers.manifest.v1"
_BLOCK_SIZE = 8 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _relative_name(name: str) -> str:
    """Validate a portable manifest name without normalizing away unsafe parts."""
    if (
        not isinstance(name, str)
        or not name
        or name.startswith("/")
        or any(part in ("", ".", "..") for part in name.split("/"))
        or any(character in name for character in '\\\x00:<>"|?*')
        or any(ord(character) < 32 for character in name)
        or PurePosixPath(name).is_absolute()
    ):
        raise UnsafePathError(f"Unsafe artifact path: {name!r}")
    return name


def _root(path: str | os.PathLike[str], *, create: bool = False) -> Path:
    path = Path(path).absolute()
    if path.is_symlink():
        raise UnsafePathError(f"Artifact root is a symbolic link: {path}")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise IntegrityError(f"Artifact root is not a directory: {path}")
    return path


def _child(root: Path, name: str) -> Path:
    name = _relative_name(name)
    target = root
    for component in name.split("/"):
        target = target / component
        if target.is_symlink():
            raise UnsafePathError(f"Artifact path contains a symbolic link: {name}")
    if not target.resolve().is_relative_to(root.resolve()):
        raise UnsafePathError(f"Artifact path escapes its root: {name}")
    return target


def _sync_directory(directory: Path) -> None:
    """Best-effort directory fsync; not supported by every mounted filesystem."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        # Some Drive/FUSE mounts reject directory fsync. File readback remains
        # available, but this must not be called remote durability attestation.
        pass


def canonical_json(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON, rejecting NaN and Infinity."""
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def hash_file(path: str | os.PathLike[str], *, chunk_size: int = _BLOCK_SIZE) -> str:
    """Stream a regular file through SHA-256; symbolic links are rejected."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    path = Path(path)
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise UnsafePathError(f"Expected an ordinary file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> Path:
    """Replace one JSON file atomically, fsync it, then verify its exact bytes.

    The temporary file lives beside the destination. Existing destination
    symlinks are rejected rather than replaced or followed.
    """
    path = Path(path).absolute()
    if path.is_symlink():
        raise UnsafePathError(f"JSON destination is a symbolic link: {path}")
    for ancestor in path.parents:
        if ancestor.is_symlink():
            raise UnsafePathError(f"JSON destination has a symbolic-link parent: {ancestor}")
    body = canonical_json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_symlink():
            raise UnsafePathError(f"JSON destination became a symbolic link: {path}")
        os.replace(temporary, path)
        _sync_directory(path.parent)
        if path.read_bytes() != body:
            raise IntegrityError(f"JSON readback differs: {path}")
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _file_names(root: Path, excluded: frozenset[str] = frozenset()) -> set[str]:
    names: set[str] = set()
    for directory, directories, files in os.walk(root, followlinks=False):
        for name in directories + files:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            _child(root, relative)
            mode = path.stat().st_mode
            if stat.S_ISREG(mode):
                if relative not in excluded:
                    names.add(relative)
            elif not stat.S_ISDIR(mode):
                raise UnsafePathError(f"Artifact contains a non-regular file: {relative}")
    return names


def build_manifest(root: str | os.PathLike[str], *, excluded: tuple[str, ...] = ()) -> dict[str, Any]:
    """Inventory every regular file under ``root`` using relative paths."""
    root = _root(root)
    omitted = frozenset(_relative_name(name) for name in excluded)
    files: dict[str, dict[str, Any]] = {}
    for name in sorted(_file_names(root, omitted)):
        path = _child(root, name)
        before = path.stat()
        digest = hash_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise IntegrityError(f"File changed while hashing: {name}")
        files[name] = {"size": after.st_size, "sha256": digest}
    return {"schema": MANIFEST_SCHEMA, "files": files}


def _manifest_files(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(manifest, Mapping):
        raise IntegrityError("Manifest must be a mapping")
    candidate = manifest.get("files")
    records = (
        candidate
        if isinstance(candidate, Mapping) and not {"size", "sha256"}.issubset(candidate)
        else manifest
    )
    if not isinstance(records, Mapping):
        raise IntegrityError("Manifest files must be a mapping")
    result = {}
    for name, record in records.items():
        _relative_name(name)
        if not isinstance(record, Mapping):
            raise IntegrityError(f"Invalid manifest entry: {name}")
        size, digest = record.get("size"), record.get("sha256")
        if type(size) is not int or size < 0 or not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise IntegrityError(f"Invalid file size or SHA-256: {name}")
        result[name] = {"size": size, "sha256": digest}
    # A file cannot also be a directory containing another file.
    for name in result:
        if any(parent.as_posix() in result for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise IntegrityError(f"Manifest has a file/directory collision: {name}")
    return result


def verify_manifest(
    root: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    exact: bool = True,
    excluded: tuple[str, ...] = (),
) -> dict[str, dict[str, Any]]:
    """Verify declared file paths, sizes, and SHA-256 values.

    ``exact=True`` also rejects undeclared files. ``excluded`` may name explicit
    sidecar files such as the manifest itself; it never disables link checks.
    The returned value is the validated file-entry mapping.
    """
    root = _root(root)
    files = _manifest_files(manifest)
    omitted = frozenset(_relative_name(name) for name in excluded)
    if omitted & files.keys():
        raise IntegrityError("A declared file cannot also be excluded")
    actual = _file_names(root, omitted)
    missing = files.keys() - actual
    extra = actual - files.keys()
    if missing or (exact and extra):
        raise IntegrityError(
            f"Artifact inventory differs: missing={sorted(missing)}, extra={sorted(extra) if exact else []}"
        )
    for name, record in files.items():
        path = _child(root, name)
        if path.stat().st_size != record["size"] or hash_file(path) != record["sha256"]:
            raise IntegrityError(f"Artifact bytes differ: {name}")
    return files


def materialize_tree(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    manifest: Mapping[str, Any],
) -> Path:
    """Copy declared bytes without replacing a differing destination file.

    Source verification precedes any destination writes. Each file is copied to
    a sibling temporary file, read back, then installed using an exclusive hard
    link when supported. Filesystems without hard-link support use exclusive
    creation and a final byte verification. An interrupted copy remains a
    mismatch on the next call and is never silently accepted.
    """
    source = _root(source)
    files = verify_manifest(source, manifest, exact=False)
    destination = _root(destination, create=True)
    if source.resolve() == destination.resolve():
        return destination
    # Fail before installing anything if existing declared files differ.
    for name, record in files.items():
        target = _child(destination, name)
        if target.exists() and (
            not target.is_file()
            or target.stat().st_size != record["size"]
            or hash_file(target) != record["sha256"]
        ):
            raise IntegrityError(f"Existing immutable destination differs: {name}")
    for name, record in files.items():
        target = _child(destination, name)
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        _child(destination, name)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".pending", dir=target.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as output, _child(source, name).open("rb") as input_stream:
                for block in iter(lambda: input_stream.read(_BLOCK_SIZE), b""):
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
            if temporary.stat().st_size != record["size"] or hash_file(temporary) != record["sha256"]:
                raise IntegrityError(f"Copied artifact readback differs: {name}")
            _child(destination, name)
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
            except OSError:
                # Drive/FUSE may not implement hard links. Exclusive creation
                # still guarantees that another file is never overwritten.
                try:
                    with target.open("xb") as output, temporary.open("rb") as input_stream:
                        for block in iter(lambda: input_stream.read(_BLOCK_SIZE), b""):
                            output.write(block)
                        output.flush()
                        os.fsync(output.fileno())
                except FileExistsError:
                    pass
            if (
                target.is_symlink()
                or not target.is_file()
                or target.stat().st_size != record["size"]
                or hash_file(target) != record["sha256"]
            ):
                raise IntegrityError(f"Installed artifact differs: {name}")
            _sync_directory(target.parent)
        finally:
            temporary.unlink(missing_ok=True)
    # The destination may hold independently owned runtime directories, such as
    # a virtual environment with interpreter symlinks. Recheck every declared
    # installed path without traversing unrelated destination contents.
    for name, record in files.items():
        target = _child(destination, name)
        if (
            not target.is_file()
            or target.stat().st_size != record["size"]
            or hash_file(target) != record["sha256"]
        ):
            raise IntegrityError(f"Installed artifact differs: {name}")
    return destination
