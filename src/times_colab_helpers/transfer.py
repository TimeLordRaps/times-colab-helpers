"""Copy large files off a streaming mount that fails partway through.

Google Drive mounts can raise transient ``OSError`` in the middle of a file.
Reading again from the same offset usually works, so this copy resumes instead
of starting over.
"""

from __future__ import annotations

import errno
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .artifacts import atomic_write_json, hash_file
from .exceptions import CapacityError, IntegrityError, StorageError

_OUT_OF_SPACE = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_OVERLAP = 64 * 1024


@dataclass(frozen=True)
class CopyReceipt:
    path: Path
    bytes: int
    read_errors: int
    reused: bool


def resumable_copy(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    sha256: str | None = None,
    attempts: int = 20,
    chunk_bytes: int = 1 << 20,
    sleep: Callable[[float], None] = time.sleep,
    opener: Callable[[Path], BinaryIO] | None = None,
) -> CopyReceipt:
    """Copy ``source`` to ``destination``, resuming after transient read errors.

    Bytes collect in ``<destination>.part`` and are renamed into place only when
    complete (and matching ``sha256`` if given), so ``destination`` is never a
    partial file; an existing one is replaced at that point. ``attempts`` counts
    consecutive failures that made no progress.

    A partial file is reused only for the same source path, size and modification
    time, and only if its last bytes still match the source. A partial that fails
    these checks is renamed, not deleted. Only ``sha256`` proves the content.
    """
    if attempts < 1 or chunk_bytes < 1:
        raise ValueError("attempts and chunk_bytes must be positive")
    src, dst = Path(source), Path(destination)
    stat = src.stat()
    identity = {"source": str(src.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if sha256 is not None and dst.exists() and dst.stat().st_size == stat.st_size:
        if hash_file(dst) == sha256:
            return CopyReceipt(dst, stat.st_size, 0, True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    note = dst.with_name(dst.name + ".part.json")
    if part.exists():
        try:
            previous: Any = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
        if previous != identity or part.stat().st_size > stat.st_size:
            _set_aside(part, "stale")
    atomic_write_json(note, identity)
    part.touch()
    open_source = opener or (lambda path: path.open("rb"))
    errors = stalled = 0
    check_overlap = part.stat().st_size > 0
    while check_overlap or part.stat().st_size < stat.st_size:
        before = part.stat().st_size
        try:
            with open_source(src) as reader:
                if check_overlap:
                    if not _tail_matches(reader, part):
                        _set_aside(part, "stale")
                        part.touch()
                    check_overlap = False
                reader.seek(part.stat().st_size)
                _append(reader, part, chunk_bytes)
            if part.stat().st_size < stat.st_size:
                raise OSError("source ended early")
        except OSError as error:
            if error.errno in _OUT_OF_SPACE:
                raise CapacityError(f"no space left while copying {src.name} to {dst.parent}") from error
            errors += 1
            stalled = 1 if part.stat().st_size > before else stalled + 1
            if stalled >= attempts:
                raise StorageError(
                    f"gave up on {src.name} after {stalled} failures without progress "
                    f"at byte {part.stat().st_size}"
                ) from error
            sleep(min(60.0, 5.0 * stalled))
    after = src.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns) or (
        part.stat().st_size != stat.st_size
    ):
        _set_aside(part, "changed")
        raise IntegrityError(f"{src.name} changed while it was being copied")
    if sha256 is not None and hash_file(part) != sha256:
        _set_aside(part, "corrupt")
        raise IntegrityError(f"{src.name} does not match the expected SHA-256")
    os.replace(part, dst)
    note.unlink(missing_ok=True)
    return CopyReceipt(dst, stat.st_size, errors, False)


def _append(reader: BinaryIO, part: Path, chunk_bytes: int) -> None:
    with part.open("ab") as writer:
        while block := reader.read(chunk_bytes):
            writer.write(block)
            writer.flush()


def _tail_matches(reader: BinaryIO, part: Path) -> bool:
    """Whether the end of the partial file equals the source at the same offset."""
    size = part.stat().st_size
    length = min(size, _OVERLAP)
    with part.open("rb") as handle:
        handle.seek(size - length)
        ours = handle.read(length)
    reader.seek(size - length)
    theirs = b""
    while len(theirs) < length:
        block = reader.read(length - len(theirs))
        if not block:
            break
        theirs += block
    return ours == theirs


def _set_aside(path: Path, reason: str) -> None:
    number = 1
    while (target := path.with_name(f"{path.name}.{reason}-{number}")).exists():
        number += 1
    path.rename(target)
