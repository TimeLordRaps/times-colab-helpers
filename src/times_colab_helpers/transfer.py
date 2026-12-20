"""Copy large files off a streaming mount that fails partway through.

Google Drive mounts can raise transient ``OSError`` in the middle of a file.
Reading again from the same offset usually works, so this copy resumes instead
of starting over.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .artifacts import atomic_write_json, hash_file
from .exceptions import IntegrityError, StorageError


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
    partial file. A partial file is reused only if the source still has the size
    and modification time it had. Mismatched files are renamed, not deleted.
    """
    if attempts < 1 or chunk_bytes < 1:
        raise ValueError("attempts and chunk_bytes must be positive")
    src, dst = Path(source), Path(destination)
    stat = src.stat()
    identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if dst.exists() and dst.stat().st_size == stat.st_size:
        if sha256 is not None and hash_file(dst) == sha256:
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
    open_source = opener or (lambda path: path.open("rb"))
    errors = 0
    part.touch()
    while part.stat().st_size < stat.st_size:
        try:
            with open_source(src) as reader, part.open("ab") as writer:
                reader.seek(part.stat().st_size)
                while True:
                    block = reader.read(chunk_bytes)
                    if not block:
                        break
                    writer.write(block)
                    writer.flush()
            if part.stat().st_size < stat.st_size:
                raise OSError("source ended early")
        except OSError as error:
            errors += 1
            if errors >= attempts:
                raise StorageError(
                    f"gave up on {src.name} after {errors} read errors at byte {part.stat().st_size}"
                ) from error
            sleep(min(60.0, 5.0 * errors))
    if part.stat().st_size != stat.st_size:
        _set_aside(part, "oversize")
        raise IntegrityError(f"{src.name} changed while it was being copied")
    if sha256 is not None and hash_file(part) != sha256:
        _set_aside(part, "corrupt")
        raise IntegrityError(f"{src.name} does not match the expected SHA-256")
    os.replace(part, dst)
    note.unlink(missing_ok=True)
    return CopyReceipt(dst, stat.st_size, errors, False)


def _set_aside(path: Path, reason: str) -> None:
    number = 1
    while (target := path.with_name(f"{path.name}.{reason}-{number}")).exists():
        number += 1
    path.rename(target)
