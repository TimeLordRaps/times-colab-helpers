"""Portable JSONL datasets, content fingerprints, and deterministic held-out splits."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .artifacts import _root, canonical_json


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid JSON at dataset line {number}") from None
            if not isinstance(value, dict):
                raise ValueError(f"Dataset line {number} is not an object")
            canonical_json(value)
            rows.append(value)
    return rows


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    target = Path(path).expanduser().absolute()
    _root(target.parent, create=True)
    if target.is_symlink():
        raise ValueError("Dataset output must not be a symbolic link")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for row in rows:
                if not isinstance(row, Mapping):
                    raise TypeError("Dataset rows must be mappings")
                stream.write(canonical_json(dict(row)))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def dataset_fingerprint(rows: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        encoded = canonical_json(dict(row))
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def split_dataset(
    rows: Iterable[Mapping[str, Any]], *, holdout_fraction: float = 0.2, seed: int = 0, id_key: str = "id"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by unique row identity, rejecting duplicates instead of leaking them across sets.

    This cannot identify semantic duplicates with different IDs. Perform any
    domain-specific deduplication before splitting and freeze held-out rows.
    """
    if (
        isinstance(holdout_fraction, bool)
        or not isinstance(holdout_fraction, (int, float))
        or not math.isfinite(holdout_fraction)
        or not 0 < holdout_fraction < 1
    ):
        raise ValueError("holdout_fraction must be strictly between zero and one")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    values = [json.loads(canonical_json(dict(row))) for row in rows]
    if len(values) < 2:
        raise ValueError("At least two rows are required")
    ids = []
    for row in values:
        value = row.get(id_key)
        if isinstance(value, bool) or not isinstance(value, (str, int)) or str(value) == "":
            raise ValueError("Each row must have a nonempty string or integer identity")
        ids.append((type(value).__name__, value))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate row identities must be resolved before splitting")
    order = sorted(
        range(len(values)),
        key=lambda index: hashlib.sha256(canonical_json([seed, *ids[index]])).digest(),
    )
    count = min(len(values) - 1, max(1, round(len(values) * holdout_fraction)))
    holdout = set(order[:count])
    return (
        [row for index, row in enumerate(values) if index not in holdout],
        [row for index, row in enumerate(values) if index in holdout],
    )
