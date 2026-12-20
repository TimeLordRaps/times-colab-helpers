"""Append-only byte mirrors for full-stage checkpoints on a mounted filesystem.

The mirror is not a distributed lock, authentication mechanism or durability
attestation. One authorized writer and a trusted, independently retained ticket
are required. No remote path is renamed, replaced, or pruned.
"""

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .artifacts import atomic_write_json, canonical_json, hash_file
from .full_stage import _digest, _lock, _ordinary, _require_posix, _syncdir

HEX = re.compile(r"[0-9a-f]{64}\Z")
GEN = re.compile(r"g-([0-9]{9})-[0-9a-f]{32}\Z")
ATT = re.compile(r"attempt-([0-9]{3})\.json\Z")
FILES = ("identity.json", "attempts.json", "receipt.json", "state.bin")
SEAL = "COMPLETE.json"
META_LIMIT = 1024 * 1024


def _dir(path):
    p = Path(path).absolute()
    if any(x.is_symlink() for x in (p, *p.parents)) or not p.is_dir():
        raise ValueError("expected ordinary directory path")
    return p


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _metadata(path):
    with _ordinary(path).open("rb") as f:
        raw = f.read(META_LIMIT + 1)
    if len(raw) > META_LIMIT:
        raise ValueError("oversized mirror metadata")
    return raw


def _json(path):
    raw = _metadata(path)
    obj = json.loads(raw)
    if not isinstance(obj, dict) or canonical_json(obj) != raw:
        raise ValueError("noncanonical mirror metadata")
    return obj


def _write_new(path, raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _copy_new(src, dest, expected):
    count = 0
    digest = hashlib.sha256()
    with _ordinary(src).open("rb") as reader, dest.open("xb") as writer:
        while data := reader.read(1024 * 1024):
            count += len(data)
            if count > expected["size"]:
                raise ValueError("mirror source grew beyond its declared size")
            digest.update(data)
            writer.write(data)
        writer.flush()
        os.fsync(writer.fileno())
    if {"size": count, "sha256": digest.hexdigest()} != expected:
        raise ValueError("copied bytes do not match mirror manifest")


def _entry(path):
    p = _ordinary(path)
    return {"size": p.stat().st_size, "sha256": hash_file(p)}


def _identity(obj, expected):
    if set(obj) != {"record", "sha256"} or obj["sha256"] != expected or _digest(obj["record"]) != expected:
        raise ValueError("run identity mismatch")
    cfg = obj["record"].get("config", {})
    if obj["record"].get("schema") != "times-colab.full-stage.v1":
        raise ValueError("unexpected run identity schema")
    limit, steps = cfg.get("max_attempts"), cfg.get("max_steps")
    if type(limit) is not int or not 1 <= limit <= 20 or type(steps) is not int or not 1 <= steps <= 1000000:
        raise ValueError("invalid identity bounds")
    return limit, steps


def _snapshot(identity, attempts, receipt, state, expected, step):
    limit, steps = _identity(_json(identity), expected)
    count = _json(attempts).get("attempts")
    if type(count) is not int or not 1 <= count <= limit or not 0 <= step <= steps:
        raise ValueError("attempt or checkpoint cursor out of bounds")
    data = _entry(state)
    if data["size"] < 1 or _json(receipt) != {"identity": expected, "step": step, **data}:
        raise ValueError("checkpoint receipt and payload do not match")
    return count, limit, data


@dataclass(frozen=True)
class MirrorTicket:
    generation: str
    identity: str
    step: int
    attempt: int
    seal_sha256: str

    def __post_init__(self):
        m = GEN.fullmatch(self.generation) if isinstance(self.generation, str) else None
        if (
            not m
            or type(self.step) is not int
            or int(m[1]) != self.step
            or not isinstance(self.identity, str)
            or not HEX.fullmatch(self.identity)
            or not isinstance(self.seal_sha256, str)
            or not HEX.fullmatch(self.seal_sha256)
            or type(self.attempt) is not int
            or not 1 <= self.attempt <= 20
        ):
            raise ValueError("invalid mirror ticket")

    def as_dict(self):
        return asdict(self)


class DurableCheckpointMirror:
    """Existing private mount directory, one run identity and one writer only."""

    def __init__(self, root):
        _require_posix()
        self.root = _dir(root)

    def _attempts(self, identity):
        path = _dir(self.root / "attempts")
        members = list(path.iterdir())
        names = [ATT.fullmatch(p.name) for p in members]
        if any(m is None for m in names) or len(members) > 20:
            raise ValueError("unexpected attempt ledger contents")
        nums = sorted(int(m[1]) for m in names)
        if nums != list(range(1, len(nums) + 1)):
            raise ValueError("missing or stale attempt ledger entry")
        for n in nums:
            if _json(path / f"attempt-{n:03}.json") != {"identity": identity, "attempt": n}:
                raise ValueError("corrupt or mixed attempt reservation")
        return len(nums)

    def reserve_attempt(self, identity, number):
        if (
            not isinstance(identity, str)
            or not HEX.fullmatch(identity)
            or type(number) is not int
            or not 1 <= number <= 20
        ):
            raise ValueError("invalid attempt reservation")
        path = self.root / "attempts"
        if number == 1:
            path.mkdir(exist_ok=False)
        if self._attempts(identity) != number - 1:
            raise ValueError("stale writer or inconsistent attempt ledger")
        record = {"identity": identity, "attempt": number}
        p = path / f"attempt-{number:03}.json"
        _write_new(p, canonical_json(record))
        if _json(p) != record:
            raise ValueError("attempt reservation failed readback")
        return number

    def publish(self, local_root, step, identity):
        """Call under the local run lock, after a complete optimizer step save."""
        root = _dir(local_root)
        if root.is_relative_to(self.root) or self.root.is_relative_to(root):
            raise ValueError("local journal and mirror must be disjoint")
        if (
            type(step) is not int
            or not 0 <= step <= 1000000
            or not isinstance(identity, str)
            or not HEX.fullmatch(identity)
        ):
            raise ValueError("invalid checkpoint publication")
        checkpoint = _dir(root / f"step-{step:09}")
        paths = [
            root / "identity.json",
            root / "attempts.json",
            checkpoint / "receipt.json",
            checkpoint / "state.bin",
        ]
        attempts, _, state = _snapshot(*paths, identity, step)
        if self._attempts(identity) != attempts:
            raise ValueError("mirror reservation must match the local attempt")
        entries = {n: (state if n == "state.bin" else _entry(p)) for n, p in zip(FILES, paths)}
        generation = f"g-{step:09}-{uuid.uuid4().hex}"
        folder = self.root / generation
        folder.mkdir(exist_ok=False)
        for name, src in zip(FILES, paths):
            _copy_new(src, folder / name, entries[name])
        if any(_entry(folder / n) != e for n, e in entries.items()):
            raise ValueError("mirror files failed mounted readback")
        if any(_entry(p) != entries[n] for n, p in zip(FILES, paths)):
            raise ValueError("local checkpoint changed during copy")
        mirrored_count, _, _ = _snapshot(*(folder / n for n in FILES), identity, step)
        if mirrored_count != attempts:
            raise ValueError("mirrored attempt snapshot differs")
        seal = {
            "format": "times-colab.mirror.v1",
            "identity": identity,
            "step": step,
            "attempt": attempts,
            "generation": generation,
            "files": entries,
        }
        raw = canonical_json(seal)
        # This is a new file, not a rename/pointer replacement. A partial seal
        # cannot validate against the out-of-band ticket.
        _write_new(folder / SEAL, raw)
        if _metadata(folder / SEAL) != raw:
            raise ValueError("mirror seal failed mounted readback")
        return MirrorTicket(generation, identity, step, attempts, _sha(raw))

    def _select(self, ticket, expected_identity, minimum_step, minimum_attempt):
        if ticket.identity != expected_identity:
            raise ValueError("ticket run identity mismatch")
        if type(minimum_step) is not int or not 0 <= minimum_step <= ticket.step:
            raise ValueError("ticket is below the trusted checkpoint floor")
        if type(minimum_attempt) is not int or not ticket.attempt <= minimum_attempt <= 20:
            raise ValueError("explicit attempt floor must cover this ticket")
        folder = _dir(self.root / ticket.generation)
        raw = _metadata(folder / SEAL)
        if _sha(raw) != ticket.seal_sha256:
            raise ValueError("mirror completion seal hash differs")
        seal = json.loads(raw)
        if canonical_json(seal) != raw or set(seal) != {
            "format",
            "identity",
            "step",
            "attempt",
            "generation",
            "files",
        }:
            raise ValueError("invalid completion seal")
        if {k: seal[k] for k in ("generation", "identity", "step", "attempt")} != {
            k: getattr(ticket, k) for k in ("generation", "identity", "step", "attempt")
        } or seal["format"] != "times-colab.mirror.v1":
            raise ValueError("completion seal belongs to a different generation")
        files = seal["files"]
        if set(files) != set(FILES) or {p.name for p in folder.iterdir()} != set(FILES) | {SEAL}:
            raise ValueError("partial or unexpected generation inventory")
        for n, e in files.items():
            if (
                not isinstance(e, dict)
                or set(e) != {"size", "sha256"}
                or type(e["size"]) is not int
                or e["size"] < 1
                or not isinstance(e["sha256"], str)
                or not HEX.fullmatch(e["sha256"])
                or (n != "state.bin" and e["size"] > META_LIMIT)
            ):
                raise ValueError("invalid file manifest")
        return folder, files, raw

    def restore(self, ticket, local_root, *, expected_identity, minimum_step, minimum_attempt):
        """No deserialization; materialize verified bytes to a new local journal."""
        if not isinstance(ticket, MirrorTicket):
            raise TypeError("supply an explicit verified mirror ticket")
        folder, files, raw = self._select(ticket, expected_identity, minimum_step, minimum_attempt)
        target = Path(local_root).absolute()
        parent = _dir(target.parent)
        if target.is_relative_to(self.root) or self.root.is_relative_to(target):
            raise ValueError("restore target must be on separate local journal storage")
        with _lock(parent):
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            # Check only metadata before copying the opaque payload; validate all
            # copied bytes against the seal and the local journal model afterward.
            limit, _ = _identity(_json(folder / "identity.json"), expected_identity)
            reserved = self._attempts(expected_identity)
            if not minimum_attempt <= reserved <= limit:
                raise ValueError("stale or over-budget attempt ledger")
            staging = Path(tempfile.mkdtemp(prefix=".restore-staging-", dir=parent))
            checkpoint = staging / f"step-{ticket.step:09}"
            checkpoint.mkdir()
            dest = [
                staging / "identity.json",
                staging / "attempts.json",
                checkpoint / "receipt.json",
                checkpoint / "state.bin",
            ]
            for name, p in zip(FILES, dest):
                _copy_new(folder / name, p, files[name])
            if any(_entry(p) != files[n] for n, p in zip(FILES, dest)):
                raise ValueError("restored local bytes failed readback")
            count, _, _ = _snapshot(*dest, expected_identity, ticket.step)
            if (
                count != ticket.attempt
                or _metadata(folder / SEAL) != raw
                or self._attempts(expected_identity) != reserved
            ):
                raise ValueError("generation or attempt ledger changed during restore")
            if count != reserved:
                atomic_write_json(staging / "attempts.json", {"attempts": reserved})
            _syncdir(checkpoint)
            _syncdir(staging)
            # Rename happens only on the required ordinary local POSIX filesystem.
            os.rename(staging, target)
            _syncdir(parent)
        return {"step": ticket.step, "attempts_accounted": reserved, "identity": expected_identity}
