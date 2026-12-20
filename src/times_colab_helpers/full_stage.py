"""Proposed standard-library full-stage scheduler and checkpoint journal.

Local POSIX semantics only; caller owns serialization and device equivalence.
"""

import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .artifacts import atomic_write_json, canonical_json, hash_file

STEP = re.compile(r"step-[0-9]{9}\Z")


@dataclass(frozen=True)
class FullConfig:
    rows: int
    epochs: int = 1
    accumulation: int = 4
    max_steps: int = 4790
    seed: int = 4319
    checkpoint_every: int = 128
    max_attempts: int = 3
    attempt_seconds: int = 7200

    def __post_init__(self):
        for k, v in asdict(self).items():
            if type(v) is not int or v < 1:
                raise ValueError(f"{k} must be a positive integer")
        if (
            self.accumulation > 32
            or self.epochs > 10
            or self.max_steps > 1000000
            or self.max_attempts > 20
            or self.attempt_seconds > 86400
            or self.checkpoint_every > self.max_steps
        ):
            raise ValueError("invalid full-stage bound")
        if self.max_steps > self.natural_steps:
            raise ValueError("step budget exceeds configured epochs")

    @property
    def per_epoch(self):
        return math.ceil(self.rows / self.accumulation)

    @property
    def natural_steps(self):
        return self.epochs * self.per_epoch

    def batches(self, start=0):
        if not 0 <= start <= self.max_steps:
            raise ValueError("invalid checkpoint cursor")
        for epoch in range(start // self.per_epoch, self.epochs):
            order = list(range(self.rows))
            random.Random((self.seed << 32) + epoch).shuffle(order)
            first = max(0, start - epoch * self.per_epoch)
            for j in range(first, self.per_epoch):
                step = epoch * self.per_epoch + j + 1
                if step > self.max_steps:
                    return
                yield step, order[j * self.accumulation : (j + 1) * self.accumulation]


def optimizer_layout(named_parameters, param_groups):
    """Bind optimizer group order to unique names, not merely tensor shapes."""
    ids = {id(p): n for n, p in named_parameters.items()}
    if len(ids) != len(named_parameters):
        raise ValueError("optimizer parameter aliases are ambiguous")
    bound = []
    seen = []
    for group in param_groups:
        try:
            names = [ids[id(p)] for p in group["params"]]
        except KeyError as exc:
            raise ValueError("optimizer group contains an unknown parameter") from exc
        if not names:
            raise ValueError("optimizer group cannot be empty")
        seen.extend(names)
        options = {k: v for k, v in group.items() if k != "params"}
        bound.append({"ordered_names": names, "options": json.loads(canonical_json(options))})
    if not seen or len(seen) != len(set(seen)) or set(seen) != set(named_parameters):
        raise ValueError("optimizer parameter coverage/order cannot be verified")
    return bound


def verify_optimizer_layout(expected, observed):
    if canonical_json(expected) != canonical_json(observed):
        raise ValueError("optimizer parameter order or group options differ")


def verify_serialized_optimizer_groups(layout, saved_groups):
    """Check the stock optimizer state_dict positional binding convention."""
    if len(layout) != len(saved_groups):
        raise ValueError("optimizer checkpoint group count differs")
    offset = 0
    for live, saved in zip(layout, saved_groups):
        size = len(live["ordered_names"])
        expected = list(range(offset, offset + size))
        if saved["params"] != expected or canonical_json(
            {k: v for k, v in saved.items() if k != "params"}
        ) != canonical_json(live["options"]):
            raise ValueError("optimizer checkpoint parameter IDs/order or group options differ")
        offset += size


def _syncdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ordinary(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected ordinary file: {path.name}")
    return path


def _read(path):
    return json.loads(_ordinary(path).read_text(encoding="utf-8"))


def _require_posix():
    if os.name != "posix" or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise NotImplementedError("full-stage checkpoints require ordinary local POSIX storage")


@contextmanager
def _lock(root):
    _require_posix()
    import fcntl

    fd = os.open(root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("full-stage run already has a writer") from exc
        yield
    finally:
        os.close(fd)


def _digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _checkpoint(root, identity, step, save):
    dest = root / f"step-{step:09d}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    tmp = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    payload = tmp / "state.bin"
    save(payload)
    with _ordinary(payload).open("rb") as f:
        os.fsync(f.fileno())
    if not payload.stat().st_size:
        raise ValueError("empty checkpoint state")
    atomic_write_json(
        tmp / "receipt.json",
        {"identity": identity, "step": step, "size": payload.stat().st_size, "sha256": hash_file(payload)},
    )
    _syncdir(tmp)
    os.rename(tmp, dest)
    _syncdir(root)


def _latest(root, identity, max_steps):
    dirs = sorted(p for p in root.iterdir() if STEP.fullmatch(p.name))
    if not dirs:
        raise ValueError("no committed checkpoint; do not reuse this output root")
    d = dirs[-1]
    if d.is_symlink() or not d.is_dir():
        raise ValueError("invalid checkpoint directory")
    step = int(d.name[5:])
    state = _ordinary(d / "state.bin")
    receipt = _read(d / "receipt.json")
    if step > max_steps or receipt != {
        "identity": identity,
        "step": step,
        "size": state.stat().st_size,
        "sha256": hash_file(state),
    }:
        raise ValueError("checkpoint identity or payload integrity mismatch")
    return step, state


def _identity_record(config, identity_fields, *, mirrored):
    if type(mirrored) is not bool or not isinstance(identity_fields, dict):
        raise TypeError("supply an explicit mirror mode and a JSON identity mapping")
    record = {"schema": "times-colab.full-stage.v1", "config": asdict(config), "inputs": identity_fields}
    if mirrored:
        record["checkpoint_mirror"] = "sealed-mirror-v1"
    return json.loads(json.dumps(record, allow_nan=False))


def full_stage_identity(config, identity_fields, *, mirrored=False):
    """Derive an expected run identity independently of any recovery ticket."""
    return _digest(_identity_record(config, identity_fields, mirrored=mirrored))


def run_full(
    root,
    config,
    identity_fields,
    *,
    resume,
    initialize,
    update,
    save,
    load,
    finish,
    clock=time.monotonic,
    mirror=None,
    announce=None,
    announce_attempt=None,
):
    """Run explicit fresh/resume lifecycle. Callbacks never receive other runs' data."""
    _require_posix()
    root = Path(root).absolute()
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("run path cannot traverse a symlink")
    if type(resume) is not bool:
        raise TypeError("resume must be explicit")
    record = _identity_record(config, identity_fields, mirrored=mirror is not None)
    if mirror is not None and not callable(announce):
        raise ValueError("mirror requires a ticket sink")
    identity = _digest(record)
    if not resume:
        root.mkdir(mode=0o700, exist_ok=False)
        _syncdir(root.parent)
    if not root.is_dir():
        raise ValueError("resume requires an existing run")
    with _lock(root):
        idpath = root / "identity.json"
        if resume:
            if _read(idpath) != {"record": record, "sha256": identity}:
                raise ValueError("full-stage run identity mismatch")
            complete = root / "complete.json"
            if complete.exists() or complete.is_symlink():
                raise ValueError("full-stage already complete; refusing replay")
            step, state = _latest(root, identity, config.max_steps)
        else:
            atomic_write_json(idpath, {"record": record, "sha256": identity})
            step, state = 0, None
        attempts_path = root / "attempts.json"
        if resume:
            n = _read(attempts_path)["attempts"]
            if type(n) is not int or n < 1:
                raise ValueError("invalid attempt counter")
        else:
            n = 0
        if n >= config.max_attempts:
            raise RuntimeError("restart attempt budget exhausted")
        if mirror is not None:
            mirror.reserve_attempt(identity, n + 1)
            if announce_attempt is not None:
                announce_attempt({"identity": identity, "reserved_attempt": n + 1})
        atomic_write_json(attempts_path, {"attempts": n + 1})
        deadline = clock() + config.attempt_seconds

        def publish(completed_step):
            if mirror is not None:
                announce(mirror.publish(root, completed_step, identity))

        def commit(completed_step):
            _checkpoint(root, identity, completed_step, save)
            publish(completed_step)

        if resume:
            load(state, step)
            publish(step)
        else:
            initialize()
            commit(0)
        committed = step
        for next_step, indices in config.batches(step):
            if clock() >= deadline:
                if step != committed:
                    commit(step)
                return {"status": "budget_stop", "step": step, "attempt": n + 1}
            update(indices)
            step = next_step
            if step % config.checkpoint_every == 0 or step == config.max_steps:
                commit(step)
                committed = step
        if clock() >= deadline:
            return {"status": "budget_stop", "step": step, "attempt": n + 1}
        result = finish(root, step)
        receipt = {
            "status": "complete",
            "step": step,
            "attempt": n + 1,
            "identity": identity,
            "result": result,
        }
        atomic_write_json(root / "complete.json", receipt)
        return receipt
