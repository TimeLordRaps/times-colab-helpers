"""Share one GPU politely and stay inside a time budget across notebook sessions.

Nothing here reserves a GPU, loads CUDA or stops another process. Waiting only
observes, and the budget is written to disk only when you ask.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json
from .exceptions import GPUBusyError
from .runtime import hardware_info


def wait_for_gpu(
    min_free_bytes: int,
    *,
    timeout: float = 0.0,
    poll: float = 60.0,
    index: int = 0,
    probe: Callable[[], Mapping[str, Any]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Return GPU ``index`` once it has ``min_free_bytes`` free, or raise.

    With the default ``timeout=0`` it checks once. A missing GPU raises at once,
    because waiting cannot create one.
    """
    if min_free_bytes < 0 or timeout < 0 or poll <= 0 or index < 0:
        raise ValueError("need min_free_bytes >= 0, timeout >= 0, poll > 0 and index >= 0")
    read = probe or (lambda: hardware_info(include_gpu=True)["gpu"])
    deadline = clock() + timeout
    while True:
        state = read()
        status = state.get("status")
        if status == "nvidia_smi_unavailable":
            raise GPUBusyError("no NVIDIA GPU is visible to this process")
        devices = state.get("devices") or []
        if status == "observed" and index < len(devices):
            device = dict(devices[index])
            if device["free_bytes"] >= min_free_bytes:
                return device
            reason = (
                f"GPU {index} has {device['free_bytes'] / 2**30:.1f} GiB free, "
                f"needs {min_free_bytes / 2**30:.1f} GiB"
            )
        else:
            reason = f"GPU {index} could not be read (status {status})"
        remaining = deadline - clock()
        if remaining <= 0:
            raise GPUBusyError(reason)
        sleep(min(poll, remaining))


class TimeBudget:
    """A cap on running time that survives disconnects.

    Time counts only while an instance is alive and is persisted by
    :meth:`save`; call it after each unit of work. Time between the last save and
    a crash is not counted.
    """

    def __init__(
        self, path: str | Path, cap_seconds: float, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if not math.isfinite(cap_seconds) or cap_seconds <= 0:
            raise ValueError("cap_seconds must be a finite positive number")
        self.path = Path(path)
        self.cap_seconds = float(cap_seconds)
        self._clock = clock
        self._started = clock()
        self._previous = 0.0
        if self.path.exists():
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            used = stored.get("used_seconds")
            if not isinstance(used, (int, float)) or not math.isfinite(used) or used < 0:
                raise ValueError(f"unreadable time budget file: {self.path}")
            self._previous = float(used)

    def used(self) -> float:
        return self._previous + self._clock() - self._started

    def remaining(self) -> float:
        return max(0.0, self.cap_seconds - self.used())

    def fits(self, seconds: float, *, margin: float = 1.1) -> bool:
        """Whether work estimated at ``seconds`` still fits, with headroom."""
        return seconds * margin <= self.remaining()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.path, {"used_seconds": self.used(), "cap_seconds": self.cap_seconds})
