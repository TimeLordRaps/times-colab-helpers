"""Explicit, resumable notebook steps with caller-owned state and artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .artifacts import _root, atomic_write_json, canonical_json


@contextmanager
def _exclusive(directory: Path) -> Iterator[None]:
    path = directory / ".workflow.lock"
    if path.is_symlink():
        raise ValueError("Workflow lock must be an ordinary file")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Another workflow is using this directory") from None
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("Another workflow is using this directory") from None
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class StepContext:
    work_dir: Path
    previous: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class WorkflowResult:
    status: str
    report_path: Path
    results: Mapping[str, Mapping[str, Any]]
    reused: tuple[str, ...] = ()

    @property
    def completed(self) -> bool:
        return self.status == "completed"


@dataclass(frozen=True)
class _Step:
    name: str
    action: Callable[[StepContext], Mapping[str, Any]]
    revision: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    validate: Callable[[Mapping[str, Any]], bool] | None = None


class ColabWorkflow:
    """Run explicitly registered steps in order; construction has no side effects.

    Step revisions and inputs define cache identity. A reusable step must also
    supply a validator that checks its persisted artifacts; otherwise it runs
    again. Results are saved only under the caller's work directory. The class
    never selects models, mounts Drive, trains, or publishes on its own.
    """

    def __init__(self, work_dir: str | os.PathLike[str]) -> None:
        self.work_dir = Path(work_dir).expanduser().absolute()
        self._steps: list[_Step] = []

    def add(
        self,
        name: str,
        action: Callable[[StepContext], Mapping[str, Any]],
        *,
        revision: str,
        inputs: Mapping[str, Any] | None = None,
        validate: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> ColabWorkflow:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("Step name must be a short portable identifier")
        if any(step.name == name for step in self._steps):
            raise ValueError("Step names must be unique")
        if not callable(action) or not isinstance(revision, str) or not revision.strip():
            raise ValueError("Each step needs an action and an explicit revision")
        if validate is not None and not callable(validate):
            raise TypeError("validate must be callable")
        copied = json.loads(canonical_json(dict(inputs or {})))
        self._steps.append(_Step(name, action, revision, copied, validate))
        return self

    def plan(self) -> list[dict[str, Any]]:
        return [
            {"name": step.name, "revision": step.revision, "resumable": step.validate is not None}
            for step in self._steps
        ]

    def run_all(self, *, resume: bool = True) -> WorkflowResult:
        if not self._steps:
            raise ValueError("Register at least one workflow step before running")
        root = _root(self.work_dir, create=True)
        with _exclusive(root):
            return self._run(root, resume)

    def _run(self, root: Path, resume: bool) -> WorkflowResult:
        report_path = root / "workflow_report.json"
        steps_dir = _root(root / "steps", create=True)
        results: dict[str, Mapping[str, Any]] = {}
        reused: list[str] = []
        records: dict[str, Any] = {}
        upstream: list[str] = []
        report = {"schema": "times-colab-helpers.workflow.v1", "status": "running", "steps": records}
        atomic_write_json(report_path, report)
        for step in self._steps:
            identity = hashlib.sha256(
                canonical_json(
                    {
                        "name": step.name,
                        "revision": step.revision,
                        "inputs": step.inputs,
                        "upstream": upstream,
                    }
                )
            ).hexdigest()
            path = steps_dir / (step.name + ".json")
            started = time.monotonic()
            records[step.name] = {"status": "running", "identity": identity}
            atomic_write_json(report_path, report)
            try:
                cached = None
                if resume and step.validate is not None and path.is_file() and not path.is_symlink():
                    try:
                        candidate = json.loads(path.read_text(encoding="utf-8"))
                        result = candidate["result"]
                        digest = hashlib.sha256(canonical_json(result)).hexdigest()
                        if (
                            candidate.get("identity") == identity
                            and candidate.get("status") == "completed"
                            and candidate.get("result_sha256") == digest
                            and isinstance(result, dict)
                            and step.validate(json.loads(canonical_json(result))) is True
                        ):
                            cached = result
                    except (KeyError, ValueError, OSError, TypeError):
                        cached = None
                if cached is None:
                    output = step.action(StepContext(root, json.loads(canonical_json(results))))
                    if not isinstance(output, Mapping):
                        raise TypeError("Workflow step must return a JSON-compatible mapping")
                    result = json.loads(canonical_json(dict(output)))
                    if (
                        step.validate is not None
                        and step.validate(json.loads(canonical_json(result))) is not True
                    ):
                        raise RuntimeError("Step output did not pass its artifact validator")
                    digest = hashlib.sha256(canonical_json(result)).hexdigest()
                    atomic_write_json(
                        path,
                        {
                            "identity": identity,
                            "status": "completed",
                            "result_sha256": digest,
                            "result": result,
                        },
                    )
                else:
                    result = cached
                    digest = hashlib.sha256(canonical_json(result)).hexdigest()
                    reused.append(step.name)
                results[step.name] = result
                upstream.append(hashlib.sha256((identity + digest).encode()).hexdigest())
                records[step.name].update(status="reused" if cached is not None else "completed")
            except BaseException as error:
                records[step.name].update(
                    status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                    error_type=type(error).__name__,
                )
                report["status"] = records[step.name]["status"]
                raise
            finally:
                records[step.name]["elapsed_seconds"] = round(time.monotonic() - started, 6)
                atomic_write_json(report_path, report)
        report["status"] = "completed"
        atomic_write_json(report_path, report)
        return WorkflowResult("completed", report_path, results, tuple(reused))


Workflow = ColabWorkflow
