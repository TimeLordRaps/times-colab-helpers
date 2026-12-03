"""Explicit access to verified scientific workflows kept outside the public wheel.

A separate interpreter keeps supplied top-level modules and runtime patches
out of the importing notebook. The profile owns its model, data, hardware and
access requirements. Constructing this adapter performs no I/O.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, materialize_tree, verify_manifest
from .exceptions import IntegrityError
from .runtime import run_command


class ScientificWorkflow:
    """Materialize and explicitly run an independently supplied workflow profile.

    ``configure(hardware=...)`` is an offline configuration check. Hardware
    supplied there is an input, not evidence of an actual accelerator. ``run``
    requires the supplied profile dependencies and access already prepared.
    Any real hardware probing is the responsibility of the supplied driver.

    Profiles are trusted Python source, not an untrusted plugin sandbox. A file
    manifest detects changed bytes; it does not authenticate a profile author.
    """

    def __init__(
        self,
        profile_dir: str | os.PathLike[str],
        work_dir: str | os.PathLike[str],
        *,
        python: str | os.PathLike[str] | None = None,
    ) -> None:
        self.profile_dir = Path(profile_dir).expanduser().absolute()
        self.work_dir = Path(work_dir).expanduser().absolute()
        self.python = python

    def _profile(self) -> tuple[dict[str, Any], bytes]:
        path = self.profile_dir / "manifest.json"
        if path.is_symlink() or not path.is_file():
            raise IntegrityError(f"A verified scientific profile manifest is required: {path}")
        if path.stat().st_size > 4 * 1024 * 1024:
            raise IntegrityError("Scientific profile manifest is oversized")
        raw = path.read_bytes()
        value = json.loads(raw)
        if (
            not isinstance(value, dict)
            or value.get("schema") != "times-colab-helpers.scientific-profile-manifest.v1"
        ):
            raise IntegrityError("Unrecognized scientific profile manifest")
        required = {"driver.py", "config.json", "requirements-runtime.txt"}
        if not required <= set(value.get("files", {})):
            raise IntegrityError("Scientific profile is missing its driver, config, or requirements")
        verify_manifest(self.profile_dir, value, exact=True, excluded=("manifest.json",))
        return value, raw

    def prepare(self) -> Path:
        """Verify and copy readable profile files, without installing or running them.

        Repeated calls reuse identical bytes. A changed existing destination is
        an integrity error, never silently overwritten. Returns the exact profile
        directory used by subsequent child processes.
        """
        manifest, raw = self._profile()
        digest = hashlib.sha256(raw).hexdigest()
        destination = self.work_dir / "profiles" / digest
        materialize_tree(self.profile_dir, destination, manifest)
        path = destination / "manifest.json"
        if path.is_symlink() or (path.exists() and path.read_bytes() != raw):
            raise IntegrityError("Materialized scientific profile manifest differs")
        try:
            with path.open("xb") as stream:
                stream.write(raw)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != raw:
                raise IntegrityError("Concurrent scientific profile manifest differs") from None
        verify_manifest(destination, manifest, exact=True, excluded=("manifest.json",))
        return destination

    def _executable(self) -> str:
        if self.python is None:
            return sys.executable
        supplied = os.fspath(self.python)
        located = shutil.which(supplied) if not Path(supplied).is_absolute() else supplied
        if not located:
            raise FileNotFoundError(f"Python executable was not found: {supplied}")
        # Keep a virtual environment's interpreter symlink rather than resolving
        # it to the host interpreter and accidentally leaving that environment.
        return str(Path(located).absolute())

    def _invoke(
        self,
        operation: str,
        *,
        hardware: Mapping[str, Any] | None = None,
        phase: str | None = None,
        resume: bool | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if hardware is not None and not isinstance(hardware, Mapping):
            raise TypeError("hardware must be a mapping or None")
        prepared = self.prepare()
        stamp = uuid.uuid4().hex
        invocation = self.work_dir / "invocations" / stamp
        request = {
            "schema": "times-colab-helpers.scientific-request.v1",
            "operation": operation,
            "phase": phase,
            "resume": resume,
            "hardware": dict(hardware) if hardware is not None else None,
            "work_dir": str(self.work_dir),
            "session_id": stamp,
            "session_started_at_unix": time.time(),
            "response": str(invocation / "response.json"),
        }
        request_path = atomic_write_json(invocation / "request.json", request)
        run_command(
            [self._executable(), "-B", str(prepared / "driver.py"), str(request_path)],
            cwd=prepared / "source",
            env={
                "PYTHONPATH": str(prepared / "source"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "USE_HUB_KERNELS": "0",
            },
            log_path=invocation / "operation.log",
            timeout=timeout,
        )
        response_path = invocation / "response.json"
        if response_path.is_symlink() or not response_path.is_file():
            raise RuntimeError("Scientific child exited without its structured response")
        response = json.loads(response_path.read_text(encoding="utf-8"))
        if (
            not isinstance(response, dict)
            or response.get("operation") != operation
            or response.get("ok") is not True
        ):
            raise RuntimeError("Scientific child returned an unsuccessful or mismatched response")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Scientific child result must be a JSON object")
        return result

    def configure(
        self, *, hardware: Mapping[str, Any] | None = None, timeout: float | None = 120
    ) -> dict[str, Any]:
        """Ask the supplied driver to verify configuration in a child process.

        The driver controls configuration semantics. A supplied hardware mapping
        is an input, not independent evidence of device capacity.
        """
        return self._invoke("configure", hardware=hardware, timeout=timeout)

    @staticmethod
    def _require_setup(setup_acknowledged: bool, resume: bool) -> None:
        if type(resume) is not bool:
            raise TypeError("resume must be Boolean")
        if setup_acknowledged is not True:
            raise RuntimeError(
                "Prepare the supplied profile's runtime requirements and access before starting; "
                "then set setup_acknowledged=True."
            )

    def run(
        self,
        *,
        hardware: Mapping[str, Any] | None = None,
        setup_acknowledged: bool = False,
        resume: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute the supplied driver with an explicit resume request.

        The caller-chosen driver owns its actions and resume policy. This adapter
        provides source verification, process isolation and response checking;
        it does not add model, cloud, checkpoint or publication destinations.
        """
        self._require_setup(setup_acknowledged, resume)
        return self._invoke("run", hardware=hardware, resume=resume, timeout=timeout)

    def run_phase(
        self,
        phase: str,
        *,
        hardware: Mapping[str, Any] | None = None,
        setup_acknowledged: bool = False,
        resume: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute one named phase; its result is not whole-workflow completion."""
        self._require_setup(setup_acknowledged, resume)
        if not isinstance(phase, str) or not phase or not all(c.isalnum() or c in "_-" for c in phase):
            raise ValueError("phase must be a portable driver phase identifier")
        return self._invoke("phase", hardware=hardware, phase=phase, resume=resume, timeout=timeout)
