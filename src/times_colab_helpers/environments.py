"""Explicit, verified virtual environments without an ensurepip dependency.

The host's pip manages the exact checked environment through its supported
``--python`` interface. Imports never install anything. Network access occurs
only when an explicit create/install operation needs an uncached package;
``create(pip_wheel=...)`` can bootstrap entirely from a local pip wheel.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .artifacts import atomic_write_json, hash_file
from .exceptions import ColabHelpersError, CommandError, UnsafePathError
from .runtime import CommandResult, ProgressEvent, run_command, sanitize_text

_OWNER_SCHEMA = "times-colab-helpers.environment-owner.v1"
_RECEIPT_SCHEMA = "times-colab-helpers.environment.v1"
_PIP_NETWORK_KEYS = {"PIP_CERT", "PIP_CLIENT_CERT", "PIP_PROXY", "PIP_CACHE_DIR"}
_PYTHON_TARGET_KEYS = {"PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "PYTHONSTARTUP"}

_HOST_PROBE = """
import importlib.metadata, json, pip, sys
from pathlib import Path
state={'prefix':sys.prefix,'base_prefix':sys.base_prefix,
 'python_version':sys.version.split()[0],'executable':sys.executable,
 'pip_version':importlib.metadata.version('pip'),'pip_path':pip.__file__}
Path(sys.argv[1]).write_text(json.dumps(state,sort_keys=True)+'\\n',encoding='utf-8')
print('Host interpreter probe complete.')
"""

_ENVIRONMENT_PROBE = """
import importlib.metadata, json, subprocess, sys, sysconfig
from pathlib import Path
root=Path(sys.argv[1]).resolve()
paths={key:sysconfig.get_path(key) for key in ('purelib','platlib','scripts')}
cfg=root/'pyvenv.cfg'
settings=dict((k.strip().lower(),v.strip().lower()) for k,v in
 (line.split('=',1) for line in cfg.read_text().splitlines() if '=' in line))
isolated=(Path(sys.prefix).resolve()==root and Path(sys.base_prefix).resolve()!=root
 and settings.get('include-system-site-packages')=='false'
 and all(Path(value).resolve().is_relative_to(root) for value in paths.values()))
state={'prefix':sys.prefix,'base_prefix':sys.base_prefix,'python_version':sys.version.split()[0],
 'executable':sys.executable,'paths':paths,'isolated':isolated,'pip_ready':False,
 'system_site_packages':settings.get('include-system-site-packages')}
if isolated:
 try:
  import pip
  distribution=importlib.metadata.distribution('pip')
  state.update(pip_version=pip.__version__,pip_distribution_version=distribution.version,
   pip_path=pip.__file__,pip_record_present=distribution.read_text('RECORD') is not None)
  state['pip_owned_by_environment']=Path(pip.__file__).resolve().is_relative_to(root)
  check=subprocess.run([sys.executable,'-I','-m','pip','--version'],capture_output=True,text=True,timeout=20)
  state['pip_exit_code']=check.returncode
  state['pip_ready']=(state['pip_owned_by_environment'] and check.returncode==0
   and state['pip_record_present'] and pip.__version__==distribution.version)
  if not state['pip_ready']:state['pip_error']=check.stderr[-2000:]
 except (Exception,SystemExit) as error:state['pip_error_type']=type(error).__name__
 try:
  state['packages']={str(d.metadata['Name']):d.version for d in importlib.metadata.distributions() if d.metadata.get('Name')}
 except Exception as error:state['package_inventory_error']=type(error).__name__
Path(sys.argv[2]).write_text(json.dumps(state,sort_keys=True)+'\\n',encoding='utf-8')
print('Environment interpreter probe complete; isolated='+str(isolated)+', pip_ready='+str(state['pip_ready']))
raise SystemExit(0 if isolated else 3)
"""


class EnvironmentSetupError(ColabHelpersError):
    """Environment isolation or its package installer could not be established."""


def installation_environment(values: Mapping[str, str] | None = None) -> dict[str, str | None]:
    """Return overrides for ``run_command`` that remove inherited targets.

    ``run_command`` merges overrides, so removed variables must explicitly map
    to ``None``. Proxy, certificate, and cache settings are preserved. All other
    inherited pip settings are removed; package indexes are selected explicitly
    by the operation or use pip's ordinary default.
    """
    values = os.environ if values is None else values
    overrides: dict[str, str | None] = {}
    for key, value in values.items():
        if key in _PYTHON_TARGET_KEYS or (key.startswith("PIP_") and key not in _PIP_NETWORK_KEYS):
            overrides[key] = None
        else:
            overrides[key] = value
    overrides.update(
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        PIP_PROGRESS_BAR="off",
    )
    return overrides


def _timeout(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("timeout must be a finite positive number")
    return value


def _index(value: str | None) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, str) or any(character in value for character in "\r\n\x00"):
        raise ValueError("index_url must be an HTTP(S) URL without control characters")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("index_url must be an HTTP(S) URL")
    return ["--index-url", value]


class Environment:
    """One explicit isolated interpreter and its installation receipts.

    ``python`` selects the host interpreter used to create the venv. The
    ``.python`` property always names the environment's own interpreter path;
    it deliberately preserves that path even when the executable is a symlink.
    ``create()`` is reusable and repairs missing/broken local pip in one bounded
    bootstrap attempt. It never upgrades or removes the host's packages.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        python: str | os.PathLike[str] | None = None,
        *,
        callback: Callable[[ProgressEvent], None] | None = None,
    ) -> None:
        self.path = Path(path).expanduser().absolute()
        requested = os.fspath(python) if python is not None else sys.executable
        found = shutil.which(requested) if not Path(requested).is_absolute() else requested
        self.host_python = Path(found or requested).expanduser().absolute()
        self.python = self.path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.receipt: dict[str, Any] | None = None
        self.receipt_path: Path | None = None
        self.callback = callback

    def _location(self) -> None:
        for parent in (self.path, *self.path.parents):
            if parent.is_symlink():
                raise UnsafePathError(f"Environment directory has a symbolic-link component: {parent}")
        if self.path == Path(self.path.anchor) or self.path.resolve() in {
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
        }:
            raise EnvironmentSetupError(
                "The target must be a separate environment, not the current or base interpreter prefix"
            )
        if self.path.exists() and not self.path.is_dir():
            raise EnvironmentSetupError("Environment target is not a directory")
        for relative in ("bin", "Scripts", "lib", "Lib", "lib64", "pyvenv.cfg", ".tch-environment"):
            child = self.path / relative
            if child.is_symlink() and not child.resolve().is_relative_to(self.path.resolve()):
                raise UnsafePathError(f"Environment component points outside its directory: {relative}")
        if self.path.exists() and any(self.path.iterdir()) and not (self.path / "pyvenv.cfg").is_file():
            owner = self.path / ".tch-environment" / "owner.json"
            if not owner.is_file() or owner.is_symlink():
                raise EnvironmentSetupError(
                    "Refusing to create a venv inside a nonempty directory without an environment ownership marker"
                )
            if json.loads(owner.read_text()) != {"schema": _OWNER_SCHEMA, "path": str(self.path)}:
                raise EnvironmentSetupError("Partial environment ownership marker differs")

    def _begin(self, operation: str) -> dict[str, Any]:
        self._location()
        self.path.mkdir(parents=True, exist_ok=True)
        metadata = self.path / ".tch-environment"
        metadata.mkdir(exist_ok=True)
        owner = metadata / "owner.json"
        expected = {"schema": _OWNER_SCHEMA, "path": str(self.path)}
        if owner.exists() and (owner.is_symlink() or json.loads(owner.read_text()) != expected):
            raise EnvironmentSetupError("Environment ownership marker differs")
        if not owner.exists():
            atomic_write_json(owner, expected)
        identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:10]
        directory = metadata / "receipts" / identifier
        directory.mkdir(parents=True, exist_ok=False)
        self.receipt_path = directory / "receipt.json"
        self.receipt = {
            "schema": _RECEIPT_SCHEMA,
            "operation": operation,
            "path": str(self.path),
            "python": str(self.python),
            "host_python": str(self.host_python),
            "ensurepip_used": False,
            "status": "running",
            "steps": [],
        }
        self._save()
        return self.receipt

    def _save(self) -> None:
        assert self.receipt_path is not None and self.receipt is not None
        atomic_write_json(self.receipt_path, self.receipt)

    def _command(
        self, name: str, arguments: Sequence[str | os.PathLike[str]], *, timeout: float, check: bool = True
    ) -> CommandResult:
        assert self.receipt_path is not None and self.receipt is not None
        log_path = self.receipt_path.parent / (f"{len(self.receipt['steps']):02d}-" + name + ".log")
        entry = {"name": name, "status": "running", "log_path": str(log_path)}
        self.receipt["steps"].append(entry)
        self._save()
        try:
            result = run_command(
                arguments,
                env=installation_environment(),
                timeout=_timeout(timeout),
                log_path=log_path,
                check=check,
                callback=self.callback,
            )
        except BaseException as error:
            entry.update(status="failed", error_type=type(error).__name__)
            if isinstance(error, CommandError):
                entry.update(returncode=error.result.returncode, elapsed_seconds=error.result.elapsed_seconds)
            self._save()
            raise
        entry.update(
            status="complete" if result.ok else "failed",
            returncode=result.returncode,
            elapsed_seconds=result.elapsed_seconds,
        )
        self._save()
        return result

    @staticmethod
    def _json(path: Path) -> dict[str, Any]:
        try:
            if path.is_symlink():
                raise UnsafePathError("Interpreter probe output is a symbolic link")
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise EnvironmentSetupError(
                "Interpreter probe did not return its expected JSON receipt"
            ) from error
        if not isinstance(value, dict):
            raise EnvironmentSetupError("Interpreter probe returned an unexpected result type")
        return value

    def _probe(self, name: str = "environment-probe") -> dict[str, Any]:
        self._location()
        if not self.python.is_file() or not (self.path / "pyvenv.cfg").is_file():
            raise EnvironmentSetupError("Environment has no usable interpreter; call create() first")
        assert self.receipt_path is not None
        output = self.receipt_path.parent / (name + ".json")
        result = self._command(
            name, [self.python, "-I", "-c", _ENVIRONMENT_PROBE, self.path, output], timeout=60, check=False
        )
        value = self._json(output)
        if result.returncode or not value.get("isolated"):
            raise EnvironmentSetupError(
                "Interpreter prefix, site-packages, scripts, or system-site-packages setting escapes the requested environment"
            )
        return value

    def _finish_failure(self, error: BaseException) -> None:
        if self.receipt is not None:
            self.receipt.update(
                status="failed", error_type=type(error).__name__, error=sanitize_text(str(error))
            )
            self._save()

    def create(
        self,
        *,
        pip_version: str | None = None,
        pip_wheel: str | os.PathLike[str] | None = None,
        index_url: str | None = None,
        timeout: float = 300,
    ) -> Environment:
        """Create/reuse the venv, verify its prefix, and repair local pip if needed.

        Missing pip is seeded through the host's pip >=22.3. The default seed
        version is the host pip's version. An explicit local ``pip_wheel`` uses
        ``--no-index`` and supports offline bootstrap. No ensurepip is invoked.
        """
        _timeout(timeout)
        index_arguments = _index(index_url)
        if pip_version is not None and (
            not isinstance(pip_version, str) or not re.fullmatch(r"[0-9][A-Za-z0-9.!+_-]*", pip_version)
        ):
            raise ValueError("pip_version must be a single version identifier")
        if pip_wheel is not None and pip_version is not None:
            raise ValueError("Choose pip_wheel or pip_version, not both")
        wheel = Path(pip_wheel).expanduser().absolute() if pip_wheel is not None else None
        if wheel is not None and (
            wheel.is_symlink()
            or not wheel.is_file()
            or not re.fullmatch(r"pip-[^-]+-[^-]+-[^-]+-[^-]+\.whl", wheel.name)
        ):
            raise ValueError("pip_wheel must be an ordinary local pip wheel file")
        self._begin("create")
        assert self.receipt is not None
        try:
            assert self.receipt_path is not None
            if not self.host_python.is_file():
                raise FileNotFoundError("The selected host Python interpreter does not exist")
            host_output = self.receipt_path.parent / "host.json"
            self._command("host-probe", [self.host_python, "-I", "-c", _HOST_PROBE, host_output], timeout=60)
            host = self._json(host_output)
            version = host.get("pip_version", "")
            version_match = re.match(r"^(\d+)\.(\d+)", version)
            if version_match is None or tuple(map(int, version_match.groups())) < (22, 3):
                raise EnvironmentSetupError(
                    "The selected host interpreter needs pip >=22.3 for its --python interface"
                )
            if self.path.resolve() in {Path(host["prefix"]).resolve(), Path(host["base_prefix"]).resolve()}:
                raise EnvironmentSetupError("Target environment cannot be the selected host's own prefix")
            self.receipt["host"] = host
            created = not self.python.is_file()
            self.receipt["created"] = created
            if created:
                self._command(
                    "create-without-ensurepip",
                    [self.host_python, "-I", "-m", "venv", "--without-pip", self.path],
                    timeout=min(timeout, 120),
                )
            before = self._probe("before")
            self.receipt["before"] = before
            requested_change = pip_version is not None and pip_version != before.get("pip_version")
            self.receipt["bootstrap_attempts"] = 0
            if not before.get("pip_ready") or requested_change:
                selected = str(wheel) if wheel is not None else "pip==" + (pip_version or version)
                self.receipt.update(bootstrap_attempts=1, bootstrap_requirement=sanitize_text(selected))
                if wheel is not None:
                    self.receipt["bootstrap_wheel_sha256"] = hash_file(wheel)
                command = [
                    self.host_python,
                    "-I",
                    "-m",
                    "pip",
                    "--python",
                    self.python,
                    "--require-virtualenv",
                    "install",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--ignore-installed",
                    "--retries",
                    "2",
                    "--timeout",
                    "60",
                ]
                command += ["--no-index"] if wheel is not None else index_arguments
                command.append(selected)
                self._command("bootstrap-local-pip", command, timeout=timeout)
            after = self._probe("after")
            if not after.get("pip_ready"):
                raise EnvironmentSetupError(
                    "The environment's local pip is still incomplete after its single bootstrap attempt"
                )
            self.receipt.update(status="ready", after=after)
            self._save()
            return self
        except BaseException as error:
            self._finish_failure(error)
            raise

    def install(
        self,
        requirements: Sequence[str | os.PathLike[str]] = (),
        *,
        requirements_file: str | os.PathLike[str] | None = None,
        index_url: str | None = None,
        timeout: float = 1800,
    ) -> dict[str, Any]:
        """Install explicit requirements into this verified environment and check it.

        Call ``create()`` first. Strings beginning with a dash are rejected as
        requirement values; arbitrary pip target-changing options are not part
        of this API. Network retries are finite and the whole install has an
        explicit wall-clock timeout.
        """
        _timeout(timeout)
        index_arguments = _index(index_url)
        if isinstance(requirements, (str, bytes)):
            raise ValueError("requirements must be a sequence of requirement strings or local wheel paths")
        items = [os.fspath(value) for value in requirements]
        if any(
            not isinstance(value, str)
            or not value
            or value.startswith("-")
            or any(character in value for character in "\r\n\x00")
            for value in items
        ):
            raise ValueError(
                "Each requirement must be a nonempty package specifier or path, not a pip option"
            )
        file = Path(requirements_file).expanduser().absolute() if requirements_file is not None else None
        if file is not None and (file.is_symlink() or not file.is_file()):
            raise ValueError("requirements_file must be an ordinary existing file")
        if not items and file is None:
            raise ValueError("Provide requirements or requirements_file")
        self._begin("install")
        assert self.receipt is not None
        try:
            before = self._probe("before")
            if not before.get("pip_ready"):
                raise EnvironmentSetupError(
                    "Local pip is incomplete; call create() to repair it before installing requirements"
                )
            self.receipt.update(before=before, requirements=[sanitize_text(value) for value in items])
            if file is not None:
                self.receipt["requirements_file"] = {"path": str(file), "sha256": hash_file(file)}
            command = [
                self.python,
                "-I",
                "-m",
                "pip",
                "--require-virtualenv",
                "install",
                "--retries",
                "2",
                "--timeout",
                "60",
                *index_arguments,
            ]
            if file is not None:
                command += ["--requirement", file]
            command += items
            self._command("install", command, timeout=timeout)
            after = self._probe("after")
            if not after.get("pip_ready"):
                raise EnvironmentSetupError("Installation left local pip incomplete")
            self._command(
                "dependency-check",
                [self.python, "-I", "-m", "pip", "--require-virtualenv", "check"],
                timeout=120,
            )
            self.receipt.update(status="ready", after=after, dependency_check="passed")
            self._save()
            return self.receipt
        except BaseException as error:
            self._finish_failure(error)
            raise

    def check(self, *, timeout: float = 120) -> dict[str, Any]:
        """Verify target isolation, local pip health, and installed dependencies."""
        _timeout(timeout)
        self._begin("check")
        assert self.receipt is not None
        try:
            state = self._probe()
            if not state.get("pip_ready"):
                raise EnvironmentSetupError("Local pip is incomplete; call create() to repair it")
            self._command(
                "dependency-check",
                [self.python, "-I", "-m", "pip", "--require-virtualenv", "check"],
                timeout=timeout,
            )
            self.receipt.update(status="ready", environment=state, dependency_check="passed")
            self._save()
            return self.receipt
        except BaseException as error:
            self._finish_failure(error)
            raise
