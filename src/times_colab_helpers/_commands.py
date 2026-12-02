"""Shared, dependency-light adapters for a materialized workflow profile."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .runtime import run_command


def absolute(path: str | os.PathLike[str]) -> Path:
    """Make a path absolute without resolving virtual-environment symlinks."""
    return Path(path).expanduser().absolute()


def positive_integer(value: int | None, name: str) -> None:
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"{name} must be a positive integer or None.")


def positive_seconds(value: float | None, name: str) -> None:
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number or None.")


def choice(value: str, allowed: Sequence[str], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}.")


def option(arguments: list[str], name: str, value: object | None) -> None:
    """Omitted optional budgets remain omitted, never replaced by a default cap."""
    if value is not None:
        arguments.extend(["--" + name.replace("_", "-"), str(value)])


def prompt_arguments(prompt: str | None, prompt_file: str | os.PathLike[str] | None) -> list[str]:
    if (prompt is None) == (prompt_file is None):
        raise ValueError("Provide exactly one of prompt or prompt_file.")
    if prompt is not None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty text.")
        return ["--prompt", prompt]
    path = absolute(prompt_file)  # type: ignore[arg-type]
    if not path.is_file():
        raise FileNotFoundError(path)
    return ["--prompt-file", str(path)]


@dataclass(frozen=True)
class RunResult:
    """A command's recorded evidence, not a claim of model quality.

    ``report`` preserves the producer's complete JSON status. In particular,
    an RL ``no_learning`` result remains distinct from a completed update run,
    and a benchmark ``pending`` result never becomes a zero score or a tie.
    """

    output_dir: Path
    report: dict[str, Any]
    report_path: Path

    @property
    def status(self) -> str:
        return str(self.report.get("status", "unreported"))

    @property
    def success(self) -> bool:
        if "success" in self.report:
            return self.report["success"] is True
        if "verified" in self.report:
            return self.report["verified"] is True
        return self.status in {"completed", "verified"}

    @property
    def html(self) -> str:
        """Read successful complete HTML, or raise for incomplete/failed output."""
        if self.report.get("success") is not True:
            raise RuntimeError(f"The recorded operation did not produce successful HTML: {self.status}.")
        value = self.report.get("html_path")
        path = absolute(value) if value else self.output_dir / "scene.html"
        # Treat result files as data. Do not follow a forged result outside its
        # own output directory or return a linked/stale artifact as success.
        if path.is_symlink() or not path.resolve().is_relative_to(self.output_dir.resolve()):
            raise ValueError("The HTML artifact is outside the operation output directory.")
        html = path.read_text(encoding="utf-8")
        from .html import extract_complete_html

        if extract_complete_html(html) != html.strip():
            raise ValueError("The saved artifact is not one complete HTML document.")
        return html


class ProfileCommand:
    """Launch an existing profile module in a child interpreter.

    The parent interpreter's import path, packages, environment and working
    directory remain unchanged. Constructing an adapter never starts a process.
    """

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        *,
        python: str | os.PathLike[str] | None = None,
        environment: Mapping[str, str | None] | None = None,
        preferred_environment: str = ".venv-release",
    ) -> None:
        self.package_root = absolute(package_root)
        self.python = python
        self.environment = dict(environment or {})
        self.preferred_environment = preferred_environment

    def executable(self) -> str:
        if self.python is not None:
            supplied = os.fspath(self.python)
            located = shutil.which(supplied) if not Path(supplied).is_absolute() else None
            return str(absolute(located or supplied))
        relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        candidate = self.package_root / self.preferred_environment / relative
        return str(candidate.absolute()) if candidate.is_file() else sys.executable

    def command(self, module: str, arguments: Sequence[str]) -> list[str]:
        if not self.package_root.is_dir():
            raise FileNotFoundError(f"Materialize the workflow profile first: {self.package_root}")
        source = self.package_root.joinpath(*module.split(".")).with_suffix(".py")
        if not source.is_file() or not source.resolve().is_relative_to(self.package_root.resolve()):
            raise FileNotFoundError(f"Profile module is missing: {module}")
        return [self.executable(), "-m", module, *arguments]

    def child_environment(self, extra: Mapping[str, str | None] | None = None) -> dict[str, str | None]:
        return {
            **self.environment,
            **dict(extra or {}),
            "PYTHONPATH": str(self.package_root),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }

    def output_path(self, value: str | os.PathLike[str] | None, operation: str) -> Path:
        if value is not None:
            return absolute(value)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return self.package_root / "runs" / f"{operation}_{stamp}_{uuid.uuid4().hex[:8]}"

    def invoke(
        self,
        module: str,
        arguments: Sequence[str],
        *,
        operation: str,
        timeout: float | None = None,
        extra_environment: Mapping[str, str | None] | None = None,
    ) -> Any:
        positive_seconds(timeout, "timeout")
        argv = self.command(module, arguments)
        log_path = self.package_root / "runs" / "logs" / f"{operation}_{uuid.uuid4().hex}.log"
        return run_command(
            argv,
            cwd=self.package_root,
            env=self.child_environment(extra_environment),
            timeout=timeout,
            log_path=log_path,
            heartbeat_seconds=15,
            check=True,
        )

    @staticmethod
    def result(output: Path, filename: str = "result.json") -> RunResult:
        path = output / filename
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Command exited without its expected result: {path}")
        body = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            raise ValueError(f"Result must be a JSON object: {path}")
        return RunResult(output_dir=output, report=body, report_path=path)
