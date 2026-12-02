"""Native generation and restricted rendering through a verified scene profile.

The adapters keep heavyweight model/browser dependencies in the profile's
isolated environment. Generation uses the entire remaining verified context
unless the caller supplies an explicit token or time budget.
"""

from __future__ import annotations

import math
import os
from typing import Mapping

from ._commands import (
    ProfileCommand,
    RunResult,
    absolute,
    choice,
    option,
    positive_integer,
    positive_seconds,
    prompt_arguments,
)


class SceneAgent(ProfileCommand):
    """Generate, render, and diagnose a local full native model.

    ``generate`` checks complete-document/EOS status. ``run`` additionally
    renders the exact generated document. Successful rendering establishes
    execution validity; it does not establish semantic task satisfaction.
    """

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        model_dir: str | os.PathLike[str] | None = None,
        *,
        python: str | os.PathLike[str] | None = None,
        device: str = "auto",
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(
            package_root, python=python, environment=environment, preferred_environment=".venv-harness"
        )
        choice(device, ("auto", "cuda", "cpu"), "device")
        self.model_dir = absolute(model_dir) if model_dir is not None else self.package_root
        self.device = device

    def _generation(
        self,
        operation: str,
        prompt: str | None,
        *,
        prompt_file: str | os.PathLike[str] | None = None,
        output: str | os.PathLike[str] | None = None,
        max_new_tokens: int | None = None,
        max_seconds: float | None = None,
        seed: int = 3407,
        thinking: bool = True,
        attention: str = "sdpa",
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 20,
        repair_attempts: int = 0,
    ) -> RunResult:
        positive_integer(max_new_tokens, "max_new_tokens")
        positive_seconds(max_seconds, "max_seconds")
        choice(attention, ("sdpa", "eager"), "attention")
        if type(thinking) is not bool or type(seed) is not int:
            raise ValueError("thinking must be boolean and seed must be an integer.")
        if type(repair_attempts) is not int or not 0 <= repair_attempts <= 3:
            raise ValueError("repair_attempts must be an integer from 0 to 3.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
            or isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
            or type(top_k) is not int
            or top_k < 0
        ):
            raise ValueError("Invalid sampling parameters.")
        destination = self.output_path(output, operation)
        args = [operation, "--model-dir", str(self.model_dir), "--output", str(destination)]
        args += prompt_arguments(prompt, prompt_file)
        for name, value in {
            "device": self.device,
            "attention": attention,
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "max_seconds": max_seconds,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }.items():
            option(args, name, value)
        if not thinking:
            args.append("--no-thinking")
        if operation == "run":
            option(args, "repair_attempts", repair_attempts)
        elif repair_attempts:
            raise ValueError("Repair attempts require run(), which records actual render feedback.")
        self.invoke("harness.cli", args, operation=operation)
        return self.result(destination)

    def generate(self, prompt: str | None = None, **kwargs: object) -> RunResult:
        """Generate once; keyword options are documented on ``run``.

        Set ``prompt_file`` instead of ``prompt`` to read UTF-8 input from disk.
        """
        return self._generation("generate", prompt, **kwargs)  # type: ignore[arg-type]

    def generate_html(self, prompt: str | None = None, **kwargs: object) -> str:
        """Return only complete successful HTML; failures raise with saved evidence."""
        return self.generate(prompt, **kwargs).html

    def run(self, prompt: str | None = None, **kwargs: object) -> RunResult:
        """Generate and render, with optional bounded repairs.

        Options: ``prompt_file``, ``output``, ``max_new_tokens=None``,
        ``max_seconds=None``, ``seed=3407``, ``thinking=True``,
        ``attention='sdpa'``, ``temperature=.6``, ``top_p=.9``, ``top_k=20``,
        and ``repair_attempts=0`` (at most 3). No retries occur by default.
        """
        return self._generation("run", prompt, **kwargs)  # type: ignore[arg-type]

    def render(
        self, html_file: str | os.PathLike[str], *, output: str | os.PathLike[str] | None = None
    ) -> RunResult:
        """Render an existing UTF-8 HTML file without loading model weights."""
        source = absolute(html_file)
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = self.output_path(output, "render")
        self.invoke(
            "harness.cli", ["render", "--html", str(source), "--output", str(destination)], operation="render"
        )
        return self.result(destination)

    def smoke(self, *, output: str | os.PathLike[str] | None = None) -> RunResult:
        """Execute the bundled known-good CPU WebGL scene; no model inference."""
        destination = self.output_path(output, "smoke")
        self.invoke("harness.cli", ["smoke", "--output", str(destination)], operation="smoke")
        return self.result(destination)

    def doctor(
        self, *, verify_weights: bool = False, output: str | os.PathLike[str] | None = None
    ) -> RunResult:
        """Check native inventory and environment without loading the model."""
        if type(verify_weights) is not bool:
            raise ValueError("verify_weights must be boolean.")
        destination = self.output_path(output, "doctor")
        args = ["doctor", "--model-dir", str(self.model_dir), "--output", str(destination)]
        if verify_weights:
            args.append("--verify-weights")
        self.invoke("harness.cli", args, operation="doctor")
        return self.result(destination)
