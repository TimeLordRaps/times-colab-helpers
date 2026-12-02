"""Export or run GGUF derivatives using the profile's exact converter contract."""

from __future__ import annotations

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


class GGUFModel(ProfileCommand):
    """GGUF conversion and canonical-token-ID inference.

    Export keeps source weights unchanged and checks the derivative's metadata,
    tokenizer behavior and real CPU smoke result. It does not publish weights.
    Inference does not silently lower context or accept truncated HTML.
    """

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        *,
        python: str | os.PathLike[str] | None = None,
        tools_cache: str | os.PathLike[str] | None = None,
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(package_root, python=python, environment=environment)
        self.tools_cache = absolute(tools_cache) if tools_cache is not None else None

    def export(
        self,
        native_dir: str | os.PathLike[str],
        output: str | os.PathLike[str],
        *,
        converter_python: str | os.PathLike[str] | None = None,
        max_seconds: float = 14400,
    ) -> RunResult:
        """Build/reuse the profile's Q4_K_M model and matching vision projector.

        The explicit conversion budget is independent of inference limits.
        Existing complete matching artifacts are verified and reused.
        """
        positive_seconds(max_seconds, "max_seconds")
        destination = absolute(output)
        args = ["export", "--native-dir", str(absolute(native_dir)), "--output", str(destination)]
        option(args, "tools_cache", self.tools_cache)
        option(args, "converter_python", absolute(converter_python) if converter_python is not None else None)
        option(args, "max_seconds", max_seconds)
        self.invoke("release_tools.gguf", args, operation="gguf_export")
        return self.result(destination, "gguf_manifest.json")

    def _generate(
        self,
        operation: str,
        prompt: str | None,
        *,
        manifest: str | os.PathLike[str],
        tokenizer_dir: str | os.PathLike[str],
        output: str | os.PathLike[str] | None = None,
        prompt_file: str | os.PathLike[str] | None = None,
        backend: str = "cpu",
        threads: int = 2,
        context_size: int | None = None,
        max_new_tokens: int | None = None,
        max_seconds: float | None = None,
        seed: int = 3407,
        thinking: bool = True,
    ) -> RunResult:
        choice(backend, ("cpu", "cuda", "vulkan"), "backend")
        positive_integer(threads, "threads")
        positive_integer(context_size, "context_size")
        positive_integer(max_new_tokens, "max_new_tokens")
        positive_seconds(max_seconds, "max_seconds")
        if type(seed) is not int or type(thinking) is not bool:
            raise ValueError("seed must be integer and thinking must be boolean.")
        destination = self.output_path(output, "gguf_" + operation)
        args = [
            operation,
            "--manifest",
            str(absolute(manifest)),
            "--tokenizer-dir",
            str(absolute(tokenizer_dir)),
            "--output",
            str(destination),
        ]
        args += prompt_arguments(prompt, prompt_file)
        for name, value in {
            "backend": backend,
            "threads": threads,
            "context_size": context_size,
            "max_new_tokens": max_new_tokens,
            "max_seconds": max_seconds,
            "seed": seed,
            "tools_cache": self.tools_cache,
        }.items():
            option(args, name, value)
        if not thinking:
            args.append("--no-thinking")
        self.invoke("release_tools.gguf", args, operation="gguf_" + operation)
        return self.result(destination)

    def generate(self, prompt: str | None = None, **kwargs: object) -> RunResult:
        """Generate with required ``manifest`` and exact native ``tokenizer_dir``.

        Optional budgets ``context_size``, ``max_new_tokens`` and ``max_seconds``
        default to None. Other options: ``output``, ``prompt_file``, ``backend``,
        ``threads``, ``seed`` and ``thinking``.
        """
        return self._generate("generate", prompt, **kwargs)  # type: ignore[arg-type]

    def run(self, prompt: str | None = None, **kwargs: object) -> RunResult:
        """Generate and render the exact output; accepts ``generate`` options."""
        return self._generate("run", prompt, **kwargs)  # type: ignore[arg-type]
