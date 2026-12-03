"""Explicit adapters for caller-installed llama.cpp conversion and serving tools."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from ._commands import absolute, positive_integer
from .runtime import CommandResult, run_command


class GGUFModel:
    """Work with supplied paths; no implicit model, repository, download or build."""

    def __init__(self, model_path: str | os.PathLike[str], *, llama_cpp_dir: str | os.PathLike[str]) -> None:
        self.model_path = absolute(model_path)
        self.llama_cpp_dir = absolute(llama_cpp_dir)

    def _binary(self, name: str) -> Path:
        suffix = ".exe" if os.name == "nt" else ""
        for directory in (self.llama_cpp_dir / "build/bin", self.llama_cpp_dir / "bin", self.llama_cpp_dir):
            path = directory / (name + suffix)
            if path.is_file():
                return path
        raise FileNotFoundError(f"Install the llama.cpp {name} binary in the supplied tools directory")

    def convert_hf(
        self,
        source_dir: str | os.PathLike[str],
        *,
        outtype: str = "f16",
        python: str | os.PathLike[str] = sys.executable,
        timeout: float | None = None,
    ) -> CommandResult:
        source = absolute(source_dir)
        converter = self.llama_cpp_dir / "convert_hf_to_gguf.py"
        if not source.is_dir() or not converter.is_file():
            raise FileNotFoundError("Source model directory and llama.cpp converter must exist")
        if outtype not in {"f32", "f16", "bf16", "q8_0", "auto"}:
            raise ValueError("Unsupported conversion type; use quantize for K-quant formats")
        if self.model_path.exists():
            raise FileExistsError("Conversion output already exists")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        result = run_command(
            [
                os.fspath(python),
                str(converter),
                str(source),
                "--outfile",
                str(self.model_path),
                "--outtype",
                outtype,
            ],
            timeout=timeout,
        )
        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            raise RuntimeError("Converter exited without a model artifact")
        return result

    def quantize(
        self,
        destination: str | os.PathLike[str],
        *,
        quantization: str = "Q4_K_M",
        timeout: float | None = None,
    ) -> CommandResult:
        output = absolute(destination)
        if not self.model_path.is_file():
            raise FileNotFoundError("Input GGUF model does not exist")
        if not re.fullmatch(r"[A-Za-z0-9_]{2,24}", quantization):
            raise ValueError("quantization must be a llama.cpp format name")
        if output.exists():
            raise FileExistsError("Quantization output already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        result = run_command(
            [str(self._binary("llama-quantize")), str(self.model_path), str(output), quantization],
            timeout=timeout,
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Quantizer exited without a model artifact")
        return result

    def server_command(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        context_size: int | None = None,
        parallel: int | None = None,
    ) -> list[str]:
        """Return a command for explicit execution; omitted context uses server/model settings."""
        if not self.model_path.is_file():
            raise FileNotFoundError("GGUF model does not exist")
        if not isinstance(host, str) or not host or host.startswith("-"):
            raise ValueError("host must be a hostname or IP address")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        positive_integer(context_size, "context_size")
        positive_integer(parallel, "parallel")
        command = [
            str(self._binary("llama-server")),
            "-m",
            str(self.model_path),
            "--host",
            host,
            "--port",
            str(port),
        ]
        if context_size is not None:
            command += ["--ctx-size", str(context_size)]
        if parallel is not None:
            command += ["--parallel", str(parallel)]
        return command
