"""Configure or serve the profile's local HTML-only MCP scene tool."""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any, Mapping

from ._commands import ProfileCommand, absolute, choice, option, positive_integer, positive_seconds


class MCPServer(ProfileCommand):
    """An MCP server configuration, inert until ``serve`` is called.

    Clients call ``generate_scene_html(description)``. Successful calls contain
    one HTML text block. Model paths, backend choices and budgets stay in the
    server configuration rather than the model-callable tool's arguments.
    """

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        model_dir: str | os.PathLike[str] | None = None,
        *,
        python: str | os.PathLike[str] | None = None,
        worker_python: str | os.PathLike[str] | None = None,
        backend: str = "native",
        gguf_manifest: str | os.PathLike[str] | None = None,
        tools_cache: str | os.PathLike[str] | None = None,
        llama_backend: str = "cpu",
        device: str = "auto",
        records_dir: str | os.PathLike[str] | None = None,
        context_size: int | None = None,
        threads: int = 4,
        max_new_tokens: int | None = None,
        max_seconds: float | None = None,
        load_timeout: float = 1200,
        seed: int = 3407,
        thinking: bool = True,
        validate_render: bool = False,
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(package_root, python=python, environment=environment)
        choice(backend, ("native", "gguf"), "backend")
        choice(llama_backend, ("cpu", "cuda"), "llama_backend")
        choice(device, ("auto", "cuda", "cpu"), "device")
        positive_integer(max_new_tokens, "max_new_tokens")
        positive_integer(context_size, "context_size")
        positive_integer(threads, "threads")
        positive_seconds(max_seconds, "max_seconds")
        positive_seconds(load_timeout, "load_timeout")
        if threads > 128 or not 1 <= load_timeout <= 3600:
            raise ValueError("threads must be at most 128 and load_timeout must be 1–3600 seconds.")
        if type(seed) is not int or type(thinking) is not bool or type(validate_render) is not bool:
            raise ValueError("seed must be integer; thinking and validate_render must be boolean.")
        self.options = {
            "backend": backend,
            "model_dir": str(absolute(model_dir)) if model_dir is not None else str(self.package_root),
            "worker_python": str(absolute(worker_python)) if worker_python is not None else None,
            "gguf_manifest": str(absolute(gguf_manifest)) if gguf_manifest is not None else None,
            "tools_cache": str(absolute(tools_cache)) if tools_cache is not None else None,
            "llama_backend": llama_backend,
            "device": device,
            "records_dir": str(absolute(records_dir)) if records_dir is not None else None,
            "context_size": context_size,
            "threads": threads,
            "max_new_tokens": max_new_tokens,
            "max_seconds": max_seconds,
            "load_timeout": load_timeout,
            "seed": seed,
        }
        self.thinking = thinking
        self.validate_render = validate_render

    def arguments(self) -> list[str]:
        """Return source-script arguments with omitted budgets left omitted."""
        self.command("release_tools.mcp_server", [])  # Check the materialized source exists.
        args = [str(self.package_root / "release_tools" / "mcp_server.py")]
        for name, value in self.options.items():
            option(args, name, value)
        if not self.thinking:
            args.append("--no-thinking")
        if self.validate_render:
            args.append("--validate-render")
        return args

    def client_config(self, name: str = "scene-agent") -> dict[str, Any]:
        """Return a standard ``mcpServers`` entry without serializing secrets.

        Explicit browser/device controls are retained. Client managers should
        inherit credentials separately; no token is embedded here. Other custom
        environment overrides apply only to ``serve``.
        This method does not load a model or launch the MCP server.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("The MCP server name must be nonempty text.")
        config = {
            "mcpServers": {
                name: {
                    "command": self.executable(),
                    "args": self.arguments(),
                    "cwd": str(self.package_root),
                }
            }
        }
        controls = {
            key: value
            for key, value in self.environment.items()
            if key
            in {
                "PLAYWRIGHT_BROWSERS_PATH",
                "PLAYWRIGHT_SKIP_BROWSER_GC",
                "CUDA_VISIBLE_DEVICES",
                "TOKENIZERS_PARALLELISM",
            }
            and value is not None
        }
        if controls:
            config["mcpServers"][name]["env"] = controls
        return config

    def serve(self) -> int:
        """Serve inherited stdio without banners, log wrapping or a time cap.

        Intended for a terminal/agent host. In Colab, use ``client_config`` to
        configure an MCP client rather than running a blocking stdio server in a
        notebook cell. Keyboard interruption gives the server time to clean up
        its model worker before forced process-group termination.
        """
        env = os.environ.copy()
        for key, value in self.child_environment().items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        kwargs: dict[str, Any] = {"cwd": self.package_root, "env": env}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        process = subprocess.Popen([self.executable(), *self.arguments()], **kwargs)
        try:
            return process.wait()
        except BaseException:
            if process.poll() is None:
                try:
                    if os.name == "nt":
                        process.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        if os.name == "nt":
                            process.kill()
                        else:
                            os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
            raise
