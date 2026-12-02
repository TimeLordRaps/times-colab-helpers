"""Prepare consumer dependencies independently of the model weight directory."""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import atomic_write_json
from .runtime import ProgressEvent, run_command


def prepare_native_runtime(
    package_root: Path,
    *,
    host_python: Path | None = None,
    torch_backend: str = "cu130",
    render_only: bool = False,
    with_system_deps: bool = False,
    callback: Callable[[ProgressEvent], None] | None = None,
) -> Path:
    """Install checked consumer dependencies and execute a real CPU render smoke.

    Model presence and inference are separate operations. This function never
    claims that absent model weights passed a doctor check, and never loads them.
    All profile source remains unchanged; this is package-owned orchestration.
    """
    from .environments import Environment

    if torch_backend not in {"cpu", "cu130"}:
        raise ValueError("torch_backend must be cpu or cu130")
    if os.name == "nt" and with_system_deps:
        raise ValueError("with_system_deps is a Linux browser installation option.")
    environment = Environment(
        package_root / ".venv-harness",
        python=host_python or Path(sys.executable),
        callback=callback,
    )
    environment.create()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    logs = package_root / ".harness-setup" / run_id
    logs.mkdir(parents=True, exist_ok=False)
    receipt: dict[str, object] = {
        "schema": "times-colab-helpers.native-runtime.v1",
        "status": "running",
        "python": str(environment.python),
        "render_only": render_only,
        "torch_backend": None if render_only else torch_backend,
        "model_loaded": False,
        "model_inventory_checked": False,
    }
    receipt_path = logs / "setup.json"
    atomic_write_json(receipt_path, receipt)
    try:
        if not render_only:
            environment.install(
                ["torch==2.14.1", "torchvision==0.29.1"],
                index_url="https://download.pytorch.org/whl/" + torch_backend,
                timeout=1800,
            )
            environment.install(requirements_file=package_root / "requirements-inference.txt", timeout=1200)
        environment.install(requirements_file=package_root / "requirements-render.txt", timeout=1200)
        child_env = {
            "PYTHONPATH": str(package_root),
            "PLAYWRIGHT_BROWSERS_PATH": str(package_root / ".harness-browser-cache"),
            "PLAYWRIGHT_SKIP_BROWSER_GC": "1",
            "PYTHONUNBUFFERED": "1",
        }
        command = [environment.python, "-m", "harness.browser_setup"]
        if with_system_deps:
            command.append("--with-system-deps")
        run_command(
            command,
            cwd=package_root,
            env=child_env,
            timeout=1200,
            callback=callback,
            log_path=logs / "browser.log",
        )
        environment.check()
        smoke = logs / "smoke"
        run_command(
            [environment.python, "-m", "harness.cli", "smoke", "--output", smoke],
            cwd=package_root,
            env=child_env,
            timeout=180,
            callback=callback,
            log_path=logs / "smoke.log",
        )
        receipt.update(status="ready", cpu_render_smoke=str(smoke / "result.json"))
        return environment.python
    except BaseException as exc:
        receipt.update(
            status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
            error_type=type(exc).__name__,
        )
        raise
    finally:
        atomic_write_json(receipt_path, receipt)
