#!/usr/bin/env python3
"""Install this repository's consumer harness, then run a real CPU render check.

Run with Python 3.11, 3.12, or 3.13. All writes stay in this checkout except
explicit --with-system-deps, which delegates OS library installation to Playwright.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import uuid
import venv

ROOT = Path(__file__).resolve().parent
TORCH_VERSION = "2.14.1"
TORCHVISION_VERSION = "0.29.1"
NATIVE_MANIFEST_SHA256 = "a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44"


def validate_package(root: Path = ROOT) -> dict:
    path = root / "harness_manifest.json"
    if not path.is_file():
        raise RuntimeError("harness_manifest.json is missing. Download the complete published model repository, including its harness files.")
    raw = path.read_bytes()
    data = json.loads(raw)
    if (data.get("schema") != "rl43d-consumer-harness.v1"
            or data.get("model_repo_id") != "TimeLordRaps/Qwen3.5-9B-3D-AGENT"
            or data.get("native_source_manifest_sha256") != NATIVE_MANIFEST_SHA256):
        raise RuntimeError("Unexpected harness manifest identity; use the verified release commit.")
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("The harness manifest has no file inventory.")
    for name, item in files.items():
        pure = PurePosixPath(name)
        if (not isinstance(name, str) or pure.is_absolute() or ".." in pure.parts
                or "\\" in name or ":" in name or str(pure) != name):
            raise RuntimeError("Unsafe path in harness manifest.")
        target = root.joinpath(*pure.parts)
        resolved = target.resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError as exc:
            raise RuntimeError("Harness file resolves outside the repository.") from exc
        if not target.is_file():
            raise RuntimeError(f"Missing harness file: {name}. Download the full repository.")
        contents = target.read_bytes()
        if len(contents) != item["size"] or hashlib.sha256(contents).hexdigest() != item["sha256"]:
            raise RuntimeError(f"Harness integrity check failed: {name}. Restore that file from the verified release commit.")
    return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "version": data["version"], "files_verified": len(files)}


def select_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if platform.system() == "Darwin":
        return "cpu"
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            probe = subprocess.run([executable, "--query-gpu=name", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=10, check=False)
            if probe.returncode == 0 and probe.stdout.strip():
                return "cu130"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "cpu"


def run_step(name: str, command: list[str], environment: dict, *, timeout: int = 1200) -> None:
    print(f"[setup] BEGIN {name}", flush=True)
    try:
        subprocess.run(command, cwd=ROOT, env=environment, timeout=timeout, check=True)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{name} exceeded its {timeout}-second limit. Rerun setup after checking connectivity; completed installations are reused.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{name} failed with exit code {exc.returncode}. See the command output above; setup did not complete.") from exc
    print(f"[setup] COMPLETE {name}", flush=True)


def write_receipt(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="Install/test browser rendering without PyTorch or model weights.")
    parser.add_argument("--torch-backend", choices=("auto", "cu130", "cu126", "cpu"), default="auto",
                        help="auto selects CUDA 13.0 when nvidia-smi sees a GPU, otherwise CPU.")
    parser.add_argument("--with-system-deps", action="store_true", help="Let Playwright install required Linux system libraries; may need administrator access.")
    parser.add_argument("--check-package", action="store_true", help="Verify bundled harness files only; install nothing.")
    args = parser.parse_args(argv)
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error("Use Python 3.11–3.13 for the pinned runtime.")
    try:
        integrity = validate_package()
        print(f"[setup] Verified {integrity['files_verified']} harness files; package {integrity['manifest_sha256']}", flush=True)
        if args.check_package:
            return 0
        if platform.system() not in ("Linux", "Windows", "Darwin"):
            raise RuntimeError("Setup supports Linux, Windows, or macOS. The default GPU path is NVIDIA CUDA on Linux/Windows.")
        if platform.system() == "Darwin" and args.torch_backend not in ("auto", "cpu"):
            raise RuntimeError("CUDA is unavailable on macOS. Use --torch-backend cpu, or --render-only.")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        setup_dir = ROOT / ".harness-setup" / run_id
        setup_dir.mkdir(parents=True, exist_ok=False)
        receipt = {"schema": "rl43d-harness-setup.v1", "ok": False, "package": integrity,
                   "platform": platform.platform(), "python": platform.python_version(),
                   "render_only": args.render_only, "created_utc": datetime.now(timezone.utc).isoformat()}
        receipt_path = setup_dir / "setup.json"
        write_receipt(receipt_path, receipt)
        try:
            env_dir = ROOT / ".venv-harness"
            python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if not python.is_file():
                print("[setup] Creating .venv-harness", flush=True)
                venv.EnvBuilder(with_pip=True, clear=False).create(env_dir)
            environment = os.environ.copy()
            environment["PYTHONNOUSERSITE"] = "1"
            environment.pop("PYTHONPATH", None)
            environment["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
            environment["PIP_NO_INPUT"] = "1"
            environment["PLAYWRIGHT_BROWSERS_PATH"] = str(ROOT / ".harness-browser-cache")
            environment["PLAYWRIGHT_SKIP_BROWSER_GC"] = "1"
            pip = [str(python), "-m", "pip", "install", "--only-binary=:all:", "--retries", "2", "--timeout", "60"]
            if not args.render_only:
                backend = select_backend(args.torch_backend)
                receipt["torch_backend"] = backend
                index = [] if platform.system() == "Darwin" else ["--index-url", "https://download.pytorch.org/whl/" + backend]
                run_step("torch_and_vision", pip + index + ["torch==" + TORCH_VERSION, "torchvision==" + TORCHVISION_VERSION], environment)
                run_step("inference_dependencies", pip + ["-r", str(ROOT / "requirements-inference.txt")], environment)
            run_step("render_dependencies", pip + ["-r", str(ROOT / "requirements-render.txt")], environment)
            browser = [str(python), "-m", "harness.browser_setup"]
            if args.with_system_deps:
                browser.append("--with-system-deps")
            run_step("chromium", browser, environment, timeout=900)
            run_step("dependency_consistency", [str(python), "-m", "pip", "check"], environment, timeout=90)
            smoke_dir = setup_dir / "smoke"
            run_step("cpu_webgl_smoke", [str(python), str(ROOT / "run_harness.py"), "smoke", "--output", str(smoke_dir)], environment, timeout=180)
            receipt["smoke_result"] = str(smoke_dir / "result.json")
            if not args.render_only:
                doctor_dir = setup_dir / "doctor"
                run_step("model_and_environment_check", [str(python), str(ROOT / "run_harness.py"), "doctor", "--output", str(doctor_dir)], environment, timeout=180)
                receipt["doctor_result"] = str(doctor_dir / "result.json")
            installed = subprocess.run([str(python), "-m", "pip", "freeze"], cwd=ROOT, env=environment,
                                       capture_output=True, text=True, timeout=60, check=True)
            (setup_dir / "installed.txt").write_text(installed.stdout, encoding="utf-8")
            receipt["ok"] = True
            receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_receipt(receipt_path, receipt)
            print(f"[setup] READY — verified CPU rendering; receipt: {receipt_path}", flush=True)
            if args.render_only:
                print("[setup] Rendering is ready. Run setup without --render-only before model generation.", flush=True)
            else:
                print("[setup] Next: python run_harness.py run --prompt-file examples/island.txt", flush=True)
            return 0
        except Exception as exc:
            receipt["error"] = f"{type(exc).__name__}: {exc}"
            write_receipt(receipt_path, receipt)
            raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[setup] FAILED — {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
