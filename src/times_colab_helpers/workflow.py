"""High-level Colab orchestration with explicit phases and durable receipts.

Heavy scientific backends run in isolated, verified profile workspaces. The
orchestrator owns configuration, progress, cancellation and phase selection;
the profile owns model identity and the registered scientific procedure.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json
from .auth import huggingface_token
from .profiles import Profile
from .runtime import ProgressEvent, run_command, sanitize_text


@dataclass(frozen=True)
class WorkflowResult:
    """Observed workflow outcome; component status is preserved in ``report``."""

    status: str
    report_path: Path
    report: dict[str, Any]

    @property
    def completed(self) -> bool:
        return self.status == "completed"


def _python(environment: Path) -> Path:
    # Resolving this symlink would discard the isolated environment identity.
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class ColabWorkflow:
    """Prepare and run the packaged release/RL workflow.

    Construction and :meth:`plan` have no external side effects. :meth:`prepare`
    writes verified source only. :meth:`run_all` explicitly starts setup,
    private source publication and (by default) the registered RL/RSI pilot.

    Example::

        workflow = ColabWorkflow(
            work_dir="/content/RL43D_Release_Additions",
            drive_root="/content/drive/MyDrive/RL43D_RLVR_RSI",
        )
        result = workflow.run_all()

    Native recovery checkpoints stay on mounted Drive. Only compact reports
    and source amendments go to the private model repository. Existing exact
    terminal experiment reports are reused before GPU setup and model downloads.
    """

    def __init__(
        self,
        work_dir: str | os.PathLike[str] | None = None,
        *,
        drive_root: str | os.PathLike[str] | None = None,
        profile: Profile | str = "rl43d-v6621",
        profile_files: Mapping[str, str | os.PathLike[str]] | None = None,
        python: str | os.PathLike[str] | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
    ) -> None:
        self.profile = Profile.bundled(profile) if isinstance(profile, str) else profile
        if profile_files:
            self.profile = self.profile.with_external_files(profile_files)
        if self.profile.manifest.get("kind") != "release":
            raise ValueError(
                "ColabWorkflow requires a release profile; use ScientificWorkflow for historical replay."
            )
        default_root = (
            self.profile.manifest["default_work_root"] if Path("/content").is_dir() else "./times-colab-work"
        )
        self.work_dir = Path(work_dir or default_root).expanduser().absolute()
        self.drive_root = (
            Path(drive_root or self.profile.manifest["default_drive_root"]).expanduser().absolute()
        )
        self.python = Path(python or sys.executable).expanduser().absolute()
        self.progress = progress
        self.package_root = self.work_dir / (
            "package_" + self.profile.manifest["extension_manifest_sha256"][:16]
        )
        self.native_dir = self.work_dir / ("native_" + self.profile.manifest["source_revision"][:16])
        self.rl_environment = self.work_dir / "rlvr_environment"
        self.publication_dir = self.work_dir / "publication"
        self._report: dict[str, Any] | None = None
        self._logs: Path | None = None
        self._environment: dict[str, str | None] = {}

    def plan(
        self, *, rl: bool = True, publish: bool = True, gguf: bool = False, mirror_benchmarks: bool = False
    ) -> dict[str, Any]:
        """Describe requested work without creating files, probing GPUs or logging in."""
        return {
            "profile": self.profile.describe(),
            "work_dir": str(self.work_dir),
            "drive_root": str(self.drive_root),
            "actions": {
                "private_source_publication": publish,
                "registered_rl_rsi": rl,
                "gguf_export": gguf,
                "original_benchmark_mirror": mirror_benchmarks,
            },
            "historical_scientific_workflow": "not_invoked",
            "model_weights_publication": "not_invoked",
            "visibility_change": "not_invoked",
        }

    def prepare(self) -> Path:
        """Materialize all profile source and assets; no installs or cloud calls."""
        if self.work_dir.is_symlink():
            raise ValueError("Work directory must not be a symbolic link.")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self.profile.materialize(self.package_root)

    def _begin(self) -> None:
        from . import __version__

        session = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self._logs = self.work_dir / "logs" / session
        self._logs.mkdir(parents=True, exist_ok=False)
        self._report = {
            "schema": "times-colab-helpers.workflow-run.v1",
            "package_version": __version__,
            "session_id": session,
            "profile": self.profile.describe(),
            "source_revision": self.profile.manifest["source_revision"],
            "status": "running",
            "phases": {},
            "errors": [],
            "original_scientific_workflow_invoked": False,
        }
        self._save()

    def _save(self) -> None:
        if self._logs is not None and self._report is not None:
            atomic_write_json(self._logs / "run_report.json", self._report)

    def _progress(self, name: str, event: ProgressEvent) -> None:
        if self.progress is not None:
            self.progress(event)
        elif event.kind == "output":
            print(event.message, end="" if event.message.endswith("\n") else "\n", flush=True)
        elif event.kind == "heartbeat":
            print(f"[{name}] running {event.elapsed_seconds:.0f}s — {event.message}", flush=True)

    def _phase(
        self,
        name: str,
        command: Sequence[str | os.PathLike[str]],
        *,
        timeout: float | None,
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        assert self._report is not None and self._logs is not None
        phase: dict[str, Any] = {
            "status": "running",
            "timeout_seconds": timeout,
            "log_path": str(self._logs / f"{name}.log"),
        }
        self._report["phases"][name] = phase
        self._save()
        print(f"[{name}] BEGIN", flush=True)
        started = time.monotonic()
        env: dict[str, str | None] = {
            "PYTHONPATH": str(self.package_root),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            **self._environment,
            **(environment or {}),
        }
        try:
            result = run_command(
                command,
                cwd=self.package_root,
                env=env,
                timeout=timeout,
                log_path=self._logs / f"{name}.log",
                heartbeat_seconds=15,
                callback=lambda event: self._progress(name, event),
            )
            phase.update(status="completed", exit_code=result.returncode)
        except BaseException as exc:
            phase.update(
                status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                error_type=type(exc).__name__,
                error=sanitize_text(
                    str(exc), env={**os.environ, **{k: v for k, v in env.items() if v is not None}}
                ),
            )
            print(f"[{name}] {phase['status'].upper()}: {phase['error']}", flush=True)
            raise
        finally:
            phase["elapsed_seconds"] = round(time.monotonic() - started, 3)
            self._save()
        print(f"[{name}] COMPLETE", flush=True)

    def setup(
        self, mode: str = "operator", *, with_system_deps: bool = False, torch_backend: str = "cu130"
    ) -> Path:
        """Explicitly install/repair one profile environment and verify it.

        Modes: operator (Hub/MCP utilities), native (native generation + renderer),
        render, conversion (CPU GGUF conversion), and rl (registered native RL).
        The original pinned installer and real health probes remain authoritative.
        """
        if mode not in {"operator", "native", "render", "conversion", "rl"}:
            raise ValueError("Unknown environment mode.")
        if torch_backend not in {"cu130", "cpu"}:
            raise ValueError("torch_backend must be cu130 or cpu.")
        self.prepare()
        standalone = self._report is None
        if standalone:
            self._begin()
        try:
            if mode in {"native", "render"}:
                from .native_runtime import prepare_native_runtime

                interpreter = prepare_native_runtime(
                    self.package_root,
                    host_python=self.python,
                    torch_backend=torch_backend,
                    render_only=mode == "render",
                    with_system_deps=with_system_deps,
                    callback=lambda event: self._progress(mode + "_setup", event),
                )
            elif mode == "rl":
                command = [
                    self.python,
                    self.package_root / "release_tools/rlvr_setup.py",
                    "--environment",
                    self.rl_environment,
                    "--torch-backend",
                    torch_backend,
                ]
                if with_system_deps:
                    command.append("--with-system-deps")
                self._phase("rl_runtime_setup", command, timeout=7200)
                receipt = self._read(self.rl_environment / "rlvr_setup_receipt.json")
                if receipt.get("status") != "ready":
                    raise RuntimeError("RL installer did not produce a ready receipt.")
                interpreter = Path(receipt["python"])
            else:
                command = [self.python, self.package_root / "release_tools/setup_extensions.py"]
                if mode != "operator":
                    command.append("--export" if mode == "conversion" else "--" + mode)
                if with_system_deps:
                    command.append("--with-system-deps")
                self._phase(
                    mode + "_setup",
                    command,
                    timeout=7200 if mode == "native" else 3600,
                    environment={
                        "PIP_INDEX_URL": "https://pypi.org/simple",
                        "PIP_EXTRA_INDEX_URL": None,
                        "PIP_PROGRESS_BAR": "off",
                    },
                )
                name = (
                    ".venv-harness"
                    if mode == "native"
                    else ".venv-gguf-convert"
                    if mode == "conversion"
                    else ".venv-release"
                )
                interpreter = _python(self.package_root / name)
            if not interpreter.is_file():
                raise RuntimeError("Installer exited without its declared interpreter.")
            if standalone:
                assert self._report is not None
                self._report["status"] = "completed"
            return interpreter
        except BaseException as exc:
            if standalone:
                assert self._report is not None
                self._report["status"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
            raise
        finally:
            self._save()
            if standalone:
                self._report = None

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError(f"Expected a report object at {path}")
        return value

    def _publication(self) -> dict[str, Any]:
        result = self._read(self.publication_dir / "extensions_release_receipt.json")
        if result.get("verified") is not True or result.get("private") is not True:
            raise RuntimeError("Private publication lacks verified remote readback.")
        assert self._report is not None
        self._report.update(published_release=result["url"], components=result["components"])
        self._save()
        return result

    def _drive_and_gpu(self) -> None:
        from .storage import mount_google_drive

        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        devices = []
        for line in probe.stdout.strip().splitlines():
            name, mib = line.rsplit(",", 1)
            devices.append({"name": name.strip(), "memory_bytes": int(mib.strip()) * 1024**2})
        minimum = self.profile.manifest["minimum_gpu_memory_bytes"]
        if not devices or devices[0]["memory_bytes"] < minimum:
            raise RuntimeError(
                "This full-parameter RL profile requires an 80 GB-class or larger GPU. "
                "Model downloads and training have not started."
            )
        mount_google_drive("/content/drive")
        if not os.path.ismount("/content/drive"):
            raise RuntimeError("Drive must be a real mounted destination before recovery state is written.")
        if not self.drive_root.resolve().is_relative_to(Path("/content/drive/MyDrive").resolve()):
            raise ValueError("drive_root must be inside mounted /content/drive/MyDrive.")
        self.drive_root.mkdir(parents=True, exist_ok=True)
        probe_path = self.drive_root / (".times-write-probe-" + uuid.uuid4().hex)
        payload = os.urandom(64)
        try:
            with probe_path.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if probe_path.read_bytes() != payload:
                raise RuntimeError("Mounted Drive write/readback differs.")
        finally:
            probe_path.unlink(missing_ok=True)
        assert self._report is not None
        self._report.update(
            gpu=devices,
            drive={
                "path": str(self.drive_root),
                "mounted_readback_verified": True,
                "remote_service_durability_attested": False,
            },
        )
        self._save()

    def _run_rl(self, publish_command: list[Any], *, publish: bool, with_system_deps: bool) -> None:
        assert self._logs is not None and self._report is not None
        self._drive_and_gpu()
        interpreter = self.setup("rl", with_system_deps=with_system_deps)
        setup = self._read(self.rl_environment / "rlvr_setup_receipt.json")
        if setup.get("native_cuda_probe_performed") is not True:
            raise RuntimeError("RL setup did not verify its actual native CUDA kernel.")
        self._environment.update(
            PLAYWRIGHT_BROWSERS_PATH=str(self.rl_environment / "browser"), PLAYWRIGHT_SKIP_BROWSER_GC="1"
        )
        self._phase(
            "prepare_native_checkpoint",
            publish_command + ["--download-native", self.native_dir],
            timeout=7200,
        )
        base = self.work_dir / "mimo_base_1f09ddcc1a0ea457"
        self._phase(
            "prepare_frozen_base",
            [interpreter, "-m", "release_tools.rlvr_prepare", "--destination", base],
            timeout=7200,
        )
        config = self._read(self.package_root / "release_tools/rlvr_config.json")
        config["verification"].update(
            vnu_jar=setup["runtime"]["vnu_jar"], acorn_module=setup["runtime"]["acorn_module"]
        )
        config_path = self._logs / "rlvr_runtime_config.json"
        atomic_write_json(config_path, config)
        report_dir = self._logs / "rlvr_result"
        error: BaseException | None = None
        try:
            self._phase(
                "rlvr_rsi_experiment",
                [
                    interpreter,
                    "-m",
                    "release_tools.rlvr_train",
                    "--config",
                    config_path,
                    "--package-root",
                    self.package_root,
                    "--native-dir",
                    self.native_dir,
                    "--base-dir",
                    base,
                    "--drive-root",
                    self.drive_root,
                    "--report-dir",
                    report_dir,
                ],
                timeout=config["operator_budgets"]["maximum_wall_seconds"] + 1800,
            )
        except BaseException as exc:
            error = exc
        report_path = report_dir / "rlvr_report.json"
        if report_path.is_file():
            result = self._read(report_path)
            self._report["rlvr_rsi"] = result
            self._save()
            if publish and not isinstance(error, KeyboardInterrupt):
                try:
                    self._phase(
                        "publish_rlvr_report", publish_command + ["--rlvr-report", report_path], timeout=1800
                    )
                    self._publication()
                except BaseException as publication_error:
                    if error is None or isinstance(publication_error, KeyboardInterrupt):
                        error = publication_error
            if result.get("status") not in {"completed", "no_learning"} and error is None:
                error = RuntimeError("RL experiment did not complete; its actual partial report is retained.")
        elif error is None:
            error = RuntimeError("Trainer exited without its experiment report.")
        if error is not None:
            raise error

    def run_all(
        self,
        *,
        rl: bool = True,
        publish: bool = True,
        gguf: bool = False,
        mirror_benchmarks: bool = False,
        campaign_folder_id: str | None = None,
        with_system_deps: bool = True,
        token: str | None = None,
    ) -> WorkflowResult:
        """Run the declared workflow, resuming exact prior results where available.

        ``rl=False`` performs only selected release operations. ``publish=False``
        suppresses source/report writes to Hugging Face. GGUF conversion and
        original benchmark mirroring are opt-in; existing published components
        are retained. An unsuccessful phase raises after saving its report.
        No action upgrades storage, changes visibility, or promotes RL weights.
        """
        for value in (rl, publish, gguf, mirror_benchmarks, with_system_deps):
            if type(value) is not bool:
                raise TypeError("Workflow switches must be booleans.")
        if mirror_benchmarks and not campaign_folder_id:
            raise ValueError("Original benchmark mirroring requires the explicit campaign_folder_id.")
        self.prepare()
        self._begin()
        assert self._report is not None and self._logs is not None
        self._report["requested"] = self.plan(
            rl=rl, publish=publish, gguf=gguf, mirror_benchmarks=mirror_benchmarks
        )
        try:
            self._environment = (
                {"HF_TOKEN": token or huggingface_token(prompt=True)} if (rl or publish or gguf) else {}
            )
            operator = self.setup("operator")
            publish_command: list[Any] = [
                operator,
                "-m",
                "release_tools.publish_extensions",
                "--package-root",
                self.package_root,
                "--output",
                self.publication_dir,
            ]
            if publish:
                self._phase("private_source_access", publish_command + ["--preflight-only"], timeout=600)
                self._phase("publish_sources", publish_command, timeout=3600)
                published = self._publication()
                previous = published.get("components", {}).get("rlvr_rsi", {})
                if (
                    rl
                    and previous.get("status") in {"completed", "no_learning"}
                    and previous.get("report_path")
                ):
                    self._report["rlvr_rsi"] = {
                        **previous,
                        "terminal_run_reused": True,
                        "observation_source": "fresh_verified_private_repo_report",
                        "gpu_work_started_this_invocation": False,
                    }
                    print(
                        "[rlvr] Reusing the verified terminal result for this exact experiment.", flush=True
                    )
                    rl = False
            if rl:
                self._run_rl(publish_command, publish=publish, with_system_deps=with_system_deps)
            elif "rlvr_rsi" not in self._report:
                self._report["rlvr_rsi"] = {"status": "operator_disabled", "training_started": False}
            additions: list[Any] = []
            if gguf:
                converter = self.setup("conversion")
                self._phase(
                    "prepare_native_for_gguf",
                    publish_command + ["--download-native", self.native_dir],
                    timeout=7200,
                )
                output = self.work_dir / "gguf_q4_k_m"
                self._phase(
                    "gguf_export",
                    [
                        operator,
                        "-m",
                        "release_tools.gguf",
                        "export",
                        "--native-dir",
                        self.native_dir,
                        "--output",
                        output,
                        "--converter-python",
                        converter,
                    ],
                    timeout=16200,
                )
                additions.extend(["--gguf-manifest", output / "gguf_manifest.json"])
            if mirror_benchmarks:
                from google.colab import auth

                auth.authenticate_user()
                output = self.work_dir / "original_benchmark_mirror"
                self._phase(
                    "original_benchmark_mirror",
                    [
                        operator,
                        "-m",
                        "release_tools.benchmark_mirror",
                        "--collect-drive",
                        "--output",
                        output,
                        "--native-manifest",
                        self.package_root / "release_tools/native_source_manifest.json",
                    ],
                    timeout=3600,
                    environment={"RL43D_CAMPAIGN_DRIVE_FOLDER_ID": campaign_folder_id},
                )
                additions.extend(["--benchmark-receipt", output / "benchmark_mirror_receipt.json"])
            if publish and additions:
                self._phase("publish_optional_components", publish_command + additions, timeout=7200)
                self._publication()
            self._report["status"] = "completed"
            self._save()
            result = WorkflowResult("completed", self._logs / "run_report.json", self._report.copy())
            print(f"[workflow] COMPLETE — report: {result.report_path}", flush=True)
            return result
        except BaseException as exc:
            self._report["status"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
            self._report["errors"].append({"type": type(exc).__name__})
            self._save()
            raise
        finally:
            # Drop references to per-run credentials; never mutate global env.
            self._environment = {}
            self._report = None

    def agent(self, *, model_dir: str | os.PathLike[str] | None = None, **kwargs: Any) -> Any:
        """Return a scene adapter after explicit local profile materialization."""
        from .scenes import SceneAgent

        if (
            _python(self.rl_environment).is_file()
            and not _python(self.package_root / ".venv-harness").is_file()
        ):
            kwargs.setdefault("python", _python(self.rl_environment))
            environment = dict(kwargs.pop("environment", {}) or {})
            environment.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(self.rl_environment / "browser"))
            kwargs["environment"] = environment
        else:
            environment = dict(kwargs.pop("environment", {}) or {})
            environment.setdefault(
                "PLAYWRIGHT_BROWSERS_PATH", str(self.package_root / ".harness-browser-cache")
            )
            kwargs["environment"] = environment
        return SceneAgent(self.prepare(), model_dir or self.native_dir, **kwargs)

    def mcp(self, **kwargs: Any) -> Any:
        """Return the stdio MCP server adapter; constructing it does not serve."""
        from .mcp import MCPServer

        kwargs.setdefault("model_dir", self.native_dir)
        if (
            _python(self.rl_environment).is_file()
            and not _python(self.package_root / ".venv-harness").is_file()
        ):
            kwargs.setdefault("worker_python", _python(self.rl_environment))
            environment = dict(kwargs.pop("environment", {}) or {})
            environment.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(self.rl_environment / "browser"))
            kwargs["environment"] = environment
        else:
            environment = dict(kwargs.pop("environment", {}) or {})
            environment.setdefault(
                "PLAYWRIGHT_BROWSERS_PATH", str(self.package_root / ".harness-browser-cache")
            )
            kwargs["environment"] = environment
        return MCPServer(self.prepare(), **kwargs)

    def benchmarks(self, **kwargs: Any) -> Any:
        """Return the original-evidence/rejudge adapter."""
        from .benchmarks import Benchmark

        return Benchmark(self.prepare(), **kwargs)

    def rl_experiment(self, **kwargs: Any) -> Any:
        """Return a lower-level experiment adapter for already prepared inputs."""
        from .rlvr import RLExperiment

        kwargs.setdefault("python", _python(self.rl_environment))
        return RLExperiment(self.prepare(), **kwargs)
