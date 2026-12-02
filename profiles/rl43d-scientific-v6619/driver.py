"""Structured adapter for the separately inventoried V6.6.19 scientific sources.

This file is new orchestration, separately inventoried from the frozen source
registry. It never evaluates notebook cells and never changes import paths.
The caller supplies source/ as the child process's PYTHONPATH and working dir.
An explicit readable-consumer transport amendment preserves the original
scientific identity registries while recording its changed loader bytes.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time

ROOT = Path(__file__).absolute().parent
SOURCE = ROOT / "source"


def _process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[1]), fields[19]
    except (OSError, IndexError, ValueError):
        return None


def _descendants():
    """Snapshot this driver's Linux descendants, including separate sessions."""
    if not Path("/proc").is_dir():
        return {}
    records = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = _process_identity(int(path.name))
            if identity is not None:
                records[int(path.name)] = identity
    owned = {os.getpid()}
    while True:
        new = {pid for pid, (parent, _) in records.items() if parent in owned} - owned
        if not new:
            break
        owned.update(new)
    return {pid: records[pid][1] for pid in owned if pid != os.getpid()}


def _terminate_descendants():
    # The historical supervisor creates independent child sessions. Killing
    # only the outer driver's group would leave those GPU workers alive.
    owned = _descendants()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, started in owned.items():
            identity = _process_identity(pid)
            if identity is None or identity[1] != started:
                continue
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM and owned:
            time.sleep(0.1)


def _on_terminate(signum, frame):
    _terminate_descendants()
    raise KeyboardInterrupt("Scientific adapter received cancellation")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_profile():
    manifest = read_json(ROOT / "manifest.json")
    if manifest.get("schema") != "times-colab-helpers.scientific-profile-manifest.v1":
        raise RuntimeError("Unknown scientific profile manifest")
    files = manifest["files"]
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != set(files) | {"manifest.json"}:
        raise RuntimeError("Scientific profile file inventory changed")
    for name, record in files.items():
        if not isinstance(name, str) or "\\" in name or any(p in {"", ".", ".."} for p in name.split("/")):
            raise RuntimeError("Invalid scientific profile path")
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError("Scientific profile contains a linked or escaping file")
        body = path.read_bytes()
        if len(body) != record["size"] or hashlib.sha256(body).hexdigest() != record["sha256"]:
            raise RuntimeError("Scientific profile bytes changed: " + name)
    config = read_json(ROOT / "config.json")
    if config.get("schema") != "times-colab-helpers.scientific-profile.v1":
        raise RuntimeError("Unknown scientific profile configuration")
    for name, digest in {**config["source_hashes"], **config["setup_only_sources"]}.items():
        if files["source/" + name]["sha256"] != digest:
            raise RuntimeError("Scientific source registry differs from the package inventory")
    amendment = read_json(ROOT / "amendments/readable_consumer_assets_v1.json")
    original = config["original_source_hashes"]
    changed = {name for name in original if original[name] != config["source_hashes"].get(name)}
    if (set(original) != set(config["source_hashes"])
            or changed != set(amendment["changed_python_modules"])):
        raise RuntimeError("Readable-consumer amendment changed an undeclared scientific module")
    for name, record in amendment["changed_python_modules"].items():
        if (original[name] != record["before_sha256"]
                or config["source_hashes"][name] != record["after_sha256"]):
            raise RuntimeError("Readable-consumer amendment source history is inconsistent")
    return config


def validate_hardware(hardware):
    if not isinstance(hardware, dict):
        raise ValueError("Explicit hardware metadata is required for offline configuration")
    memory = hardware.get("memory_GiB")
    if isinstance(memory, bool) or not isinstance(memory, (int, float)) or not math.isfinite(memory) or memory < 70:
        raise ValueError("The full native profile requires a GPU with at least 70 GiB")
    if hardware.get("bf16_supported") is not True:
        raise ValueError("The full native profile requires BF16 support")
    return copy.deepcopy(hardware)


def runtime_preflight(config, work_dir, supplied):
    if platform.system() != "Linux":
        raise RuntimeError("The frozen scientific workflow requires Linux/Colab; generic helpers are separate")
    missing, versions = [], {}
    for requirement in config["runtime_requirements"] + config["additional_runtime_requirements"]:
        name, _, wanted = requirement.partition("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(requirement)
            continue
        versions[name] = actual
        if wanted and actual != wanted:
            missing.append(f"{requirement} (installed {actual})")
    if missing:
        raise RuntimeError("Historical runtime is incomplete: " + "; ".join(missing) + ". Follow this private profile's README before run().")
    if not os.environ.get("HF_TOKEN", "").strip():
        raise RuntimeError("Set HF_TOKEN through the notebook secret/environment before scientific work; no interactive prompt runs in this child")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required before scientific work can begin")
    gpu = torch.cuda.get_device_properties(0)
    hardware = validate_hardware({
        "gpu": gpu.name,
        "memory_GiB": gpu.total_memory / 1024**3,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "free_disk_GiB": shutil.disk_usage(work_dir).free / 1024**3,
    })
    if supplied is not None:
        supplied = validate_hardware(supplied)
        for name in ("gpu", "bf16_supported"):
            if name in supplied and supplied[name] != hardware[name]:
                raise RuntimeError("Supplied hardware differs from the actual runtime: " + name)
        if abs(supplied["memory_GiB"] - hardware["memory_GiB"]) > 0.1:
            raise RuntimeError("Supplied GPU memory differs from the actual runtime")
    # Load credentials only. Authorization must happen in the foreground Colab
    # notebook before this child runs; never open an OAuth flow in a subprocess.
    import google.auth

    google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return hardware, versions


def configure(config, request, hardware):
    from v5_stage_workflow import resolve_campaign
    from v6_workflow import configure as resolve_workflow

    work = Path(request["work_dir"])
    legacy = resolve_campaign(
        copy.deepcopy(config["defaults"]), config["legacy_source_hashes"], hardware,
        work / "legacy", request["session_id"], request["session_started_at_unix"],
    )
    overrides = copy.deepcopy(config["overrides"])
    overrides.update(
        source_hashes=config["source_hashes"], hardware=hardware,
        session_id=request["session_id"], session_started_at_unix=request["session_started_at_unix"],
    )
    bundle = resolve_workflow(
        legacy_cfg=legacy, config=overrides,
        output=work / "full_parameter_campaign_v661_historical_recovery", source_directory=SOURCE,
    )
    if bundle["config"]["campaign_hash"] != config["expected_campaign_hash"]:
        raise RuntimeError("The extracted profile changed the existing ranked campaign identity")
    return bundle, overrides


def main(request):
    if request.get("schema") != "times-colab-helpers.scientific-request.v1":
        raise RuntimeError("Unknown scientific request schema")
    operation = request.get("operation")
    if operation not in {"configure", "run", "phase"}:
        raise ValueError("Unknown scientific operation")
    config = verify_profile()
    phase = request.get("phase")
    if operation == "phase" and phase not in config["phases"]:
        raise ValueError("Unknown scientific phase: " + str(phase))
    work = Path(request["work_dir"])
    if operation == "configure":
        hardware = validate_hardware(request.get("hardware"))
        versions = None
    else:
        hardware, versions = runtime_preflight(config, work, request.get("hardware"))
    bundle, overrides = configure(config, request, hardware)
    if operation == "configure":
        return {"status": "configured", "configuration_verified": True,
                "live_hardware_verified": False, "workflow_started": False, "bundle": bundle}
    from v6_workflow import run, invoke_worker, write_json as scientific_json
    from v6_runall_controller import RunAllController, RunAllPolicy

    if operation == "run":
        result = run(legacy_cfg=bundle["legacy_config"], config=overrides,
                     output=work / "full_parameter_campaign_v661_historical_recovery", source_directory=SOURCE)
        return result
    bundle_path = scientific_json(Path(bundle["output"]) / "workflow" / "invocation_config.json", bundle)
    cfg = bundle["config"]
    controller = RunAllController(Path(bundle["output"]) / "workflow", cfg["run_id"],
        policy=RunAllPolicy(**cfg.get("runall_policy", {"maximum_wall_seconds": None})))
    result = controller.run_step(phase,
        lambda context: invoke_worker(bundle_path, phase, context),
        reconcile=lambda context, pause: invoke_worker(bundle_path, "reconcile", context, pause=pause),
        resume_after_unknown_mutation=True)
    return {"status": "phase_completed", "phase": phase, "result": result,
            "whole_experiment_verified": False, "campaign_hash": cfg["campaign_hash"],
            "runtime_versions": versions, "live_hardware_verified": True}


if __name__ == "__main__":
    request = read_json(sys.argv[1])
    previous_termination = signal.signal(signal.SIGTERM, _on_terminate)
    try:
        result = main(request)
        write_json(request["response"], {"operation": request["operation"], "ok": True, "result": result})
    except BaseException as error:
        # The outer runner sanitizes its full diagnostic stream. The structured
        # failure records only the error class, never credentials or URLs.
        write_json(request["response"], {"operation": request.get("operation"), "ok": False,
                                      "error_type": type(error).__name__})
        raise
    finally:
        _terminate_descendants()
        signal.signal(signal.SIGTERM, previous_termination)
