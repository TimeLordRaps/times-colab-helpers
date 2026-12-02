"""V6.6.6 setup-only recovery for causal-conv1d 1.7.0.

No campaign reads/writes, no model downloads, and no dependency upgrades.
Official artifacts, pinned on 2026-11-08:
  https://github.com/unslothai/unsloth/releases/expanded_assets/prebuilt-wheels-cu13
  https://pypi.org/pypi/causal-conv1d/1.7.0/json
The existing v5_native_kernels.py numerical/dispatch gate must still run afterward.
"""
from __future__ import annotations
import argparse
import email.utils
import hashlib
import http.client
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

VERSION = "1.7.0"
SCHEMA = "rl43d-native-install-recovery.v1"
WHEEL_BASE = "https://github.com/unslothai/unsloth/releases/download/prebuilt-wheels-cu13/"
WHEELS = {
    "2.13": ("causal_conv1d-1.7.0+cu13torch2.13cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
             "6f1680673cdd6088a4b96b36f58cf38240a637241117a4e4936bf80e843889e6"),
    "2.14": ("causal_conv1d-1.7.0+cu13torch2.14cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
             "ab41ee29fcc9a287eb5e1d5597553e2fc1d0bda6aa6ce4016e18875dd98544eb"),
}
SDIST_URL = "https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/causal_conv1d-1.7.0.tar.gz"
SDIST_SHA256 = "3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b"
PROTECTED = ("torch", "triton", "transformers", "unsloth", "unsloth_zoo", "peft",
             "bitsandbytes", "fla-core", "huggingface_hub", "datasets")
TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
MAX_DOWNLOAD_BYTES = 768 * 1024 * 1024


def say(message):
    print("[kernels] [native install] " + str(message), flush=True)


def safe_error(exc):
    value = str(exc)
    value = re.sub(r"\bhf_[A-Za-z0-9]{8,}\b", "[REDACTED]", value)
    # Do not log signed redirect URLs or environment values.
    value = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[REDACTED_QUERY]", value)
    return (type(exc).__name__ + ": " + value)[-1500:]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def allowed_url(url):
    p = urllib.parse.urlsplit(url)
    host = (p.hostname or "").lower()
    if p.scheme != "https" or p.username or p.password or p.port not in (None, 443):
        raise ValueError("Artifact URL must be credential-free HTTPS.")
    if host not in {"github.com", "files.pythonhosted.org"} and not host.endswith(".githubusercontent.com"):
        raise ValueError("Artifact redirect is not on the approved publisher hosts.")
    return url


class ApprovedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def retry_delay(headers, attempt, wall_time=None):
    delay = (5, 15, 30)[min(attempt, 2)]
    value = (headers or {}).get("Retry-After")
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = email.utils.parsedate_to_datetime(value).timestamp() - (time.time() if wall_time is None else wall_time)
            except (TypeError, ValueError, OverflowError):
                seconds = 0
        delay = max(delay, seconds)
    return max(0, delay)


def download_verified(url, path, expected_sha, *, max_seconds=360, attempts=3,
                      opener=None, sleep=time.sleep, clock=time.monotonic, emit=say):
    """Bounded GET retries; resume partials only with matching Content-Range.

    A completed artifact is usable ONLY after the independently pinned SHA-256
    matches. An HTML error page, truncated response, or wrong wheel never installs.
    """
    allowed_url(url)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("A pinned SHA-256 is required.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if path.is_file():
        if sha256(path) == expected_sha:
            emit("Verified cached artifact: " + path.name)
            return path
        path.rename(path.with_name(path.name + ".corrupt-" + uuid.uuid4().hex[:8]))
        emit("Quarantined mismatched installer artifact; campaign files are untouched.")
    if partial.is_file() and sha256(partial) == expected_sha:
        partial.replace(path)
        emit("Verified completed partial download: " + path.name)
        return path
    open_url = opener or urllib.request.build_opener(ApprovedRedirect()).open
    deadline = clock() + max_seconds
    last_error = "No transfer attempted."
    for attempt in range(attempts):
        if clock() >= deadline:
            break
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset > MAX_DOWNLOAD_BYTES:
            partial.unlink()
            offset = 0
        headers = {"User-Agent": "RL43D-native-install/6.6.6", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = "bytes=" + str(offset) + "-"
        emit("Download attempt %d/%d: %s; cached %.1f MiB" %
             (attempt + 1, attempts, path.name, offset / 1024**2))
        response_headers = {}
        retry = True
        try:
            request = urllib.request.Request(url, headers=headers, method="GET")
            with open_url(request, timeout=max(1, min(30, deadline - clock()))) as response:
                allowed_url(response.geturl())
                response_headers = response.headers
                status = response.getcode()
                content_type = response_headers.get("Content-Type", "").lower()
                if "text/html" in content_type or "application/json" in content_type:
                    raise ValueError("Server returned an error document instead of a package.")
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response_headers.get("Content-Range", ""))
                    if not match or int(match.group(1)) != offset:
                        raise ValueError("Invalid partial-download range.")
                    total_expected = int(match.group(3))
                    mode = "ab" if offset else "wb"
                elif status == 200:
                    offset = 0  # Server ignored Range; overwrite partial, never concatenate.
                    mode = "wb"
                    length = response_headers.get("Content-Length")
                    total_expected = int(length) if length else None
                else:
                    raise ValueError("Unexpected download status: " + str(status))
                if total_expected is not None and total_expected > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Artifact exceeds the installer download bound.")
                total, last_print = offset, clock()
                with partial.open(mode) as stream:
                    while True:
                        if clock() >= deadline:
                            raise TimeoutError("Artifact download time budget exhausted.")
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > MAX_DOWNLOAD_BYTES:
                            raise ValueError("Artifact exceeds the installer download bound.")
                        stream.write(block)
                        if clock() - last_print >= 15:
                            emit("Downloading %s: %.1f MiB" % (path.name, total / 1024**2))
                            last_print = clock()
                if total_expected is not None and total != total_expected:
                    raise EOFError("Incomplete transfer: %d/%d bytes" % (total, total_expected))
            if sha256(partial) != expected_sha:
                partial.rename(partial.with_name(partial.name + ".corrupt-" + uuid.uuid4().hex[:8]))
                raise ValueError("Artifact SHA-256 does not match its publisher pin.")
            partial.replace(path)
            emit("Publisher SHA-256 verified: " + path.name)
            return path
        except urllib.error.HTTPError as exc:
            response_headers = exc.headers
            last_error = "HTTP " + str(exc.code)
            retry = exc.code in TRANSIENT_HTTP
            if exc.code == 416 and partial.exists():
                partial.unlink()  # Only our incomplete transport scratch file.
                retry = True
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, EOFError, ValueError) as exc:
            last_error = safe_error(exc)
        emit("Transfer did not complete: " + last_error)
        if not retry or attempt + 1 >= attempts:
            break
        delay = retry_delay(response_headers, attempt)
        if clock() + delay >= deadline:
            emit("Provider retry delay exceeds the transfer budget; switching recovery route.")
            break
        emit("Retrying in %.0f seconds (bounded recovery, not a workflow restart)." % delay)
        sleep(delay)
    raise RuntimeError("Verified artifact unavailable after bounded recovery: " + path.name + "; " + last_error)


def package_snapshot():
    result = {}
    for name in PROTECTED:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def assert_environment_unchanged(before, after):
    changed = {name: [before.get(name), after.get(name)] for name in PROTECTED if before.get(name) != after.get(name)}
    if changed:
        raise RuntimeError("Protected runtime packages changed unexpectedly: " + json.dumps(changed, sort_keys=True))


RUNTIME_CODE = r'''
import json, platform, sys, torch
from torch.utils.cpp_extension import CUDA_HOME
print(json.dumps({"python_tag":"cp%d%d"%sys.version_info[:2],
 "python":platform.python_version(),"torch":str(torch.__version__),
 "cuda":str(torch.version.cuda),"abi":bool(torch._C._GLIBCXX_USE_CXX11_ABI),
 "platform":sys.platform,"machine":platform.machine().lower(),
 "capability":list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
 "cuda_home":str(CUDA_HOME) if CUDA_HOME else None}))
'''
PROBE_CODE = r'''
import json, importlib, importlib.metadata as m, importlib.machinery as machinery
try:
    import torch
    version=m.version("causal-conv1d")
    if version.split("+")[0] != "1.7.0":
        raise RuntimeError("Expected causal-conv1d 1.7.0, observed " + version)
    ext=importlib.import_module("causal_conv1d_cuda")
    origin=getattr(ext,"__file__","")
    if not any(origin.endswith(s) for s in machinery.EXTENSION_SUFFIXES):
        raise RuntimeError("Native extension is not a compiled shared library")
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    if not torch.cuda.is_available(): raise RuntimeError("No CUDA device")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(3407)
        x=(torch.randn(2,64,16,device="cuda",dtype=torch.bfloat16)*.1).requires_grad_()
        w=(torch.randn(64,4,device="cuda",dtype=torch.bfloat16)*.1).requires_grad_()
        y=causal_conv1d_fn(x,w,activation="silu")
        ref=torch.nn.functional.silu(torch.nn.functional.conv1d(x.float(),w.float().unsqueeze(1),padding=3,groups=64)[...,:16])
        torch.testing.assert_close(y.float(),ref,rtol=.08,atol=.01)
        y.float().square().mean().backward()
        torch.cuda.synchronize()
        if not torch.isfinite(y).all() or x.grad is None or w.grad is None or not torch.isfinite(x.grad).all() or not torch.isfinite(w.grad).all():
            raise RuntimeError("Nonfinite or missing native gradients")
    print(json.dumps({"ok":True,"version":version,"extension":origin,"cuda_forward_backward_verified":True}))
except Exception as exc:
    print(json.dumps({"ok":False,"error_type":type(exc).__name__,"error":str(exc)[-1000:]}))
'''


def run_command(args, log, seconds, *, env=None):
    """Real process result, bounded wall time, process-group cleanup on interrupt."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= seconds:
                    raise TimeoutError("Subprocess time budget exhausted; log: " + str(log))
                time.sleep(min(2, max(.05, seconds - elapsed)))
                if int(elapsed) // 30 != int(time.monotonic() - started) // 30:
                    say(log.stem + " active; %.0fs elapsed; log: " % (time.monotonic() - started) + str(log))
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    if process.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace")[-3500:]
        raise RuntimeError("Subprocess failed with exit %s; log: %s\n%s" % (process.returncode, log, tail))
    return log


def last_json(log):
    for line in reversed(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    raise RuntimeError("Subprocess did not return a JSON result: " + str(log))


def native_probe(log):
    try:
        return last_json(run_command([sys.executable, "-u", "-c", PROBE_CODE], log, 180))
    except Exception as exc:
        return {"ok": False, "error": safe_error(exc)}


def select_wheel(runtime):
    mm = ".".join(runtime["torch"].split(".")[:2])
    if (runtime.get("platform") == "linux" and runtime.get("machine") in {"x86_64", "amd64"}
            and runtime.get("python_tag") == "cp313" and runtime.get("abi") is True
            and runtime.get("cuda", "").split(".")[0] == "13"):
        return WHEELS.get(mm)
    return None


def validate_wheel(path, *, expected_sha=None):
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.tags import sys_tags
    path = Path(path)
    if expected_sha and sha256(path) != expected_sha:
        raise ValueError("Wheel checksum mismatch.")
    name, version, _, tags = parse_wheel_filename(path.name)
    if canonicalize_name(name) != "causal-conv1d" or version.base_version != VERSION:
        raise ValueError("Unexpected wheel package/version.")
    if not tags.intersection(set(sys_tags())):
        raise ValueError("Wheel does not match this Python/platform.")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if sum(x.file_size for x in entries) > 2 * 1024**3:
            raise ValueError("Expanded wheel exceeds the inspection bound.")
        if archive.testzip() is not None:
            raise ValueError("Corrupt wheel archive.")
        if not any(x.filename.startswith("causal_conv1d_cuda") and x.filename.endswith(".so") for x in entries):
            raise ValueError("Wheel is missing the required native CUDA extension.")
    return path


def install_wheel(path, logs, label):
    validate_wheel(path)
    run_command([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                 "--force-reinstall", str(path)], logs / (label + ".log"), 180)
    check = native_probe(logs / (label + "_probe.log"))
    if check.get("ok") is not True:
        raise RuntimeError("Installed package failed native CUDA probe: " + json.dumps(check))
    return check


def prepare_build_tools(logs):
    # Only install missing build helpers. Existing helpers and runtime pins stay put.
    missing = []
    for package in ("setuptools", "wheel", "packaging", "ninja"):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            missing.append(package)
    if missing:
        run_command([sys.executable, "-m", "pip", "install", "--no-deps", "--retries", "3",
                     "--timeout", "30", *missing], logs / "build_helpers.log", 240)


def build_environment(runtime, cache):
    home = runtime.get("cuda_home")
    nvcc = str(Path(home) / "bin/nvcc") if home else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        raise RuntimeError("No native CUDA compiler found for source recovery; no slow fallback is allowed.")
    env = os.environ.copy()
    env.update(CAUSAL_CONV1D_FORCE_BUILD="TRUE", CAUSAL_CONV1D_SKIP_CUDA_BUILD="FALSE",
               MAX_JOBS="2", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
    # Never force an ABI different from torch. An inherited override must not win.
    env.pop("CAUSAL_CONV1D_FORCE_CXX11_ABI", None)
    env.pop("CAUSAL_CONV1D_LOCAL_VERSION", None)
    env["CUDA_HOME"] = str(Path(nvcc).resolve().parent.parent)
    env["PATH"] = str(Path(nvcc).parent) + os.pathsep + env.get("PATH", "")
    env["TORCH_EXTENSIONS_DIR"] = str(cache / "build_extensions")
    return env


def build_source(runtime, cache, logs):
    env = build_environment(runtime, cache)
    compiler_log = run_command([str(Path(env["CUDA_HOME"]) / "bin/nvcc"), "--version"], logs / "nvcc.log", 30)
    compiler = re.search(r"release\s+(\d+)\.(\d+)", compiler_log.read_text())
    if not compiler or compiler.group(1) != runtime["cuda"].split(".")[0]:
        raise RuntimeError("CUDA compiler/PyTorch major versions differ; refusing an incompatible build.")
    prepare_build_tools(logs)
    source = download_verified(SDIST_URL, cache / "causal_conv1d-1.7.0.tar.gz", SDIST_SHA256, max_seconds=150)
    build_dir = cache / ("build-" + uuid.uuid4().hex[:8])
    build_dir.mkdir()
    say("Wheel route unavailable; building the SHA-256-verified 1.7.0 source with the existing CUDA/PyTorch. MAX_JOBS=2.")
    run_command([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                 "--no-index", "--no-cache-dir", "--wheel-dir", str(build_dir), str(source)],
                logs / "source_build.log", 1500, env=env)
    built = list(build_dir.glob("causal_conv1d-*.whl"))
    if len(built) != 1:
        raise RuntimeError("Source recovery did not produce exactly one native wheel.")
    wheel = validate_wheel(built[0])
    installed = install_wheel(wheel, logs, "source_install")
    saved = cache / wheel.name
    shutil.copy2(wheel, saved)
    write_json(cache / "built_wheel.json", {"schema": SCHEMA, "runtime": runtime,
               "filename": saved.name, "sha256": sha256(saved), "source_sha256": SDIST_SHA256})
    return installed, saved


def ensure_native(cache_root, logs):
    cache_root, logs = Path(cache_root), Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    before = package_snapshot()
    receipt = {"schema": SCHEMA, "status": "running", "attempts": [],
               "protected_packages_before": before, "campaign_state_modified": False,
               "full_native_dispatch_preflight": "required_next_not_claimed_by_installer"}
    receipt_path = logs / "native_install_receipt.json"
    write_json(receipt_path, receipt)
    try:
        runtime = last_json(run_command([sys.executable, "-u", "-c", RUNTIME_CODE], logs / "runtime.json.log", 120))
        receipt["runtime"] = runtime
        if runtime.get("platform") != "linux" or runtime.get("capability") is None:
            raise RuntimeError("This notebook requires a Linux CUDA runtime.")
        key = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()[:20]
        cache = cache_root / key
        cache.mkdir(parents=True, exist_ok=True)
        installed = native_probe(logs / "existing_native_probe.log")
        receipt["existing_probe"] = installed
        if installed.get("ok") is True:
            receipt.update(status="ready", route="already_installed", native_probe=installed)
            say("Existing native CUDA forward/backward passed; no installation needed.")
            return receipt
        say("Native package needs recovery: " + str(installed.get("error_type", "probe_failed")) + ": " + str(installed.get("error", ""))[:300])
        built_receipt = cache / "built_wheel.json"
        if built_receipt.is_file():
            try:
                entry = json.loads(built_receipt.read_text())
                if (entry.get("runtime") != runtime or entry.get("source_sha256") != SDIST_SHA256
                    or Path(entry["filename"]).name != entry["filename"]
                    or not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", "")))):
                    raise ValueError("Cached build identity mismatch.")
                wheel = validate_wheel(cache / entry["filename"], expected_sha=entry["sha256"])
                installed = install_wheel(wheel, logs, "cached_build_install")
                receipt.update(status="ready", route="cached_source_build", native_probe=installed,
                               artifact_sha256=sha256(wheel))
                return receipt
            except Exception as exc:
                receipt["attempts"].append({"route":"cached_source_build", "error":safe_error(exc)})
                say("Cached build unusable; continuing bounded recovery.")
        selected = select_wheel(runtime)
        if selected:
            name, expected_sha = selected
            try:
                wheel = download_verified(WHEEL_BASE + name, cache / name, expected_sha)
                validate_wheel(wheel, expected_sha=expected_sha)
                installed = install_wheel(wheel, logs, "publisher_wheel_install")
                receipt.update(status="ready", route="publisher_wheel", native_probe=installed,
                               artifact_sha256=expected_sha, artifact_url=WHEEL_BASE + name)
                return receipt
            except Exception as exc:
                receipt["attempts"].append({"route":"publisher_wheel", "error":safe_error(exc)})
                write_json(receipt_path, receipt)
                say("Pinned wheel recovery exhausted; trying independent source distribution.")
        installed, wheel = build_source(runtime, cache, logs)
        receipt.update(status="ready", route="source_build", native_probe=installed,
                       artifact_sha256=sha256(wheel), source_sha256=SDIST_SHA256, source_url=SDIST_URL)
        return receipt
    except BaseException as exc:
        receipt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=safe_error(exc))
        raise
    finally:
        after = package_snapshot()
        receipt["protected_packages_after"] = after
        receipt["protected_packages_unchanged"] = before == after
        if before != after:
            receipt["status"] = "failed"
        write_json(receipt_path, receipt)
        assert_environment_unchanged(before, after)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    def terminated(signum, frame):
        raise KeyboardInterrupt("Native installation interrupted; preserving all campaign state.")
    previous_handler = signal.signal(signal.SIGTERM, terminated)
    try:
        result = ensure_native(args.cache, args.logs)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    if result.get("status") != "ready":
        raise RuntimeError("Native installation is not ready.")
    say("Installation ready via " + result["route"] + "; next: unchanged native dispatch/numerical preflight.")


if __name__ == "__main__":
    main()
