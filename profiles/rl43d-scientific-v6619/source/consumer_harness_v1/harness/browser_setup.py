"""Install the pinned consumer browser without training or private source access.

Ordinary Playwright installation is attempted once. Linux x86-64 can fall back
to the exact same official Chrome-for-Testing archive, verified by size and
SHA256. System dependency installation is an explicit, separate option.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

PLAYWRIGHT_VERSION = "1.64.1"
BROWSER_VERSION = "156.0.8078.4"
BROWSER_REVISION = "1248"
BROWSER_URL = "https://storage.googleapis.com/chrome-for-testing-public/" + BROWSER_VERSION + "/linux64/chrome-headless-shell-linux64.zip"
BROWSER_SHA256 = "c3e50596aef52c58f8fda3c6b3411c33d34c88b177b3ed1c2243359fd3b8ba20"
BROWSER_SIZE = 125797539
INSTALL_TIMEOUT = 180
DOWNLOAD_TIMEOUT = 180
SYSTEM_DEPS_TIMEOUT = 600
ARCHIVE_ROOT = "chrome-headless-shell-linux64"


def _say(message):
    print("[browser setup] " + message, flush=True)


def _verify_descriptor():
    if importlib.metadata.version("playwright") != PLAYWRIGHT_VERSION:
        raise RuntimeError("Install the pinned playwright==" + PLAYWRIGHT_VERSION + " before browser setup.")
    spec = importlib.util.find_spec("playwright")
    if spec is None or spec.origin is None:
        raise RuntimeError("The pinned Playwright package is unavailable.")
    registry = Path(spec.origin).parent / "driver" / "package" / "browsers.json"
    entries = json.loads(registry.read_text(encoding="utf-8"))["browsers"]
    entry = next(item for item in entries if item["name"] == "chromium-headless-shell")
    if str(entry["revision"]) != BROWSER_REVISION or entry["browserVersion"] != BROWSER_VERSION:
        raise RuntimeError("Installed Playwright browser metadata differs from the pinned browser.")


def _stop_owned(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        finally:
            # A wrapper can exit before a TERM-ignoring descendant. The owned
            # session must be cleared even when its original leader has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
    else:
        # This PID belongs to the command just started by this invocation.
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           check=False, timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


def _run(command, environment, timeout):
    _say("Running " + " ".join(command[1:]) + " (limit " + str(timeout) + "s).")
    process = subprocess.Popen(command, env=environment, start_new_session=(os.name == "posix"))
    try:
        return process.wait(timeout=timeout)
    except BaseException:
        _stop_owned(process)
        raise


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def _download_archive(cache):
    archive = cache / "chrome_headless_shell_1248.zip"
    if (not archive.is_symlink() and archive.is_file() and archive.stat().st_size == BROWSER_SIZE
            and _sha256(archive) == BROWSER_SHA256):
        _say("Reusing the verified official browser archive.")
        return archive
    if archive.is_symlink():
        raise RuntimeError("The browser archive cache path is a symlink.")
    descriptor, name = tempfile.mkstemp(prefix=".browser_download_", suffix=".part", dir=cache)
    temporary = Path(name)
    started = last = time.monotonic()
    count, digest = 0, hashlib.sha256()
    _say("Downloading the exact official Chrome-for-Testing fallback (125.8 MB).")
    try:
        with os.fdopen(descriptor, "wb") as target:
            with urllib.request.urlopen(BROWSER_URL, timeout=60) as response:
                # read1 performs at most one underlying buffered read. A
                # trickling server cannot hold a whole multi-megabyte read
                # indefinitely between the monotonic deadline checks.
                read = getattr(response, "read1", response.read)
                while True:
                    if time.monotonic() - started > DOWNLOAD_TIMEOUT:
                        raise TimeoutError("The official browser fallback exceeded its download deadline.")
                    block = read(8 * 1024**2)
                    if not block:
                        break
                    count += len(block)
                    if count > BROWSER_SIZE:
                        raise RuntimeError("Official browser download exceeded its pinned size.")
                    digest.update(block)
                    target.write(block)
                    if time.monotonic() - last > 15:
                        _say("Browser archive: %.1f / %.1f MB." % (count / 1e6, BROWSER_SIZE / 1e6))
                        last = time.monotonic()
            target.flush()
            os.fsync(target.fileno())
        if count != BROWSER_SIZE or digest.hexdigest() != BROWSER_SHA256:
            raise RuntimeError("Official browser archive failed its pinned size/SHA256 check.")
        temporary.replace(archive)
        return archive
    finally:
        temporary.unlink(missing_ok=True)


def _archive_members(archive):
    members, names = archive.infolist(), set()
    if len(members) > 5000 or sum(member.file_size for member in members) > 1024**3:
        raise RuntimeError("The pinned browser archive exceeds extraction bounds.")
    for member in members:
        name = member.filename.rstrip("/")
        path = PurePosixPath(name)
        mode = member.external_attr >> 16
        if (not name or path.is_absolute() or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
                or path.parts[0] != ARCHIVE_ROOT or name in names
                or stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise RuntimeError("The pinned browser archive contains an unsafe or duplicate member.")
        names.add(name)
    return members


def _linux_binary(cache):
    return cache / ("chromium_headless_shell-" + BROWSER_REVISION) / ARCHIVE_ROOT / "chrome-headless-shell"


def _existing_linux_browser(cache):
    binary = _linux_binary(cache)
    if binary.is_symlink() or not binary.is_file():
        return False
    result = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=20, check=False)
    return result.returncode == 0 and result.stdout.strip() == "Google Chrome for Testing " + BROWSER_VERSION


def _install_official_fallback(cache):
    archive = _download_archive(cache)
    target = cache / ("chromium_headless_shell-" + BROWSER_REVISION)
    if target.exists() or target.is_symlink():
        if _existing_linux_browser(cache):
            return
        raise RuntimeError("An unusable browser directory already exists at " + str(target)
                           + "; choose a fresh browser cache directory. Existing files were preserved.")
    with tempfile.TemporaryDirectory(prefix=".browser_extract_", dir=cache) as directory:
        temporary = Path(directory)
        with zipfile.ZipFile(archive) as zipped:
            members = _archive_members(zipped)
            for member in members:
                zipped.extract(member, temporary)
        binary = temporary / ARCHIVE_ROOT / "chrome-headless-shell"
        if not binary.is_file() or binary.is_symlink():
            raise RuntimeError("The verified browser archive has no expected executable.")
        binary.chmod(0o755)
        for crash_handler in temporary.rglob("chrome_crashpad_handler"):
            crash_handler.chmod(0o755)
        # Only this Linux fallback publishes this directory. Refuse even an
        # empty destination that another installer creates after validation.
        import ctypes
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if rename is None:
            raise RuntimeError("Atomic no-replace browser installation is unavailable on this Linux runtime.")
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(temporary), -100, os.fsencode(target), 1):
            raise OSError(ctypes.get_errno(), "Existing browser installation preserved", str(target))
    if not _existing_linux_browser(cache):
        raise RuntimeError("The exact browser could not start. Install its OS libraries with --with-system-deps.")


def ensure_browser(cache_dir=None, *, with_system_deps=False):
    _verify_descriptor()
    cache = Path(cache_dir or os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
                 or Path(__file__).resolve().parents[1] / ".harness-browser-cache").expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(cache))
    linux_x64 = sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64", "amd64")
    if with_system_deps:
        if _run([sys.executable, "-m", "playwright", "install-deps", "chromium"], environment, SYSTEM_DEPS_TIMEOUT):
            raise RuntimeError("System browser dependency installation failed; browser setup stopped.")
    route = "existing_pinned_browser"
    if not (linux_x64 and _existing_linux_browser(cache)):
        try:
            installed = _run([sys.executable, "-m", "playwright", "install", "chromium", "--only-shell",
                              "--no-remove", "--no-progress"], environment, INSTALL_TIMEOUT) == 0
        except subprocess.TimeoutExpired:
            installed = False
            _say("Ordinary Playwright download reached its bounded deadline.")
        if installed:
            route = "playwright_installer"
        elif linux_x64:
            _install_official_fallback(cache)
            route = "verified_official_linux_fallback"
        else:
            raise RuntimeError("Playwright browser installation failed on this platform; no alternate browser was substituted.")
    result = {"playwright_version": PLAYWRIGHT_VERSION, "browser_version": BROWSER_VERSION,
              "browser_revision": BROWSER_REVISION, "browser_cache": str(cache), "installation_route": route,
              "system_dependencies_requested": bool(with_system_deps), "browser_render_smoke_verified": False}
    if route == "verified_official_linux_fallback":
        result["archive"] = {"url": BROWSER_URL, "size": BROWSER_SIZE, "sha256": BROWSER_SHA256}
    (cache / "harness_browser_install.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _say("Pinned browser installation is available; run `python run_harness.py smoke` for the actual WebGL check.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir")
    parser.add_argument("--with-system-deps", action="store_true")
    arguments = parser.parse_args(argv)
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Browser setup was terminated.")
    # Allow an outer setup supervisor to terminate this process without
    # stranding the separately grouped Playwright/node installation children.
    signal.signal(signal.SIGTERM, interrupted)
    try:
        ensure_browser(arguments.cache_dir, with_system_deps=arguments.with_system_deps)
    except (Exception, KeyboardInterrupt) as error:
        print("[browser setup] FAILED: " + type(error).__name__ + ": " + str(error), file=sys.stderr, flush=True)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
