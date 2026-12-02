"""Explicit subprocess execution and lightweight hardware observations.

Importing this module does not inspect the machine, start a process, install
packages, or initialize a GPU. Call the functions when those actions are wanted.
"""

from __future__ import annotations

import codecs
import csv
import io
import math
import os
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .exceptions import CommandError, CommandTimeoutError

_OUTPUT_LIMIT = 1024 * 1024
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:TOKEN|PASSWORD|PASSWD|SECRET|API_?KEY|CREDENTIALS?|PRIVATE_KEY|ACCESS_KEY)(?:$|_)",
    re.IGNORECASE,
)
_NONCREDENTIAL_SETTINGS = {
    "TOKENIZERS_PARALLELISM",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    "HUGGINGFACE_HUB_DISABLE_IMPLICIT_TOKEN",
    "ENABLE_BROWSER_CREDENTIAL_CAPABILITIES",
}
_SECRET_FLAG = re.compile(
    r"^--?(?:.*[-_])?(?:token|password|passwd|secret|api[-_]?key|credential|access[-_]?key)$", re.IGNORECASE
)


@dataclass(frozen=True)
class ProgressEvent:
    """One sanitized command event; ``kind`` is start, output, heartbeat, or end."""

    kind: str
    message: str
    elapsed_seconds: float
    pid: int


@dataclass(frozen=True)
class CommandResult:
    """A completed command and its bounded, sanitized diagnostic tail."""

    argv: tuple[str, ...]
    returncode: int
    elapsed_seconds: float
    output: str
    log_path: str | None

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class _Redactor:
    def __init__(self, environment: Mapping[str, str], arguments: Sequence[str] = ()) -> None:
        values: set[str] = set()
        for name, value in environment.items():
            if value and name.upper() not in _NONCREDENTIAL_SETTINGS and _SECRET_NAME.search(name):
                values.add(value)
                # Multiline private keys must remain protected in line output.
                values.update(line for line in value.splitlines() if line)
        previous_secret = False
        for argument in arguments:
            if previous_secret and argument:
                values.add(argument)
            key, separator, value = argument.partition("=")
            if separator and _SECRET_FLAG.match(key) and value:
                values.add(value)
            previous_secret = bool(_SECRET_FLAG.match(argument))
        self.values = sorted(values, key=len, reverse=True)
        self.overlap = max((len(value) for value in self.values), default=0) + 2048

    def __call__(self, text: str) -> str:
        for value in self.values:
            text = text.replace(value, "[REDACTED]")
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
        text = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1[REDACTED]@", text)
        text = re.sub(r"(?i)\bBearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", text)
        text = re.sub(r"\bhf_[A-Za-z0-9]{6,}\b", "[REDACTED]", text)
        text = re.sub(r"\bgh[pousr]_[A-Za-z0-9]{10,}\b", "[REDACTED]", text)
        text = re.sub(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b", "[REDACTED]", text)
        return text


def sanitize_text(text: str, *, env: Mapping[str, str] | None = None) -> str:
    """Redact known environment secrets and common bearer/token representations."""
    return _Redactor(os.environ if env is None else env)(str(text))


class _WindowsJob:
    """Kill-on-close process ownership; attached before the command is started."""

    def __init__(self, pid: int) -> None:
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("process_time", ctypes.c_longlong),
                ("job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD),
                ("minimum_working_set", ctypes.c_size_t),
                ("maximum_working_set", ctypes.c_size_t),
                ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in (
                    "read_count",
                    "write_count",
                    "other_count",
                    "read_bytes",
                    "write_bytes",
                    "other_bytes",
                )
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("basic", BasicLimits),
                ("io", IOCounters),
                ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t),
            ]

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        api.SetInformationJobObject.restype = wintypes.BOOL
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        api.AssignProcessToJobObject.restype = wintypes.BOOL
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        self.api = api
        self.handle = api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        process = None
        try:
            limits = ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            process = api.OpenProcess(0x0100 | 0x0001 | 0x1000, False, pid)
            if not process or not api.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise
        finally:
            if process:
                api.CloseHandle(process)

    def close(self) -> None:
        if getattr(self, "handle", None):
            handle, self.handle = self.handle, None
            self.api.CloseHandle(handle)


def _stop_process_group(process: subprocess.Popen[bytes], job: _WindowsJob | None = None) -> None:
    """Stop only the process tree this runner created, including its descendants."""
    if job is not None:
        job.close()
    elif os.name == "nt":
        if process.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=5)
    if os.name != "nt":
        # The leader may already have exited while a child still holds pipes.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_command(
    argv: Sequence[str | os.PathLike[str]],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str | None] | None = None,
    timeout: float | None = None,
    log_path: str | os.PathLike[str] | None = None,
    heartbeat_seconds: float = 15,
    callback: Callable[[ProgressEvent], None] | None = None,
    check: bool = True,
) -> CommandResult:
    """Run an argument vector with visible progress and owned-process cleanup.

    ``env`` merges overrides into the current environment; a ``None`` value
    removes that variable. No shell is used. Omitting ``timeout`` imposes no
    hidden time limit. KeyboardInterrupt, timeout, or a callback exception stops
    the owned process group before propagating. Nonzero exits raise
    :class:`CommandError` unless ``check=False``.

    Output and logs redact known environment secrets. The in-memory diagnostic
    tail is limited to one MiB; an explicit ``log_path`` retains the full
    sanitized stream and is created exclusively to protect earlier evidence.
    The callback receives events instead of the default progress printing.
    """
    if isinstance(argv, (str, bytes)) or not argv:
        raise ValueError("argv must be a non-empty argument sequence, not a shell string")
    arguments = tuple(os.fspath(argument) for argument in argv)
    if any(not isinstance(argument, str) or "\x00" in argument for argument in arguments):
        raise ValueError("argv entries must be strings without NUL bytes")
    if not arguments[0]:
        raise ValueError("The executable name cannot be empty")
    for name, value in (("timeout", timeout), ("heartbeat_seconds", heartbeat_seconds)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number")
    if heartbeat_seconds is None:
        raise ValueError("heartbeat_seconds must be a finite positive number")
    environment = os.environ.copy()
    for name, value in (env or {}).items():
        if not isinstance(name, str) or not name or "=" in name or "\x00" in name:
            raise ValueError("Environment variable names must be non-empty strings without '=' or NUL")
        if value is None:
            environment.pop(name, None)
        elif isinstance(value, str) and "\x00" not in value:
            environment[name] = value
        else:
            raise ValueError("Environment values must be strings without NUL bytes, or None")
    redactor = _Redactor(environment, arguments)
    public_arguments = tuple(redactor(argument) for argument in arguments)
    log = None
    log_name = None
    if log_path is not None:
        path = Path(log_path).absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
        log = path.open("x", encoding="utf-8", newline="")
        log_name = str(path)
    process = None
    job = None
    reader = None
    started = time.monotonic()
    output = ""
    pending = ""
    timed_out = False

    def emit(kind: str, message: str) -> None:
        safe = redactor(message)
        event = ProgressEvent(kind, safe, time.monotonic() - started, process.pid if process else -1)
        if callback is not None:
            callback(event)
        elif kind == "output":
            print(safe, end="", flush=True)
        else:
            print(f"[times-colab-helpers] {safe}", flush=True)

    def record(text: str) -> None:
        nonlocal output
        safe = redactor(text)
        output = (output + safe).encode("utf-8")[-_OUTPUT_LIMIT:].decode("utf-8", errors="ignore")
        if log is not None:
            log.write(safe)
            log.flush()
        emit("output", safe)

    try:
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        # Windows starts a standard-library-only gate and assigns its Job
        # Object before releasing the real command. A fast child cannot escape
        # ownership by spawning descendants before the assignment completes.
        launch_arguments = arguments
        if os.name == "nt":
            gate = (
                "import subprocess,sys; "
                "permit=sys.stdin.buffer.read(1); "
                "sys.stdin.close(); "
                "sys.exit(125) if permit != b'1' else None; "
                "sys.exit(subprocess.run(sys.argv[1:],stdin=subprocess.DEVNULL).returncode)"
            )
            launch_arguments = (sys.executable, "-I", "-S", "-c", gate, *arguments)
        process = subprocess.Popen(
            launch_arguments,
            cwd=cwd,
            env=environment,
            stdin=subprocess.PIPE if os.name == "nt" else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            **options,
        )
        if os.name == "nt":
            job = _WindowsJob(process.pid)
            assert process.stdin is not None
            process.stdin.write(b"1")
            process.stdin.flush()
            process.stdin.close()
        events: queue.Queue[bytes | None | BaseException] = queue.Queue(maxsize=64)
        reader_stop = threading.Event()

        def enqueue(item: bytes | None | BaseException) -> None:
            while not reader_stop.is_set():
                try:
                    events.put(item, timeout=0.1)
                    return
                except queue.Full:
                    pass

        def read_output() -> None:
            try:
                assert process is not None and process.stdout is not None
                while not reader_stop.is_set():
                    data = process.stdout.read(8192)
                    if not data:
                        break
                    enqueue(data)
            except BaseException as error:
                enqueue(error)
            finally:
                enqueue(None)

        reader = threading.Thread(target=read_output, name=f"times-colab-command-{process.pid}", daemon=True)
        reader.start()
        emit("start", "Running " + shlex.join(public_arguments))
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        next_heartbeat = started + heartbeat_seconds
        leader_cleaned = False
        while True:
            now = time.monotonic()
            if timeout is not None and now - started >= timeout:
                timed_out = True
                _stop_process_group(process, job)
                break
            if process.poll() is not None and not leader_cleaned:
                _stop_process_group(process, job)
                leader_cleaned = True
            if now >= next_heartbeat:
                emit("heartbeat", f"Still running; elapsed {now - started:.0f} s; PID {process.pid}")
                next_heartbeat = now + heartbeat_seconds
            try:
                item = events.get(timeout=min(0.1, heartbeat_seconds))
            except queue.Empty:
                continue
            if isinstance(item, BaseException):
                raise item
            if item is None:
                pending += decoder.decode(b"", final=True)
                if pending:
                    record(pending)
                    pending = ""
                break
            pending += decoder.decode(item)
            # Keep complete lines together for token/URL redaction. Bound long
            # lines while retaining overlap around any known secret value.
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                record(line + "\n")
            if len(pending) > 262144 + redactor.overlap:
                boundary = len(pending) - redactor.overlap
                # Redact before slicing so a secret spanning the boundary is
                # replaced rather than divided into two visible fragments.
                safe = redactor(pending)
                boundary = max(1, len(safe) - redactor.overlap)
                record(safe[:boundary])
                pending = safe[boundary:]
        if timed_out:
            # Preserve buffered diagnostics, but never wait for an unbounded
            # child-owned pipe after the timeout has been enforced.
            while True:
                try:
                    item = events.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, bytes):
                    pending += decoder.decode(item)
            if pending:
                record(pending)
        returncode = process.wait(timeout=5)
        result = CommandResult(public_arguments, returncode, time.monotonic() - started, output, log_name)
        if timed_out:
            emit("end", f"Stopped after the explicit {timeout:g} s timeout")
            raise CommandTimeoutError(f"Command exceeded its {timeout:g} s timeout", result)
        emit("end", f"Command exited with code {returncode} after {result.elapsed_seconds:.1f} s")
        if check and returncode != 0:
            raise CommandError(f"Command exited with code {returncode}", result)
        return result
    finally:
        if process is not None:
            _stop_process_group(process, job)
            if "reader_stop" in locals():
                reader_stop.set()
            if process.stdout is not None:
                process.stdout.close()
        if reader is not None:
            reader.join(timeout=1)
        if log is not None:
            log.close()


def hardware_info(
    path: str | os.PathLike[str] = ".", *, include_gpu: bool = True, probe_timeout: float = 5
) -> dict[str, Any]:
    """Observe CPU, RAM, local filesystem space, and optional NVIDIA inventory.

    This does not load CUDA or reserve VRAM. GPU absence, probe failure, and a
    successful inventory are distinct states. Filesystem free space is not a
    cloud account quota.
    """
    if (
        isinstance(probe_timeout, bool)
        or not isinstance(probe_timeout, (int, float))
        or not math.isfinite(probe_timeout)
        or probe_timeout <= 0
    ):
        raise ValueError("probe_timeout must be a finite positive number")
    disk = shutil.disk_usage(path)
    memory: dict[str, int | None] = {"total_bytes": None, "available_bytes": None}
    proc_memory = Path("/proc/meminfo")
    if proc_memory.is_file():
        records = {}
        for line in proc_memory.read_text().splitlines():
            name, _, value = line.partition(":")
            parts = value.strip().split()
            if parts and parts[0].isdigit():
                records[name] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
        memory.update(total_bytes=records.get("MemTotal"), available_bytes=records.get("MemAvailable"))
    elif hasattr(os, "sysconf"):
        try:
            memory["total_bytes"] = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            pass
    result: dict[str, Any] = {
        # platform.platform() may invoke an unbounded `uname -p` subprocess.
        "platform": "-".join((platform.system(), platform.release(), platform.machine())),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory": memory,
        "disk": {
            "path": str(Path(path).absolute()),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "scope": "mounted_filesystem",
        },
        "gpu": {"status": "not_requested", "devices": []},
    }
    if not include_gpu:
        return result
    executable = shutil.which("nvidia-smi")
    if executable is None:
        result["gpu"]["status"] = "nvidia_smi_unavailable"
        return result
    try:
        probe = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=probe_timeout,
            check=False,
        )
        if probe.returncode:
            result["gpu"].update(
                status="probe_failed",
                returncode=probe.returncode,
                error=sanitize_text(probe.stderr.strip())[:2000],
            )
        else:
            devices = []
            for row in csv.reader(io.StringIO(probe.stdout)):
                if len(row) != 4:
                    raise ValueError("Unexpected nvidia-smi CSV columns")
                name, total, free, driver = (value.strip() for value in row)
                devices.append(
                    {
                        "name": name,
                        "total_bytes": int(total) * 1024**2,
                        "free_bytes": int(free) * 1024**2,
                        "driver_version": driver,
                    }
                )
            result["gpu"].update(status="observed", devices=devices)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        result["gpu"].update(status="probe_failed", error=sanitize_text(str(error))[:2000])
    return result
