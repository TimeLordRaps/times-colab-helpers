"""Bound preflight waiting while preserving an existing recoverable runtime.

This setup-only helper never runs authentication, training, or checkpoint I/O.
A separate process owns one fixed deadline. The notebook must atomically finish
preflight AND join that process before native setup or any worker can start.
Expiry wins permanently. A fresh runtime with no recoverable local payload or
active compute is eligible for automatic release. An explicitly admitted warm
resume only interrupts its owned notebook at expiry; its VM is never released.

The public google.colab.runtime.unassign API is used unchanged. Its official
implementation POSTs to this VM's runtime service, then notifies the frontend:
https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py
An API return is not independent proof that provider teardown/billing ended.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

SCHEMA = 'rl43d-preflight-runtime-guard.v1'
DEFAULT_DEADLINE_SECONDS = 300
RELEASE_CALL_SECONDS = 30
MAX_RELEASE_ATTEMPTS = 2
POLL_SECONDS = .1
_ACTIVE = {'starting', 'armed', 'release_due', 'expiring', 'disarming'}


class RuntimeGuardError(RuntimeError):
    pass


class UnsafeRuntime(RuntimeGuardError):
    pass


class PreflightDeadlineExpired(RuntimeGuardError):
    pass


def _proc_start(pid):
    # comm can contain spaces/parentheses; fields after the LAST ')' start at3.
    value = Path('/proc', str(pid), 'stat').read_text()
    return value.rsplit(')', 1)[1].split()[19]


def _runtime_binding():
    address = os.environ.get('TBE_RUNTIME_ADDR', '')
    if not address:
        raise RuntimeGuardError('Colab runtime management is unavailable; authorization was not started.')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return hashlib.sha256((boot+'\0'+address).encode()).hexdigest()


def _public_unassign():
    from google.colab import runtime
    if not callable(getattr(runtime, 'unassign', None)):
        raise RuntimeGuardError('Public Colab runtime release is unavailable; authorization was not started.')
    return runtime.unassign


def _safe_for_release(run_root):
    """Conservative fresh-runtime check, repeated immediately before release."""
    run_root = Path(run_root)
    started, visited = time.monotonic(), 0
    def inventory_error(error):
        raise UnsafeRuntime('Local inventory is incomplete; automatic release is disabled.') from None
    for directory, folders, files in os.walk(run_root, onerror=inventory_error):
        relative = Path(directory).relative_to(run_root).parts
        if relative and relative[0] == '.preflight_runtime_guard':
            folders[:] = []
            continue
        if any((Path(directory)/name).is_symlink() for name in [*folders, *files]):
            raise UnsafeRuntime('Local inventory contains a symbolic link; automatic release is disabled.')
        setup_only = bool(relative and (re.fullmatch(r'setup_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}', relative[0])
                          or relative[0] in {'runtime_native_wheels', 'runtime_browser'}))
        if files and not setup_only:
            raise UnsafeRuntime('Existing campaign/local evidence files are present; automatic release is disabled.')
        visited += len(files)+len(folders)
        if visited > 200000 or time.monotonic()-started > 5:
            raise UnsafeRuntime('Fresh-runtime inventory was incomplete; automatic release is disabled.')
        if 'pending_transaction.json' in files:
            raise UnsafeRuntime('A pending recovery transaction exists; automatic release is disabled.')
        if 'v6_training' in relative or 'v6_training' in folders:
            # Even an empty .pending slot can be a checkpoint serialization
            # already under way. A training state without weights is not fresh.
            raise UnsafeRuntime('Local training state/checkpoint directories exist; automatic release is disabled.')
        if any(name.endswith(('.safetensors', '.pt', '.pth', '.ckpt')) for name in files):
            raise UnsafeRuntime('Local model/checkpoint payload exists; automatic release is disabled.')
    _assert_compute_idle()


def _assert_compute_idle():
    """Exclude active workers and GPU compute before a protected resume."""
    markers = (b'v6_worker.py', b'v6_full_training.py', b'v6_workflow.py', b'v5_campaign.py')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = path.read_bytes()
        except FileNotFoundError:
            continue
        except PermissionError:
            raise UnsafeRuntime('Process inventory is incomplete; automatic release is disabled.') from None
        if any(marker in command for marker in markers):
            raise UnsafeRuntime('An existing workflow worker is active; automatic release is disabled.')
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5, check=False)
    except FileNotFoundError:
        if list(Path('/dev').glob('nvidia[0-9]*')):
            raise UnsafeRuntime('GPU process inventory is unavailable; automatic release is disabled.') from None
    except subprocess.TimeoutExpired:
        raise UnsafeRuntime('GPU process inventory timed out; automatic release is disabled.') from None
    else:
        if result.returncode:
            raise UnsafeRuntime('GPU process inventory failed; automatic release is disabled.')
        if any(line.strip() for line in result.stdout.splitlines()):
            raise UnsafeRuntime('A GPU compute process is active; automatic release is disabled.')


@contextmanager
def _locked(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    with (directory/'state.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read(directory):
    path = Path(directory)/'state.json'
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text())
    except (ValueError, OSError):
        raise RuntimeGuardError('Runtime guard state is unreadable; authorization was not started.') from None
    if state.get('schema') != SCHEMA:
        raise RuntimeGuardError('Unknown runtime guard state; authorization was not started.')
    return state


def _write(directory, state):
    path = Path(directory)/'state.json'
    temporary = path.with_suffix('.tmp')
    state['updated_at_unix'] = time.time()
    with temporary.open('w') as target:
        json.dump(state, target, sort_keys=True)
        target.flush()
        os.fsync(target.fileno())
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def _owned(directory, nonce, binding):
    state = _read(directory)
    if not state or state.get('nonce') != nonce or state.get('runtime_binding') != binding:
        raise RuntimeGuardError('Runtime guard ownership changed; no release or continuation is permitted.')
    return state


def _interrupt_parent(state):
    """Only called after expiry wins and the fresh-runtime check passes."""
    pid = state['parent_pid']
    try:
        if _proc_start(pid) != state['parent_start']:
            return False
        os.kill(pid, signal.SIGINT)
        return True
    except (FileNotFoundError, ProcessLookupError):
        return False


class _ReleaseCallDeadline(RuntimeError):
    pass


def _bounded_unassign():
    # This is exclusively the dedicated watchdog's main thread. No Jupyter
    # handler/timer is touched and no private Colab method is replaced.
    unassign = _public_unassign()
    def deadline(signum, frame):
        raise _ReleaseCallDeadline('Public release call reached its deadline.')
    old = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, RELEASE_CALL_SECONDS)
    try:
        unassign()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _watchdog(directory, nonce, *, release=_bounded_unassign, safety=_safe_for_release,
              interrupt=_interrupt_parent, clock=time.monotonic, binding=None):
    binding = binding or _runtime_binding()
    _public_unassign()  # Capability check before the notebook may ask for consent.
    with _locked(directory):
        state = _owned(directory, nonce, binding)
        if state['phase'] == 'starting':
            state.update(phase='armed')
        if state['phase'] in {'armed', 'release_due', 'disarming'}:
            state.update(watchdog_pid=os.getpid(), watchdog_finished=False)
            _write(directory, state)
    while True:
        with _locked(directory):
            state = _owned(directory, nonce, binding)
            if state['phase'] == 'disarming':
                state.update(phase='disarmed', watchdog_finished=True)
                _write(directory, state)
                return
            if state['phase'] not in {'armed', 'release_due'}:
                return
            if state['phase'] == 'release_due' or clock() >= state['deadline_monotonic']:
                state.update(phase='expiring', expiry_claimed_at_unix=time.time(),
                             release_reason=state.get('release_reason', 'authorization_deadline'))
                _write(directory, state)
                break
        time.sleep(POLL_SECONDS)
    if state.get('release_mode') == 'interrupt_only':
        # A resume can contain the only local copy of in-flight work. Bound its
        # authorization wait without ever deleting that populated runtime.
        if _runtime_binding() != binding:
            raise UnsafeRuntime('Runtime binding changed; preflight interruption was suppressed.')
        interrupted = interrupt(state) if state.get('interrupt_parent_on_release', True) else False
        with _locked(directory):
            state = _owned(directory, nonce, binding)
            state.update(phase='deadline_interrupted_protected',
                         parent_interrupt_requested=bool(interrupted),
                         runtime_release_requested=False, provider_teardown_verified=False,
                         protected_local_state_preserved=True, watchdog_finished=True)
            _write(directory, state)
        return
    try:
        if _runtime_binding() != binding:
            raise UnsafeRuntime('Runtime binding changed; release was suppressed.')
        safety(state['run_root'])
    except Exception as exc:
        with _locked(directory):
            state = _owned(directory, nonce, binding)
            state.update(phase='release_blocked_safety', failure_type=type(exc).__name__,
                         provider_teardown_verified=False, watchdog_finished=True)
            _write(directory, state)
        return
    # Finishing can no longer win once expiring was committed. Stop the exact
    # blocked notebook preflight so an unsuccessful API request cannot leave
    # OAuth executing indefinitely. Never interrupt a different/restarted PID.
    # An authorization wait needs an interrupt. A NEW guard created only after
    # native setup has already failed can preserve the original traceback by
    # requesting release without sending another interrupt to the notebook.
    interrupted = interrupt(state) if state.get('interrupt_parent_on_release', True) else False
    with _locked(directory):
        state = _owned(directory, nonce, binding)
        state['parent_interrupt_requested'] = bool(interrupted)
        _write(directory, state)
    attempts = []
    for attempt in range(MAX_RELEASE_ATTEMPTS):
        # A retry is a new destructive boundary. The previous request may have
        # stalled while some other cell created evidence or started compute.
        try:
            if _runtime_binding() != binding:
                raise UnsafeRuntime('Runtime binding changed; release was suppressed.')
            safety(state['run_root'])
        except Exception as exc:
            with _locked(directory):
                state = _owned(directory, nonce, binding)
                state.update(phase='release_blocked_safety', failure_type=type(exc).__name__,
                             release_attempts=attempts, provider_teardown_verified=False, watchdog_finished=True)
                _write(directory, state)
            return
        with _locked(directory):
            state = _owned(directory, nonce, binding)
            state.update(release_attempt=attempt+1, release_call_started_at_unix=time.time(),
                         provider_teardown_verified=False)
            _write(directory, state)
        try:
            release()
        except BaseException as exc:
            # The official API can fail while notifying the frontend AFTER its
            # release POST succeeded. Never call that proof of retained/released
            # compute, and never log raw exception text or credentials.
            attempts.append({'attempt': attempt+1, 'outcome': 'unknown', 'error_type': type(exc).__name__})
            if attempt+1 < MAX_RELEASE_ATTEMPTS:
                time.sleep(1)
        else:
            attempts.append({'attempt': attempt+1, 'outcome': 'call_returned'})
            break
    with _locked(directory):
        state = _owned(directory, nonce, binding)
        state.update(phase='release_call_returned' if attempts[-1]['outcome']=='call_returned' else 'release_outcome_unknown',
                     release_attempts=attempts, provider_teardown_verified=False, watchdog_finished=True)
        _write(directory, state)


class PreflightRuntimeGuard:
    """One-shot fresh-runtime guard; setup-failure release may suppress SIGINT."""
    def __init__(self, run_root, *, timeout_seconds=DEFAULT_DEADLINE_SECONDS, session_id=None,
                 interrupt_parent_on_release=True, allow_protected_resume=False):
        self.run_root = Path(run_root).resolve()
        self.directory = self.run_root/'.preflight_runtime_guard'
        self.timeout = float(timeout_seconds)
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= 900:
            raise ValueError('Preflight deadline must be positive and at most900seconds.')
        if type(interrupt_parent_on_release) is not bool:
            raise ValueError('Parent interruption policy must be a boolean.')
        self.interrupt_parent_on_release = interrupt_parent_on_release
        if type(allow_protected_resume) is not bool:
            raise ValueError('Protected resume policy must be a boolean.')
        self.allow_protected_resume = allow_protected_resume
        self.session_id = str(session_id or '')[:128]
        self.pid, self.parent_start = os.getpid(), _proc_start(os.getpid())
        self.nonce = self.binding = self.process = None
        self._continuation_permitted = False
        self._recovery_started = False

    def _owner(self):
        if os.getpid() != self.pid or _proc_start(self.pid) != self.parent_start:
            raise RuntimeGuardError('Only the original notebook process may finish this guard.')

    def _spawn_watchdog(self):
        environment = os.environ.copy()
        for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_STORAGE_READ_TOKEN', 'GOOGLE_APPLICATION_CREDENTIALS'):
            environment.pop(name, None)
        log_path = self.directory/'watchdog.log'
        with log_path.open('ab') as log:
            os.chmod(log_path, 0o600)
            self.process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--watchdog', str(self.directory), '--nonce', self.nonce], stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, env=environment, start_new_session=True, close_fds=True)

    def start(self):
        self._owner()
        if self.nonce is not None:
            raise RuntimeGuardError('This preflight deadline is already started and cannot be reset.')
        self.binding = _runtime_binding()
        _public_unassign()
        self.run_root.mkdir(parents=True, exist_ok=True)
        release_mode = 'fresh_runtime_release'
        try:
            _safe_for_release(self.run_root)
        except UnsafeRuntime:
            if not self.allow_protected_resume:
                raise
            _assert_compute_idle()
            release_mode = 'interrupt_only'
        nonce = uuid.uuid4().hex
        with _locked(self.directory):
            previous = _read(self.directory)
            if previous and previous.get('runtime_binding') == self.binding and previous.get('phase') not in {'disarmed', 'deadline_interrupted_protected'}:
                raise RuntimeGuardError('A previous preflight guard is unresolved; its deadline cannot be reset. No new authorization or training started.')
            state = {'schema': SCHEMA, 'nonce': nonce, 'runtime_binding': self.binding,
                'phase': 'starting', 'run_root': str(self.run_root), 'session_id': self.session_id,
                'parent_pid': self.pid, 'parent_start': self.parent_start,
                'interrupt_parent_on_release': self.interrupt_parent_on_release,
                'release_mode': release_mode,
                'deadline_monotonic': time.monotonic()+self.timeout,
                'timeout_seconds': self.timeout, 'armed_at_unix': time.time(),
                'provider_teardown_verified': False}
            _write(self.directory, state)
        self.nonce = nonce
        self._spawn_watchdog()
        until = min(time.monotonic()+10, state['deadline_monotonic'])
        while time.monotonic() < until:
            with _locked(self.directory):
                current = _owned(self.directory, nonce, self.binding)
            if current['phase'] == 'armed':
                if release_mode == 'interrupt_only':
                    print('[credit guard] %.0fs authorization deadline armed for resume. Timeout stops preflight and preserves the populated runtime.' % self.timeout, flush=True)
                elif self.interrupt_parent_on_release:
                    print('[credit guard] %.0fs authorization/preflight deadline armed. If unfinished, this fresh runtime will request automatic release.' % self.timeout, flush=True)
                else:
                    print('[credit guard] Failed setup: safety checks passed; release watcher armed.', flush=True)
                return self
            if current['phase'] != 'starting' or self.process.poll() is not None:
                break
            time.sleep(.02)
        self.fail_preflight()
        raise RuntimeGuardError('Runtime watchdog did not arm; authorization and training were not started. Check the runtime session before leaving it idle.')

    def fail_preflight(self):
        """Request release promptly on failure; do not cancel the original timer."""
        self._owner()
        if self.nonce is None:
            return {'status': 'not_armed'}
        if self._continuation_permitted:
            return {'status': 'disarmed', 'runtime_release_requested': False}
        restart = False
        with _locked(self.directory):
            state = _owned(self.directory, self.nonce, self.binding)
            if state['phase'] in {'starting', 'armed', 'disarming', 'disarmed', 'release_due'}:
                # A disarm that has not produced a continuation permit cannot
                # strand an idle runtime. The file lock excludes expiry while
                # an old disarming watcher is stopped. Recover once, preserving
                # the original deadline and scope; never restart an expiring one.
                disarm_failed = state['phase'] in {'disarming', 'disarmed'}
                dead = self.process is None or self.process.poll() is not None
                if (disarm_failed or dead) and not self._recovery_started and state.get('watchdog_recoveries', 0) < 1:
                    if self.process is not None and not dead:
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait(timeout=2)
                    self._recovery_started = True
                    state['watchdog_recoveries'] = 1
                    restart = True
                state.update(phase='release_due', release_reason='preflight_failed_or_interrupted')
                _write(self.directory, state)
            phase = state['phase']
        if restart:
            try:
                self._spawn_watchdog()
            except Exception as exc:
                with _locked(self.directory):
                    state = _owned(self.directory, self.nonce, self.binding)
                    state.update(phase='release_watchdog_unavailable', failure_type=type(exc).__name__,
                                 provider_teardown_verified=False)
                    _write(self.directory, state)
                print('[credit guard] Release watchdog unavailable. Use Colab Runtime > Disconnect and delete runtime; release is not verified.', flush=True)
                raise RuntimeGuardError('Release watchdog recovery failed; native setup and training remain blocked.') from None
        if self.interrupt_parent_on_release:
            print('[credit guard] Preflight stopped; guard state=%s. No native setup or training may start.' % phase, flush=True)
        else:
            print('[credit guard] Setup stopped; runtime release request state=%s. Release is not verified.' % phase, flush=True)
        return {'status': phase, 'provider_teardown_verified': False}

    def complete_preflight(self):
        """Only this acknowledged disarm permits any following native/GPU phase."""
        self._owner()
        if self.nonce is None or self.process is None:
            raise RuntimeGuardError('A live preflight guard was required before authorization.')
        with _locked(self.directory):
            state = _owned(self.directory, self.nonce, self.binding)
            if state['phase'] != 'armed' or time.monotonic() >= state['deadline_monotonic']:
                if state['phase'] == 'armed':
                    state.update(phase='release_due', release_reason='authorization_deadline')
                    _write(self.directory, state)
                raise PreflightDeadlineExpired('Authorization/preflight deadline elapsed or release began. This invocation cannot start native setup or training.')
            state.update(phase='disarming', preflight_completed_at_unix=time.time())
            _write(self.directory, state)
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.fail_preflight()
            raise RuntimeGuardError('Watchdog disarm was not acknowledged; native setup and training remain blocked.') from None
        with _locked(self.directory):
            state = _owned(self.directory, self.nonce, self.binding)
        if self.process.returncode != 0 or state['phase'] != 'disarmed' or state.get('watchdog_finished') is not True:
            self.fail_preflight()
            raise RuntimeGuardError('Watchdog exit/disarm was not verified; native setup and training remain blocked.')
        self._continuation_permitted = True
        print('[credit guard] Authorization and capacity passed; watchdog disarmed and exited before native setup.', flush=True)
        return {'status': 'disarmed', 'watchdog_exited': True, 'deadline_seconds': self.timeout,
                'runtime_release_requested': False}


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watchdog', required=True)
    parser.add_argument('--nonce', required=True)
    args = parser.parse_args()
    try:
        _watchdog(Path(args.watchdog), args.nonce)
    except BaseException as exc:
        print('[credit guard] Watchdog failed: '+type(exc).__name__+'; runtime release is not verified.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
