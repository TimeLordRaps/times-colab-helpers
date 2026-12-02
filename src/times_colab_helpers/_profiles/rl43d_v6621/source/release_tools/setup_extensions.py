#!/usr/bin/env python3
"""Install the same-repository release tools in isolated, reusable environments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import uuid
import venv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Seed through the host pip's supported --python interface. Colab's system
# Python can create a venv while its ensurepip subprocess is unavailable.
BOOTSTRAP_PIP = 'pip==26.2.2'

ENVIRONMENT_PROBE = r'''
import json, os, subprocess, sys, sysconfig
from pathlib import Path
folder = Path(sys.argv[1]).resolve()
prefix = Path(sys.prefix).resolve()
isolated = prefix == folder and prefix != Path(sys.base_prefix).resolve()
paths = {key: sysconfig.get_path(key) for key in ('purelib', 'platlib', 'scripts')}
isolated = isolated and all(Path(value).resolve().is_relative_to(folder) for value in paths.values())
cfg = folder / 'pyvenv.cfg'
settings = dict((key.strip().lower(), value.strip().lower())
                for key, value in (line.split('=', 1) for line in cfg.read_text().splitlines() if '=' in line))
isolated = isolated and settings.get('include-system-site-packages') == 'false'
result = {'prefix': str(prefix), 'base_prefix': sys.base_prefix,
          'executable': sys.executable, 'paths': paths, 'isolated': isolated,
          'pip_ready': False}
if isolated:
    try:
        import pip
        result['pip_version'] = pip.__version__
        result['pip_path'] = pip.__file__
        result['pip_owned_by_environment'] = Path(pip.__file__).resolve().is_relative_to(folder)
        check = subprocess.run([sys.executable, '-I', '-m', 'pip', '--version'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        result['pip_exit_code'] = check.returncode
        result['pip_ready'] = result['pip_owned_by_environment'] and check.returncode == 0
        if not result['pip_ready']:
            result['pip_error'] = check.stderr[-2000:]
    except (Exception, SystemExit) as exc:
        result['pip_error_type'] = type(exc).__name__
print(json.dumps(result, sort_keys=True))
raise SystemExit(0 if isolated else 3)
'''


def python_path(folder):
    return Path(folder) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def installation_environment(values):
    """Keep proxy/certificate access, but never inherit an installation target."""
    environment = dict(values)
    for variable in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_ROOT', 'PIP_USER', 'PIP_EXTRA_INDEX_URL'):
        environment.pop(variable, None)
    environment.update(PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                       PIP_NO_INPUT='1', PIP_CONFIG_FILE=os.devnull)
    return environment


def run_step(name, command, *, environment, output, timeout=1800):
    """One bounded attempt, visible heartbeat; logs do not become notebook bulk."""
    path = output / (name + '.log')
    print('[extensions setup] BEGIN ' + name, flush=True)
    started = time.monotonic()
    from release_tools.process_control import WindowsJob, spawn_group, stop_group
    with path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, **spawn_group())
        job = None
        try:
            if os.name == 'nt':
                job = WindowsJob(process.pid)
            while True:
                try:
                    code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    print('[extensions setup] %s running %.0fs; log: %s' % (name, elapsed, path), flush=True)
                    if elapsed >= timeout:
                        raise TimeoutError('%s exceeded %ds' % (name, timeout))
        finally:
            stop_group(process, job)
    if code:
        tail = path.read_text(encoding='utf-8', errors='replace')[-8000:]
        print(tail, file=sys.stderr)
        raise RuntimeError('%s failed with exit %d; log: %s' % (name, code, path))
    print('[extensions setup] COMPLETE ' + name, flush=True)


def prepare_venv(folder, *, environment, output, name, receipt):
    """Create or repair one isolated environment without invoking ensurepip."""
    environment = installation_environment(environment)
    folder = Path(folder).expanduser().absolute()
    executable = python_path(folder)  # Do not resolve the interpreter symlink.
    if folder.is_symlink():
        raise RuntimeError('Refusing a symbolic-link environment directory.')
    for relative in ('bin', 'Scripts', 'lib', 'Lib', 'lib64', 'pyvenv.cfg'):
        path = folder / relative
        if path.is_symlink() and not path.resolve().is_relative_to(folder.resolve()):
            raise RuntimeError('Environment location points outside its directory: ' + relative)
    created = not executable.is_file()
    if not executable.is_file():
        print('[extensions setup] Creating %s without ensurepip.' % name, flush=True)
        venv.EnvBuilder(with_pip=False, clear=False).create(folder)

    def inspect(label):
        run_step(label, [str(executable), '-I', '-c', ENVIRONMENT_PROBE, str(folder)],
                 environment=environment, output=output, timeout=60)
        return json.loads((output / (label + '.log')).read_text(encoding='utf-8').splitlines()[-1])

    state = {'folder': str(folder), 'created': created, 'ensurepip_used': False,
             'bootstrap_attempts': 0, 'bootstrap_requirement': BOOTSTRAP_PIP}
    receipt.setdefault('environments', {})[name] = state
    before = inspect(name + '_environment_probe')
    state['before'] = before
    if not before['pip_ready']:
        print('[extensions setup] %s has no working local pip; seeding it through the host pip.' % name, flush=True)
        try:
            version = importlib.metadata.version('pip')
            major, minor = (int(part) for part in version.split('.')[:2])
        except (importlib.metadata.PackageNotFoundError, ValueError) as exc:
            raise RuntimeError('The notebook Python needs an installed pip >=22.3 to seed the isolated environment.') from exc
        if (major, minor) < (22, 3):
            raise RuntimeError('The notebook Python needs pip >=22.3 for --python; found ' + version)
        state['host_pip_version'] = version
        state['bootstrap_attempts'] = 1
        # --ignore-installed repairs missing/corrupt pip even when its old
        # distribution metadata lacks RECORD. Writes remain confined to the
        # checked target venv; no base-environment install or removal occurs.
        command = [sys.executable, '-m', 'pip', '--python', str(executable),
                   '--require-virtualenv', 'install', '--only-binary=:all:',
                   '--no-deps', '--ignore-installed', '--retries', '2', '--timeout', '60',
                   '--index-url', 'https://pypi.org/simple', BOOTSTRAP_PIP]
        run_step(name + '_pip_bootstrap', command, environment=environment, output=output, timeout=300)
        after = inspect(name + '_environment_verified')
        if not after['pip_ready']:
            raise RuntimeError(name + ' pip is still unusable after its single bootstrap attempt.')
        state['after'] = after
    else:
        print('[extensions setup] Reusing %s with a verified local pip.' % name, flush=True)
        state['after'] = before
    state['ready'] = True
    return executable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='Also install isolated CPU GGUF conversion dependencies.')
    parser.add_argument('--native', action='store_true', help='Also run the repository native-model setup and real renderer check.')
    parser.add_argument('--render', action='store_true', help='Install Chromium in the local harness cache; no model load.')
    parser.add_argument('--with-system-deps', action='store_true', help='Explicitly allow Playwright to install Linux system libraries.')
    parser.add_argument('--check-package', action='store_true', help='Only verify the extension inventory; install nothing.')
    args = parser.parse_args(argv)
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error('Use Python 3.11, 3.12, or 3.13 for the pinned environments.')
    from release_tools.publish_extensions import _package
    _, integrity = _package(ROOT, lambda msg: print('[extensions setup] ' + msg, flush=True))
    if args.check_package:
        print(json.dumps(integrity, indent=2))
        return 0
    output = ROOT / '.extension-setup' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    receipt = {'schema': 'rl43d-extension-setup.v1', 'ok': False, 'package': integrity,
               'python': platform.python_version(), 'platform': platform.platform(),
               'export_environment_requested': args.export, 'native_requested': args.native,
               'render_requested': args.render, 'model_loaded': False}
    environment = installation_environment(os.environ)
    environment.update(TOKENIZERS_PARALLELISM='false', PLAYWRIGHT_BROWSERS_PATH=str(ROOT / '.harness-browser-cache'),
                       PLAYWRIGHT_SKIP_BROWSER_GC='1')
    try:
        operator = prepare_venv(ROOT / '.venv-release', environment=environment, output=output,
                                name='release', receipt=receipt)
        pip = [str(operator), '-m', 'pip', '--require-virtualenv', 'install', '--only-binary=:all:', '--retries', '2', '--timeout', '60']
        run_step('release_dependencies', pip + ['-r', str(ROOT / 'release_tools/requirements-release.txt')],
                 environment=environment, output=output)
        run_step('release_dependency_check', [str(operator), '-m', 'pip', 'check'], environment=environment, output=output, timeout=120)
        if args.export:
            converter = prepare_venv(ROOT / '.venv-gguf-convert', environment=environment, output=output,
                                    name='converter', receipt=receipt)
            cpip = [str(converter), '-m', 'pip', '--require-virtualenv', 'install', '--only-binary=:all:', '--retries', '2', '--timeout', '60']
            index = [] if platform.system() == 'Darwin' else ['--index-url', 'https://download.pytorch.org/whl/cpu']
            run_step('conversion_cpu_torch', cpip + index + ['torch==2.11.0'], environment=environment, output=output)
            run_step('conversion_dependencies', cpip + ['-r', str(ROOT / 'release_tools/requirements-conversion.txt')],
                     environment=environment, output=output)
            run_step('conversion_dependency_check', [str(converter), '-m', 'pip', 'check'], environment=environment, output=output, timeout=120)
            receipt['converter_python'] = str(converter)
        if args.native:
            script = ROOT / 'setup_harness.py'
            if not script.is_file():
                raise RuntimeError('Download setup_harness.py and the complete original harness from this same model repository.')
            prepare_venv(ROOT / '.venv-harness', environment=environment, output=output,
                         name='native_harness', receipt=receipt)
            command = [sys.executable, str(script)] + (['--with-system-deps'] if args.with_system_deps else [])
            run_step('native_harness_setup', command, environment=environment, output=output, timeout=3600)
        elif args.render:
            command = [str(operator), '-m', 'playwright', 'install']
            if args.with_system_deps:
                command.append('--with-deps')
            command.append('chromium')
            run_step('chromium_install', command, environment=environment, output=output, timeout=1200)
        receipt.update(ok=True, operator_python=str(operator))
        print('[extensions setup] READY: ' + str(operator), flush=True)
        print('[extensions setup] No model generation, benchmark request, conversion, or publication was started.', flush=True)
        return 0
    finally:
        (output / 'setup.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Setup interrupted; stopping owned children.')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except Exception as exc:
        print('[extensions setup] FAILED: ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
