"""Pinned official llama.cpp dependencies; no model or repository downloads.

The default is the CPU release. CUDA/Vulkan are explicit choices. Archives are
size/SHA checked before safe extraction, and cached binaries are rechecked.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

TAG = 'b12774'
COMMIT = '171527522610996f5f0acf12334e185156ca8f44'
SOURCE = {'name': 'llama.cpp-' + COMMIT + '.tar.gz', 'size': 39780440,
          'sha256': '00fe7d900aac2906edb7fee0a11c7255709f72c022ac1ba54a58984562eaf60c',
          'url': 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/' + COMMIT}
_ASSETS = {
    ('Linux', 'cpu'): [('llama-b12774-bin-ubuntu-x64.tar.gz', 23454685, 'ab5837cca2317cfb7ecb5f85b550934e7355cd9df74cdde6e106581457034dbb')],
    ('Linux', 'vulkan'): [('llama-b12774-bin-ubuntu-vulkan-x64.tar.gz', 37166104, '75b7044df1232bd5bc78ffc753f14a5a44d9f3b5c67228b6103705c57084d02d')],
    ('Linux', 'cuda'): [('llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz', 220356732, '0b21de91989e04e7cca05a320b1c075046ce427b59256ba51038df61e52bd5fe'),
                        ('cudart-llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz', 594377009, 'b8fd3ce0bf1a3f437bcd2b2df81e635828d58f3c9f0606faddbe813d56589590')],
    ('Windows', 'cpu'): [('llama-b12774-bin-win-cpu-x64.zip', 25288075, '44b70b20f3374eec3d16a002beceefef33cc3565678caeb3eea5f6cacba61836')],
    ('Windows', 'vulkan'): [('llama-b12774-bin-win-vulkan-x64.zip', 39160850, 'd29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22')],
    ('Windows', 'cuda'): [('llama-b12774-bin-win-cuda-12.4-x64.zip', 357985904, '7c2f8e99f7ffe244e5cba92e6c2b65f1d04fbabe8d4eb304d3fa200778ccf8f3'),
                          ('cudart-llama-bin-win-cuda-12.4-x64.zip', 391443627, '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6')],
}


def emit(message):
    print('[llama.cpp] ' + str(message), file=sys.stderr, flush=True)


def describe(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError('Expected a regular file: ' + str(p))
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return {'size': p.stat().st_size, 'sha256': h.hexdigest()}


def _matches(path, spec):
    return Path(path).is_file() and not Path(path).is_symlink() and describe(path) == {k: spec[k] for k in ('size', 'sha256')}


def _relative(name):
    if (not name or '\\' in name or '\x00' in name or ':' in name or name.startswith('/')
            or any(x in ('', '.', '..') for x in name.rstrip('/').split('/'))):
        raise ValueError('Unsafe archive member path.')
    return PurePosixPath(name.rstrip('/'))


def _extract(archive, target):
    """Only regular files/directories and in-tree relative symlinks are accepted.

    Symlinks are materialized as regular copies after extraction, so consumers
    cannot redirect subsequent writes through an archive-created link.
    """
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    links, names, expanded = [], set(), 0
    is_zip = zipfile.is_zipfile(archive)
    with (zipfile.ZipFile(archive) if is_zip else tarfile.open(archive, 'r:gz')) as package:
        entries = package.infolist() if is_zip else package.getmembers()
        if len(entries) > 12000:
            raise ValueError('Archive member count exceeds its bound.')
        for entry in entries:
            name = entry.filename if is_zip else entry.name
            relative = _relative(name)
            key = str(relative)
            if key in names:
                raise ValueError('Duplicate archive member.')
            names.add(key)
            output = target.joinpath(*relative.parts)
            if is_zip:
                mode = entry.external_attr >> 16
                directory, link = entry.is_dir(), stat.S_ISLNK(mode)
                regular = not directory and not link and (not stat.S_IFMT(mode) or stat.S_ISREG(mode))
                size = entry.file_size
            else:
                directory, link, regular, size = entry.isdir(), entry.issym(), entry.isfile(), entry.size
                mode = entry.mode
            if not (directory or link or regular):
                raise ValueError('Special or hard-linked archive members are not supported.')
            expanded += size
            if expanded > 3 * 1024**3 or size > 2 * 1024**3:
                raise ValueError('Archive expanded size exceeds its bound.')
            if directory:
                output.mkdir(parents=True, exist_ok=True)
            elif link:
                raw = package.read(entry).decode('utf-8') if is_zip else entry.linkname
                # Official shared-library links are simple same-directory names.
                link_name = _relative(raw)
                links.append((output, output.parent.joinpath(*link_name.parts)))
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with (package.open(entry) if is_zip else package.extractfile(entry)) as stream, output.open('xb') as dest:
                    shutil.copyfileobj(stream, dest, 1024**2)
                if os.name != 'nt':
                    output.chmod(0o755 if mode & 0o111 else 0o644)
        while links:
            pending = []
            for output, source in links:
                if source.is_file() and not source.is_symlink():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, output)
                else:
                    pending.append((output, source))
            if len(pending) == len(links):
                raise ValueError('Archive link target is absent or cyclic.')
            links = pending


def _download(spec, cache, *, max_seconds=600):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec['name']
    if path.exists():
        if _matches(path, spec):
            return path
        raise ValueError('Cached dependency bytes differ; retained for inspection: ' + str(path))
    started = time.monotonic()
    last = started
    fd, temporary = tempfile.mkstemp(prefix='.download_', dir=cache)
    temp = Path(temporary)
    try:
        req = urllib.request.Request(spec['url'], headers={'User-Agent': 'RL43D-GGUF/1.0'})
        with os.fdopen(fd, 'wb') as dest, urllib.request.urlopen(req, timeout=30) as response:
            total = 0
            while block := response.read(1024**2):
                total += len(block)
                if total > spec['size'] or time.monotonic() - started > max_seconds:
                    raise TimeoutError('Dependency download exceeded size or time bound.')
                dest.write(block)
                if time.monotonic() - last > 15:
                    emit('Downloading %s: %.1f / %.1f MB' % (spec['name'], total / 1e6, spec['size'] / 1e6))
                    last = time.monotonic()
        if not _matches(temp, spec):
            raise ValueError('Official dependency archive failed size/SHA256 verification.')
        if path.exists():
            if not _matches(path, spec):
                raise ValueError('A different cache file appeared during download.')
        else:
            os.link(temp, path)  # atomic create, never replace a concurrent destination
        return path
    finally:
        temp.unlink(missing_ok=True)


def stop_owned(process):
    """Bounded cleanup of only the process group started by this module."""
    if os.name == 'nt':
        # A server/quantizer is a single executable, but taskkill also owns any
        # descendants it launched. No name-based or account-wide termination.
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=10)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        # The group may still have a child after its leader has exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Owned subprocess did not acknowledge exit.') from exc


def spawn_options():
    return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}


def run_command(command, log_path, *, timeout, env=None, cwd=None):
    """No shell; complete log and periodic progress; cancellation kills descendants."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started, last = time.monotonic(), time.monotonic()
    with log_path.open('wb') as log:
        process = subprocess.Popen([str(x) for x in command], stdout=log, stderr=subprocess.STDOUT,
                                   env=env, cwd=cwd, **spawn_options())
        try:
            while process.poll() is None:
                if time.monotonic() - started >= timeout:
                    raise TimeoutError('Subprocess exceeded %.0f seconds; log: %s' % (timeout, log_path))
                if time.monotonic() - last >= 15:
                    emit('%s is active (%ds); log %s' % (Path(str(command[0])).name, time.monotonic() - started, log_path))
                    last = time.monotonic()
                time.sleep(.2)
            if process.returncode:
                raise RuntimeError('Subprocess exited %d; log: %s' % (process.returncode, log_path))
        except BaseException:
            stop_owned(process)
            raise
    return {'exit_code': process.returncode, 'elapsed_seconds': time.monotonic() - started, 'log': str(log_path)}


@contextmanager
def _cache_lock(path):
    # Bounded fail-fast lock; a crashed setup leaves a visible lock instead of
    # silently replacing another installation. An intact cache never needs it.
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError('Dependency installation is already locked: ' + str(path)) from exc
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        Path(path).unlink(missing_ok=True)


def _install(specs, destination, cache):
    receipt = destination / 'installation.json'
    if destination.exists():
        if destination.is_symlink() or not receipt.is_file():
            raise ValueError('Dependency destination exists without a verified installation receipt.')
        state = json.loads(receipt.read_text())
        if state.get('archives') != specs or state.get('commit') != COMMIT:
            raise ValueError('Cached dependency installation identity changed.')
        for name, expected in state['files'].items():
            _relative(name)
            if not _matches(destination / name, expected):
                raise ValueError('Cached dependency installation bytes changed: ' + name)
        return state
    with _cache_lock(destination.with_name(destination.name + '.lock')):
        stage = Path(tempfile.mkdtemp(prefix='.install_', dir=destination.parent))
        try:
            for index, spec in enumerate(specs):
                archive = _download(spec, cache)
                _extract(archive, stage / ('part_%d' % index))
            files = {str(p.relative_to(stage)).replace(os.sep, '/'): describe(p)
                     for p in sorted(stage.rglob('*')) if p.is_file()}
            state = {'commit': COMMIT, 'tag': TAG, 'archives': specs, 'files': files}
            (stage / 'installation.json').write_text(json.dumps(state, sort_keys=True, indent=2) + '\n')
            if destination.exists():
                raise ValueError('Dependency destination appeared while installing.')
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return state


def ensure_tools(cache_dir, *, backend='cpu', need_source=False):
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    system, machine = platform.system(), platform.machine().lower()
    if machine not in {'x86_64', 'amd64'} or (system, backend) not in _ASSETS:
        raise ValueError('Pinned binaries support Linux/Windows x86_64; select cpu, cuda or vulkan.')
    specs = [{'name': name, 'size': size, 'sha256': sha,
              'url': 'https://github.com/ggml-org/llama.cpp/releases/download/' + TAG + '/' + name}
             for name, size, sha in _ASSETS[system, backend]]
    destination = cache / (TAG + '-' + system.lower() + '-' + backend)
    receipt = _install(specs, destination, cache / 'archives')
    suffix = '.exe' if system == 'Windows' else ''
    paths = {}
    for key in ('server', 'quantize', 'tokenize'):
        found = list(destination.glob('part_0/**/llama-' + key + suffix))
        if len(found) != 1:
            raise ValueError('Pinned release is missing a unique llama-' + key + ' executable.')
        paths[key] = str(found[0].resolve())
    env = os.environ.copy()
    # CUDA redistributables can be a second archive with their own directory.
    library_dirs = sorted({str(p.parent) for p in destination.rglob('*') if p.is_file()
                           and (p.suffix == '.dll' or '.so' in p.name)})
    env['PATH'] = os.pathsep.join(library_dirs + [env.get('PATH', '')])
    if system == 'Linux':
        env['LD_LIBRARY_PATH'] = os.pathsep.join(library_dirs + [env.get('LD_LIBRARY_PATH', '')])
    version = subprocess.run([paths['server'], '--version'], env=env, capture_output=True, text=True, timeout=30)
    version_text = (version.stdout + version.stderr).strip()
    if version.returncode or COMMIT[:9] not in version_text or '12774' not in version_text:
        raise RuntimeError('Pinned llama-server does not execute with the expected version: ' + version_text[:500])
    source = None
    if need_source:
        source_root = cache / ('source-' + COMMIT)
        _install([SOURCE], source_root, cache / 'archives')
        source = source_root / 'part_0' / ('llama.cpp-' + COMMIT)
        if not (source / 'convert_hf_to_gguf.py').is_file():
            raise ValueError('Pinned converter source is absent.')
    return {**paths, 'source_dir': str(source) if source else None, 'env': env,
            'provenance': {'tag': TAG, 'commit': COMMIT, 'backend': backend,
                           'platform': system, 'archives': specs, 'source_archive': SOURCE if need_source else None,
                           'server_version': version_text,
                           'executable_files': {key: describe(path) for key, path in paths.items()}}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', default=str(Path(__file__).resolve().parents[1] / '.llama-tools'))
    parser.add_argument('--backend', choices=('cpu', 'cuda', 'vulkan'), default='cpu')
    parser.add_argument('--with-source', action='store_true')
    args = parser.parse_args(argv)
    value = ensure_tools(args.cache_dir, backend=args.backend, need_source=args.with_source)
    print(json.dumps({key: val for key, val in value.items() if key != 'env'}, indent=2))
    return 0


if __name__ == '__main__':
    if os.name != 'nt':
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    raise SystemExit(main())
