"""Publish additive release artifacts without changing native model or training files.

This operator tool deliberately has no dependency on the historical V6 training
workflow or Google Drive.  Model bytes are read from one pinned private HF
revision; GGUF and benchmark evidence are independently gated artifacts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
OWNER = 'TimeLordRaps'
SOURCE_REVISION = '545a8d84b8d17a48c73504442754134e7d13cc16'
NATIVE_MANIFEST_SHA256 = 'a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44'
HARNESS_PARENT_SHA256 = 'f3211eeeca6922c0a2c905b5dc7f010e07653154a182d3d7f301171265990dd0'
CAMPAIGN = '48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6'
CHECKPOINT = 'fbffac30c6d3b8ad53ea3cdbeae2ae89bd04337c900756e393f89cc0d8773ef1'
TRAINING_ID = 'dc8792179f3ba2b7848bc50095f4726ed45222665044f6594b9570d57978fa67'
NATIVE_BYTES = 18840109387
PACKAGE_SCHEMA = 'rl43d-release-extension-package.v1'
PACKAGE_MANIFEST = 'release_tools/extension_manifest.json'
STATUS_PATH = 'release_tools/release_status.json'
SCHEMA = 'rl43d-release-extensions-publication.v1'
BEGIN = '<!-- RL43D RELEASE EXTENSIONS BEGIN -->'
END = '<!-- RL43D RELEASE EXTENSIONS END -->'
SHA = re.compile(r'^[a-f0-9]{64}$')
COMMIT = re.compile(r'^[a-f0-9]{40}$')
BLOCK = 4 * 1024**2
SOURCE = {'repo_id': REPO_ID, 'revision': SOURCE_REVISION,
          'campaign_hash': CAMPAIGN, 'checkpoint_sha256': CHECKPOINT,
          'training_identity_sha256': TRAINING_ID, 'selected_step': 256,
          'native_source_manifest_sha256': NATIVE_MANIFEST_SHA256}


class ExtensionError(RuntimeError):
    pass


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _relative(value):
    if (not isinstance(value, str) or not value or '\\' in value or '\x00' in value
            or value.startswith('/') or any(x in ('', '.', '..') for x in value.split('/'))
            or str(PurePosixPath(value)) != value):
        raise ExtensionError('Invalid repository-relative path.')
    return value


def _plain(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ExtensionError('A declared artifact is missing or is a symbolic link: ' + str(path))
    return path


def _describe(path):
    path = _plain(path)
    size = path.stat().st_size
    sha = hashlib.sha256()
    git = hashlib.sha1(('blob %d\0' % size).encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            sha.update(block)
            git.update(block)
    return {'size': size, 'sha256': sha.hexdigest(), 'git_blob_sha1': git.hexdigest()}


def _same(left, right):
    return all(left.get(key) == right.get(key) for key in ('size', 'sha256'))


def _spec(value):
    if (not isinstance(value, dict) or type(value.get('size')) is not int
            or value['size'] < 0 or not SHA.fullmatch(str(value.get('sha256', '')))):
        raise ExtensionError('Invalid artifact byte inventory.')
    return {'size': value['size'], 'sha256': value['sha256']}


def _write(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ExtensionError('Refusing to replace a symbolic-link output.')
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else canonical(value)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def _json(path, maximum=16 * 1024**2):
    path = _plain(path)
    if path.stat().st_size > maximum:
        raise ExtensionError('Metadata exceeds its bounded size.')
    return json.loads(path.read_text(encoding='utf-8'))


def _safe_error(exc):
    message = re.sub(r'\bhf_[A-Za-z0-9_-]+', '[REDACTED_TOKEN]', str(exc))
    message = re.sub(r'(?i)(authorization|token|signature)=([^&\s]+)', r'\1=[REDACTED]', message)
    if any(word in message.lower() for word in ('quota', 'storage limit', 'storage quota')):
        return 'Hugging Face storage capacity rejected this addition. Verified local artifacts are retained; nothing was deleted, purchased, or made public.'
    return type(exc).__name__ + ': ' + message[:1500]


def _emit(emit, message):
    if emit is print:
        print(message, flush=True)
    else:
        emit(message)


@contextmanager
def progress(emit, label):
    stop = threading.Event()
    started = time.monotonic()
    _emit(emit, '[release] ' + label)
    def heartbeat():
        while not stop.wait(15):
            _emit(emit, '[release] %s — active for %ds' % (label, time.monotonic() - started))
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


class _PrivateRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if result is not None and (old.scheme, old.netloc) != (new.scheme, new.netloc):
            for mapping in (result.headers, result.unredirected_hdrs):
                for key in list(mapping):
                    if key.lower() in ('authorization', 'cookie'):
                        del mapping[key]
        return result


class HubTransport:
    def __init__(self, api=None):
        from huggingface_hub import HfApi
        self.api = api or HfApi(endpoint='https://huggingface.co')
        if str(getattr(self.api, 'endpoint', '')).rstrip('/') != 'https://huggingface.co':
            raise ExtensionError('Only the official Hugging Face endpoint is allowed.')

    def check_access(self):
        if str(self.api.whoami().get('name', '')).casefold() != OWNER.casefold():
            raise ExtensionError('Use the authorized repository owner token.')
        self.api.auth_check(repo_id=REPO_ID, repo_type='model', write=True)

    def head(self, revision='main'):
        value = self.api.repo_info(repo_id=REPO_ID, repo_type='model', revision=revision,
                                   files_metadata=True, timeout=60)
        if _field(value, 'id') != REPO_ID or _field(value, 'private') is not True:
            raise ExtensionError('The exact existing model repository must remain private.')
        sha = _field(value, 'sha')
        if not COMMIT.fullmatch(str(sha)) or (revision != 'main' and revision != sha):
            raise ExtensionError('The requested immutable repository revision was not returned.')
        files = {}
        for item in _field(value, 'siblings', []) or []:
            name = _relative(_field(item, 'rfilename', _field(item, 'path')))
            if name in files:
                raise ExtensionError('Duplicate remote repository path.')
            lfs = _field(item, 'lfs') or {}
            files[name] = {'size': _field(item, 'size'), 'sha256': _field(lfs, 'sha256'),
                           'git_blob_sha1': _field(item, 'blob_id')}
        return {'sha': sha, 'private': True, 'files': files}

    def stream(self, revision, name):
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers
        if not COMMIT.fullmatch(str(revision)):
            raise ExtensionError('A stream must use an immutable commit.')
        url = hf_hub_url(repo_id=REPO_ID, repo_type='model', revision=revision,
                         filename=_relative(name), endpoint='https://huggingface.co')
        headers = build_hf_headers(token=True, library_name='rl43d-release-extensions')
        headers['Accept-Encoding'] = 'identity'
        with build_opener(_PrivateRedirect()).open(Request(url, headers=headers), timeout=120) as response:
            while True:
                block = response.read(BLOCK)
                if not block:
                    break
                yield block

    def read(self, revision, name, maximum):
        pieces, size = [], 0
        for block in self.stream(revision, name):
            size += len(block)
            if size > maximum:
                raise ExtensionError('Remote metadata exceeded its declared byte bound.')
            pieces.append(block)
        return b''.join(pieces)

    def commit(self, parent, additions):
        from huggingface_hub import CommitOperationAdd
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                      for name, path in sorted(additions.items())]
        result = self.api.create_commit(repo_id=REPO_ID, repo_type='model', revision='main',
            parent_commit=parent, operations=operations, create_pr=False, num_threads=4,
            commit_message='Add verified release tools, GGUF, or original benchmark evidence')
        sha = _field(result, 'oid')
        if not COMMIT.fullmatch(str(sha)):
            raise ExtensionError('Commit result has no immutable revision.')
        return sha


def _matches(remote, expected):
    if not remote or remote.get('size') != expected['size']:
        return False
    if remote.get('sha256'):
        return remote['sha256'] == expected['sha256']
    return bool(expected.get('git_blob_sha1')) and remote.get('git_blob_sha1') == expected['git_blob_sha1']


def native_equivalence(transport, current=None, *, emit=print):
    """Fresh immutable metadata plus byte checks for non-LFS native files.

    Large weights are bound by their recorded LFS SHA256, not downloaded again
    merely to append release metadata. Downloaded native inputs are separately
    SHA256 checked by prepare_native and by the GGUF exporter.
    """
    source_head = transport.head(SOURCE_REVISION)
    current = current or transport.head()
    raw = transport.read(SOURCE_REVISION, 'native_release_manifest.json', 1024**2)
    if hashlib.sha256(raw).hexdigest() != NATIVE_MANIFEST_SHA256:
        raise ExtensionError('Pinned native source manifest changed.')
    manifest = json.loads(raw)
    if (manifest.get('campaign_hash') != CAMPAIGN or manifest.get('checkpoint_sha256') != CHECKPOINT
            or manifest.get('training_identity_sha256') != TRAINING_ID
            or manifest.get('selected_step') != 256 or len(manifest.get('files', {})) != 19
            or sum(x['size'] for x in manifest['files'].values()) != NATIVE_BYTES):
        raise ExtensionError('Native source does not describe the completed selected model.')
    expected = {}
    for name, value in sorted(manifest['files'].items()):
        _relative(name)
        if '/' in name:
            raise ExtensionError('Native source inventory escaped the repository root.')
        spec = _spec(value)
        source_item = source_head['files'].get(name)
        if not source_item or source_item.get('size') != spec['size']:
            raise ExtensionError('Pinned native source inventory is incomplete: ' + name)
        if source_item.get('sha256'):
            if source_item['sha256'] != spec['sha256']:
                raise ExtensionError('Pinned LFS source differs from the saved native export: ' + name)
            spec['git_blob_sha1'] = source_item.get('git_blob_sha1')
        else:
            if spec['size'] > 64 * 1024**2:
                raise ExtensionError('A large native file has no verifiable LFS identity: ' + name)
            body = transport.read(SOURCE_REVISION, name, max(1, spec['size']))
            if len(body) != spec['size'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
                raise ExtensionError('Pinned native metadata bytes differ: ' + name)
            spec['git_blob_sha1'] = hashlib.sha1(('blob %d\0' % len(body)).encode() + body).hexdigest()
            if source_item.get('git_blob_sha1') != spec['git_blob_sha1']:
                raise ExtensionError('Pinned native Git object differs: ' + name)
        if not _matches(current['files'].get(name), spec):
            raise ExtensionError('Current repository native model differs from the pinned source: ' + name)
        expected[name] = spec
    return {'source': dict(SOURCE), 'verified': True, 'current_commit_sha': current['sha'],
            'files': expected, 'source_manifest': manifest,
            'method': 'fresh_immutable_lfs_sha256_and_streamed_non_lfs_native_metadata',
            'large_native_weights_downloaded_for_publication': False}


def _prepare_native(destination, output_dir, *, transport=None, emit=print):
    """Download each of the19 native source files at most once; no GPU imports."""
    transport = transport or HubTransport()
    transport.check_access()
    proof = native_equivalence(transport, emit=emit)
    destination, output_dir = Path(destination), Path(output_dir)
    if destination.is_symlink():
        raise ExtensionError('Native destination must not be a symbolic link.')
    destination.mkdir(parents=True, exist_ok=True)
    journal_path = output_dir / 'native_download_journal.json'
    journal = {'schema': 'rl43d-native-download-journal.v1', 'source': dict(SOURCE),
               'destination': str(destination.resolve()), 'files': {}}
    prior = _json(journal_path) if journal_path.is_file() else None
    if prior is not None and (prior.get('schema') != journal['schema'] or prior.get('source') != SOURCE
                              or prior.get('destination') != journal['destination']):
        raise ExtensionError('Native download journal belongs to a different source or destination.')
    for name, spec in proof['files'].items():
        temporary_name = '.rl43d_download_' + hashlib.sha256((SOURCE_REVISION + '/' + name).encode()).hexdigest()[:24] + '.partial'
        record = {'temporary_name': temporary_name, **_spec(spec)}
        temporary_path = destination / temporary_name
        if temporary_path.exists() or temporary_path.is_symlink():
            if prior is None or prior.get('files', {}).get(name) != record:
                raise ExtensionError('An unowned partial-download path exists; it was not changed.')
            if _plain(temporary_path).stat().st_size > spec['size']:
                raise ExtensionError('An owned partial-download path exceeds its declared size; it was retained for inspection.')
            temporary_path.unlink()
            _emit(emit, '[release] Retired this downloader\'s interrupted partial file: ' + name)
        journal['files'][name] = record
    _write(journal_path, journal)
    manifest_bytes = transport.read(SOURCE_REVISION, 'native_release_manifest.json', 1024**2)
    if hashlib.sha256(manifest_bytes).hexdigest() != NATIVE_MANIFEST_SHA256:
        raise ExtensionError('Native input manifest changed.')
    manifest_path = destination / 'native_release_manifest.json'
    if manifest_path.exists() or manifest_path.is_symlink():
        if _plain(manifest_path).read_bytes() != manifest_bytes:
            raise ExtensionError('Existing native input manifest differs; it was not overwritten.')
    else:
        descriptor, temporary = tempfile.mkstemp(prefix='.native_manifest.', dir=destination)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(manifest_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, manifest_path)
            except FileExistsError:
                if _plain(manifest_path).read_bytes() != manifest_bytes:
                    raise ExtensionError('Concurrent native input manifest differs.')
        finally:
            Path(temporary).unlink(missing_ok=True)
    pending = []
    for name, spec in proof['files'].items():
        path = destination / name
        if path.exists() or path.is_symlink():
            with progress(emit, 'Checking reusable native input ' + name):
                if not _same(_describe(path), spec):
                    raise ExtensionError('Existing native input differs; it was not overwritten: ' + name)
        else:
            pending.append((name, spec))
    required = sum(spec['size'] for _, spec in pending) + 2 * 1024**3
    if shutil.disk_usage(destination).free < required:
        raise ExtensionError('Insufficient local disk for missing native inputs plus a 2 GiB margin.')
    def fetch(item):
        name, spec = item
        temporary = destination / journal['files'][name]['temporary_name']
        size, sha = 0, hashlib.sha256()
        owned = False
        try:
            with temporary.open('xb') as stream:
                owned = True
                for block in transport.stream(SOURCE_REVISION, name):
                    size += len(block)
                    if size > spec['size']:
                        raise ExtensionError('Native download exceeded expected length: ' + name)
                    sha.update(block)
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
            if size != spec['size'] or sha.hexdigest() != spec['sha256']:
                raise ExtensionError('Native download SHA256 differs: ' + name)
            # Hard-link installation is atomic and refuses a concurrently created
            # destination rather than replacing any user's file.
            os.link(temporary, destination / name)
        finally:
            if owned:
                temporary.unlink(missing_ok=True)
    if pending:
        with progress(emit, 'Downloading %d missing native files with 4 workers' % len(pending)):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(fetch, pending))
    result = {'schema': 'rl43d-extension-native-inputs.v1', 'status': 'verified',
              'source': dict(SOURCE), 'native_directory': str(destination.resolve()),
              'native_source_manifest_path': str(manifest_path.resolve()),
              'files': {name: _spec(value) for name, value in proof['files'].items()},
              'model_loaded': False, 'downloaded_file_count': len(pending)}
    _write(output_dir / 'native_source_receipt.json', result)
    return result


def _package(package_root, emit):
    root = Path(package_root).resolve()
    path = root / PACKAGE_MANIFEST
    manifest = _json(path)
    if (manifest.get('schema') != PACKAGE_SCHEMA or manifest.get('source') != SOURCE
            or not isinstance(manifest.get('version'), str) or not manifest.get('files')):
        raise ExtensionError('Extension package manifest has the wrong source or schema.')
    files = {}
    with progress(emit, 'Verifying extension package bytes'):
        for name, spec in manifest['files'].items():
            _relative(name)
            if not name.startswith('release_tools/') or name == PACKAGE_MANIFEST:
                raise ExtensionError('Extension package inventory escaped its dedicated directory.')
            local = root / name
            if not local.resolve().is_relative_to(root):
                raise ExtensionError('Extension package file resolves outside its root.')
            if not _same(_describe(local), _spec(spec)):
                raise ExtensionError('Extension package file changed: ' + name)
            files[name] = local
    files[PACKAGE_MANIFEST] = _plain(path)
    return files, {'status': 'verified', 'version': manifest['version'],
        'manifest_path': PACKAGE_MANIFEST, 'manifest_sha256': _describe(path)['sha256'],
        'file_count': len(manifest['files'])}


def _harness_amendment(package_root):
    """Publish the explicitly versioned consumer amendment with the MCP tools.

    The manifest is required by the extension package, and each changed source
    is validated independently. Native weight/tokenizer paths are forbidden.
    """
    root = Path(package_root).resolve()
    extension = _json(root / PACKAGE_MANIFEST)
    expected = extension.get('consumer_harness_manifest_sha256')
    if expected is None:
        return {}, None  # Backward-compatible historical package publication.
    path = root / 'harness_manifest.json'
    if _describe(path)['sha256'] != expected:
        raise ExtensionError('Consumer amendment manifest differs from the extension binding.')
    value = _json(path)
    if (value.get('schema') != 'rl43d-consumer-harness.v1'
            or value.get('model_repo_id') != REPO_ID
            or value.get('native_source_manifest_sha256') != NATIVE_MANIFEST_SHA256
            or value.get('parent_manifest_sha256') != HARNESS_PARENT_SHA256
            or value.get('version') != '1.1.0'):
        raise ExtensionError('Consumer amendment lineage is not the reviewed source.')
    allowed_root = {'.gitignore', 'AGENTS.md', 'LICENSE-HARNESS.txt', 'QUICKSTART.md',
                    'THIRD_PARTY_NOTICES.md', 'requirements-inference.txt', 'requirements-render.txt',
                    'run_harness.py', 'setup_harness.py'}
    files = {'harness_manifest.json': path}
    if not isinstance(value.get('files'), dict) or len(value['files']) > 256:
        raise ExtensionError('Consumer amendment has an invalid source inventory.')
    for name, spec in value.get('files', {}).items():
        _relative(name)
        if name not in allowed_root and not name.startswith(('harness/', 'examples/', 'tests/')):
            raise ExtensionError('Consumer amendment escaped its source paths: ' + name)
        if name not in allowed_root and Path(name).suffix not in {'.py', '.md', '.txt', '.js', '.json', '.jinja'}:
            raise ExtensionError('Consumer amendment may publish source files only: ' + name)
        local = root / name
        if not local.resolve().is_relative_to(root) or not _same(_describe(local), _spec(spec)):
            raise ExtensionError('Consumer amendment source differs: ' + name)
        if spec['size'] > 4 * 1024**2:
            raise ExtensionError('Consumer amendment source is oversized: ' + name)
        try:
            source_text = local.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            raise ExtensionError('Consumer amendment source must be readable UTF-8: ' + name) from None
        if '\x00' in source_text:
            raise ExtensionError('Consumer amendment contains binary source bytes: ' + name)
        files[name] = local
    if not {'harness/contracts.py', 'harness/inference.py', 'run_harness.py'} <= files.keys():
        raise ExtensionError('Consumer amendment is incomplete.')
    return files, {'status': 'verified', 'version': value['version'], 'manifest_sha256': expected,
                   'parent_manifest_sha256': value['parent_manifest_sha256'], 'file_count': len(files) - 1}


def _check_harness_baseline(transport, baseline, files, amendment):
    """Refuse to overwrite an independently edited or unknown consumer revision."""
    if amendment is None:
        return
    if 'harness_manifest.json' not in baseline['files']:
        raise ExtensionError('Current consumer manifest is missing; refusing an ungrounded replacement.')
    raw = transport.read(baseline['sha'], 'harness_manifest.json', 4 * 1024**2)
    observed_sha = hashlib.sha256(raw).hexdigest()
    if observed_sha not in {HARNESS_PARENT_SHA256, amendment['manifest_sha256']}:
        raise ExtensionError('Current consumer manifest is neither the reviewed parent nor this amendment.')
    previous = json.loads(raw)
    previous_files = previous.get('files')
    if not isinstance(previous_files, dict):
        raise ExtensionError('Current consumer source inventory is invalid.')
    for name, local in files.items():
        if name == 'harness_manifest.json':
            continue
        desired = _describe(local)
        if _matches(baseline['files'].get(name), desired):
            continue
        if name not in previous_files:
            if name in baseline['files']:
                raise ExtensionError('Consumer amendment would replace an untracked existing file: ' + name)
            continue
        spec = _spec(previous_files[name])
        remote = baseline['files'].get(name)
        if not remote or remote.get('size') != spec['size']:
            raise ExtensionError('Current consumer source changed outside its manifest: ' + name)
        body = transport.read(baseline['sha'], name, max(1, spec['size']))
        if len(body) != spec['size'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise ExtensionError('Current consumer source changed outside its manifest: ' + name)


def _rlvr_expected(package_root):
    """Bind an experiment to the declared config and actual reviewed source bytes."""
    root = Path(package_root).resolve()
    extension = _json(root / PACKAGE_MANIFEST)
    config_path = 'release_tools/rlvr_config.json'
    if config_path not in extension.get('files', {}):
        return None
    config = _json(root / config_path)
    from .rlvr_train import experiment_identity
    identifier, identity = experiment_identity(config, root)
    return {'experiment_id': identifier, 'experiment_identity': identity,
            'max_updates': config.get('training', {}).get('max_updates')}


def _rlvr_report(path, *, expected=None):
    report = _json(path, maximum=4 * 1024**2)
    identifier, identity = report.get('experiment_id'), report.get('experiment_identity')
    if (not SHA.fullmatch(str(identifier)) or report.get('schema') != 'rl43d-rsi-experiment-report.v1'
            or type(report.get('optimizer_steps')) is not int or report['optimizer_steps'] < 0):
        raise ExtensionError('RL report is missing its experiment identity or actual optimizer count.')
    if (not isinstance(identity, dict) or identity.get('schema') != 'rl43d-rsi-experiment-identity.v1'
            or hashlib.sha256(canonical(identity)).hexdigest() != identifier
            or any(not SHA.fullmatch(str(report.get(key))) or report.get(key) != identity.get(key)
                   for key in ('config_sha256', 'source_bundle_sha256'))):
        raise ExtensionError('RL report identity does not bind its configuration and implementation.')
    if expected is not None and (identifier != expected['experiment_id'] or identity != expected['experiment_identity']):
        raise ExtensionError('RL report belongs to a different configuration or implementation.')
    if expected is not None:
        maximum = expected.get('max_updates')
        if type(maximum) is not int or maximum < 1 or report['optimizer_steps'] > maximum:
            raise ExtensionError('RL report optimizer count exceeds the registered experiment.')
    if report.get('status') not in {'completed', 'no_learning', 'failed'}:
        raise ExtensionError('RL report has an unknown experiment status.')
    if (report.get('source_repo') != REPO_ID or report.get('source_revision') != identity.get('native_revision')
            or report.get('source_checkpoint') != identity.get('native_checkpoint')
            or report.get('judge_repo') != identity.get('judge_repo')
            or report.get('judge_revision') != identity.get('judge_revision')
            or report.get('full_parameter_training') is not True or report.get('adapter_training') is not False
            or report.get('model_publication_performed') is not False
            or report.get('original_benchmark_changed') is not False):
        raise ExtensionError('RL report source, training method, or publication claims are inconsistent.')
    if report['status'] == 'completed':
        checkpoint = report.get('checkpoint', {})
        heldout = report.get('heldout', {})
        if (not isinstance(checkpoint, dict) or checkpoint.get('step') != report['optimizer_steps']
                or not SHA.fullmatch(str(checkpoint.get('manifest_sha256')))
                or not isinstance(heldout, dict) or not {'base', 'start', 'final'} <= heldout.keys()):
            raise ExtensionError('Completed RL training requires the matching Drive checkpoint and all three held-out evaluations.')
    name = 'experiments/rlvr_rsi/' + identifier + '/rlvr_report.json'
    status = {'status': report['status'], 'experiment_id': identifier,
              'experiment_identity': identity, 'config_sha256': report['config_sha256'],
              'source_bundle_sha256': report['source_bundle_sha256'],
              'optimizer_steps': report['optimizer_steps'], 'report_path': name,
              'checkpoint_destination': 'owner_google_drive', 'model_promoted': False,
              'report_sha256': _describe(path)['sha256'], 'files': {name: _describe(path)}}
    if status['status'] == 'completed' and status['optimizer_steps'] == 0:
        raise ExtensionError('Zero optimizer steps cannot be published as completed training.')
    return {name: Path(path)}, status


def _retained_rlvr(previous, transport, baseline, output, expected):
    """Read back a prior report before retaining any status, then separate its round."""
    if not isinstance(previous, dict) or not previous.get('report_path'):
        return None, False
    name, identifier = previous['report_path'], previous.get('experiment_id')
    if (not SHA.fullmatch(str(identifier)) or name != 'experiments/rlvr_rsi/' + identifier + '/rlvr_report.json'
            or not SHA.fullmatch(str(previous.get('report_sha256'))) or name not in baseline['files']):
        raise ExtensionError('Previously published RL report has no verifiable repository identity.')
    raw = transport.read(baseline['sha'], name, 4 * 1024**2)
    if hashlib.sha256(raw).hexdigest() != previous['report_sha256']:
        raise ExtensionError('Previously published RL report bytes changed.')
    local = _write(output / 'prior_rlvr_reports' / (identifier + '.json'), raw)
    _, verified = _rlvr_report(local)
    if verified['experiment_id'] != identifier:
        raise ExtensionError('Previously published RL report path differs from its actual identity.')
    current = (expected is not None and identifier == expected['experiment_id']
               and verified['experiment_identity'] == expected['experiment_identity'])
    if current:
        _, verified = _rlvr_report(local, expected=expected)
    return verified, current


def _gguf(path, emit):
    path = _plain(path)
    receipt = _json(path)
    if (receipt.get('schema') != 'rl43d-gguf-export.v1' or receipt.get('status') != 'verified'
            or receipt.get('source') != SOURCE or receipt.get('recipe', {}).get('quantization') != 'Q4_K_M'
            or not SHA.fullmatch(str(receipt.get('recipe_sha256', '')))
            or receipt.get('repo_prefix') != 'gguf/' + receipt['recipe_sha256']
            or not receipt.get('files')):
        raise ExtensionError('GGUF receipt does not bind a verified Q4_K_M derivative of the pinned model.')
    validation = receipt.get('validation', {})
    if any(validation.get(key) is not True for key in ('metadata_verified', 'tokenizer_verified', 'cpu_smoke_verified')):
        raise ExtensionError('GGUF metadata, tokenizer, and actual CPU smoke must all pass before upload.')
    if validation.get('quality_benchmark_claimed') is not False:
        raise ExtensionError('GGUF conversion cannot imply quality benchmark results.')
    if hashlib.sha256(canonical(receipt['recipe']).rstrip(b'\n')).hexdigest() != receipt['recipe_sha256']:
        raise ExtensionError('GGUF recipe digest changed.')
    files, inventory = {}, {}
    with progress(emit, 'Checking GGUF output hashes before publication'):
        for name, spec in receipt['files'].items():
            _relative(name)
            if '/' in name or (not name.endswith('.gguf') and name != 'validation.json'):
                raise ExtensionError('Only declared GGUF payloads and their validation record may enter the derivative folder.')
            if name.endswith('.gguf') and 'Q4_K_M' not in name and 'mmproj' not in name.lower():
                raise ExtensionError('A full-precision text intermediate must not be published.')
            local = path.parent / name
            actual = _describe(local)
            if not _same(actual, _spec(spec)):
                raise ExtensionError('GGUF payload bytes changed: ' + name)
            files[receipt['repo_prefix'] + '/' + name] = local
            inventory[receipt['repo_prefix'] + '/' + name] = actual
    files[receipt['repo_prefix'] + '/gguf_manifest.json'] = path
    inventory[receipt['repo_prefix'] + '/gguf_manifest.json'] = _describe(path)
    from .gguf import validate_export
    try:
        exact = validate_export(path.parent, verify_files=False)
    except Exception as exc:
        raise ExtensionError('GGUF supported recipe validation failed: ' + _safe_error(exc)) from None
    if exact != receipt:
        raise ExtensionError('GGUF manifest changed during validation.')
    return files, {'status': 'verified', 'recipe_sha256': receipt['recipe_sha256'],
        'manifest_path': receipt['repo_prefix'] + '/gguf_manifest.json',
        'manifest_sha256': _describe(path)['sha256'], 'quantization': 'Q4_K_M',
        'validation': validation, 'file_count': len(receipt['files']),
        'files': inventory}


def _benchmark(path, emit):
    receipt = _json(path)
    status = receipt.get('status')
    if (status not in ('pending', 'verified') or not isinstance(receipt.get('files'), dict)
            or receipt.get('campaign_hash') != CAMPAIGN or receipt.get('checkpoint_sha256') != CHECKPOINT
            or receipt.get('source_native_manifest_sha256') != NATIVE_MANIFEST_SHA256):
        raise ExtensionError('Original benchmark mirror must explicitly report pending or verified.')
    if status == 'verified':
        if (receipt.get('native_byte_equivalence_verified') is not True
                or receipt.get('visual_inputs_verified') is not True
                or not SHA.fullmatch(str(receipt.get('original_protocol_sha256', '')))):
            raise ExtensionError('Original benchmark mirror lacks exact native and visual-evidence verification.')
    from .benchmark_mirror import digest as mirror_digest, verify_bundle
    bundle = Path(receipt.get('bundle_dir', '')).resolve()
    try:
        checked = verify_bundle(bundle)
    except Exception as exc:
        raise ExtensionError('Original benchmark bundle verification failed: ' + _safe_error(exc)) from None
    if (any(receipt.get(key) != value for key, value in checked['report'].items())
            or receipt.get('mirror_manifest_sha256') != _describe(bundle / 'mirror_manifest.json')['sha256']):
        raise ExtensionError('Benchmark receipt differs from its verified bundle report.')
    if status == 'verified' and not (checked.get('inspection') or {}).get('completed'):
        raise ExtensionError('A verified benchmark requires a complete original protocol and evidence inventory.')
    original_sha = checked['report'].get('original_protocol_sha256')
    suffix = original_sha or 'observations/' + mirror_digest({
        'observation': checked['report'].get('source_observation', {}),
        'inspection_status': checked['report'].get('inspection_status')})
    prefix = 'benchmarks/original/' + suffix
    files = {}
    members = set()
    with progress(emit, 'Checking original benchmark mirror inventory'):
        for name, spec in receipt['files'].items():
            _relative(name)
            if not name.startswith('benchmarks/original/'):
                raise ExtensionError('Original benchmark evidence escaped its dedicated namespace.')
            local = Path(spec.get('local_path', ''))
            if not local.resolve().is_relative_to(bundle):
                raise ExtensionError('Benchmark receipt path is outside its verified bundle.')
            member = local.resolve().relative_to(bundle).as_posix()
            members.add(member)
            if name != prefix + '/' + member:
                raise ExtensionError('Benchmark publication path differs from its preserved bundle path.')
            if not _same(_describe(local), _spec(spec)):
                raise ExtensionError('Original benchmark evidence changed: ' + name)
            files[name] = local
    if not files:
        raise ExtensionError('An original benchmark observation must contain a publishable status artifact.')
    if members != set(checked['manifest']['files']) | {'mirror_manifest.json'}:
        raise ExtensionError('Benchmark publication must include the exact complete verified mirror bundle.')
    return files, {'status': status, 'inspection_status': receipt.get('inspection_status'),
        'original_protocol_sha256': receipt.get('original_protocol_sha256'),
        'native_byte_equivalence_verified': receipt.get('native_byte_equivalence_verified') is True,
        'visual_inputs_verified': receipt.get('visual_inputs_verified') is True,
        'published_paths': sorted(files), 'receipt_sha256': _describe(path)['sha256'],
        'files': {name: _describe(local) for name, local in files.items()},
        'scores_inferred': False}


def _merge_readme(raw, status):
    text = raw.decode('utf-8')
    if text.count(BEGIN) != text.count(END) or text.count(BEGIN) > 1:
        raise ExtensionError('Existing README extension section is ambiguous; it was not overwritten.')
    package = status['package']
    lines = [BEGIN, '## Release tools and additional artifacts', '',
             'The native model and original training provenance above are unchanged.',
             'See [release tools](release_tools/README.md) for reproducible setup, original-evidence comparison, and GGUF use.',
             'The MCP tool `generate_scene_html` returns one complete HTML text block on success; diagnostics and saved evidence are kept outside that response.',
             '- Extension package: `%s` (manifest `%s`).' % (package['version'], package['manifest_sha256'])]
    if status.get('consumer_harness'):
        lines += ['- MCP and native generation use the remaining configured model context by default, with no fixed 8,192-token output or default generation timer. Explicit operator budgets are supported.']
    if status.get('rlvr_rsi'):
        lines += ['- [RL/RSI experiment](release_tools/RLVR_RSI.md): reproducible validity checks, frozen MiMo render judging, and Drive checkpoints. Experiment status: `%s`.' % status['rlvr_rsi']['status']]
    gguf = status.get('gguf', {})
    if gguf.get('status') == 'verified':
        lines += ['- [Q4_K_M GGUF manifest](%s): artifact hashes, metadata, tokenizer, and CPU smoke verified; conversion is not a quality score.' % gguf['manifest_path']]
    else:
        lines += ['- GGUF: no verified GGUF artifact has been published by this extension.']
    benchmark = status.get('original_benchmark', {})
    if benchmark.get('status') == 'verified':
        lines += ['- Original base-versus-trained-model comparison: verified evidence is available under `benchmarks/original/%s/`. Original scores and protocol identity are preserved.' % benchmark['original_protocol_sha256']]
    else:
        lines += ['- Original benchmark comparison: pending (`%s`). No model-quality result is inferred from training or conversion.' % benchmark.get('inspection_status', 'not_inspected')]
    lines += ['- The original31-phase training/benchmark/gradient workflow has its own completion gate; this extension does not claim that it finished.', END]
    section = '\n'.join(lines)
    if BEGIN in text:
        start, end = text.index(BEGIN), text.index(END) + len(END)
        text = text[:start] + section + text[end:]
    else:
        text = text.rstrip() + '\n\n' + section + '\n'
    # A narrowly scoped factual update to the already reviewed model card.
    # Preserve all other newcomer-facing text and any concurrent custom edits.
    old = ('The original renderer harness defaults to thinking enabled, seed 3407, temperature 0.6, top-p 0.9, top-k 20, and 4,096 new tokens. '
           'The MCP default allows 8,192 new tokens. Record overrides when comparing runs.')
    if status.get('consumer_harness'):
        text = text.replace(old, 'The renderer harness and MCP default to thinking enabled, seed 3407, temperature 0.6, top-p 0.9, and top-k 20. '
            'Generation uses the remaining configured model context and stops at EOS; no fixed output-token cap or default generation timer is imposed. '
            'Operators may set explicit token, time, and GGUF context budgets. Record these settings when comparing runs.')
    return text.encode('utf-8')


@contextmanager
def _owned_output(output):
    import fcntl
    output = Path(output)
    if output.is_symlink():
        raise ExtensionError('Publication output must not be a symbolic link.')
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / '.publisher.lock'
    if lock_path.is_symlink():
        raise ExtensionError('Publication lock must not be a symbolic link.')
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ExtensionError('Another extension publisher owns this output directory.') from None
        try:
            yield output
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare_native(destination, output_dir, *, transport=None, emit=print):
    with _owned_output(output_dir):
        return _prepare_native(destination, output_dir, transport=transport, emit=emit)


def publish(package_root, output_dir, *, gguf_manifest=None, benchmark_receipt=None, rlvr_report=None,
            transport=None, emit=print):
    transport = transport or HubTransport()
    with _owned_output(output_dir) as output:
        try:
            transport.check_access()
            baseline = transport.head()
            native = native_equivalence(transport, baseline, emit=emit)
            files, package = _package(package_root, emit)
            amended_files, amended_harness = _harness_amendment(package_root)
            _check_harness_baseline(transport, baseline, amended_files, amended_harness)
            if set(files) & set(amended_files):
                raise ExtensionError('Extension and consumer amendment paths collide.')
            files.update(amended_files)
            expected_rlvr = _rlvr_expected(package_root)
            status = {'schema': SCHEMA, 'source': dict(SOURCE), 'package': package,
                'gguf': {'status': 'pending'},
                'original_benchmark': {'status': 'pending', 'inspection_status': 'not_inspected'},
                'original_workflow_completion_claimed': False}
            if amended_harness:
                status['consumer_harness'] = amended_harness
            if expected_rlvr is not None:
                status['rlvr_rsi'] = {'status': 'implemented_not_run', 'checkpoint_destination': 'owner_google_drive',
                                      'model_promoted': False, 'readme': 'release_tools/RLVR_RSI.md',
                                      'experiment_id': expected_rlvr['experiment_id'],
                                      'experiment_identity': expected_rlvr['experiment_identity']}
            if STATUS_PATH in baseline['files']:
                old = json.loads(transport.read(baseline['sha'], STATUS_PATH, 4 * 1024**2))
                if old.get('schema') != SCHEMA or old.get('source') != SOURCE:
                    raise ExtensionError('Existing extension status belongs to a different native model.')
                for key in ('gguf', 'original_benchmark'):
                    status[key] = old.get(key, status[key])
                    prior = status[key]
                    if prior.get('status') == 'verified':
                        inventory = prior.get('files')
                        if (not isinstance(inventory, dict) or not inventory
                                or any(not _matches(baseline['files'].get(name), spec)
                                       for name, spec in inventory.items())):
                            raise ExtensionError('A previously verified extension artifact is now missing or changed: ' + key)
                history = old.get('prior_rlvr_experiments', [])
                if not isinstance(history, list) or len(history) > 128:
                    raise ExtensionError('Prior RL experiment history is not a bounded list.')
                history = [*history, old.get('rlvr_rsi', {})]
                prior_experiments = {}
                for prior in history:
                    retained_rlvr, matches_current = _retained_rlvr(prior, transport, baseline, output, expected_rlvr)
                    if retained_rlvr is None:
                        continue
                    files[retained_rlvr['report_path']] = output / 'prior_rlvr_reports' / (retained_rlvr['experiment_id'] + '.json')
                    if matches_current:
                        status['rlvr_rsi'] = retained_rlvr
                    else:
                        prior_experiments[retained_rlvr['experiment_id']] = retained_rlvr
                if prior_experiments:
                    status['prior_rlvr_experiments'] = [prior_experiments[key] for key in sorted(prior_experiments)]
            if rlvr_report:
                if expected_rlvr is None:
                    raise ExtensionError('This source package does not declare an RL experiment configuration.')
                extra, result = _rlvr_report(rlvr_report, expected=expected_rlvr)
                files.update(extra)
                status['rlvr_rsi'] = result
            if gguf_manifest:
                extra, result = _gguf(gguf_manifest, emit)
                if set(extra) & set(files):
                    raise ExtensionError('GGUF/package publication paths collide.')
                files.update(extra)
                status['gguf'] = result
            if benchmark_receipt:
                extra, result = _benchmark(benchmark_receipt, emit)
                if set(extra) & set(files):
                    raise ExtensionError('Benchmark/package publication paths collide.')
                files.update(extra)
                # A new pending observation cannot erase a verified prior result.
                if result['status'] == 'verified' or status['original_benchmark'].get('status') != 'verified':
                    status['original_benchmark'] = result
                else:
                    prior_files = status['original_benchmark']['files']
                    if any(name in prior_files and not _same(result['files'][name], prior_files[name]) for name in extra):
                        raise ExtensionError('A pending observation cannot replace verified original benchmark evidence.')
                    status['last_benchmark_observation'] = result
            if 'README.md' not in baseline['files']:
                raise ExtensionError('Existing model README is missing; refusing to invent its provenance.')
            readme = transport.read(baseline['sha'], 'README.md', 4 * 1024**2)
            files['README.md'] = _write(output / 'staging' / 'README.md', _merge_readme(readme, status))
            files[STATUS_PATH] = _write(output / 'staging' / 'release_status.json', status)
            component_specs = {**status.get('gguf', {}).get('files', {}),
                               **status.get('original_benchmark', {}).get('files', {}),
                               **status.get('last_benchmark_observation', {}).get('files', {})}
            with progress(emit, 'Hashing exact additive publication inventory'):
                expected = {name: dict(component_specs[name]) if name in component_specs else _describe(path)
                            for name, path in sorted(files.items())}
            if set(expected) & set(native['files']):
                raise ExtensionError('Native model files must never be submitted by this publisher.')
            release = {'schema': SCHEMA, 'source': dict(SOURCE), 'components': status,
                       'files': {name: _spec(spec) for name, spec in expected.items()},
                       'native_files_submitted': 0, 'deletions': []}
            release_id = hashlib.sha256(canonical(release)).hexdigest()
            marker = 'release_tools/releases/' + release_id + '.json'
            files[marker] = _write(output / 'staging' / 'release_manifest.json', release)
            expected[marker] = _describe(files[marker])
            missing = {name: files[name] for name, spec in expected.items()
                       if not _matches(baseline['files'].get(name), spec)}
            if missing:
                before = transport.head()
                if before['sha'] != baseline['sha']:
                    raise ExtensionError('Repository changed during preparation; rerun against its new private head.')
                try:
                    with progress(emit, 'Uploading %d changed extension files; native weights are omitted' % len(missing)):
                        revision = transport.commit(baseline['sha'], missing)
                except Exception as exc:
                    observed = transport.head()
                    if (observed['sha'] != baseline['sha']
                            and all(_matches(observed['files'].get(n), s) for n, s in expected.items())):
                        revision = observed['sha']
                        _emit(emit, '[release] Lost commit response reconciled against the complete immutable artifact inventory.')
                    else:
                        raise ExtensionError(_safe_error(exc)) from None
            else:
                revision = baseline['sha']
            immutable = transport.head(revision)
            if any(not _matches(immutable['files'].get(name), spec) for name, spec in expected.items()):
                raise ExtensionError('Committed extension inventory differs from the expected bytes.')
            if any(not _matches(immutable['files'].get(name), spec) for name, spec in native['files'].items()):
                raise ExtensionError('Native model changed in the additive commit.')
            retained = {name: spec for key in ('gguf', 'original_benchmark')
                        if status.get(key, {}).get('status') == 'verified'
                        for name, spec in status[key]['files'].items()}
            for experiment in [status.get('rlvr_rsi', {}), *status.get('prior_rlvr_experiments', [])]:
                retained.update(experiment.get('files', {}))
            if any(not _matches(immutable['files'].get(name), spec) for name, spec in retained.items()):
                raise ExtensionError('A retained verified component changed during the additive commit.')
            readbacks_path = output / 'remote_byte_verification.json'
            old = _json(readbacks_path) if readbacks_path.is_file() else {}
            if old.get('source') != SOURCE:
                old = {}
            proofs = {}
            for name, spec in expected.items():
                previous = old.get('files', {}).get(name, {})
                if (_same(previous, spec) and previous.get('method') == 'streamed_remote_bytes_sha256'
                        and COMMIT.fullmatch(str(previous.get('byte_verified_at_commit_sha', '')))):
                    proofs[name] = {**previous, 'verified_at_commit_sha': revision}
            _write(readbacks_path, {'source': dict(SOURCE), 'commit_sha': revision, 'files': proofs})
            for name, spec in expected.items():
                if name in proofs:
                    continue
                size, sha = 0, hashlib.sha256()
                with progress(emit, 'Verifying remote extension bytes: ' + name):
                    for block in transport.stream(revision, name):
                        size += len(block)
                        if size > spec['size']:
                            raise ExtensionError('Remote extension exceeded its expected length: ' + name)
                        sha.update(block)
                if size != spec['size'] or sha.hexdigest() != spec['sha256']:
                    raise ExtensionError('Remote extension byte verification failed: ' + name)
                proofs[name] = {'size': size, 'sha256': sha.hexdigest(),
                    'method': 'streamed_remote_bytes_sha256', 'byte_verified_at_commit_sha': revision,
                    'verified_at_commit_sha': revision}
                _write(readbacks_path, {'source': dict(SOURCE), 'commit_sha': revision, 'files': proofs})
            current = transport.head()
            if (any(not _matches(current['files'].get(n), s) for n, s in expected.items())
                    or any(not _matches(current['files'].get(n), s) for n, s in native['files'].items())
                    or any(not _matches(current['files'].get(n), s) for n, s in retained.items())):
                raise ExtensionError('Current repository no longer contains the verified additive release.')
            result = {'schema': SCHEMA, 'status': 'verified', 'verified': True, 'private': True,
                'repo_id': REPO_ID, 'commit_sha': revision, 'observed_current_commit_sha': current['sha'],
                'url': 'https://huggingface.co/' + REPO_ID + '/tree/' + revision,
                'source': dict(SOURCE), 'source_equivalence_verified': True,
                'source_equivalence_method': native['method'], 'components': status,
                'current_remote_component_inventory_verified': True,
                'release_manifest_path': marker, 'release_manifest_sha256': expected[marker]['sha256'],
                'files': proofs, 'new_upload_file_count': len(missing), 'native_files_uploaded': 0,
                'deletions': [], 'visibility_changed': False, 'original_workflow_completion_claimed': False}
            _write(output / 'extensions_release_receipt.json', result)
            _emit(emit, '[release] VERIFIED ADDITIVE RELEASE: ' + result['url'])
            return result
        except BaseException as exc:
            _write(output / 'last_publication_attempt.json', {'schema': SCHEMA, 'status': 'failed',
                'error': _safe_error(exc), 'local_artifacts_retained': True,
                'note': 'A prior verified receipt, if present, describes its own immutable commit only.'})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-root', default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument('--output', required=True)
    parser.add_argument('--gguf-manifest')
    parser.add_argument('--benchmark-receipt')
    parser.add_argument('--rlvr-report')
    parser.add_argument('--download-native')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(argv)
    if args.download_native:
        prepare_native(args.download_native, args.output)
    elif args.preflight_only:
        transport = HubTransport()
        transport.check_access()
        value = native_equivalence(transport)
        _write(Path(args.output) / 'source_equivalence_receipt.json', value)
        print('[release] Private target write access and pinned native model identity verified.', flush=True)
    else:
        publish(args.package_root, args.output, gguf_manifest=args.gguf_manifest,
                benchmark_receipt=args.benchmark_receipt, rlvr_report=args.rlvr_report)


if __name__ == '__main__':
    main()
