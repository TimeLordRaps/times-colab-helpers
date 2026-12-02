"""CPU-only private HF test mirror of the already finished, pinned Drive export.

Run through v5_notebook_support.logged_command with a 7,200-second process-group
deadline. This helper performs no training, checkpoint upload, source-cache
mutation, visibility change, repository creation, or history rewrite. Drive
remains the workflow's primary publication and recovery destination.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import threading
import time
import zipfile

SCHEMA = 'rl43d-private-test-mirror.v1'
OWNER = 'TimeLordRaps'
REPO_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
URL = 'https://huggingface.co/' + REPO_ID
FOLDER_ID = '1tZzNdx8fx5Y08aLXVoyWJriqNIWOqsXJ'
EVIDENCE_FOLDER_ID = '12j42aEnNaN62lulnUwnJVmVERTGweXEA'
MANIFEST_ID = '1E7dpIOPwFLbN-0j_JNz7wulQokDrIVko'
MANIFEST_SHA256 = 'a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44'
MANIFEST_SIZE = 14469
CAMPAIGN = '48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6'
TRAINING_ID = 'dc8792179f3ba2b7848bc50095f4726ed45222665044f6594b9570d57978fa67'
CHECKPOINT = 'fbffac30c6d3b8ad53ea3cdbeae2ae89bd04337c900756e393f89cc0d8773ef1'
NATIVE_BYTES = 18840109387
TRAINING_PREFIX = 'training/v6/' + TRAINING_ID + '/'
WEIGHT_NAMES = {f'model-{i:05d}-of-00010.safetensors' for i in range(1, 11)}
NATIVE_NAMES = WEIGHT_NAMES | {'config.json', 'generation_config.json', 'chat_template.jinja',
    'full_parameter_training_receipt.json', 'model.safetensors.index.json',
    'parameter_update_evidence.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json'}
OBSOLETE_ADAPTERS = {'adapter_config.json', 'adapter_model.safetensors'}
RECEIPT_NAME = 'private_test_release_receipt.json'
MARKER_PATH = 'release_receipts/private_test/' + MANIFEST_SHA256 + '.json'
BLOCK = 8 * 1024**2
DRIVE_CHUNK = 32 * 1024**2
HEARTBEAT_SECONDS = 20
MAX_ATTEMPTS = 2
DEADLINE_SECONDS = 7200
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
COMMIT = re.compile(r'[0-9a-f]{40}\Z')


class PrivateTestReleaseError(RuntimeError):
    pass


def _field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise PrivateTestReleaseError('A local staging path is a symbolic link.')
    raw = value if isinstance(value, bytes) else _canonical(value)
    temporary = path.with_name(path.name + '.tmp')
    if temporary.is_symlink():
        raise PrivateTestReleaseError('A local temporary path is a symbolic link.')
    with temporary.open('wb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    return path


def _relative(name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name
            or PurePosixPath(name).is_absolute() or any(p in {'', '.', '..'} for p in name.split('/'))):
        raise PrivateTestReleaseError('Invalid artifact-relative path.')
    return name


def _status(exc):
    return (getattr(getattr(exc, 'response', None), 'status_code', None)
            or getattr(getattr(exc, 'resp', None), 'status', None) or getattr(exc, 'code', None))


def _safe_error(exc):
    if isinstance(exc, PrivateTestReleaseError):
        return str(exc)
    status = _status(exc)
    if status in {402, 413, 507} or any(word in str(exc).casefold() for word in ('quota', 'storage limit', 'storage exceeded')):
        return 'Hugging Face rejected storage capacity or upload size. No GPU setup started; verified local files are retained.'
    if status in {401, 403}:
        return 'HTTP %s: the existing private repository requires a write-enabled token for %s.' % (status, OWNER)
    return '%s (HTTP %s); verified local files are retained.' % (type(exc).__name__, status)


def _retryable(exc):
    if isinstance(exc, PrivateTestReleaseError):
        return False
    if any(word in str(exc).casefold() for word in ('quota', 'storage limit', 'storage exceeded')):
        return False
    status = _status(exc)
    if status is not None:
        return status in {408, 425, 429, 500, 502, 503, 504}
    return isinstance(exc, (TimeoutError, ConnectionError)) or any(word in type(exc).__name__.casefold()
        for word in ('timeout', 'connectionerror', 'connecterror', 'networkerror', 'readerror', 'remoteprotocolerror'))


def _announce(emit, message):
    emit('[Hub] ' + message)


@contextmanager
def _progress(emit, label):
    """Only the foreground performs I/O; this joined thread emits status text."""
    started, stop = time.monotonic(), threading.Event()
    _announce(emit, label + ' — started.')
    def heartbeat():
        while not stop.wait(HEARTBEAT_SECONDS):
            _announce(emit, '%s — still working, %.0fs elapsed.' % (label, time.monotonic() - started))
    thread = threading.Thread(target=heartbeat, name='private-mirror-status', daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _describe(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise PrivateTestReleaseError('A native source file is missing or is a symbolic link.')
    size = path.stat().st_size
    sha, git = hashlib.sha256(), hashlib.sha1(('blob %d\0' % size).encode())
    count = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            count += len(block)
            sha.update(block)
            git.update(block)
    if count != size:
        raise PrivateTestReleaseError('A source file changed during checksum verification.')
    return {'size': size, 'sha256': sha.hexdigest(), 'git_blob_sha1': git.hexdigest()}


def _same(actual, expected):
    return actual.get('size') == expected['size'] and actual.get('sha256') == expected['sha256']


def _new_api(*, bounded_client=False):
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise PrivateTestReleaseError('A write-enabled token for %s must be authorized in the notebook first.' % OWNER)
    if bounded_client:
        import httpx
        from huggingface_hub import set_client_factory
        set_client_factory(lambda: httpx.Client(timeout=httpx.Timeout(120, connect=30), follow_redirects=True))
    from huggingface_hub import HfApi
    return HfApi(endpoint='https://huggingface.co', token=token)


def _head(api, revision='main'):
    value = api.repo_info(repo_id=REPO_ID, repo_type='model', revision=revision, files_metadata=True, timeout=60)
    if _field(value, 'id') != REPO_ID or _field(value, 'private') is not True:
        raise PrivateTestReleaseError('The exact existing target must remain private. Its visibility was not changed.')
    sha = _field(value, 'sha')
    if not isinstance(sha, str) or not COMMIT.fullmatch(sha):
        raise PrivateTestReleaseError('Hugging Face did not report an immutable target commit.')
    if revision != 'main' and sha != revision:
        raise PrivateTestReleaseError('Hugging Face returned a different immutable verification revision.')
    files = {}
    for item in _field(value, 'siblings', []) or []:
        name = _relative(_field(item, 'rfilename', _field(item, 'path')))
        lfs = _field(item, 'lfs') or {}
        files[name] = {'size': _field(item, 'size'), 'sha256': _field(lfs, 'sha256'),
                       'git_blob_sha1': _field(item, 'blob_id')}
    # Do not silently leave a conflicting alternate loader artifact, or broaden
    # deletion beyond the two already identified obsolete adapter files.
    for name in files:
        if '/' in name or name in NATIVE_NAMES or name in OBSOLETE_ADAPTERS:
            continue
        if (name.endswith(('.safetensors', '.bin', '.h5', '.msgpack'))
                or name.startswith(('adapter_', 'pytorch_model'))):
            raise PrivateTestReleaseError('Unexpected active model artifact requires review before publication: ' + name)
    return {'sha': sha, 'private': True, 'files': files}


def preflight_write_access(cfg, output_dir, interactive=False, *, api=None):
    """No-mutation permission check; token acquisition belongs to v41_auth."""
    for key, expected in (('hf_owner', OWNER), ('hf_repo_id', REPO_ID)):
        if cfg.get(key, expected) != expected:
            raise PrivateTestReleaseError('Private test publication has a different configured target: ' + key)
    api = api or _new_api()
    if str(getattr(api, 'endpoint', '')).rstrip('/') != 'https://huggingface.co':
        raise PrivateTestReleaseError('Private test publication must use the official Hugging Face endpoint.')
    try:
        identity = api.whoami()
        if str(identity.get('name', '')).casefold() != OWNER.casefold():
            raise PrivateTestReleaseError('The token must belong to ' + OWNER + '.')
        head = _head(api)
        api.auth_check(repo_id=REPO_ID, repo_type='model', write=True)
    except Exception as exc:
        raise PrivateTestReleaseError(_safe_error(exc)) from None
    result = {'schema': SCHEMA, 'verified': True, 'access_mode': 'write', 'owner': OWNER,
              'repo_id': REPO_ID, 'private': True, 'observed_head': head['sha'],
              'permission_method': 'HfApi.auth_check(write=True)', 'hf_writes_performed': False}
    _write(Path(output_dir) / 'private_test_write_access.json', result)
    return result


class _BoundedSink:
    def __init__(self, stream, expected_size):
        self.stream, self.expected_size, self.count = stream, expected_size, 0
    def write(self, data):
        if self.count + len(data) > self.expected_size:
            raise PrivateTestReleaseError('Drive returned more bytes than the pinned artifact allows.')
        self.count += len(data)
        return self.stream.write(data)


def _download(drive, record, name, parent, target, emit, check_deadline):
    """File-granularity resume; never buffer native weight shards in memory."""
    from googleapiclient.http import MediaIoBaseDownload
    check_deadline()
    fields = 'id,name,size,parents,trashed,shared,sha256Checksum'
    metadata = drive.service.files().get(fileId=record['file_id'], fields=fields).execute(num_retries=2)
    if (metadata.get('id') != record['file_id'] or metadata.get('name') != name
            or parent not in metadata.get('parents', []) or metadata.get('trashed')
            or metadata.get('shared') is not False or int(metadata.get('size', -1)) != record['size']
            or (metadata.get('sha256Checksum') and metadata['sha256Checksum'] != record['sha256'])):
        raise PrivateTestReleaseError('Drive source identity, size, checksum, or private visibility differs: ' + name)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise PrivateTestReleaseError('A staging file is a symbolic link.')
    if target.is_file() and target.stat().st_size == record['size']:
        with _progress(emit, 'Checking retained ' + name):
            if _same(_describe(target), record):
                _announce(emit, 'Reusing verified local bytes: ' + name)
                return target
    partial = target.with_name(target.name + '.part')
    if partial.is_symlink():
        raise PrivateTestReleaseError('A staging partial file is a symbolic link.')
    # A wrong-size or corrupt retained file is not reusable. The verified
    # replacement is written beside it before atomic replacement, so reserve
    # its full additional bytes. Only this exact .part is truncated below.
    reclaimable_partial = partial.stat().st_size if partial.is_file() else 0
    required_free = max(0, record['size'] - reclaimable_partial) + 2_000_000_000
    if shutil.disk_usage(target.parent).free < required_free:
        raise PrivateTestReleaseError('Local disk cannot stage this exact file plus a 2 GB margin: ' + name)
    with _progress(emit, 'Downloading ' + name + ' from Drive'):
        with partial.open('wb') as stream:
            os.chmod(partial, 0o600)
            sink = _BoundedSink(stream, record['size'])
            request = drive.service.files().get_media(fileId=record['file_id'])
            downloader = MediaIoBaseDownload(sink, request, chunksize=DRIVE_CHUNK)
            done = False
            while not done:
                check_deadline()
                _, done = downloader.next_chunk(num_retries=2)
            stream.flush()
            os.fsync(stream.fileno())
        check_deadline()
        with _progress(emit, 'Checking SHA256 of ' + name):
            if not _same(_describe(partial), record):
                raise PrivateTestReleaseError('Downloaded source checksum differs from the pinned export: ' + name)
        partial.replace(target)
    return target


def _manifest(path):
    value = json.loads(Path(path).read_bytes())
    expected = {'schema': 'rl43d-drive-native-model-release.v1', 'folder_id': FOLDER_ID,
        'campaign_hash': CAMPAIGN, 'training_identity_sha256': TRAINING_ID,
        'checkpoint_sha256': CHECKPOINT, 'selected_step': 256, 'native_export_file_count': 19,
        'total_native_export_bytes': NATIVE_BYTES, 'release_status': 'native_model_files_complete'}
    if any(value.get(k) != v for k, v in expected.items()) or set(value.get('files', {})) != NATIVE_NAMES:
        raise PrivateTestReleaseError('Pinned Drive manifest does not describe the expected finished native export.')
    if sum(r['size'] for r in value['files'].values()) != NATIVE_BYTES:
        raise PrivateTestReleaseError('Pinned native byte inventory is inconsistent.')
    for record in value['files'].values():
        if record.get('encoding') != 'identity' or not SHA256.fullmatch(str(record.get('sha256', ''))):
            raise PrivateTestReleaseError('Native model files must be exact uncompressed exported bytes.')
    return value


def _evidence(archive, manifest, directory):
    """Keep original card evidence separate from the new honest test-mirror card."""
    expected = manifest['historical_publication_evidence']['files']
    export_name = TRAINING_PREFIX + 'export_receipt.json'
    required = {TRAINING_PREFIX + suffix for suffix in ('QWEN_ANCESTOR_APACHE_LICENSE.txt',
        'dataset_release.json', 'export_receipt.json', 'training_receipt.json', 'upstream/README.md', 'upstream_notice.json')}
    required |= {'README.md', 'provenance.json', 'card_receipt.json'}
    if set(expected) != required:
        raise PrivateTestReleaseError('The pinned historical attribution and provenance inventory differs.')
    payloads, paths = {}, {}
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if len(names) != len(set(names)) or set(names) != required | {'prepared_hf_plan.json'}:
            raise PrivateTestReleaseError('Historical evidence ZIP has unexpected or duplicate members.')
        for member in zipped.infolist():
            _relative(member.filename)
            mode = member.external_attr >> 16
            if member.is_dir() or stat.S_ISLNK(mode) or member.file_size > 8 * 1024**2:
                raise PrivateTestReleaseError('Historical evidence ZIP contains an unsafe or oversized member.')
            raw = zipped.read(member)
            if member.filename in expected:
                spec = expected[member.filename]
                if len(raw) != spec['size'] or hashlib.sha256(raw).hexdigest() != spec['sha256']:
                    raise PrivateTestReleaseError('Historical evidence checksum differs: ' + member.filename)
            payloads[member.filename] = raw
    export = json.loads(payloads[export_name])
    plan = json.loads(payloads['prepared_hf_plan.json'])
    if (export.get('verified') is not True or export.get('standalone_reload_verified') is not True
            or export.get('checkpoint_sha256') != CHECKPOINT or export.get('training_identity_sha256') != TRAINING_ID
            or plan.get('repo_id') != REPO_ID or plan.get('repo_type') != 'model'):
        raise PrivateTestReleaseError('Original export proof or historical target differs.')
    native = {}
    for name, record in manifest['files'].items():
        original = export.get('files', {}).get(name, {})
        planned = plan.get('files', {}).get(name, {})
        if not _same(original, record) or not _same(planned, record) or not COMMIT.fullmatch(str(planned.get('git_blob_sha1', ''))):
            raise PrivateTestReleaseError('Original export and Drive file mapping disagree: ' + name)
        native[name] = {**record, 'git_blob_sha1': planned['git_blob_sha1']}
    for name in sorted(required):
        destination = name if name.startswith('training/') else 'transfer_source_evidence/' + name
        paths[destination] = _write(Path(directory) / destination, payloads[name])
    return native, paths


def _consumer_harness(directory):
    from v6_agent_harness_payload import materialize
    package = materialize(directory)
    declared = package['manifest']
    if (declared.get('model_repo_id') != REPO_ID
            or declared.get('native_source_manifest_sha256') != MANIFEST_SHA256
            or declared.get('consumer_files_location') != 'same_model_repository'):
        raise PrivateTestReleaseError('Consumer harness is bound to a different model source or location.')
    marker_path = 'release_receipts/agent_harness/' + package['manifest_sha256'] + '.json'
    marker = {'schema': 'rl43d-consumer-harness-publication.v1',
        'repo_id': REPO_ID, 'version': package['version'],
        'manifest_path': package['manifest_path'], 'manifest_sha256': package['manifest_sha256'],
        'file_count': package['file_count'], 'native_source_manifest_sha256': MANIFEST_SHA256,
        'native_checkpoint_sha256': CHECKPOINT, 'model_and_harness_share_repository': True,
        'consumer_requires_private_drive_access': False}
    package['files'][marker_path] = _write(Path(directory) / marker_path, marker)
    package['marker_path'] = marker_path
    return package


def _documents(manifest, manifest_path, native, directory, harness):
    scope = {'schema': SCHEMA, 'repo_id': REPO_ID, 'release_kind': 'private_test_mirror',
        'campaign_hash': CAMPAIGN, 'training_identity_sha256': TRAINING_ID, 'checkpoint_sha256': CHECKPOINT,
        'selected_step': 256, 'source_manifest_sha256': MANIFEST_SHA256,
        'source_folder_url': 'https://drive.google.com/drive/folders/' + FOLDER_ID,
        'primary_release_backend': 'google_drive', 'native_file_count': 19, 'native_bytes': NATIVE_BYTES,
        'training_status': 'completed', 'export_status': 'completed', 'benchmark_status': 'pending',
        'gradient_study_status': 'pending', 'workflow_completion_claimed': False,
        'source_files': {name: {k: item[k] for k in ('size', 'sha256')} for name, item in sorted(native.items())}}
    readme = f'''---
license: mit
library_name: transformers
pipeline_tag: image-text-to-text
base_model: XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B
base_model_relation: finetune
tags: [qwen3_5, threejs, 3d, code, full-fine-tuning, safetensors]
---
# MiMo 9B Top512 — private test model

This is the completed native full-parameter model at training step 256, copied
from the existing verified Drive export. It contains all ten BF16 weight shards,
configuration, tokenizer, processor, and original training evidence. It is a
standalone Transformers checkpoint; it does not require a PEFT adapter.

Training completed 256 steps over two epochs on the selected 512 training rows.
The original export receipt records a successful independent native reload and
a numerical sanity check. Benchmark evaluation and the gradient study remain
pending. This private test release makes no measured model-quality or full
workflow-completion claim. The original run used code/text supervision and does
not establish image-conditioned fine-tuning performance.

Drive remains the primary model, evidence, and recovery destination:
https://drive.google.com/drive/folders/{FOLDER_ID}

## Provenance and use

- Immediate base: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` at
  `1f09ddcc1a0ea45751ae0dfe2af20d533168c46f`.
- Campaign: `{CAMPAIGN}`.
- Selected checkpoint: `{CHECKPOINT}`.
- The exact 19-file inventory and source hashes are in
  `native_release_manifest.json` and `private_test_provenance.json`.
- `training/v6/{TRAINING_ID}/` preserves the original training/export receipts,
  dataset release record, upstream README and notices, and the Qwen ancestor's
  Apache 2.0 license. The immediate base declares MIT; its retained upstream
  notice describes that declaration and the available license evidence.
- `transfer_source_evidence/` preserves the original prepared card, provenance,
  and card receipt as historical evidence. Those receipts bind the historical
  card, not this new test-release README.

Authenticate to this private repository and load the native model using a
Transformers version supporting its `qwen3_5` configuration and the tokenizer /
processor in this repository. Pin the verified commit from the notebook receipt
for reproducible tests. This CPU transfer does not execute another model load or
repeat training. Keep any evaluation results separate from training evidence.
'''
    heading = '# MiMo 9B Top512 — private test model\n'
    if readme.count(heading) != 1:
        raise PrivateTestReleaseError('Private model README quickstart insertion is ambiguous.')
    quickstart = harness['files']['QUICKSTART.md'].read_text(encoding='utf-8')
    readme = readme.replace(heading, quickstart.rstrip() + '\n\n---\n\n' + heading, 1)
    return {'README.md': _write(Path(directory) / 'README.md', readme.encode()),
        'private_test_provenance.json': _write(Path(directory) / 'private_test_provenance.json', scope),
        'native_release_manifest.json': _write(Path(directory) / 'native_release_manifest.json', Path(manifest_path).read_bytes()),
        MARKER_PATH: _write(Path(directory) / MARKER_PATH, scope)}


def _matches(remote, expected):
    if remote is None or remote.get('size') != expected['size']:
        return False
    if remote.get('sha256'):
        return remote['sha256'] == expected['sha256']
    return bool(expected.get('git_blob_sha1')) and remote.get('git_blob_sha1') == expected['git_blob_sha1']


def _complete(head, expected):
    return not (OBSOLETE_ADAPTERS & head['files'].keys()) and all(
        _matches(head['files'].get(name), record) for name, record in expected.items())


def _commit(api, baseline, expected, paths, emit, check_deadline):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    for attempt in range(MAX_ATTEMPTS):
        check_deadline()
        head = _head(api)
        if _complete(head, expected):
            _announce(emit, 'Existing private commit already matches the complete test release; no weight upload needed.')
            return head['sha']
        if head['sha'] != baseline['sha']:
            raise PrivateTestReleaseError('The target changed during preparation; refusing to overwrite another commit.')
        missing = [name for name, record in expected.items() if not _matches(head['files'].get(name), record)]
        if any(name not in paths for name in missing):
            raise PrivateTestReleaseError('A publication source is not locally verified.')
        # The SDK mutates operation instances. Construct new ones after every
        # reconciliation; never resubmit a consumed operation object.
        try:
            with _progress(emit, 'Hashing and uploading changed private model/harness files (four parallel file workers)'):
                operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(paths[name])) for name in sorted(missing)]
                deletions = sorted(OBSOLETE_ADAPTERS & head['files'].keys())
                operations.extend(CommitOperationDelete(path_in_repo=name) for name in deletions)
                before_commit = _head(api)
                if before_commit['sha'] != head['sha']:
                    if _complete(before_commit, expected):
                        return before_commit['sha']
                    raise PrivateTestReleaseError('The target changed before commit; no upload mutation was made.')
                check_deadline()
                result = api.create_commit(repo_id=REPO_ID, repo_type='model', revision='main',
                    operations=operations, parent_commit=head['sha'], create_pr=False, num_threads=4,
                    commit_message='Publish verified native model and self-contained agent harness; Drive remains primary')
            oid = _field(result, 'oid')
            observed = _head(api)
            if not COMMIT.fullmatch(str(oid or '')) or observed['sha'] != oid or not _complete(observed, expected):
                raise PrivateTestReleaseError('The committed private file inventory could not be verified.')
            return oid
        except Exception as exc:
            # A lost response can follow a successful commit. Reconcile all
            # files, marker, adapter absence, and privacy before any retry.
            observed = _head(api)
            if _complete(observed, expected):
                _announce(emit, 'Upload response was interrupted; the complete private commit was found and will be byte-verified.')
                return observed['sha']
            if observed['sha'] != baseline['sha']:
                raise PrivateTestReleaseError('Publication outcome conflicts with a newer target commit; no retry was made.') from None
            if attempt + 1 == MAX_ATTEMPTS or not _retryable(exc):
                raise PrivateTestReleaseError(_safe_error(exc)) from None
            _announce(emit, 'One transient upload failure; unchanged private parent verified. Retrying once with deduplicated file hashes.')
            time.sleep(2)
    raise PrivateTestReleaseError('Private publication did not complete.')


def _verify_remote(api, revision, expected, output, emit, check_deadline):
    from v6_publish import HfTransport
    transport = HfTransport(api=api)
    path = Path(output) / 'remote_byte_verification.json'
    previous = json.loads(path.read_text()) if path.is_file() and not path.is_symlink() else {}
    if (previous.get('repo_id') != REPO_ID or previous.get('source_manifest_sha256') != MANIFEST_SHA256
            or not COMMIT.fullmatch(str(previous.get('commit_sha', '')))):
        previous = {}
    # Metadata is freshly read at this exact immutable revision before any byte
    # proof can be reused. A docs-only commit must not force another18.84GB
    # readback when the provider's content identities are unchanged.
    current = _head(api, revision)
    if not _complete(current, expected):
        raise PrivateTestReleaseError('Immutable private publication inventory changed before byte verification.')
    saved = {'schema': 'rl43d-private-readbacks.v2', 'repo_id': REPO_ID, 'commit_sha': revision,
             'source_manifest_sha256': MANIFEST_SHA256, 'files': {}}
    reused = 0
    for name, record in sorted(expected.items()):
        proof = previous.get('files', {}).get(name, {})
        origin = proof.get('byte_verified_at_commit_sha', previous.get('commit_sha'))
        if (_same(proof, record) and proof.get('method') == 'streamed_remote_bytes_sha256'
                and COMMIT.fullmatch(str(origin or ''))):
            remote = current['files'][name]
            object_id = ('sha256:' + remote['sha256'] if remote.get('sha256')
                         else 'git:' + remote['git_blob_sha1'])
            saved['files'][name] = {**proof, 'byte_verified_at_commit_sha': origin,
                'verified_at_commit_sha': revision, 'remote_object_identity': object_id,
                'current_immutable_identity_verified': True,
                'byte_proof_reused_across_commit': origin != revision}
            reused += 1
    # Keep all adopted proofs before streaming new code/assets so interruption
    # of a new small file cannot discard the already verified weight proofs.
    _write(path, saved)
    if reused:
        _announce(emit, 'Reused %d prior byte proofs after checking current immutable file identities; unchanged weights are not downloaded again.' % reused)
    for name, record in sorted(expected.items()):
        proof = saved.get('files', {}).get(name, {})
        if _same(proof, record) and proof.get('method') == 'streamed_remote_bytes_sha256':
            continue
        check_deadline()
        for attempt in range(MAX_ATTEMPTS):
            sha, size = hashlib.sha256(), 0
            try:
                with _progress(emit, 'Verifying private Hub bytes: ' + name):
                    for chunk in transport._stream(REPO_ID, 'model', revision, name):
                        check_deadline()
                        size += len(chunk)
                        if size > record['size']:
                            raise PrivateTestReleaseError('Remote bytes exceed the expected export length: ' + name)
                        sha.update(chunk)
                remote = current['files'][name]
                object_id = ('sha256:' + remote['sha256'] if remote.get('sha256')
                             else 'git:' + remote['git_blob_sha1'])
                proof = {'size': size, 'sha256': sha.hexdigest(), 'method': 'streamed_remote_bytes_sha256',
                    'byte_verified_at_commit_sha': revision, 'verified_at_commit_sha': revision,
                    'remote_object_identity': object_id, 'current_immutable_identity_verified': True,
                    'byte_proof_reused_across_commit': False}
                if not _same(proof, record):
                    raise PrivateTestReleaseError('Private Hub byte SHA256 differs from the export: ' + name)
                saved.setdefault('files', {})[name] = proof
                _write(path, saved)
                break
            except Exception as exc:
                if attempt + 1 == MAX_ATTEMPTS or not _retryable(exc):
                    raise PrivateTestReleaseError(_safe_error(exc)) from None
                time.sleep(2)
    return saved


@contextmanager
def _owned_directory(output):
    output = Path(output)
    if output.is_symlink():
        raise PrivateTestReleaseError('The private release staging directory is a symbolic link.')
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / '.private_test_release.lock'
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PrivateTestReleaseError('Another private model uploader owns this staging directory; this invocation stopped.') from None
        yield output
    finally:
        os.close(fd)


def run(output_dir, *, drive=None, api=None, emit=print):
    """Mirror the fixed finished model; no new source judgments or GPU work."""
    started = time.monotonic()
    def check_deadline():
        if time.monotonic() - started >= DEADLINE_SECONDS:
            raise PrivateTestReleaseError('Private transfer reached its two-hour deadline; verified local files are retained for rerun.')
    with _owned_directory(output_dir) as output:
        # Always replace a stale success before starting a new attempt.
        _write(output / RECEIPT_NAME, {'schema': SCHEMA, 'status': 'running', 'verified': False, 'repo_id': REPO_ID})
        try:
            api = api or _new_api(bounded_client=True)
            preflight_write_access({}, output, api=api)
            baseline = _head(api)
            if drive is None:
                from v6_drive_store import DriveClient
                drive = DriveClient(output / 'drive_access', authenticate=False)
            manifest_record = {'file_id': MANIFEST_ID, 'size': MANIFEST_SIZE, 'sha256': MANIFEST_SHA256}
            manifest_path = _download(drive, manifest_record, 'native_release_manifest.json', FOLDER_ID,
                output / 'source' / 'native_release_manifest.json', emit, check_deadline)
            manifest = _manifest(manifest_path)
            evidence_record = manifest['historical_publication_evidence']
            archive = _download(drive, evidence_record, 'prepared_publication_evidence.zip', EVIDENCE_FOLDER_ID,
                output / 'source' / 'prepared_publication_evidence.zip', emit, check_deadline)
            native, paths = _evidence(archive, manifest, output / 'publication')
            harness = _consumer_harness(output / 'publication')
            documents = _documents(manifest, manifest_path, native, output / 'publication', harness)
            if set(harness['files']) & (set(native) | set(paths) | set(documents)):
                raise PrivateTestReleaseError('Consumer harness paths collide with native weights or historical evidence.')
            paths.update(documents)
            paths.update(harness['files'])
            expected = {**native, **{name: _describe(path) for name, path in paths.items()}}
            needed = {name: record for name, record in native.items() if not _matches(baseline['files'].get(name), record)}
            remaining = sum(r['size'] for name, r in needed.items()
                if not (output / 'native' / name).is_file())
            if shutil.disk_usage(output).free < remaining + 2_000_000_000:
                raise PrivateTestReleaseError('Local disk cannot stage the missing native files plus a 2 GB margin; no checkpoint files were downloaded.')
            _announce(emit, 'Private test payload: 19 native files, %.2f GB total; %.2f GB absent from the target. No optimizer checkpoint is included.' %
                      (NATIVE_BYTES / 1e9, sum(r['size'] for r in needed.values()) / 1e9))
            for name, record in sorted(needed.items()):
                paths[name] = _download(drive, record, name, FOLDER_ID, output / 'native' / name, emit, check_deadline)
            check_deadline()
            revision = _commit(api, baseline, expected, paths, emit, check_deadline)
            readback = _verify_remote(api, revision, expected, output, emit, check_deadline)
            final = _head(api)
            if final['sha'] != revision or not _complete(final, expected):
                raise PrivateTestReleaseError('The private target changed before final verification completed.')
            receipt = {'schema': SCHEMA, 'status': 'completed', 'verified': True, 'private': True,
                'repo_id': REPO_ID, 'commit_sha': revision, 'url': URL, 'immutable_url': URL + '/tree/' + revision,
                'campaign_hash': CAMPAIGN, 'training_identity_sha256': TRAINING_ID, 'checkpoint_sha256': CHECKPOINT,
                'selected_step': 256, 'source_manifest_sha256': MANIFEST_SHA256,
                'drive_folder_url': 'https://drive.google.com/drive/folders/' + FOLDER_ID,
                'primary_release_backend': 'google_drive', 'native_file_count': 19, 'native_bytes': NATIVE_BYTES,
                'published_file_count': len(expected), 'files': readback['files'], 'benchmark_status': 'pending',
                'consumer_harness': {'schema': harness['schema'], 'version': harness['version'],
                    'verified': True, 'repo_id': REPO_ID, 'commit_sha': revision,
                    'manifest_path': harness['manifest_path'], 'manifest_sha256': harness['manifest_sha256'],
                    'file_count': harness['file_count'], 'files': harness['inventory'],
                    'marker_path': harness['marker_path'],
                    'manifest_url': URL + '/blob/' + revision + '/' + harness['manifest_path'],
                    'quickstart_url': URL + '/blob/' + revision + '/QUICKSTART.md',
                    'consumer_files_location': 'same_model_repository',
                    'consumer_requires_private_drive_access': False},
                'gradient_study_status': 'pending', 'workflow_completion_claimed': False,
                'verified_at_unix': time.time(), 'elapsed_seconds': time.monotonic() - started}
            _write(output / RECEIPT_NAME, receipt)
            _announce(emit, 'PRIVATE MODEL AND HARNESS VERIFIED: ' + URL + ' at commit ' + revision)
            return receipt
        except BaseException as exc:
            _write(output / RECEIPT_NAME, {'schema': SCHEMA, 'status': 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed',
                'verified': False, 'repo_id': REPO_ID, 'error': _safe_error(exc), 'error_type': type(exc).__name__})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        run(args.output, emit=lambda value: print(value, flush=True))
    except Exception as exc:
        print('[Hub] PRIVATE TEST RELEASE STOPPED: ' + _safe_error(exc), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
