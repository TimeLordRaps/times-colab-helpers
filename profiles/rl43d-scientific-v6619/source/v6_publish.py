"""Evidence-bound V6 Hub publication, using the current runtime's HF identity.

No login, token discovery, visibility changes, history rewriting, model-cache
uploads, or adapter merging occurs here. Native weights and removal of active
adapter artifacts share one conditional atomic commit. New remote bytes are
streamed through SHA-256; unchanged immutable content reuses that byte proof.
"""
from __future__ import annotations

from collections import Counter
import copy
import fnmatch
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import v6_release_cards as cards

SCHEMA = 'rl43d-v6-publication.v1'
DATASET_SCHEMA = 'rl43d-v6-weighted-filtered-dataset.v1'
POLICY = 'strict_gt_90_task_importance_weighted_mean'
OWNER = 'TimeLordRaps'
REPOSITORIES = {'model': cards.MODEL_ID, 'dataset': cards.DATASET_ID}
BLOCK = 4 * 1024 * 1024
MAX_SMALL = 8 * 1024 * 1024
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
WEIGHT_NAME = re.compile(r'model(?:-\d{5}-of-\d{5})?\.safetensors\Z')
ACCESS_SCHEMA = 'rl43d-v6-access-probe.v1'
ACCESS_PATH = 'provenance/v6_access_probe.json'
ACCESS_PURPOSE = 'Verify existing private release-repository write access and exact byte readback before workflow identity freeze; no training or model-quality claim.'


class PublicationError(RuntimeError):
    """A deterministic evidence, identity or concurrent-writer failure."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _field(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise PublicationError('Invalid repository-relative artifact path.')
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {'', '.', '..'} for part in value.split('/')) or ':' in value:
        raise PublicationError('Artifact paths must remain within their repository prefix.')
    return path.as_posix()


def _sha(value, label):
    if not cards.SHA256.fullmatch(str(value or '')): raise PublicationError('Invalid ' + label + ' SHA-256.')
    return value


def _commit(value, label):
    if not cards.COMMIT.fullmatch(str(value or '')): raise PublicationError('Invalid immutable ' + label + ' commit.')
    return value


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else (
        value.encode('utf-8') if isinstance(value, str) else
        (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    temporary = path.with_name(path.name + '.tmp'); temporary.write_bytes(raw); temporary.replace(path)
    return path


def describe(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise PublicationError('Publication artifact is missing or is a symbolic link.')
    size = path.stat().st_size; sha = hashlib.sha256(); git = hashlib.sha1(f'blob {size}\0'.encode('ascii'))
    total = 0
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(BLOCK), b''):
            total += len(chunk); sha.update(chunk); git.update(chunk)
    if total != size: raise PublicationError('Publication artifact changed while being read.')
    return {'size': size, 'sha256': sha.hexdigest(), 'git_blob_sha1': git.hexdigest()}


def _content(record):
    return {'size': record['size'], 'sha256': record['sha256']}


def _redacted_error(exc):
    message = re.sub(r'hf_[A-Za-z0-9_-]+', '<redacted>', str(exc))
    message = re.sub(r'(?i)(authorization|bearer|token|api[_-]?key)[=: ]+[^\s,;]+', r'\1=<redacted>', message)
    message = re.sub(r'https?://[^\s\]\)]+', '<remote URL>', message)
    return type(exc).__name__ + ': ' + message[:600]


def _transport_error(exc, *, repo_id, repo_type, mutation=False):
    from v6_runall_controller import RetryableStepError
    response = getattr(exc, 'response', None)
    status = getattr(response, 'status_code', getattr(exc, 'code', None))
    name = type(exc).__name__.lower()
    transient = status in {408, 425, 429, 500, 502, 503, 504} if status is not None else (
        isinstance(exc, (TimeoutError, URLError)) or any(word in name for word in
        ('timeout', 'connectionerror', 'connecterror', 'networkerror', 'readerror', 'remoteprotocolerror')))
    if not transient:
        raise PublicationError('Hub publication stopped: ' + _redacted_error(exc)) from None
    reason = 'server_rate_limit' if status == 429 else ('transient_http_status' if status else 'http_transport_failure')
    record = {'reason': reason, 'request_method': 'POST' if mutation else 'GET',
        'mutation_outcome_unknown': mutation, 'repo_id': repo_id, 'repo_type': repo_type,
        'message': _redacted_error(exc), 'reconciler': 'v6_publish.reconcile_publications'}
    headers = getattr(response, 'headers', getattr(exc, 'headers', {})) or {}
    retry = headers.get('Retry-After', headers.get('retry-after'))
    if retry is not None:
        try:
            seconds = float(retry)
            if 0 <= seconds <= 86400: record['retry_not_before_unix'] = time.time() + seconds
        except (TypeError, ValueError): pass
    raise RetryableStepError(record) from None


class _NoCrossOriginAuthorization(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if result is not None and (old.scheme, old.netloc) != (new.scheme, new.netloc):
            for mapping in (result.headers, result.unredirected_hdrs):
                for key in list(mapping):
                    if key.lower() in {'authorization', 'cookie'}: del mapping[key]
        return result


class HfTransport:
    """Small public-HfApi adapter; authentication stays inside the Colab runtime."""
    def __init__(self, api=None):
        from huggingface_hub import HfApi
        self.api = api or HfApi(endpoint='https://huggingface.co')
        if str(getattr(self.api, 'endpoint', 'https://huggingface.co')).rstrip('/') != 'https://huggingface.co':
            raise PublicationError('Release publication must use the official Hugging Face endpoint.')
        self._owner_verified = False

    def ensure_target(self, repo_id, repo_type):
        if REPOSITORIES.get(repo_type) != repo_id: raise PublicationError('Publication target is outside the authorized repositories.')
        if not self._owner_verified:
            identity = self.api.whoami()
            if str(identity.get('name', '')).casefold() != OWNER.casefold():
                raise PublicationError('The runtime token must belong to ' + OWNER + ', the authorized repository owner.')
            if ((identity.get('auth') or {}).get('accessToken') or {}).get('role') == 'read':
                raise PublicationError('The current runtime token has read-only permissions; publication cannot proceed.')
            self._owner_verified = True
        info = self.info(repo_id, repo_type)
        if info.get('private') is not True: raise PublicationError('The expected private repository visibility changed; no visibility mutation was made.')
        return info

    def check_write(self, repo_id, repo_type):
        method = getattr(self.api, 'auth_check', None)
        if not callable(method): return False
        try:
            result = method(repo_id=repo_id, repo_type=repo_type, write=True)
        except TypeError as exc:
            if 'write' in str(exc) and 'unexpected keyword' in str(exc): return False
            raise
        # The documented method returns None on success and raises on denial.
        return result is None or result is True

    def info(self, repo_id, repo_type, revision='main'):
        value = self.api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision, files_metadata=True)
        data = _field(value, 'card_data') or _field(value, 'cardData') or {}
        if hasattr(data, 'to_dict'): data = data.to_dict()
        files = {}
        for item in _field(value, 'siblings', []) or []:
            lfs = _field(item, 'lfs') or {}
            name = _field(item, 'rfilename', _field(item, 'path'))
            files[_relative(name)] = {'size': _field(item, 'size'), 'blob_id': _field(item, 'blob_id'),
                'sha256': _field(lfs, 'sha256'), 'xet_hash': _field(item, 'xet_hash')}
        return {'sha': _commit(_field(value, 'sha'), 'Hub'), 'private': _field(value, 'private'),
                'files': files, 'card_data': dict(data) if isinstance(data, dict) else {}}

    def _stream(self, repo_id, repo_type, revision, name):
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers
        url = hf_hub_url(repo_id=repo_id, filename=_relative(name), repo_type=repo_type,
            revision=_commit(revision, 'readback'), endpoint='https://huggingface.co')
        # token=True asks the normal HF runtime credential provider, not a new
        # secret source. The resulting headers are never returned or logged.
        headers = build_hf_headers(token=True, library_name='rl43d-v6-publication')
        headers['Accept-Encoding'] = 'identity'
        response = build_opener(_NoCrossOriginAuthorization()).open(Request(url, headers=headers), timeout=120)
        try:
            while True:
                chunk = response.read(BLOCK)
                if not chunk: break
                yield chunk
        finally:
            response.close()

    def read_small(self, repo_id, repo_type, revision, name, maximum=MAX_SMALL):
        pieces = []; size = 0
        for block in self._stream(repo_id, repo_type, revision, name):
            size += len(block)
            if size > maximum: raise PublicationError('Remote metadata exceeded its declared readback bound.')
            pieces.append(block)
        return b''.join(pieces)

    def stream_file(self, repo_id, repo_type, revision, name, expected):
        size = 0; sha = hashlib.sha256(); started = time.monotonic(); heartbeat = started
        for chunk in self._stream(repo_id, repo_type, revision, name):
            size += len(chunk)
            if size > expected['size']: raise PublicationError('Remote readback exceeded the expected artifact length: ' + name)
            sha.update(chunk)
            if time.monotonic() - heartbeat >= 20:
                print(f'[V6 publish] verifying {name}: {size / 1024**3:.2f}/{expected["size"] / 1024**3:.2f} GiB', flush=True)
                heartbeat = time.monotonic()
        result = {'size': size, 'sha256': sha.hexdigest(), 'method': 'streamed_remote_bytes_sha256'}
        if _content(result) != _content(expected): raise PublicationError('Remote byte SHA-256 mismatch: ' + name)
        return result

    def commit(self, repo_id, repo_type, parent_commit, additions, deletions, message):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in sorted(additions.items())]
        operations.extend(CommitOperationDelete(path_in_repo=name) for name in sorted(deletions))
        result = self.api.create_commit(repo_id=repo_id, repo_type=repo_type, revision='main',
            parent_commit=parent_commit, operations=operations, commit_message=message, create_pr=False)
        return _commit(_field(result, 'oid'), 'created')


def preflight_access(cfg, output_dir, interactive=False):
    """Authenticate both existing private targets with access-only write proofs.

    Compatible with v41_auth.authenticate_hub's preflight callback. Credential
    acquisition belongs to that caller; interactive never enables a prompt here.
    A prior byte-verified proof is reusable only after a fresh write=True auth
    check. Otherwise a new tiny conditional write and streamed readback is
    mandatory. Cards, weights, run markers and the legacy cache are untouched.
    """
    cfg = dict(cfg)
    for key, expected in (('hf_owner', OWNER), ('hf_repo_id', cards.MODEL_ID), ('hf_dataset_repo_id', cards.DATASET_ID)):
        if cfg.get(key, expected) != expected: raise PublicationError('Access preflight configuration has a different authorized destination: ' + key)
    output = Path(output_dir).resolve(); directory = output / 'hub'; directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / 'v6_access_state.json'; receipt_path = output / 'v6_access_preflight.json'
    if state_path.exists():
        if state_path.is_symlink() or state_path.stat().st_size > MAX_SMALL:
            raise PublicationError('Access-preflight state is not a bounded ordinary metadata file.')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('schema') != ACCESS_SCHEMA: raise PublicationError('Access-preflight state has a different schema.')
    else: state = {'schema': ACCESS_SCHEMA, 'targets': {}, 'pending': {}}
    binding = {'schema': ACCESS_SCHEMA, 'status': 'PREFLIGHT_RUNNING', 'verified': False,
        'owner': OWNER, 'repo_id': cards.MODEL_ID, 'repo_url': 'https://huggingface.co/' + cards.MODEL_ID,
        'purpose': ACCESS_PURPOSE, 'credential_values_saved': False, 'targets': {}}
    _write(receipt_path, binding)

    def call(transport, name, repo, kind, *args, mutation=False, **kwargs):
        try: return getattr(transport, name)(repo, kind, *args, **kwargs)
        except PublicationError: raise
        except Exception as exc: _transport_error(exc, repo_id=repo, repo_type=kind, mutation=mutation)

    def check_body(value, repo, kind):
        if (not isinstance(value, dict) or value.get('schema') != ACCESS_SCHEMA or value.get('owner') != OWNER
                or value.get('repo_id') != repo or value.get('repo_type') != kind or value.get('purpose') != ACCESS_PURPOSE
                or not re.fullmatch(r'[a-f0-9]{32}', str(value.get('nonce', '')))
                or type(value.get('created_unix_ns')) is not int or value['created_unix_ns'] <= 0
                or not cards.SHA256.fullmatch(str(value.get('publisher_source_sha256', '')))):
            raise PublicationError('Access probe does not have the expected scoped identity and evidence.')

    def verify_probe(transport, repo, kind, revision, expected, *, before=None):
        revision = _commit(revision, 'access proof')
        info = call(transport, 'info', repo, kind, revision)
        if info.get('sha') != revision or info.get('private') is not True:
            raise PublicationError('Access proof lost its immutable commit or required private visibility.')
        remote = info['files'].get(ACCESS_PATH)
        if not remote or remote.get('size') != expected['size']:
            raise PublicationError('Access probe is missing or has a different size.')
        if remote.get('sha256') and remote['sha256'] != expected['sha256']:
            raise PublicationError('Access probe remote content address changed.')
        if before is not None:
            left = {key: value for key, value in before['files'].items() if key != ACCESS_PATH}
            right = {key: value for key, value in info['files'].items() if key != ACCESS_PATH}
            if left != right: raise PublicationError('Access-probe commit changed an artifact outside its one authorized probe path.')
        actual = call(transport, 'stream_file', repo, kind, revision, ACCESS_PATH, expected)
        if _content(actual) != _content(expected) or actual.get('method') != 'streamed_remote_bytes_sha256':
            raise PublicationError('Access proof has no exact streamed remote byte verification.')
        raw = call(transport, 'read_small', repo, kind, revision, ACCESS_PATH)
        if len(raw) != expected['size'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise PublicationError('Access proof JSON readback differs from its exact streamed bytes.')
        check_body(json.loads(raw), repo, kind)
        return info

    try:
        transport = HfTransport()
        for kind in ('model', 'dataset'):
            repo = REPOSITORIES[kind]
            head = call(transport, 'ensure_target', repo, kind)
            if head.get('private') is not True: raise PublicationError('Both existing release targets must remain private.')
            _commit(head.get('sha'), 'access target')
            write_checked = call(transport, 'check_write', repo, kind) if callable(getattr(transport, 'check_write', None)) else False
            prior = state['targets'].get(kind); reused = False
            if (write_checked is True and prior and prior.get('verified') is True and prior.get('remote_verified') is True
                    and prior.get('actual_write_proof_verified') is True and prior.get('only_probe_path_changed_verified') is True):
                if (prior.get('repo_id'), prior.get('repo_type'), prior.get('path')) != (repo, kind, ACCESS_PATH):
                    raise PublicationError('Saved access proof targets a different repository or file.')
                expected = prior['file']; _sha(expected.get('sha256'), 'saved access probe')
                verify_probe(transport, repo, kind, prior['commit_sha'], expected)
                current = head['files'].get(ACCESS_PATH)
                if current and current.get('size') == expected['size'] and (
                        current.get('sha256') == expected['sha256'] or current.get('blob_id') == expected.get('git_blob_sha1')):
                    if head['sha'] != prior['commit_sha']: verify_probe(transport, repo, kind, head['sha'], expected)
                    result = {**prior, 'current_auth_check_write_verified': True,
                        'verified_at_head': head['sha'], 'reused_prior_actual_write_proof': True}
                    reused = True
            if not reused:
                body = {'schema': ACCESS_SCHEMA, 'owner': OWNER, 'repo_id': repo, 'repo_type': kind,
                    'purpose': ACCESS_PURPOSE, 'publisher_schema': SCHEMA,
                    'publisher_source_sha256': describe(Path(__file__))['sha256'],
                    'created_unix_ns': time.time_ns(), 'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'nonce': uuid.uuid4().hex}
                path = _write(directory / ('v6_access_probe_' + kind + '.json'), body); expected = describe(path)
                state['pending'][kind] = {'repo_id': repo, 'repo_type': kind, 'parent_commit': head['sha'],
                    'path': ACCESS_PATH, 'file': expected, 'nonce': body['nonce']}
                _write(state_path, state)
                try:
                    revision = transport.commit(repo, kind, head['sha'], {ACCESS_PATH: path}, [],
                        'Verify V6 release write access; no model or dataset claims')
                except Exception as original:
                    # A lost successful response is resolved only from the exact
                    # new bytes at a private immutable commit, never by hope.
                    try:
                        latest = call(transport, 'ensure_target', repo, kind)
                        verify_probe(transport, repo, kind, latest['sha'], expected, before=head)
                        revision = latest['sha']
                    except Exception:
                        if isinstance(original, PublicationError): raise original
                        _transport_error(original, repo_id=repo, repo_type=kind, mutation=True)
                verify_probe(transport, repo, kind, revision, expected, before=head)
                result = {'repo_id': repo, 'repo_type': kind,
                    'repo_url': 'https://huggingface.co/' + ('datasets/' if kind == 'dataset' else '') + repo,
                    'verified': True, 'remote_verified': True, 'private': True, 'commit_sha': revision,
                    'path': ACCESS_PATH, 'file': expected, 'nonce': body['nonce'],
                    'actual_write_proof_verified': True, 'only_probe_path_changed_verified': True,
                    'current_auth_check_write_verified': write_checked is True,
                    'reused_prior_actual_write_proof': False, 'verified_at_head': revision}
            state['targets'][kind] = result; state['pending'].pop(kind, None)
            _write(state_path, state); binding['targets'][kind] = result
        binding.update(status='PREFLIGHT_VERIFIED', verified=True, private=True,
            preflight_commit=binding['targets']['model']['commit_sha'],
            model_commit_sha=binding['targets']['model']['commit_sha'],
            dataset_commit_sha=binding['targets']['dataset']['commit_sha'],
            verified_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        _write(receipt_path, binding)
        print('[V6 access] Both private release targets passed actual write/readback verification. Cards and weights were not changed.', flush=True)
        return binding
    except Exception as exc:
        binding.update(status='PREFLIGHT_FAILED', verified=False, error=_redacted_error(exc))
        _write(receipt_path, binding)
        raise


def release_transport(cfg, output, store, *, create=True):
    """Select the explicit publication provider without an HF write fallback."""
    if cfg.get('release_backend') == 'google_drive':
        from v6_drive_release import DriveReleaseTransport
        return DriveReleaseTransport(cfg, output, store, create=create)
    if cfg.get('release_backend') not in (None, 'huggingface'):
        raise PublicationError('Unknown publication backend.')
    return HfTransport()


class _Publication:
    def __init__(self, cfg, output, store, *, reader=None, transport=None):
        from v6_curation import CheckedArtifacts
        self.cfg, self.output, self.store = dict(cfg), Path(output).resolve(), store
        self.reader = reader or getattr(store, 'reader', None) or CheckedArtifacts(store, self.output)
        if Path(self.reader.output).resolve() != self.output:
            raise PublicationError('Publication reader belongs to a different child output directory.')
        if self.cfg.get('release_backend') not in (None, 'huggingface', 'google_drive'):
            raise PublicationError('Unknown publication backend; no release mutation was attempted.')
        if self.cfg.get('release_backend') == 'google_drive':
            from v6_drive_release import DriveReleaseTransport, JOURNAL
            self.transport = transport or DriveReleaseTransport(self.cfg, self.output, store)
            if getattr(self.transport, 'storage_backend', None) != 'google_drive':
                raise PublicationError('Drive release mode cannot use a Hugging Face mutation transport.')
            journal = JOURNAL
        else:
            self.transport = transport or HfTransport()
            journal = 'publication/state.json'
        self.path = self.output / journal
        self.state = self.reader.json(journal, None, required=False) or {
            'schema': SCHEMA, 'plans': {}, 'readbacks': {}, 'releases': {}}
        if self.state.get('schema') != SCHEMA: raise PublicationError('Unsupported publication journal.')

    def publication_metadata(self, repo_id, repo_type, revision=None):
        method = getattr(self.transport, 'describe_revision', None)
        return method(repo_id, repo_type, revision) if callable(method) else {}

    def save(self):
        _write(self.path, self.state)
        receipt = self.store.save([self.path], {'publication': {'schema': SCHEMA,
            'completed_plan_ids': sorted(k for k, v in self.state['plans'].items() if v.get('status') == 'completed')}},
            'Persist verified V6 publication progress')
        if (not isinstance(receipt, dict) or receipt.get('verified') is False or receipt.get('remote_verified') is False):
            raise PublicationError('Publication journal was not durably verified.')
        _commit(receipt.get('commit_sha'), 'publication journal')

    def call(self, function, repo_id, repo_type, *args, mutation=False, **kwargs):
        try: return function(repo_id, repo_type, *args, **kwargs)
        except PublicationError: raise
        except Exception as exc:
            if self.cfg.get('release_backend') == 'google_drive':
                raise PublicationError('Drive publication stopped with its immutable state retained: ' + _redacted_error(exc)) from None
            _transport_error(exc, repo_id=repo_id, repo_type=repo_type, mutation=mutation)

    def target(self, repo_id, repo_type):
        if REPOSITORIES.get(repo_type) != repo_id: raise PublicationError('Publication target mismatch.')
        info = self.call(self.transport.ensure_target, repo_id, repo_type)
        if info.get('private') is not True: raise PublicationError('The authorized release repositories must remain private.')
        _commit(info.get('sha'), 'target head')
        return info

    def info(self, repo_id, repo_type, revision):
        info = self.call(self.transport.info, repo_id, repo_type, revision)
        if info.get('private') is not True: raise PublicationError('Private publication visibility changed.')
        if info.get('sha') != revision: raise PublicationError('Hub readback returned a different immutable commit.')
        return info

    @staticmethod
    def object_id(record):
        if record.get('sha256'): return 'sha256:' + record['sha256']
        if record.get('blob_id'): return 'git:' + record['blob_id']
        if record.get('xet_hash'): return 'xet:' + record['xet_hash']
        raise PublicationError('Remote artifact has no immutable content identity.')

    @staticmethod
    def metadata_matches(remote, expected):
        if not remote or remote.get('size') != expected['size']: return False
        return remote.get('sha256') == expected['sha256'] or (
            expected.get('git_blob_sha1') and remote.get('blob_id') == expected['git_blob_sha1'])

    def verify(self, repo_id, repo_type, revision, expected, *, deleted=(), persist=True):
        info = self.info(repo_id, repo_type, revision)
        if set(deleted) & set(info['files']): raise PublicationError('Obsolete active artifacts remain after the release commit.')
        newly_verified = 0
        for name, record in sorted(expected.items()):
            item = info['files'].get(name)
            if item is None or item.get('size') != record['size']: raise PublicationError('Remote artifact missing or size mismatch: ' + name)
            if item.get('sha256') and item['sha256'] != record['sha256']:
                raise PublicationError('Remote content-address mismatch: ' + name)
            key = digest([repo_id, repo_type, name, _content(record)])
            previous = self.state['readbacks'].get(key)
            object_id = self.object_id(item)
            if previous and (previous.get('object_id') == object_id and previous.get('verified') is True
                    and previous.get('method') == 'streamed_remote_bytes_sha256' and _content(previous) == _content(record)):
                continue
            actual = self.call(self.transport.stream_file, repo_id, repo_type, revision, name, record)
            if _content(actual) != _content(record) or actual.get('method') != 'streamed_remote_bytes_sha256':
                raise PublicationError('Transport did not establish actual remote byte equality.')
            self.state['readbacks'][key] = {**actual, 'verified': True, 'repo_id': repo_id,
                'repo_type': repo_type, 'path': name, 'object_id': object_id, 'commit_sha': revision}
            newly_verified += 1
            # Weight-shard proofs survive immediately. Small files are batched.
            if persist and (record['size'] >= 32 * 1024 * 1024 or newly_verified % 20 == 0): self.save()
        if newly_verified and persist: self.save()
        return info

    def commit_files(self, repo_id, repo_type, kind, files, *, deletions=(), current=False, expected_parent=None):
        """Conditional atomic commit, reconciled by an exact remote plan digest."""
        files = {_relative(name): Path(path) for name, path in files.items()}
        expected = {name: describe(path) for name, path in sorted(files.items())}
        deletions = sorted({_relative(name) for name in deletions})
        # After a successful migration the old files are absent. Recover its
        # original deletion list from the exact same content plan, otherwise a
        # resumed call would manufacture a new initial card/weights commit.
        if not deletions:
            wanted = {name: _content(value) for name, value in expected.items()}
            for previous in self.state['plans'].values():
                prior_files = {name: _content(value) for name, value in previous.get('files', {}).items()
                    if not name.startswith('release_receipts/v6/')}
                if (previous.get('repo_id'), previous.get('repo_type'), previous.get('kind'), prior_files) == (
                        repo_id, repo_type, kind, wanted):
                    deletions = list(previous.get('deleted_paths', [])); break
        if set(deletions) & set(files): raise PublicationError('A release cannot delete one of its required artifacts.')
        plan = {'schema': SCHEMA, 'repo_id': repo_id, 'repo_type': repo_type, 'kind': kind,
            'files': expected, 'deleted_paths': deletions}
        ident = digest(plan); marker_name = 'release_receipts/v6/' + ident + '.json'
        marker = _write(self.output / 'publication' / 'plans' / (ident + '.json'), {**plan, 'release_plan_sha256': ident})
        complete = {**expected, marker_name: describe(marker)}
        files = {**files, marker_name: marker}
        head = self.target(repo_id, repo_type)
        prior = self.state['plans'].get(ident)
        if prior and prior.get('status') == 'completed' and not current:
            revision = _commit(prior.get('commit_sha'), 'completed publication')
            self.verify(repo_id, repo_type, revision, complete, deleted=deletions)
            return copy.deepcopy(prior)
        if marker_name in head['files']:
            raw = self.call(self.transport.read_small, repo_id, repo_type, head['sha'], marker_name)
            if hashlib.sha256(raw).hexdigest() != complete[marker_name]['sha256']:
                raise PublicationError('Remote publication marker disagrees with this exact release plan.')
            self.verify(repo_id, repo_type, head['sha'], complete, deleted=deletions)
            revision = head['sha']
        else:
            parent = prior.get('parent_commit') if prior else expected_parent or head['sha']
            if parent != head['sha']:
                raise PublicationError('The repository changed after publication was prepared; refusing to overwrite a concurrent writer.')
            if not set(deletions) <= set(head['files']): raise PublicationError('Deletion is not grounded in observed active files.')
            self.state['plans'][ident] = {**plan, 'release_plan_sha256': ident, 'marker_path': marker_name,
                'parent_commit': parent, 'status': 'prepared'}
            self.save()
            additions = {name: path for name, path in files.items() if not self.metadata_matches(head['files'].get(name), complete[name])}
            # No blind retry of a mutation. If the response is lost, only an
            # exact marker + complete immutable readback can establish success.
            try:
                revision = self.transport.commit(repo_id, repo_type, parent, additions, deletions,
                    'Publish verified V6 ' + kind + ' [' + ident[:12] + ']')
            except Exception as original:
                try:
                    latest = self.target(repo_id, repo_type)
                    if marker_name not in latest['files']: raise PublicationError('No committed release marker yet.')
                    raw = self.call(self.transport.read_small, repo_id, repo_type, latest['sha'], marker_name)
                    if hashlib.sha256(raw).hexdigest() != complete[marker_name]['sha256']:
                        raise PublicationError('Ambiguous publication marker mismatch.')
                    self.verify(repo_id, repo_type, latest['sha'], complete, deleted=deletions)
                    revision = latest['sha']
                except Exception as reconciliation_error:
                    if isinstance(reconciliation_error, PublicationError) and str(reconciliation_error) != 'No committed release marker yet.':
                        raise reconciliation_error
                    if isinstance(original, PublicationError): raise original
                    if self.cfg.get('release_backend') == 'google_drive':
                        raise PublicationError('Drive publication interrupted; exact pending plan retained: ' + _redacted_error(original)) from None
                    _transport_error(original, repo_id=repo_id, repo_type=repo_type, mutation=True)
            self.verify(repo_id, repo_type, _commit(revision, 'publication'), complete, deleted=deletions)
        receipt = {**plan, 'status': 'completed', 'verified': True, 'remote_verified': True,
            'release_plan_sha256': ident, 'marker_path': marker_name, 'commit_sha': revision,
            'parent_commit': (prior or self.state['plans'].get(ident) or {}).get('parent_commit'),
            'private': True, 'files': {name: _content(value) for name, value in complete.items()},
            'files_sha256': digest({name: _content(value) for name, value in complete.items()})}
        if callable(getattr(self.transport, 'decorate', None)):
            receipt = self.transport.decorate(receipt)
        self.state['plans'][ident] = receipt; self.save()
        return copy.deepcopy(receipt)

    def finish(self, kind, identity, receipt):
        if callable(getattr(self.transport, 'decorate', None)):
            receipt = self.transport.decorate(receipt)
        path = _write(self.output / 'publication' / kind / (identity + '.json'), receipt)
        self.state['releases'].setdefault(kind, {})[identity] = receipt
        saved = self.store.save([path], {'publication_releases': {kind: receipt}}, 'Persist verified V6 ' + kind + ' release receipt')
        if not isinstance(saved, dict) or saved.get('verified') is False or saved.get('remote_verified') is False:
            raise PublicationError('Release receipt was not durably verified.')
        _commit(saved.get('commit_sha'), 'release receipt')
        self.save()
        return copy.deepcopy(receipt)


def reconcile_publications(cfg, output, store, *, pause=None, reader=None, transport=None):
    """Fresh read-only recovery proof for RunAllController; no Hub/store writes."""
    if cfg.get('release_backend') == 'google_drive':
        from v6_drive_release import DriveReleaseTransport, JOURNAL
        selected_reader = reader or store.reader
        state = selected_reader.json(JOURNAL, None, required=False)
        if state is None or not state.get('plans'):
            revision, index = store.catalog.get()
            if index.get('campaign_hash') != cfg['campaign_hash']:
                raise PublicationError('Drive publication recovery belongs to a different campaign.')
            return {'verified': True, 'no_remote_writes': True, 'retry_safe': True,
                'source_commit': revision, 'storage_backend': 'google_drive',
                'progress_token': {'drive_release_plans': 0, 'recovery_manifest': revision},
                'mutation_resolution': 'resume_from_authoritative_state', 'replay_original_request': False}
        transport = transport or DriveReleaseTransport(cfg, output, store, create=False)
    context = _Publication(cfg, output, store, reader=reader, transport=transport)
    pending = [value for value in context.state['plans'].values() if value.get('status') != 'completed']
    checked = []; commit = None
    for plan in pending:
        repo, kind = plan['repo_id'], plan['repo_type']; head = context.target(repo, kind); commit = head['sha']
        marker = plan['marker_path']
        if marker in head['files']:
            raw = context.call(context.transport.read_small, repo, kind, commit, marker)
            expected_marker = {key: plan[key] for key in ('schema', 'repo_id', 'repo_type', 'kind', 'files', 'deleted_paths')}
            expected_marker['release_plan_sha256'] = plan['release_plan_sha256']
            if json.loads(raw) != expected_marker: raise PublicationError('Recovery marker does not match the prepared release.')
            context.verify(repo, kind, commit, plan['files'], deleted=plan['deleted_paths'], persist=False)
            checked.append({'plan': plan['release_plan_sha256'], 'committed': True, 'files': len(plan['files'])})
        elif head['sha'] == plan['parent_commit']:
            # Fresh operation reconstructs only outstanding artifacts against
            # this current parent; a late first commit makes its CAS fail safely.
            checked.append({'plan': plan['release_plan_sha256'], 'committed': False, 'files': 0})
        else:
            raise PublicationError('Recovery found an unrelated concurrent repository change.')
    if commit is None:
        kind = (pause or {}).get('repo_type', 'model'); repo = REPOSITORIES.get(kind)
        if repo is None: raise PublicationError('Recovery target is not an authorized repository.')
        commit = context.target(repo, kind)['sha']
    return {'verified': True, 'no_remote_writes': True, 'retry_safe': True, 'source_commit': commit,
        'progress_token': {'plans': checked, 'verified_content_count': len(context.state['readbacks'])},
        'mutation_resolution': 'resume_from_authoritative_state', 'replay_original_request': False}


def _upstream(context, repo_id, repo_type, revision, expected_license):
    """Preserve the exact pinned source card/license; never download its weights."""
    ident = digest([repo_id, repo_type, revision]); folder = context.output / 'publication' / 'upstream' / ident
    known = context.reader.json(folder / 'notice.json', None, required=False)
    if known:
        if (known['repo_id'], known['revision'], known['license']) != (repo_id, revision, expected_license):
            raise PublicationError('Cached upstream licensing identity mismatch.')
        files = {name: context.reader.file(folder / name, expected_sha256=item['sha256']) for name, item in known['files'].items()}
        return known, files
    info = context.call(context.transport.info, repo_id, repo_type, revision)
    if info['sha'] != revision: raise PublicationError('Upstream metadata is not pinned to its required immutable revision.')
    names = [name for name in ('README.md', 'LICENSE', 'LICENSE.md', 'LICENSE.txt') if name in info['files']]
    if 'README.md' not in names: raise PublicationError('The pinned upstream card is required for attribution.')
    files = {}
    for name in names:
        raw = context.call(context.transport.read_small, repo_id, repo_type, revision, name)
        if len(raw) != info['files'][name].get('size'): raise PublicationError('Upstream metadata readback size mismatch.')
        path = _write(folder / name, raw); observed = describe(path)
        if not context.metadata_matches(info['files'][name], observed):
            raise PublicationError('Upstream card/license bytes disagree with their immutable Hub object.')
        files[name] = path
    import yaml
    raw_card = files['README.md'].read_text(encoding='utf-8')
    front = yaml.safe_load(raw_card.split('---', 2)[1]) if raw_card.startswith('---\n') else {}
    license_value = (front or {}).get('license', info.get('card_data', {}).get('license'))
    if license_value != expected_license: raise PublicationError('Pinned upstream license does not match the requested release lineage.')
    notice = {'repo_id': repo_id, 'repo_type': repo_type, 'revision': revision, 'license': license_value,
        'license_file_present': any(name.startswith('LICENSE') for name in files),
        'files': {name: _content(describe(path)) for name, path in files.items()},
        'verification': 'exact pinned upstream card/license bytes and immutable content identities'}
    notice_path = _write(folder / 'notice.json', notice)
    saved = context.store.save([*files.values(), notice_path], {}, 'Preserve pinned upstream attribution without downloading model tensors')
    if not isinstance(saved, dict) or saved.get('verified') is False or saved.get('remote_verified') is False:
        raise PublicationError('Upstream attribution evidence was not saved durably.')
    _commit(saved.get('commit_sha'), 'upstream evidence')
    return notice, files


def _hydrate_observation(reader, score, render):
    """Hydrate precisely the committed observation files required by a replay."""
    for item in [render, *(render or {}).get('attempts', [])]:
        if item.get('html_path'): reader.file(item['html_path'])
        for path in item.get('frame_paths', []): reader.file(path)
    for attempt in (score or {}).get('attempts', []):
        if attempt.get('raw_path'): reader.file(attempt['raw_path'])
    for image in (score or {}).get('images', []):
        reader.file(image['path'], expected_sha256=image.get('source_sha256'))


def validate_curation(context, supplied_report=None):
    """Recheck strict weighted admission from state-bound observations."""
    from v6_topk import enabled as ranked_enabled, validate as validate_ranked
    if ranked_enabled(context.cfg): return validate_ranked(context, supplied_report)
    import v6_curation as curation
    from v6_execution_compat import registered_curation_source_sha256
    from v6_benchmark_suite import validate_partitions
    from v5_student import canonical_messages, corpus_fingerprint
    reader = context.reader
    report = reader.json('curation/curation_report.json')
    if supplied_report is not None and supplied_report != report: raise PublicationError('Supplied curation report differs from the committed child artifact.')
    if (report.get('schema') != curation.SCHEMA or report.get('status') != 'completed'
            or report.get('all_eligible_references_accounted_for') is not True
            or report.get('pending_reference_count') != 0 or report.get('accepted_count_cap') is not None
            or report.get('historical_count_is_not_strict_quality_count') is not True):
        raise PublicationError('Dataset publication requires complete strict V6 curation coverage.')
    policy = curation.QualityPolicy(); expected_policy = policy.to_dict()
    if report.get('quality_policy') != expected_policy:
        raise PublicationError('Curation report uses a different quality policy; the historical lower threshold cannot be published as V6.')
    tasks = reader.json('data/tasks.json'); train = reader.json('curation/accepted_train.json')
    identity = reader.json('curation/quality_policy.json'); weights = reader.json('curation/importance_weights.json')
    registration = reader.json('curation/policy_registration.json')
    references = reader.json('curation/reference_index.json'); previews = reader.json('curation/preview_index.json')
    source = reader.json('data/source_manifest.json')
    if (source.get('dataset_id'), source.get('dataset_revision')) != (cards.SOURCE_ID, cards.SOURCE_REVISION):
        raise PublicationError('Prepared source data does not match the required pinned upstream dataset.')
    expected_count = int(context.cfg.get('expected_source_rows', 4146))
    eligible = curation.validate_source_tasks(tasks, expected_source_rows=expected_count)
    if (identity.get('quality_policy') != expected_policy or identity.get('tasks_sha256') != curation.digest(tasks)
            or identity.get('importance_sha256') != curation.digest(weights)
            or identity.get('curation_identity_sha256') != curation.digest({key: value for key, value in identity.items() if key != 'curation_identity_sha256'})
            or identity.get('curation_source_sha256') != registered_curation_source_sha256(Path(curation.__file__))
            or identity.get('candidate_selection') != 'all_eligible_official_train_representatives_no_accepted_count_cap'):
        raise PublicationError('The registered curation identity, source, estimator or task inventory changed.')
    if (report.get('curation_identity_sha256') != identity['curation_identity_sha256']
            or report.get('source') != identity.get('legacy_source')
            or registration.get('curation_identity_sha256') != identity['curation_identity_sha256']
            or registration.get('before_v6_admission_and_score_replay') is not True
            or registration.get('before_historical_v5_judgments') is not False
            or registration.get('commit_sha') != report.get('policy_registration_commit')):
        raise PublicationError('Curation ancestry or preregistration evidence is inconsistent.')
    _commit(registration['commit_sha'], 'quality-policy registration')
    expected_weights = {curation.source_key(task): curation.estimate_importance(task) for task in tasks}
    if weights != expected_weights: raise PublicationError('Task importance differs from its registered task-only deterministic estimator.')
    if set(references) != set(eligible) or set(previews) != {curation.source_key(task) for task in tasks}:
        raise PublicationError('Published audit would omit eligible references or source-preview outcomes.')
    by_original = {row.get('quality_admission', {}).get('original_id'): row for row in train}
    if None in by_original or len(by_original) != len(train): raise PublicationError('Accepted targets lack unique source-admission identities.')
    admitted = {ident for ident, entry in references.items() if entry.get('decision', {}).get('accepted') is True}
    if set(by_original) != admitted: raise PublicationError('Accepted training rows do not match the complete reference decisions.')
    counts = Counter(); records = {}; observations = {}; visuals = []
    for ident, entry in references.items():
        record = reader.json(entry['record_path']); decision = entry.get('decision', {})
        if (record.get('task_id') != ident or record.get('decision') != decision
                or record.get('curation_identity_sha256') != identity['curation_identity_sha256']
                or decision.get('policy_sha256') != curation.digest(expected_policy)
                or decision.get('quality_100_is_weighted') is not True):
            raise PublicationError('A reference decision is not bound to the exact weighted curation policy.')
        status = decision.get('status')
        if status not in {'accepted', 'rejected', 'unknown'}: raise PublicationError('A reference outcome lacks a measured status.')
        if (status == 'accepted') != (decision.get('accepted') is True): raise PublicationError('Accepted reference status is inconsistent.')
        counts[status] += 1; records[ident] = record
        if ident not in admitted: continue
        target = by_original[ident]; original = eligible[ident]; admission = target['quality_admission']
        if (target.get('partition') != 'train' or target.get('source_split') != 'train'
                or target.get('is_training_eligible') is not True
                or curation.source_key(target) != curation.source_key(original)
                or target.get('component_id') != original['component_id']
                or target.get('prompt_sha256') != original['prompt_sha256']
                or target.get('prompt_text') != original['prompt_text']
                or target.get('expected_objects') != original.get('expected_objects')
                or record.get('accepted_target_id') != target.get('task_id')
                or admission.get('decision') != decision or admission.get('record_path') != entry['record_path']
                or admission.get('quality_policy_sha256') != curation.digest(expected_policy)
                or admission.get('policy_registration_commit') != registration['commit_sha']):
            raise PublicationError('A published training target has changed source or admission provenance.')
        if curation.digest(target['reference_html']) != target['reference_sha256'] or curation.digest(target['target_response']) != target['target_response_sha256']:
            raise PublicationError('An accepted complete target differs from its preserved content hash.')
        if target.get('repair_lineage'):
            if target.get('reasoning_content') or target['repair_lineage'].get('old_reasoning_reused_for_supervision') is not False:
                raise PublicationError('Changed teacher code cannot inherit original reasoning as supervision.')
        elif any(target.get(key) != original.get(key) for key in ('reference_html', 'target_response', 'reasoning_content')):
            raise PublicationError('An unrepaired source target was changed.')
        canonical_messages(target)
        score = reader.json(record['admitted_judge_path']); render = record['admitted_render']
        _hydrate_observation(reader, score, render)
        curation._verify_render_html(render, target); curation._verify_score_render(score, render)
        if (not render.get('html_path') or not render.get('frame_paths')
                or curation.assess_quality(score, weights[curation.source_key(original)], policy, render=render) != decision):
            raise PublicationError('An admitted target fails exact executed weighted >90 evidence replay.')
        observations[ident] = score
        for index, path in enumerate(render['frame_paths']):
            file = reader.file(path); relative = reader.relative(path)
            visuals.append({'source_task_id': ident, 'target_id': target['task_id'],
                'source_id': str(target['source_id']), 'source_split': target['source_split'],
                'evidence_kind': 'executed_admitted_repair' if target.get('repair_lineage') else 'executed_admitted_original',
                'frame_index': index, 'original_relative_path': relative, 'image_sha256': describe(file)['sha256'],
                'render_status': render['status'], 'weighted_quality_100': decision['quality_100'],
                'unweighted_quality_100': decision.get('unweighted_quality_100'),
                'view_actions_json': json.dumps(render.get('view_actions', []), ensure_ascii=False)})
    if (dict(counts) != report.get('observed_outcomes') or report.get('accepted') != len(train)
            or report.get('reference_outcomes') != len(eligible)
            or report.get('eligible_training_representatives') != len(eligible)
            or report.get('source_rows') != len(tasks)
            or len(train) < int(identity.get('minimum_train_examples', 512))):
        raise PublicationError('Curation counts, coverage or minimum-data gate do not reconcile.')
    dev = [row for row in tasks if row.get('partition') == 'dev']
    test = [row for row in tasks if row.get('partition') == 'test']
    split = validate_partitions(train, dev, test)
    panel_ids = {}
    for name, permitted in (('dev_loss_rows', dev), ('benchmark_tasks', dev + test)):
        panel = reader.json('data/' + name + '.json'); lookup = {row['task_id']: row for row in permitted}
        if any(row.get('task_id') not in lookup or any(row.get(key) != lookup[row['task_id']].get(key)
                for key in ('source_split', 'prompt_sha256', 'reference_sha256')) for row in panel):
            raise PublicationError('An inherited held-out panel changed its source task.')
        panel_ids[name] = {row['task_id'] for row in panel}
    filter_receipt = {'schema': DATASET_SCHEMA, 'verified': True, 'quality_policy': POLICY,
        'quality_metric': 'task_importance_weighted_mean', 'quality_comparator': '>', 'quality_threshold': 90,
        'importance_method': curation.IMPORTANCE_RULES['method'],
        'curation_identity_sha256': identity['curation_identity_sha256'],
        'policy_registration_commit': registration['commit_sha'], 'quality_policy_sha256': curation.digest(expected_policy),
        'input_rows': len(eligible), 'accepted_rows': len(train), 'rejected_rows': counts['rejected'],
        'unknown_rows': counts['unknown'], 'all_eligible_references_accounted_for': True,
        'artifact_sha256': describe(reader.file('curation/curation_report.json'))['sha256']}
    return {'report': report, 'identity': identity, 'source': source, 'tasks': tasks, 'train': train,
        'dev': dev, 'test': test, 'previews': previews, 'references': references, 'records': records,
        'observations': observations, 'visuals': visuals, 'weights': weights, 'panel_ids': panel_ids,
        'filter_receipt': filter_receipt, 'split_integrity': split, 'corpus_fingerprint': corpus_fingerprint(train)}


def _jsonl(folder, stem, rows, maximum_bytes=64 * 1024 * 1024):
    """Deterministic gzip shards loadable by the standard HF JSON builder."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    files = []; handle = stream = None; size = count = total = 0
    try:
        for row in rows:
            raw = (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')
            if stream is None or (count and (size + len(raw) > maximum_bytes or count >= 512)):
                if stream is not None: stream.close(); handle.close()
                path = folder / (stem + '-' + str(len(files)).zfill(5) + '.jsonl.gz'); files.append(path)
                handle = path.open('wb'); stream = gzip.GzipFile(filename='', fileobj=handle, mode='wb', mtime=0)
                size = count = 0
            stream.write(raw); size += len(raw); count += 1; total += 1
    finally:
        if stream is not None: stream.close(); handle.close()
    if total == 0: raise PublicationError('A declared dataset configuration cannot have an empty data-file stream.')
    return files, total


class _HashingReader:
    def __init__(self, source): self.source, self.sha, self.size = source, hashlib.sha256(), 0
    def read(self, size=-1):
        block = self.source.read(size); self.sha.update(block); self.size += len(block); return block


def _archives(folder, members, *, maximum_bytes=MAX_ARCHIVE_BYTES):
    """Pack only enumerated evidence, with deterministic headers and member hashes."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    grouped = []; current = []; size = 0
    for name, item in sorted(members.items()):
        _relative(name)
        if current and size + item['size'] > maximum_bytes:
            grouped.append(current); current = []; size = 0
        current.append((name, item)); size += item['size']
    if current: grouped.append(current)
    archives = []; logical = {}
    for index, group in enumerate(grouped):
        path = folder / ('evidence-' + str(index).zfill(5) + '.tar.gz')
        with path.open('wb') as disk, gzip.GzipFile(filename='', fileobj=disk, mode='wb', mtime=0, compresslevel=6) as compressed:
            with tarfile.open(fileobj=compressed, mode='w|', format=tarfile.PAX_FORMAT) as archive:
                for name, item in group:
                    source_path = Path(item['local_path'])
                    if source_path.is_symlink() or source_path.stat().st_size != item['size']:
                        raise PublicationError('Evidence archive member changed before publication.')
                    header = tarfile.TarInfo(name); header.size = item['size']; header.mode = 0o644
                    header.uid = header.gid = 0; header.uname = header.gname = ''; header.mtime = 0
                    with source_path.open('rb') as stream:
                        checked = _HashingReader(stream); archive.addfile(header, checked)
                        if checked.size != item['size'] or checked.sha.hexdigest() != item['sha256']:
                            raise PublicationError('Evidence archive contains a changed source member: ' + name)
                    logical[name] = {'archive': path.name, 'member': name, 'size': item['size'], 'sha256': item['sha256']}
        archives.append(path)
        print(f'[V6 publish] prepared evidence archive {index + 1}/{len(grouped)} ({len(group)} exact members)', flush=True)
    return archives, logical


def _tracked_members(context, names):
    result = {}
    for name in sorted(set(names)):
        name = _relative(name); path = context.reader.file(name)
        expected = context.store.state.get('files', {}).get(name)
        if not expected or type(expected.get('size')) is not int: raise PublicationError('Evidence lacks a tracked durable descriptor: ' + name)
        result[name] = {**_content(expected), 'local_path': str(path)}
    return result


def _publish_payload(context, repo_id, repo_type, prefix, files, label):
    receipts = []; items = sorted(files.items())
    for offset in range(0, len(items), 60):
        group = dict(items[offset:offset + 60])
        receipts.append(context.commit_files(repo_id, repo_type, label + ' payload',
            {prefix + '/' + name: path for name, path in group.items()}))
    if not receipts: raise PublicationError('Release payload is empty.')
    return receipts


def _verify_card(context, repo_id, repo_type, revision, prepared):
    import yaml
    raw = context.call(context.transport.read_small, repo_id, repo_type, revision, 'README.md')
    if raw != prepared['markdown'].encode('utf-8'): raise PublicationError('Published README bytes differ from the prepared professional card.')
    try: metadata = yaml.safe_load(raw.decode('utf-8').split('---', 2)[1])
    except Exception: raise PublicationError('Published card front matter is not valid YAML.') from None
    if metadata != prepared['metadata']: raise PublicationError('Published card provenance metadata differs from the verified release.')
    provenance_raw = context.call(context.transport.read_small, repo_id, repo_type, revision, 'provenance.json')
    expected = prepared['receipt']['files']['provenance.json']
    if hashlib.sha256(provenance_raw).hexdigest() != expected: raise PublicationError('Published provenance bytes changed.')
    return {'verified': True, 'method': 'immutable_remote_README_front_matter_and_provenance_bytes',
        'readme_sha256': hashlib.sha256(raw).hexdigest(), 'provenance_sha256': expected, 'metadata': metadata}


def _dataset_rows(data, split):
    from v5_student import canonical_messages
    for task in data[split]:
        admission = task.get('quality_admission', {}) if split == 'train' else {}
        decision = admission.get('decision', {})
        yield {'task_id': task['task_id'], 'source_id': str(task['source_id']),
            'source_split': task['source_split'], 'partition': task['partition'], 'component_id': task['component_id'],
            'source_dataset_id': cards.SOURCE_ID, 'source_revision': cards.SOURCE_REVISION,
            'title': task.get('title'), 'domain': task.get('domain'), 'level': task.get('level'), 'voxel': task.get('voxel'),
            'prompt_text': task['prompt_text'], 'expected_objects': task.get('expected_objects', []),
            'prompt_sha256': task['prompt_sha256'], 'reasoning_content': task.get('reasoning_content'),
            'target_response': task.get('target_response'), 'target_response_sha256': task.get('target_response_sha256'),
            'reference_html': task.get('reference_html'), 'reference_sha256': task['reference_sha256'],
            'source_response': task.get('source_response'), 'source_reasoning_content': task.get('source_reasoning_content'),
            'messages': [{'role': item['role'], 'content': item['content'], 'reasoning_content': item.get('reasoning_content')}
                for item in canonical_messages(task)],
            'quality_accepted': True if split == 'train' else None,
            'weighted_quality_100': decision.get('quality_100'),
            'unweighted_quality_100': decision.get('unweighted_quality_100'),
            'quality_policy': data['filter_receipt']['quality_policy'] if split == 'train' else None,
            'importance_points_json': json.dumps(decision.get('importance_points'), ensure_ascii=False, sort_keys=True),
            'is_fixed_dev_loss': task['task_id'] in data['panel_ids']['dev_loss_rows'],
            'is_fixed_visual_panel': task['task_id'] in data['panel_ids']['benchmark_tasks'],
            'training_exposure_observed': None,
            'complete_record_json': json.dumps(task, ensure_ascii=False, sort_keys=True, allow_nan=False)}


def _audit_rows(data):
    import v6_curation as curation
    for task in data['tasks']:
        key = curation.source_key(task); ident = task['task_id']
        reference = data['references'].get(ident) if task.get('partition') == 'train' and task.get('is_training_eligible') else None
        decision = (reference or {}).get('decision', {})
        if task.get('partition') in {'dev', 'test'}: status = 'held_out_unchanged'
        elif task.get('partition') == 'quarantine': status = 'quarantined'
        elif reference: status = ('ranked_' if data['filter_receipt'].get('quality_comparator') == 'rank_top_k' else 'strict_') + decision.get('status', 'unknown')
        else: status = 'ineligible_training_source'
        yield {'source_key': key, 'source_id': str(task['source_id']), 'source_split': task['source_split'],
            'task_id': ident, 'partition': task.get('partition'), 'component_id': task.get('component_id'),
            'quarantine_reason': task.get('quarantine_reason'), 'selection_status': status,
            'accepted_target_id': (reference or {}).get('accepted_target_id'),
            'weighted_quality_100': decision.get('quality_100'),
            'unweighted_quality_100': decision.get('unweighted_quality_100'), 'unknown_imputed_as_zero': False,
            'quality_policy': data['filter_receipt']['quality_policy'], 'normalized_task_json': json.dumps(task, ensure_ascii=False, sort_keys=True),
            'task_importance_json': json.dumps(data['weights'][key], ensure_ascii=False, sort_keys=True),
            'preview_audit_json': json.dumps(data['previews'][key], ensure_ascii=False, sort_keys=True),
            'reference_record_json': json.dumps(data['records'].get(ident) if reference else None, ensure_ascii=False, sort_keys=True)}


def _old_dataset_data(head, new_prefix):
    patterns = []
    for config in head.get('card_data', {}).get('configs', []) or []:
        if not isinstance(config, dict): continue
        files = config.get('data_files', [])
        if isinstance(files, str): patterns.append(files); continue
        if isinstance(files, dict): files = [{'path': path} for path in files.values()]
        for item in files if isinstance(files, list) else []:
            path = item.get('path') if isinstance(item, dict) else item
            patterns.extend(path if isinstance(path, list) else [path] if isinstance(path, str) else [])
    deleted = set()
    for name in head['files']:
        if name.startswith(new_prefix + '/') or name.startswith('release_receipts/'): continue
        if name in {'dataset_info.json', 'dataset_infos.json'} or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            deleted.add(name)
        elif name.startswith(('data/', 'sft/', 'audit/', 'visual_evidence/')) and name.endswith(('.parquet', '.jsonl', '.jsonl.gz', '.csv', '.csv.gz')):
            deleted.add(name)
    return sorted(deleted)


def publish_dataset(cfg, output, store, curation_report=None, *, reader=None, training_receipt=None, transport=None):
    """Publish actual strict weighted train, unchanged heldouts and complete audit."""
    context = _Publication(cfg, output, store, reader=reader, transport=transport)
    context.target(cards.DATASET_ID, 'dataset')
    data = validate_curation(context, curation_report)
    upstream, upstream_files = _upstream(context, cards.SOURCE_ID, 'dataset', cards.SOURCE_REVISION, 'mit')
    source_hashes = {name: describe(Path(__file__).with_name(name))['sha256'] for name in
        ('v6_publish.py', 'v6_release_cards.py', 'v6_curation.py', 'v6_benchmark_suite.py', 'v6_javascript_support.py',
         'v5_data.py', 'v5_student.py', 'v5_generation.py', 'v4_generation.py', 'v5_renderer.py', 'v4_render_judge.py',
         'v5_judge.py', 'v5_campaign.py', 'v5_config.py', 'v5_runtime_assets.py', 'v5_reference_autotune.py',
         'v5_reference_batch.py', 'v5_reference_pipeline.py', 'v5_hub.py', 'v5_hub_transport.py',
         'v5_storage.py', 'v5_telemetry.py', 'v5_native_kernels.py', 'v4_training.py', 'v5_export.py')}
    if cfg.get('ranked_selection'):
        for name in ('v6_topk.py','v6_grading.py','v6_grading_v2.py','v6_grading_legacy.py','v6_execution_compat.py'):
            source_hashes[name] = describe(Path(__file__).with_name(name))['sha256']
    if cfg.get('release_backend') == 'google_drive':
        source_hashes['v6_drive_release.py'] = describe(Path(__file__).with_name('v6_drive_release.py'))['sha256']
    if training_receipt is not None and training_receipt.get('corpus_fingerprint') != data['corpus_fingerprint']:
        raise PublicationError('Training receipt is bound to a different accepted corpus.')
    identity = digest({'curation_identity_sha256': data['identity']['curation_identity_sha256'],
        'curation_report_sha256': data['filter_receipt']['artifact_sha256'], 'source_hashes': source_hashes,
        'corpus_fingerprint': data['corpus_fingerprint'], 'upstream': upstream,
        'training_receipt_sha256': digest(training_receipt) if training_receipt else None})
    folder = context.output / 'publication' / 'dataset_payloads' / identity
    prefix = 'releases/v6/' + identity
    files = {}; configs = []; splits = {}
    sft_mapping = []
    for split in ('train', 'dev', 'test'):
        paths, count = _jsonl(folder / 'sft', split, _dataset_rows(data, split))
        names = [path.relative_to(folder).as_posix() for path in paths]
        files.update(dict(zip(names, paths))); sft_mapping.append({'split': split, 'path': [prefix + '/' + name for name in names]})
        splits[split] = {'num_examples': count, 'num_bytes': sum(path.stat().st_size for path in paths)}
    configs.append({'config_name': 'sft', 'default': True, 'data_files': sft_mapping})
    for name, rows in (('audit', _audit_rows(data)), ('visual_evidence', iter(data['visuals']))):
        paths, count = _jsonl(folder / name, name, rows)
        names = [path.relative_to(folder).as_posix() for path in paths]; files.update(dict(zip(names, paths)))
        configs.append({'config_name': name, 'data_files': [{'split': 'train', 'path': [prefix + '/' + value for value in names]}]})
        splits[name] = {'num_examples': count, 'num_bytes': sum(path.stat().st_size for path in paths)}
    tracked = [name for name in store.state.get('files', {}) if
        name.startswith(('data/', 'curation/', 'lineage/v5_evidence/', 'lineage/ranked_parent/')) or name == 'assets/three_0.160.0.module.js']
    if any(name.endswith(('.safetensors', '.bin', '.pt', '.pth', '.ckpt')) for name in tracked):
        raise PublicationError('Dataset evidence selection unexpectedly contains model or optimizer tensors.')
    members = _tracked_members(context, tracked)
    archives, logical = _archives(folder / 'replay', members)
    files.update({path.relative_to(folder).as_posix(): path for path in archives})
    evidence_index = {'schema': SCHEMA, 'original_output_root': str(context.output),
        'instructions': 'Extract archives into one directory; original absolute child paths can be rebased from original_output_root. Imported V5 bytes retain their original paths and source mappings.',
        'members': {name: {**record, 'archive': prefix + '/replay/' + record['archive']} for name, record in logical.items()},
        'member_inventory_sha256': digest({name: _content(item) for name, item in members.items()})}
    files['replay/evidence_index.json'] = _write(folder / 'replay' / 'evidence_index.json', evidence_index)
    files['filter_receipt.json'] = _write(folder / 'filter_receipt.json', data['filter_receipt'])
    files.update({'upstream/' + name: path for name, path in upstream_files.items()})
    files['upstream/notice.json'] = _write(folder / 'upstream_notice.json', upstream)
    files.update({'sources/' + name: Path(__file__).with_name(name) for name in source_hashes})
    gallery = []
    by_target = {row['task_id']: row for row in data['train']}
    for observation in data['visuals']:
        if observation['frame_index'] != 0 or len(gallery) >= 4: continue
        task = by_target[observation['target_id']]
        name = 'gallery/' + str(len(gallery)).zfill(2) + Path(observation['original_relative_path']).suffix.lower()
        files[name] = context.reader.file(observation['original_relative_path'])
        gallery.append({'path': prefix + '/' + name, 'prompt': task['prompt_text'],
            'weighted_quality_100': observation['weighted_quality_100'], 'sha256': observation['image_sha256']})
    license_name = next((name for name in ('LICENSE', 'LICENSE.md', 'LICENSE.txt') if name in upstream_files), None)
    if license_name:
        license_path = upstream_files[license_name]
    else:
        # The source card's verified MIT declaration is retained verbatim. No
        # invented upstream copyright year or nonexistent license file is cited.
        license_path = _write(folder / 'SOURCE_LICENSE_NOTICE.md',
            '# Source licensing and attribution\n\nThe pinned source card declares the MIT license. '
            'The original dataset is ccore/ThreeJS-3D-Scenes (CCORE); its exact card and revision are retained under upstream/. '
            'No separate source LICENSE file was present at that revision. Derived filtering and release metadata are licensed MIT by TimeLordRaps.\n')
    files['SOURCE_LICENSE_NOTICE.md'] = license_path
    manifest = {'schema': DATASET_SCHEMA, 'release_identity_sha256': identity, 'snapshot_semantics': data['filter_receipt']['quality_policy'],
        'experiment_status': 'Ranked top512 selection complete; saved scores reused, not a >90 pass claim.' if cfg.get('ranked_selection') else 'Strict weighted curation complete; training exposure is reported only when separately observed.',
        'source': {'dataset_id': cards.SOURCE_ID, 'revision': cards.SOURCE_REVISION, 'license': 'mit',
            'source_rows': len(data['tasks']), 'source_counts': data['source'].get('source_counts'),
            'original_scene_teacher_attribution': 'MiniMax M3.1 Flash, as documented by the source', 'upstream_evidence': upstream},
        'curation_identity_sha256': data['identity']['curation_identity_sha256'], 'quality_policy': data['report']['quality_policy'],
        'quality_gates': ({'policy': data['filter_receipt']['quality_policy'], 'quality_comparator': 'rank_top_k',
            'quality_threshold': None, 'top_k': 512, 'cutoff_quality_100': data['filter_receipt']['cutoff_quality_100'],
            'exact_executed_target_required': True, 'all_eligible_representatives_accounted_for': True,
            'historical_quality_flags_retained': True, 'additional_study_controls_excluded_from_regular_SFT':64}
            if cfg.get('ranked_selection') else {'policy': POLICY, 'quality_comparator': '>', 'quality_threshold': 90,
            'minimum_data_adherence': 7, 'minimum_judge_confidence': .6, 'no_severe_defects': True,
            'exact_executed_target_required': True, 'all_eligible_representatives_accounted_for': True}),
        'splits': splits, 'configs': configs, 'split_integrity': data['split_integrity'],
        'corpus_fingerprint': data['corpus_fingerprint'],
        'accepted_train_artifact_sha256': describe(context.reader.file('curation/accepted_train.json'))['sha256'],
        'filter_receipt': data['filter_receipt'], 'audit_counts': {'source_rows': len(data['tasks']),
            'eligible_representatives': len(data['references']), **data['report']['observed_outcomes'],
            'historical_v5_accepted_under_70_policy_not_current_accepted_count': data['report'].get('historical_v5_accepted_under_70_policy')},
        'coverage': data['report'].get('coverage'), 'source_hashes': source_hashes, 'gallery': gallery,
        'judge': {'model_id': cfg.get('judge_model_id', 'Qwen/Qwen3.8-27B'),
            'revision': cfg.get('judge_revision', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'), 'precision': cfg.get('judge_precision', 'nf4'),
            'grading_policy': copy.deepcopy(cfg.get('grading_policy'))},
        'training_exposure': {'status': 'per_record_exposure_unknown',
            'training_receipt_sha256': digest(training_receipt) if training_receipt else None,
            'accepted_is_not_equivalent_to_optimizer_exposure': True},
        'replay_index': prefix + '/replay/evidence_index.json',
        'files': {name: _content(describe(path)) for name, path in sorted(files.items())},
        'file_inventory_scope': 'Payload files other than this self-describing manifest; exact manifest bytes are bound by the publication receipt.'}
    manifest_path = _write(folder / 'release_manifest.json', manifest); files['release_manifest.json'] = manifest_path
    publication_label = 'ranked top512 dataset' if cfg.get('ranked_selection') else 'strict weighted dataset'
    staged = _publish_payload(context, cards.DATASET_ID, 'dataset', prefix, files, publication_label)
    card_folder = context.output / 'publication' / 'dataset_cards' / identity / 'initial'
    prepared = cards.prepare_dataset_card(card_folder, manifest, configs, filter_receipt=data['filter_receipt'],
        publication=context.publication_metadata(cards.DATASET_ID, 'dataset'))
    head = context.target(cards.DATASET_ID, 'dataset')
    obsolete = _old_dataset_data(head, prefix)
    activation_files = {Path(path).name: Path(path) for path in prepared['files']}
    activation_files.update({'dataset_manifest.json': manifest_path, 'SOURCE_LICENSE_NOTICE.md': license_path})
    activated = context.commit_files(cards.DATASET_ID, 'dataset', 'activate ' + publication_label, activation_files,
        deletions=obsolete, expected_parent=head['sha'])
    obsolete = activated['deleted_paths']
    # Pin to an already complete, correctly configured data commit. The later
    # card-only commit avoids trying to place its own impossible self-hash in it.
    prepared = cards.prepare_dataset_card(card_folder.parent / 'pinned', manifest, configs,
        revision=activated['commit_sha'], filter_receipt=data['filter_receipt'],
        publication=context.publication_metadata(cards.DATASET_ID, 'dataset', activated['commit_sha']))
    final = context.commit_files(cards.DATASET_ID, 'dataset', 'pin ' + publication_label + ' card',
        {Path(path).name: Path(path) for path in prepared['files']}, current=True)
    all_files = {}
    for stage in [*staged, activated, final]: all_files.update(stage['files'])
    context.verify(cards.DATASET_ID, 'dataset', final['commit_sha'], all_files, deleted=obsolete)
    card_proof = _verify_card(context, cards.DATASET_ID, 'dataset', final['commit_sha'], prepared)
    receipt = {'schema': SCHEMA, 'status': 'completed', 'verified': True, 'remote_verified': True,
        'repo_id': cards.DATASET_ID, 'repo_type': 'dataset', 'private': True, 'commit_sha': final['commit_sha'],
        'data_commit_sha': activated['commit_sha'], 'files_verified': True, 'card_verified': True,
        'card_verification': card_proof, 'source_datasets': [cards.SOURCE_ID], 'source_revision': cards.SOURCE_REVISION,
        'quality_policy': data['filter_receipt']['quality_policy'], 'filter_receipt': data['filter_receipt'], 'manifest': manifest,
        'files': all_files, 'files_sha256': digest(all_files), 'release_identity_sha256': identity,
        'removed_obsolete_active_data_paths': obsolete, 'historical_commits_preserved': True,
        'release_prefix': prefix, 'corpus_fingerprint': data['corpus_fingerprint']}
    return context.finish('dataset', identity, receipt)


def _validate_native_export(training, export, folder):
    cards.verify_training_evidence(training, export)
    files = export.get('files'); folder = Path(folder).resolve()
    if not isinstance(files, dict) or not files: raise PublicationError('Native export has no complete file inventory.')
    required = {'config.json', 'tokenizer.json', 'tokenizer_config.json'}
    if not required <= set(files) or not set(files) & {'processor_config.json', 'preprocessor_config.json'}:
        raise PublicationError('Native model/tokenizer/processor files are incomplete.')
    names = set(files)
    if names & {'README.md', 'provenance.json', 'card_receipt.json'}:
        raise PublicationError('Inference inventory unexpectedly contains mutable release-card files.')
    if any(PurePosixPath(name).name.startswith('adapter_') or name.endswith(('.bin', '.pt', '.pth')) for name in names):
        raise PublicationError('Native export contains adapter or binary checkpoint artifacts.')
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if config.get('model_type') != 'qwen3_5' or not config.get('text_config') or not config.get('vision_config'):
        raise PublicationError('Native Qwen3.5 language and vision configurations must both be retained.')
    checked = {}
    for name, expected in files.items():
        name = _relative(name); path = folder / name
        if not path.resolve().is_relative_to(folder): raise PublicationError('Native export artifact escapes its verified folder.')
        actual = describe(path)
        if _content(actual) != _content(expected): raise PublicationError('Verified native export bytes changed: ' + name)
        checked[name] = actual
    weights = [name for name in checked if WEIGHT_NAME.fullmatch(name)]
    total = sum(checked[name]['size'] for name in weights); audit = export.get('inventory', {})
    if (not weights or total <= 10 * 1024**3 or audit.get('weight_bytes') != total
            or audit.get('tensor_elements', 0) < 5_000_000_000
            or audit.get('tensor_elements', 0) < .99 * training['parameter_audit']['native_parameter_count']):
        raise PublicationError('Native export does not have the verified complete multimodal 9B weight payload.')
    return checked


def _obsolete_model_files(head, native_files):
    result = []
    for name in head['files']:
        if '/' in name or name in native_files: continue
        if (name.startswith('adapter_') or WEIGHT_NAME.fullmatch(name) or name == 'model.safetensors.index.json'
                or re.fullmatch(r'pytorch_model(?:-\d{5}-of-\d{5})?\.bin(?:\.index\.json)?', name)):
            result.append(name)
    return sorted(result)


def _verify_dataset_release(context, release):
    from v6_topk import enabled as ranked_enabled, NAME as RANKED_NAME
    expected_policy = RANKED_NAME if ranked_enabled(context.cfg) else POLICY
    if context.cfg.get('release_backend') == 'google_drive':
        from v6_drive_release import REVISION_KIND
        if (release.get('storage_backend') != 'google_drive' or release.get('revision_kind') != REVISION_KIND
                or release.get('drive_manifest_sha256') != release.get('commit_sha')):
            raise PublicationError('Drive model publication requires the explicitly namespaced Drive dataset release.')
    if (release.get('verified') is not True or release.get('files_verified') is not True
            or release.get('card_verified') is not True or release.get('repo_id') != cards.DATASET_ID
            or release.get('quality_policy') != expected_policy or release.get('source_datasets') != [cards.SOURCE_ID]
            or release.get('source_revision') != cards.SOURCE_REVISION):
        raise PublicationError('Model publication requires the verified actual strict weighted dataset release.')
    if digest(release.get('files', {})) != release.get('files_sha256'):
        raise PublicationError('Dataset publication inventory digest changed.')
    context.verify(cards.DATASET_ID, 'dataset', _commit(release.get('commit_sha'), 'dataset release'), release['files'])


def publish_model(cfg, output, store, training_receipt, export_receipt, export_folder, dataset_release,
                  *, benchmark_receipt=None, gradient_report=None, reader=None, transport=None):
    """Publish native weights atomically, then measured cards without reuploading weights.

    With no benchmark receipt, return the initial immutable candidate commit.
    With a published completed receipt, return the final card commit plus the
    updated benchmark_receipt with verified candidate-to-release byte equality.
    """
    context = _Publication(cfg, output, store, reader=reader, transport=transport)
    # This guard precedes every mutation, including any README update.
    cards.verify_training_evidence(training_receipt, export_receipt)
    native = _validate_native_export(training_receipt, export_receipt, export_folder)
    _verify_dataset_release(context, dataset_release)
    if training_receipt.get('corpus_fingerprint') != dataset_release.get('corpus_fingerprint'):
        raise PublicationError('The trained corpus differs from the published strict weighted dataset.')
    native_digest = digest(export_receipt['files'])
    identity = digest({'training_identity_sha256': training_receipt['training_identity_sha256'],
        'inference_artifact_sha256': native_digest, 'dataset_commit': dataset_release['commit_sha']})
    stage = context.output / 'publication' / 'model_cards' / identity
    folder = Path(export_folder).resolve()
    initial = context.state['releases'].get('model_weights', {}).get(identity)
    benchmark = copy.deepcopy(benchmark_receipt) if benchmark_receipt else None
    if benchmark:
        if not initial: raise PublicationError('Final benchmark card requires this publisher\'s verified initial full-weight release.')
        if not cards.verify_benchmark_evidence(benchmark, export_receipt): raise PublicationError('Final benchmark card cannot publish pending quality claims.')
        if benchmark['candidate_commit_sha'] != initial['commit_sha']:
            raise PublicationError('The benchmark candidate differs from the immutable initial full-weight publication.')
        publication = benchmark.get('publication', {})
        if (publication.get('verified') is not True or publication.get('repo_id') != cards.MODEL_ID
                or publication.get('commit_sha') != benchmark.get('results_commit_sha')
                or digest(publication.get('files', {})) != publication.get('files_sha256')):
            raise PublicationError('Benchmark results have not been published with a verified immutable artifact inventory.')
        context.verify(cards.MODEL_ID, 'model', publication['commit_sha'], publication['files'])
        context.verify(cards.MODEL_ID, 'model', initial['commit_sha'], native)
    upstream, upstream_files = _upstream(context, cards.BASE_ID, 'model', cards.BASE_REVISION, 'mit')
    prepared = cards.prepare_model_card(stage / ('final' if benchmark else 'initial'), cfg, training_receipt,
        export_receipt, dataset_release['manifest'], benchmark,
        publication={'commit_sha': initial['commit_sha'] if benchmark else None,
            'dataset_commit_sha': dataset_release['commit_sha'],
            'dataset_drive_folder_url': dataset_release.get('drive_folder_url'),
            **context.publication_metadata(cards.MODEL_ID, 'model', initial['commit_sha'] if benchmark else None)},
        gradient_report=gradient_report)
    files = {Path(path).name: Path(path) for path in prepared['files']}
    evidence_prefix = 'training/v6/' + training_receipt['training_identity_sha256']
    files[evidence_prefix + '/training_receipt.json'] = _write(stage / 'training_receipt.json', training_receipt)
    files[evidence_prefix + '/export_receipt.json'] = _write(stage / 'export_receipt.json', export_receipt)
    files[evidence_prefix + '/dataset_release.json'] = _write(stage / 'dataset_release.json', dataset_release)
    files[evidence_prefix + '/upstream_notice.json'] = _write(stage / 'upstream_notice.json', upstream)
    files.update({evidence_prefix + '/upstream/' + name: path for name, path in upstream_files.items()})
    for name in ('LICENSE', 'LICENSE.md', 'LICENSE.txt'):
        if name in upstream_files:
            files['LICENSE'] = upstream_files[name]; break
    # Preserve the actual ancestor notice without inventing an absent MiMo LICENSE file.
    from v5_export import BASE_MODEL_LICENSE_TEXT, BASE_MODEL_LICENSE_SHA256
    ancestor_license = BASE_MODEL_LICENSE_TEXT.encode('utf-8')
    if hashlib.sha256(ancestor_license).hexdigest() != BASE_MODEL_LICENSE_SHA256: raise PublicationError('Qwen ancestor license digest differs.')
    files[evidence_prefix + '/QWEN_ANCESTOR_APACHE_LICENSE.txt'] = _write(stage / 'QWEN_ANCESTOR_APACHE_LICENSE.txt', BASE_MODEL_LICENSE_TEXT)
    if gradient_report is not None:
        files[evidence_prefix + '/gradient_study_report.json'] = _write(stage / 'gradient_study_report.json', gradient_report)
    if benchmark:
        # The final immutable commit is added to the durable verification
        # receipt after commit; no impossible recursive self-reference is used.
        files['benchmarks/v6/' + benchmark['protocol_sha256'] + '/published_receipt.json'] = _write(stage / 'published_benchmark_receipt.json', benchmark)
    else:
        files.update({name: folder / name for name in native})
    head = context.target(cards.MODEL_ID, 'model')
    obsolete = _obsolete_model_files(head, native)
    if benchmark and obsolete: raise PublicationError('Adapter or stale weight files reappeared before final card publication.')
    if benchmark: context.verify(cards.MODEL_ID, 'model', head['sha'], native)
    committed = context.commit_files(cards.MODEL_ID, 'model', 'final native model card' if benchmark else 'native full weights',
        files, deletions=obsolete, current=bool(benchmark), expected_parent=head['sha'])
    # Required native files must be present in the exact card commit. Adapter
    # removal and native publication were one transaction, never an early retag.
    context.verify(cards.MODEL_ID, 'model', committed['commit_sha'], native, deleted=obsolete)
    final_head = context.info(cards.MODEL_ID, 'model', committed['commit_sha'])
    if _obsolete_model_files(final_head, native): raise PublicationError('Published model still exposes active adapter/stale weights.')
    card_proof = _verify_card(context, cards.MODEL_ID, 'model', committed['commit_sha'], prepared)
    if benchmark:
        benchmark['candidate_artifact_matches_release_verified'] = True
        benchmark['verified_final_model_commit_sha'] = committed['commit_sha']
        benchmark['release_equivalence'] = {'verified': True, 'candidate_commit_sha': benchmark['candidate_commit_sha'],
            'release_commit_sha': committed['commit_sha'], 'inference_artifact_sha256': native_digest,
            'method': 'immutable native file identities bound to prior streamed remote SHA256 byte proofs'}
    receipt = {'schema': SCHEMA, 'status': 'completed', 'verified': True, 'remote_verified': True,
        'repo_id': cards.MODEL_ID, 'repo_type': 'model', 'private': True, 'commit_sha': committed['commit_sha'],
        'weights_commit_sha': initial['commit_sha'] if benchmark else committed['commit_sha'],
        'base_model': cards.BASE_ID, 'base_model_relation': 'finetune', 'base_model_revision': cards.BASE_REVISION,
        'method': 'full_parameter', 'adapter_training': False, 'full_weight_files_verified': True,
        'standalone_reload_verified': True, 'card_verified': True, 'card_verification': card_proof,
        'inference_artifact_sha256': native_digest, 'files': copy.deepcopy(export_receipt['files']),
        'publication_files': committed['files'], 'publication_files_sha256': committed['files_sha256'],
        'dataset_commit_sha': dataset_release['commit_sha'], 'training_identity_sha256': training_receipt['training_identity_sha256'],
        'removed_active_adapter_or_stale_weight_paths': committed['deleted_paths'], 'historical_commits_preserved': True,
        'benchmark_receipt': benchmark, 'benchmark_status': benchmark['status'] if benchmark else 'pending',
        'artifact_folder': str(folder)}
    return context.finish('model_final' if benchmark else 'model_weights', identity, receipt)


def publish_benchmarks(cfg, output, store, benchmark_receipt, model_release, *, reader=None, transport=None,
                       extra_evidence=None):
    """Publish all exact benchmark bytes and bind results to an immutable model.

    extra_evidence may contain explicit checked child paths for the separate
    gradient study; model/optimizer tensors are never included.
    """
    context = _Publication(cfg, output, store, reader=reader, transport=transport)
    if cfg.get('release_backend') == 'google_drive':
        from v6_drive_release import REVISION_KIND
        if (model_release.get('storage_backend') != 'google_drive' or model_release.get('revision_kind') != REVISION_KIND
                or benchmark_receipt.get('candidate_storage_backend') != 'google_drive'
                or benchmark_receipt.get('candidate_revision_kind') != REVISION_KIND):
            raise PublicationError('Drive benchmark publication requires a benchmark bound to that Drive candidate.')
    if (model_release.get('repo_id') != cards.MODEL_ID or model_release.get('verified') is not True
            or model_release.get('full_weight_files_verified') is not True or model_release.get('standalone_reload_verified') is not True):
        raise PublicationError('Benchmark publication requires the verified native model release.')
    inference = model_release.get('files', {})
    if digest(inference) != model_release.get('inference_artifact_sha256'): raise PublicationError('Model inference inventory changed.')
    if not cards.verify_benchmark_evidence(benchmark_receipt, {'files': inference}):
        raise PublicationError('Required benchmark suites are incomplete.')
    if benchmark_receipt['candidate_commit_sha'] != model_release['commit_sha']:
        raise PublicationError('Benchmark candidate commit differs from the provided initial model release.')
    stored = context.reader.json('v6_benchmarks/benchmark_receipt.json')
    for key, value in stored.items():
        if key not in {'results_commit_sha', 'candidate_artifact_matches_release_verified'} and benchmark_receipt.get(key) != value:
            raise PublicationError('Supplied benchmark receipt differs from the tracked measured artifact.')
    context.verify(cards.MODEL_ID, 'model', model_release['commit_sha'], inference)
    inventory = benchmark_receipt['full_evidence_inventory']
    if any(not item['path'].startswith('v6_benchmarks/') for item in inventory):
        raise PublicationError('Benchmark inventory escapes its dedicated evidence tree.')
    members = _tracked_members(context, [item['path'] for item in inventory] + ['v6_benchmarks/benchmark_receipt.json'])
    for item in inventory:
        if _content(members[item['path']]) != {'size': item['size_bytes'], 'sha256': item['sha256']}:
            raise PublicationError('Benchmark evidence differs from its measured inventory.')
    protocol = context.reader.json('v6_benchmarks/protocol.json')
    if (protocol.get('protocol_sha256') != benchmark_receipt['protocol_sha256'] or
            digest({key: value for key, value in protocol.items() if key != 'protocol_sha256'}) != protocol.get('protocol_sha256')
            or protocol.get('candidate', {}).get('revision') != model_release['commit_sha']
            or protocol.get('candidate', {}).get('inference_artifact_sha256') != model_release['inference_artifact_sha256']):
        raise PublicationError('Benchmark protocol no longer binds the evaluated native artifact.')
    for name, suite in benchmark_receipt['suites'].items():
        file = members.get('v6_benchmarks/suites/' + name + '.json')
        if not file or file['sha256'] != suite['artifact_sha256']: raise PublicationError('Benchmark suite summary hash mismatch.')
    extra = _tracked_members(context, extra_evidence or [])
    if any(not _gradient_evidence_name(name) for name in extra):
        raise PublicationError('Additional evidence must be explicit gradient-study observations/descriptors, without native model, optimizer or RNG payloads.')
    identity = digest({'protocol_sha256': benchmark_receipt['protocol_sha256'],
        'full_evidence_inventory_sha256': benchmark_receipt['full_evidence_inventory_sha256'],
        'extra_inventory': {name: _content(item) for name, item in extra.items()}})
    folder = context.output / 'publication' / 'benchmark_payloads' / identity
    prefix = 'benchmarks/v6/' + benchmark_receipt['protocol_sha256']
    archives, logical = _archives(folder / 'evidence', members)
    files = {path.relative_to(folder).as_posix(): path for path in archives}
    logical = {name: {**record, 'archive': prefix + '/evidence/' + record['archive']} for name, record in logical.items()}
    if extra:
        extra_archives, extra_logical = _archives(folder / 'gradient_evidence', extra)
        files.update({path.relative_to(folder).as_posix(): path for path in extra_archives})
        logical.update({name: {**record, 'archive': prefix + '/gradient_evidence/' + record['archive']} for name, record in extra_logical.items()})
    for name in ('protocol.json', 'benchmark_receipt.json'):
        files[name] = context.reader.file('v6_benchmarks/' + name)
    for name in benchmark_receipt['required_suites']:
        files['suites/' + name + '.json'] = context.reader.file('v6_benchmarks/suites/' + name + '.json')
    index = {'schema': SCHEMA, 'protocol_sha256': benchmark_receipt['protocol_sha256'],
        'candidate_commit_sha': benchmark_receipt['candidate_commit_sha'],
        'measured_evidence_inventory_sha256': benchmark_receipt['full_evidence_inventory_sha256'],
        'original_output_root': str(context.output),
        'instructions': 'Extract every evidence archive into one directory. Rebase original_output_root in absolute paths; member bytes and names are preserved exactly.',
        'members': logical, 'additional_gradient_study_evidence': sorted(extra),
        'gradient_evidence_scope': 'Observations, execution recipes and checkpoint descriptors only; native model, optimizer and initial RNG payloads are deliberately omitted. Archived evidence alone is not a replayable full training checkpoint.'}
    files['evidence_index.json'] = _write(folder / 'evidence_index.json', index)
    staged = _publish_payload(context, cards.MODEL_ID, 'model', prefix, files, 'comprehensive benchmark evidence')
    all_files = {}
    for stage in staged: all_files.update(stage['files'])
    result_commit = staged[-1]['commit_sha']
    context.verify(cards.MODEL_ID, 'model', result_commit, all_files)
    context.verify(cards.MODEL_ID, 'model', result_commit, inference)
    receipt = copy.deepcopy(benchmark_receipt)
    receipt.update(results_commit_sha=result_commit, candidate_artifact_matches_release_verified=True,
        publication={'schema': SCHEMA, 'status': 'completed', 'verified': True, 'remote_verified': True,
            'repo_id': cards.MODEL_ID, 'repo_type': 'model', 'private': True, 'commit_sha': result_commit,
            'files': all_files, 'files_sha256': digest(all_files), 'release_prefix': prefix,
            'evidence_index_path': prefix + '/evidence_index.json', 'release_identity_sha256': identity},
        publication_status='completed')
    return context.finish('benchmarks', identity, receipt)


def _gradient_evidence_name(name):
    parts = PurePosixPath(_relative(name)).parts
    return (len(parts) >= 3 and parts[0] == 'gradient_studies'
        and not {'native_tensor_cache', 'initial_runtime', 'optimizer_rng', 'model'} & set(parts)
        and not name.endswith(('.safetensors', '.bin', '.pt', '.pth', '.ckpt')))


def gradient_evidence_paths(store, protocol_sha256):
    """Select only tracked non-tensor evidence for one immutable gradient study."""
    _sha(protocol_sha256, 'gradient protocol')
    prefix = 'gradient_studies/' + protocol_sha256 + '/'
    return sorted(name for name in store.state.get('files', {}) if name.startswith(prefix) and _gradient_evidence_name(name))


def verify_release(cfg, output, store, training_receipt, export_receipt, model_release, dataset_release,
                   benchmark_receipt=None, *, reader=None, transport=None):
    """Observe current target heads and return the controller's final manifest.

    Uses prior streamed-byte proofs only when current immutable file identities
    are unchanged. This function does not retrain, regenerate, retag or mutate
    either release repository. Its final verification receipt goes to the child
    durable store after every model, dataset, card and benchmark check passes.
    """
    from v6_benchmark_suite import SUITES
    from v6_runall_controller import ReleaseContract, validate_release_manifest
    context = _Publication(cfg, output, store, reader=reader, transport=transport)
    cards.verify_training_evidence(training_receipt, export_receipt)
    _verify_dataset_release(context, dataset_release)
    benchmark = copy.deepcopy(benchmark_receipt or model_release.get('benchmark_receipt') or {})
    if not cards.verify_benchmark_evidence(benchmark, export_receipt): raise PublicationError('Final release still lacks completed benchmark evidence.')
    if (model_release.get('verified') is not True or model_release.get('card_verified') is not True
            or model_release.get('repo_id') != cards.MODEL_ID or model_release.get('benchmark_status') != 'completed'
            or model_release.get('method') != 'full_parameter' or model_release.get('adapter_training') is not False
            or model_release.get('files') != export_receipt['files']
            or model_release.get('inference_artifact_sha256') != digest(export_receipt['files'])
            or training_receipt.get('corpus_fingerprint') != dataset_release.get('corpus_fingerprint')):
        raise PublicationError('Final model, training, dataset or complete-card identity is inconsistent.')
    publication = benchmark.get('publication', {})
    if (publication.get('verified') is not True or publication.get('repo_id') != cards.MODEL_ID
            or publication.get('commit_sha') != benchmark.get('results_commit_sha')
            or digest(publication.get('files', {})) != publication.get('files_sha256')):
        raise PublicationError('Final benchmark publication is not bound to immutable verified results.')
    if digest(model_release.get('publication_files', {})) != model_release.get('publication_files_sha256'):
        raise PublicationError('Final model card/evidence inventory changed.')
    model_head = context.target(cards.MODEL_ID, 'model'); dataset_head = context.target(cards.DATASET_ID, 'dataset')
    native = export_receipt['files']
    if _obsolete_model_files(model_head, native): raise PublicationError('Active adapter or stale weight artifacts reappeared on the model target.')
    context.verify(cards.MODEL_ID, 'model', model_head['sha'], {**native, **model_release['publication_files']})
    context.verify(cards.MODEL_ID, 'model', benchmark['candidate_commit_sha'], native)
    context.verify(cards.MODEL_ID, 'model', benchmark['results_commit_sha'], publication['files'])
    context.verify(cards.DATASET_ID, 'dataset', dataset_head['sha'], dataset_release['files'],
        deleted=dataset_release.get('removed_obsolete_active_data_paths', []))
    model = copy.deepcopy(model_release); model['commit_sha'] = model_head['sha']
    dataset = copy.deepcopy(dataset_release); dataset['commit_sha'] = dataset_head['sha']
    benchmark['candidate_artifact_matches_release_verified'] = True
    benchmark['verified_final_model_commit_sha'] = model_head['sha']
    benchmark['release_equivalence'] = {'verified': True, 'candidate_commit_sha': benchmark['candidate_commit_sha'],
        'release_commit_sha': model_head['sha'], 'inference_artifact_sha256': digest(native),
        'method': 'fresh current-head file identities bound to streamed remote SHA256 byte proofs'}
    model['benchmark_receipt'] = copy.deepcopy(benchmark)
    result = {'schema': SCHEMA, 'status': 'completed', 'verified': True, 'training': training_receipt,
        'model': model, 'dataset': dataset, 'benchmarks': benchmark,
        'verification_scope': 'Current private target heads, exact native weights, complete cards and provenance, strict weighted dataset and immutable complete benchmark evidence.'}
    contract = ReleaseContract(model_repo_id=cards.MODEL_ID, base_model_id=cards.BASE_ID,
        base_model_revision=cards.BASE_REVISION, dataset_repo_id=cards.DATASET_ID,
        source_dataset_id=cards.SOURCE_ID, source_dataset_revision=cards.SOURCE_REVISION,
        required_benchmark_suites=tuple(SUITES))
    validate_release_manifest(result, contract)
    identity = digest([model_head['sha'], dataset_head['sha'], benchmark['results_commit_sha'], benchmark['protocol_sha256']])
    return context.finish('final_verification', identity, result)
