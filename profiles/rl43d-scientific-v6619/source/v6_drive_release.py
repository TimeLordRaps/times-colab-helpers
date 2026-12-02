"""Immutable Google Drive release transport for the existing V6 publisher.

The legacy repo_id/commit_sha fields remain logical compatibility identifiers.
They are explicitly namespaced as Drive manifest identities, never HF commits.
Upstream Hugging Face access is read-only. Native checkpoint objects are reused
and durably pinned before a release can refer to them. No object is deleted.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re

import v6_publish as publication

SCHEMA = 'rl43d-drive-release.v1'
REVISION_KIND = 'drive_release_manifest_sha256'
SHA256 = re.compile(r'^[0-9a-f]{64}$')
MD5 = re.compile(r'^[0-9a-f]{32}$')
JOURNAL = 'publication/drive_state.json'


def enabled(cfg):
    return cfg.get('release_backend') == 'google_drive'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _identity(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _write(path, raw):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(raw); temporary.replace(path)
    return path


def _content(value):
    return {key: value[key] for key in ('size', 'sha256')}


class DriveReleaseTransport:
    """HfTransport-compatible API; all release mutations go exclusively to Drive."""
    storage_backend = 'google_drive'
    revision_kind = REVISION_KIND

    def __init__(self, cfg, output, store, *, upstream=None, create=True):
        if not enabled(cfg):
            raise publication.PublicationError('Explicit Google Drive release selection is required.')
        if not hasattr(store, 'drive_client') or not hasattr(store, 'catalog'):
            raise publication.PublicationError('Drive release requires the existing verified Drive durable store.')
        self.cfg, self.output, self.store = dict(cfg), Path(output).resolve(), store
        self.client, self.catalog = store.drive_client, store.catalog
        self.local = self.output / 'publication' / 'drive_transport'
        self.local.mkdir(parents=True, exist_ok=True)
        self.campaign = cfg['campaign_hash']
        if getattr(self.catalog, 'campaign', self.campaign) != self.campaign:
            raise publication.PublicationError('Drive release and recovery campaigns differ.')
        self.upstream = upstream
        self.create = bool(create)
        self.targets, self.cache = {}, {}

    def _upstream(self, repo_id, repo_type):
        allowed = {(publication.cards.BASE_ID, 'model'), (publication.cards.SOURCE_ID, 'dataset')}
        if (repo_id, repo_type) not in allowed:
            raise publication.PublicationError('Drive publication may read only its pinned upstream HF sources.')
        if self.upstream is None:
            self.upstream = publication.HfTransport()
        return self.upstream

    def _target(self, repo_id, repo_type):
        if publication.REPOSITORIES.get(repo_type) != repo_id:
            raise publication.PublicationError('Drive release target is outside the authorized logical artifacts.')
        key = (repo_id, repo_type)
        if key not in self.targets:
            ident = _identity({'campaign': self.campaign, 'repo_id': repo_id, 'repo_type': repo_type})
            folder = self.client.folder(self.catalog.folder, 'Published_' + repo_type,
                ident, 'release_' + repo_type, create=self.create)
            manifests = self.client.folder(folder, 'Manifests', ident,
                'release_manifests', create=self.create)
            payloads = self.client.folder(folder, 'Files', ident,
                'release_payloads', create=self.create)
            self.targets[key] = {'folder': folder, 'manifests': manifests,
                'payloads': payloads, 'identity': ident}
        target = self.targets[key]
        self.client.private_folder(target['folder'])
        return target

    def _rows(self, target):
        rows = self.client.children(target['manifests'], kind='release_manifest')
        generations = {}
        for row in rows:
            props = row.get('appProperties', {})
            sha, generation = props.get('rl43d_key', ''), props.get('generation', '')
            if not SHA256.fullmatch(sha) or not generation.isdigit():
                raise publication.PublicationError('Malformed immutable Drive release manifest metadata.')
            generations.setdefault(int(generation), set()).add(sha)
        if any(len(values) != 1 for values in generations.values()):
            raise publication.PublicationError('Concurrent Drive release writers created a fork; every branch is retained.')
        if generations and sorted(generations) != list(range(max(generations) + 1)):
            raise publication.PublicationError('Drive release manifest history is incomplete.')
        return sorted(rows, key=lambda row: (int(row['appProperties']['generation']), row['id']))

    def _manifest_record(self, target, row):
        sha = row['appProperties']['rl43d_key']
        if row.get('shared') is not False:
            raise publication.PublicationError('Drive release manifest visibility is no longer private.')
        if not MD5.fullmatch(str(row.get('md5Checksum', ''))):
            raise publication.PublicationError('Drive release manifest lacks its server checksum.')
        if row.get('sha256Checksum') and row['sha256Checksum'] != sha:
            raise publication.PublicationError('Drive release manifest server identity changed.')
        return {'provider': 'google_drive', 'parent': target['manifests'],
            'kind': 'release_manifest', 'key': sha, 'codec': 'identity',
            'sha256': sha, 'size': int(row['size']),
            'stored': {'file_id': row['id'], 'sha256': sha,
                'size': int(row['size']), 'md5': row['md5Checksum']}}

    def _load(self, repo_id, repo_type, revision='main'):
        target = self._target(repo_id, repo_type)
        rows = self._rows(target)
        if not rows:
            if not self.create or revision not in (None, 'main'):
                raise publication.PublicationError('The requested Drive release does not exist.')
            value = {'schema': SCHEMA, 'campaign_hash': self.campaign,
                'repo_id': repo_id, 'repo_type': repo_type, 'generation': 0,
                'previous': None, 'files': {}, 'card_data': {},
                'message': 'Initialize private Drive publication; no HF release mutation.'}
            sha = self._publish(repo_id, repo_type, target, value)
            return self._load(repo_id, repo_type, sha)
        if revision in (None, 'main'):
            row = rows[-1]
            revision = row['appProperties']['rl43d_key']
        else:
            if not SHA256.fullmatch(str(revision)):
                raise publication.PublicationError('A Drive release needs its exact manifest SHA256, not an HF commit.')
            matching = [row for row in rows if row['appProperties']['rl43d_key'] == revision]
            if not matching:
                raise publication.PublicationError('The requested immutable Drive release manifest is absent.')
            row = matching[-1]
        record = self._manifest_record(target, row)
        cache_key = (repo_id, repo_type, revision)
        if cache_key in self.cache:
            value, cached_record = self.cache[cache_key]
            if record != cached_record:
                raise publication.PublicationError('Immutable Drive release metadata changed.')
            self.client._verify(self.client.metadata(record['stored']['file_id']), record['stored'],
                record['parent'], record['kind'], record['key'])
        else:
            path = self.local / ('manifest_' + revision + '.json')
            self.client.read(record, path)
            value = json.loads(path.read_bytes())
            if _identity(value) != revision:
                raise publication.PublicationError('Drive release canonical manifest digest differs.')
            self.cache[cache_key] = (value, record)
        if (value.get('schema') != SCHEMA or value.get('campaign_hash') != self.campaign
                or value.get('repo_id') != repo_id or value.get('repo_type') != repo_type
                or value.get('generation') != int(row['appProperties']['generation'])):
            raise publication.PublicationError('Foreign or misbound Drive release manifest.')
        generation = value['generation']
        previous = {r['appProperties']['rl43d_key'] for r in rows
            if int(r['appProperties']['generation']) == generation - 1}
        if (generation == 0 and value.get('previous') is not None
                or generation > 0 and previous != {value.get('previous')}):
            raise publication.PublicationError('Drive release predecessor chain is invalid.')
        for name, item in value['files'].items():
            publication._relative(name)
            if (item.get('provider') != 'google_drive' or not SHA256.fullmatch(str(item.get('sha256', '')))
                    or type(item.get('size')) is not int or item['size'] < 0
                    or not item.get('stored', {}).get('file_id')):
                raise publication.PublicationError('Release manifest contains an invalid Drive object reference.')
        return revision, copy.deepcopy(value), copy.deepcopy(record)

    def _publish(self, repo_id, repo_type, target, value):
        raw = _canonical(value); sha = hashlib.sha256(raw).hexdigest()
        path = _write(self.local / ('release_' + sha + '.json'), raw)
        self.client.put(path, parent=target['manifests'],
            name='release_%09d_%s.json' % (value['generation'], sha),
            kind='release_manifest', key=sha, properties={'generation': str(value['generation'])})
        self.cache.pop((repo_id, repo_type, sha), None)
        actual_sha, actual, _ = self._load(repo_id, repo_type, sha)
        if actual_sha != sha or actual != value:
            raise publication.PublicationError('Drive release manifest readback differs from the proposed release.')
        if self._rows(target)[-1]['appProperties']['rl43d_key'] != sha:
            raise publication.PublicationError('Drive release advanced concurrently; no history was overwritten.')
        return sha

    def ensure_target(self, repo_id, repo_type):
        return self.info(repo_id, repo_type)

    def info(self, repo_id, repo_type, revision='main'):
        if publication.REPOSITORIES.get(repo_type) != repo_id:
            return self._upstream(repo_id, repo_type).info(repo_id, repo_type, revision)
        sha, value, record = self._load(repo_id, repo_type, revision)
        target = self._target(repo_id, repo_type)
        # Unlike a Git snapshot, a Drive manifest cannot make its referenced
        # objects undeletable. Check their CURRENT provider identity before the
        # existing publisher may reuse a prior streamed-byte proof.
        observed = {}
        for item in value['files'].values():
            file_id = item['stored']['file_id']
            if file_id not in observed:
                observed[file_id] = self.client.metadata(file_id)
            metadata = observed[file_id]
            self.client._verify(metadata, item['stored'], item['parent'], item['kind'], item['key'])
            if metadata.get('shared') is not False:
                raise publication.PublicationError('A Drive release payload is no longer private.')
        return {'sha': sha, 'private': True, 'files': {name: {**_content(item),
                    'drive_file_id': item['stored']['file_id']} for name, item in value['files'].items()},
            'card_data': value.get('card_data', {}), 'storage_backend': 'google_drive',
            'revision_kind': REVISION_KIND, 'drive_folder_id': target['folder'],
            'drive_manifest_file_id': record['stored']['file_id']}

    def describe_revision(self, repo_id, repo_type, revision=None):
        target = self._target(repo_id, repo_type)
        result = {'storage_backend': 'google_drive', 'revision_kind': REVISION_KIND,
            'logical_artifact_id': repo_id, 'hf_release_mutated': False,
            'drive_folder_id': target['folder'],
            'drive_folder_url': 'https://drive.google.com/drive/folders/' + target['folder']}
        if revision:
            sha, _, record = self._load(repo_id, repo_type, revision)
            result.update(drive_manifest_sha256=sha,
                drive_manifest_file_id=record['stored']['file_id'],
                drive_manifest_url='https://drive.google.com/file/d/' + record['stored']['file_id'] + '/view')
        return result

    def _record(self, repo_id, repo_type, revision, name):
        _, manifest, _ = self._load(repo_id, repo_type, revision)
        name = publication._relative(name)
        if name not in manifest['files']:
            raise publication.PublicationError('File absent from immutable Drive release: ' + name)
        return manifest['files'][name]

    def read_small(self, repo_id, repo_type, revision, name, maximum=publication.MAX_SMALL):
        if publication.REPOSITORIES.get(repo_type) != repo_id:
            return self._upstream(repo_id, repo_type).read_small(repo_id, repo_type, revision, name, maximum)
        record = self._record(repo_id, repo_type, revision, name)
        if record['size'] > maximum:
            raise publication.PublicationError('Drive release metadata exceeds its read bound.')
        path = self.local / 'readbacks' / record['sha256'] / PurePosixPath(name).name
        self.client.read(record, path)
        return path.read_bytes()

    def stream_file(self, repo_id, repo_type, revision, name, expected):
        if publication.REPOSITORIES.get(repo_type) != repo_id:
            return self._upstream(repo_id, repo_type).stream_file(repo_id, repo_type, revision, name, expected)
        record = self._record(repo_id, repo_type, revision, name)
        if _content(record) != _content(expected):
            raise publication.PublicationError('Drive release object differs from the exact expected bytes.')
        # One object at a time: the Drive client streams download and verifies
        # stored and decoded SHA256/length. Large verification copies are freed
        # immediately, so an entire second native model is never staged.
        path = self.local / 'readbacks' / record['sha256'] / PurePosixPath(name).name
        try:
            self.client.read(record, path)
            actual = publication.describe(path)
            if _content(actual) != _content(expected):
                raise publication.PublicationError('Actual Drive readback differs from the inference artifact.')
            return {**_content(actual), 'method': 'streamed_remote_bytes_sha256',
                'storage_backend': 'google_drive', 'drive_file_id': record['stored']['file_id']}
        finally:
            if expected['size'] >= 32 * 1024 * 1024:
                path.unlink(missing_ok=True)

    def _pool(self):
        _, value = self.catalog.get()
        result = {}
        for item in value['files'].values():
            if item.get('provider') == 'google_drive':
                result.setdefault((item['size'], item['sha256']), item)
        return result

    def _pin_native(self, additions, descriptions):
        native = {name: path for name, path in additions.items() if '/' not in name
            and name not in {'README.md', 'provenance.json', 'card_receipt.json', 'LICENSE'}
            and (publication.WEIGHT_NAME.fullmatch(name) or name.endswith(('.json', '.jinja')))}
        if not any(publication.WEIGHT_NAME.fullmatch(name) for name in native):
            return
        identity = _identity({name: _content(descriptions[name]) for name in sorted(native)})
        paths = []
        for name, source in sorted(native.items()):
            relative = 'publication/drive_inference_pins/' + identity + '/' + name
            known = self.store.state.get('files', {}).get(relative)
            if known and _content(known) == _content(descriptions[name]):
                continue
            target = self.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if _content(publication.describe(target)) != _content(descriptions[name]):
                    raise publication.PublicationError('A local immutable inference pin changed.')
            else:
                # Export and durable output share the Colab filesystem. A hard
                # link protects the exact local snapshot without copying 19GB.
                os.link(Path(source).resolve(), target)
            paths.append(target)
        if paths:
            receipt = self.store.save(paths, {'drive_release_pins': {identity: {
                'inference_files': sorted(native), 'purpose': 'Retain published native bytes independently of checkpoint rotation'}}},
                'Pin native inference objects for immutable Drive publication')
            if receipt.get('verified') is not True or receipt.get('remote_verified') is not True:
                raise publication.PublicationError('Native release object pins were not durably verified.')

    def _payload_folder(self, target, name):
        parent = target['payloads']
        for index, component in enumerate(PurePosixPath(name).parts[:-1]):
            key = _identity([target['identity'], *PurePosixPath(name).parts[:index + 1]])
            parent = self.client.folder(parent, component, key, 'release_directory', create=True)
        return parent

    def commit(self, repo_id, repo_type, parent_commit, additions, deletions, message):
        target = self._target(repo_id, repo_type)
        current, value, _ = self._load(repo_id, repo_type)
        if current != parent_commit:
            raise publication.PublicationError('Drive release parent changed; no concurrent writer was overwritten.')
        additions = {publication._relative(name): Path(path) for name, path in additions.items()}
        deletions = {publication._relative(name) for name in deletions}
        if not deletions <= set(value['files']) or deletions & set(additions):
            raise publication.PublicationError('Drive release deletion lacks a valid observed logical target.')
        descriptions = {name: publication.describe(path) for name, path in additions.items()}
        if repo_type == 'model':
            self._pin_native(additions, descriptions)
        pool = self._pool()
        new_bytes = sum(item['size'] for item in descriptions.values()
            if (item['size'], item['sha256']) not in pool)
        from v6_drive_store import capacity
        capacity(self.client, new_bytes, phase='Drive release new bytes only')
        updated = copy.deepcopy(value)
        for name, path in sorted(additions.items()):
            description = descriptions[name]
            existing = pool.get((description['size'], description['sha256']))
            if existing:
                self.client._verify(self.client.metadata(existing['stored']['file_id']), existing['stored'],
                    existing['parent'], existing['kind'], existing['key'])
                record = copy.deepcopy(existing)
            else:
                parent = self._payload_folder(target, name)
                key = _identity([repo_id, name, _content(description)])
                stored = self.client.put(path, parent=parent, name=PurePosixPath(name).name,
                    kind='release_file', key=key)
                record = {'provider': 'google_drive', 'parent': parent, 'kind': 'release_file',
                    'key': key, 'codec': 'identity', **_content(description), 'stored': stored}
            updated['files'][name] = record
        for name in deletions:
            updated['files'].pop(name)
        if 'README.md' in additions:
            import yaml
            raw = additions['README.md'].read_text(encoding='utf-8')
            try:
                metadata = yaml.safe_load(raw.split('---', 2)[1])
            except Exception:
                raise publication.PublicationError('Drive release card front matter is invalid.') from None
            if not isinstance(metadata, dict):
                raise publication.PublicationError('Drive release card metadata must be a mapping.')
            updated['card_data'] = metadata
        updated.update(generation=value['generation'] + 1, previous=current, message=str(message)[:240])
        if self._load(repo_id, repo_type)[0] != current:
            raise publication.PublicationError('Drive release advanced during payload transfer; uploads are retained.')
        return self._publish(repo_id, repo_type, target, updated)

    def decorate(self, receipt):
        value = copy.deepcopy(receipt)
        if value.get('repo_type') in publication.REPOSITORIES and value.get('repo_id'):
            value.update(self.describe_revision(value['repo_id'], value['repo_type'], value.get('commit_sha')))
        else:
            value.update(storage_backend='google_drive', hf_release_mutated=False)
        for key in ('model', 'dataset', 'publication', 'benchmark_receipt', 'benchmarks'):
            if isinstance(value.get(key), dict):
                value[key] = self.decorate(value[key])
        if value.get('candidate_commit_sha'):
            value['candidate_revision_kind'] = REVISION_KIND
            value['candidate_storage_backend'] = 'google_drive'
        if value.get('results_commit_sha'):
            value['results_revision_kind'] = REVISION_KIND
        return value


def hydrate_candidate(cfg, output, store, release, destination):
    """Hydrate only exact native inference bytes, never optimizer state or HF weights."""
    if (release.get('storage_backend') != 'google_drive'
            or release.get('revision_kind') != REVISION_KIND
            or release.get('verified') is not True or release.get('full_weight_files_verified') is not True):
        raise publication.PublicationError('Candidate requires a verified immutable Drive native-model release.')
    files = release.get('files', {})
    if not files or publication.digest(files) != release.get('inference_artifact_sha256'):
        raise publication.PublicationError('Candidate inference inventory identity changed.')
    transport = DriveReleaseTransport(cfg, output, store, create=False)
    revision, manifest, _ = transport._load(release['repo_id'], 'model', release['commit_sha'])
    if revision != release.get('drive_manifest_sha256'):
        raise publication.PublicationError('Candidate Drive receipt and manifest identity differ.')
    current = transport.info(release['repo_id'], 'model', revision)
    if current['drive_folder_id'] != release.get('drive_folder_id'):
        raise publication.PublicationError('Candidate Drive folder differs from its verified release receipt.')
    root = Path(destination).resolve(); root.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        name = publication._relative(name)
        target = root / name
        if not target.resolve().is_relative_to(root):
            raise publication.PublicationError('Candidate inference path escapes its native model folder.')
        record = manifest['files'].get(name)
        if not record or _content(record) != _content(expected):
            raise publication.PublicationError('Drive candidate native file differs from its verified export: ' + name)
        if target.is_file() and _content(publication.describe(target)) == _content(expected):
            continue
        transport.client.read(record, target)
        if _content(publication.describe(target)) != _content(expected):
            raise publication.PublicationError('Hydrated Drive inference bytes failed verification.')
    return {'repo_id': release['repo_id'], 'revision': revision, 'folder': str(root),
        'files': copy.deepcopy(files), 'inference_artifact_sha256': release['inference_artifact_sha256'],
        **transport.describe_revision(release['repo_id'], 'model', revision)}
