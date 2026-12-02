"""Bound small evidence file counts without changing scientific state or checkpoints.

Only lineage/ and curation/ evidence is packed. Native model checkpoints remain
separate files. Each conditional commit atomically adds a verified tar/index and
removes its redundant native evidence paths from the current tree. Earlier Git
commits remain intact. Pending state/transaction identities are never rewritten.
"""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile

import v6_durable_store as ds

INDEX = 'v6/evidence_packs.json'
PREFIX = 'v6/evidence_packs/'
SCHEMA = 'rl43d-v6-evidence-packs.v1'
MAX_MEMBERS = 400
MAX_MEMBER_BYTES = 8 * 1024**2
MAX_CONTENT_BYTES = 64 * 1024**2
MAX_ARCHIVE_BYTES = MAX_CONTENT_BYTES + 2 * 1024**2


def eligible(logical, entry):
    return (logical.startswith(('lineage/', 'curation/'))
        and Path(logical).suffix.lower() in {'.json', '.jsonl', '.png', '.jpg', '.jpeg', '.webp', '.txt', '.html', '.js'}
        and entry['size'] <= MAX_MEMBER_BYTES)


def empty(store):
    return {'schema': SCHEMA, 'repo_id': store.repo_id, 'campaign_hash': store.semantic_hash,
        'packs': {}, 'objects': {}}


def load_index(store, info):
    revision = ds._commit_id(ds.hub._field(info, 'sha'), empty=True)
    cache = getattr(store, '_evidence_index_cache', None)
    if cache and cache[0] == revision:
        return cache[1]
    value, _ = store._remote_json(info, INDEX, required=False)
    if value is None:
        value = empty(store)
    if (not isinstance(value, dict) or any(value.get(k) != v for k, v in empty(store).items() if k not in ('packs', 'objects'))
            or not isinstance(value.get('packs'), dict) or not isinstance(value.get('objects'), dict)):
        raise ds.StoreIntegrityError('Evidence pack index belongs to another store or is malformed.')
    remote = ds._files(info)
    members = {}
    for name, entry in value['packs'].items():
        ds._descriptor(entry)
        if name != PREFIX + entry['sha256'] + '.tar' or entry['size'] > MAX_ARCHIVE_BYTES:
            raise ds.StoreIntegrityError('Invalid bounded evidence pack identity.')
        if not ds._remote_matches(remote.get(name), entry, name):
            raise ds.StoreIntegrityError('Evidence pack is missing or has mismatched bytes: ' + name)
        members[name] = []
    for name, record in value['objects'].items():
        if not isinstance(record, dict) or not isinstance(record.get('descriptor'), dict):
            raise ds.StoreIntegrityError('Invalid packed evidence record.')
        entry = record['descriptor']; ds._descriptor(entry)
        logical = ds._name(record.get('logical'))
        if (not eligible(logical, entry) or name != ds._object_name(logical, entry)
                or record.get('member') != name or record.get('pack') not in members):
            raise ds.StoreIntegrityError('Packed evidence identity or scope is invalid.')
        members[record['pack']].append(name)
    for name, names in members.items():
        if not 1 <= len(names) <= MAX_MEMBERS or sum(value['objects'][n]['descriptor']['size'] for n in names) > MAX_CONTENT_BYTES:
            raise ds.StoreIntegrityError('Evidence pack exceeds its bounded member inventory.')
    store._evidence_index_cache = (revision, value)
    return value


def matches(store, info, remote_name, expected):
    return matches_inventory(ds._files(info), load_index(store, info), remote_name, expected)


def matches_inventory(remote, index, remote_name, expected, logical=None):
    native = remote.get(remote_name)
    if native is not None:
        return ds._remote_matches(native, expected, remote_name)
    if logical is not None and not eligible(logical, expected):
        return False
    record = index['objects'].get(remote_name)
    return bool(record and all(record['descriptor'].get(k) == expected.get(k)
        for k in ('size', 'sha256', 'git_blob_sha1')))


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, git, count = hashlib.sha256(), hashlib.sha1(('blob ' + str(expected['size']) + '\0').encode()), 0
    temporary = target.with_name(target.name + '.verify')
    try:
        with Path(source).open('rb') as src, temporary.open('wb') as dst:
            if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
                raise ds.StoreIntegrityError('Evidence download is not a regular file.')
            for block in iter(lambda: src.read(1024**2), b''):
                count += len(block)
                if count > expected['size']:
                    raise ds.StoreIntegrityError('Evidence exceeds its declared size.')
                digest.update(block); git.update(block); dst.write(block)
        if count != expected['size'] or digest.hexdigest() != expected['sha256'] or git.hexdigest() != expected['git_blob_sha1']:
            raise ds.StoreIntegrityError('Evidence bytes do not match their exact descriptor.')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def verify_archive(path, records, *, content=False):
    with tarfile.open(path, 'r:') as archive:
        seen = set()
        for member in archive:
            if (member.name not in records or member.name in seen or not member.isfile()
                    or member.issparse() or member.size != records[member.name]['descriptor']['size']):
                raise ds.StoreIntegrityError('Evidence archive has an unexpected, unsafe, or mismatched member.')
            seen.add(member.name)
            if content:
                stream = archive.extractfile(member)
                digest = hashlib.sha256(); git = hashlib.sha1(('blob ' + str(member.size) + '\0').encode())
                for block in iter(lambda: stream.read(1024**2), b''):
                    digest.update(block); git.update(block)
                expected = records[member.name]['descriptor']
                if digest.hexdigest() != expected['sha256'] or git.hexdigest() != expected['git_blob_sha1']:
                    raise ds.StoreIntegrityError('Evidence archive member failed its digest check.')
        if seen != set(records):
            raise ds.StoreIntegrityError('Evidence archive is missing declared members.')


def hydrate(store, info, entry, target):
    if not eligible(ds._relative(store.output, target), entry):
        return False
    if entry['remote_path'] in ds._files(info):
        return False
    index = load_index(store, info)
    record = index['objects'].get(entry['remote_path'])
    if not record or not matches(store, info, entry['remote_path'], entry):
        return False
    pack_name = record['pack']; descriptor = index['packs'][pack_name]
    cache = store.internal / 'evidence_pack_cache' / (descriptor['sha256'] + '.tar')
    checked = getattr(store, '_checked_evidence_packs', set())
    signature = None
    if cache.is_file() and not cache.is_symlink():
        m = cache.stat(); signature = (str(cache), m.st_size, m.st_mtime_ns, m.st_ctime_ns)
    if signature not in checked:
        source = store._read_retry(lambda: store.publisher.download(repo_id=store.repo_id, repo_type='model',
            filename=pack_name, revision=ds._commit_id(ds.hub._field(info, 'sha'))), 'download bounded evidence pack')
        copy_verified(source, cache, descriptor)
        records = {n: r for n, r in index['objects'].items() if r['pack'] == pack_name}
        verify_archive(cache, records, content=True)
        m = cache.stat(); checked.add((str(cache), m.st_size, m.st_mtime_ns, m.st_ctime_ns))
        store._checked_evidence_packs = checked
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.packed')
    try:
        with tarfile.open(cache, 'r:') as archive:
            member = archive.getmember(record['member'])
            if not member.isfile() or member.size != entry['size']:
                raise ds.StoreIntegrityError('Requested evidence member is not a regular file of the committed size.')
            with archive.extractfile(member) as src, temporary.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024**2)
        observed = ds._inventory_file(temporary)
        if any(observed[k] != entry[k] for k in ('size', 'sha256', 'git_blob_sha1')):
            raise ds.StoreIntegrityError('Restored evidence member failed its digest check.')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def ensure_capacity(store, info, plan):
    limit = int(store.config.get('store_repository_file_limit', 20000))
    if not 16 <= limit <= 20000:
        raise ds.StoreIntegrityError('Invalid enforced repository file-count bound.')
    target = int(limit * .70)
    index = copy.deepcopy(load_index(store, info))
    blocked = {e['remote_path'] for state in (store.state, plan['next_state'])
        for n,e in state['files'].items() if not eligible(n,e)}
    pending = {}
    for logical, item in plan['payloads'].items():
        entry = item['descriptor']
        if eligible(logical, entry) and entry['remote_path'] not in index['objects'] and entry['remote_path'] not in blocked:
            pending[entry['remote_path']] = (logical, entry)
    existing = {e['remote_path']: (n, e) for n, e in store.state['files'].items()
        if eligible(n, e) and e['remote_path'] not in index['objects'] and e['remote_path'] not in blocked}
    staging = store.internal / ('evidence_pack_' + plan['transaction_id'])
    staging.mkdir(exist_ok=True)
    while True:
        remote = ds._files(info)
        missing_native = {v['descriptor']['remote_path'] for n,v in plan['payloads'].items()
            if v['descriptor']['remote_path'] not in remote
            and (not eligible(n,v['descriptor']) or v['descriptor']['remote_path'] not in index['objects'])}
        projected = len(remote) + len(missing_native) + 4
        needs_space = projected > target
        if not pending and not needs_space:
            break
        candidates = dict(pending)
        if needs_space:
            candidates.update({n: v for n, v in existing.items() if n not in index['objects']})
        if not candidates:
            if projected > limit:
                raise ds.StoreIntegrityError('Native-only payload would exceed the repository file limit; state and pending intent retained.')
            break
        # At a completely full tree, retire only old transaction receipts from
        # main. Their original immutable Git commits are preserved. The current
        # and pending receipts, all payloads, and every state pointer are kept.
        if len(remote) + 2 > limit:
            protected = {store.state.get('transaction_id'), plan['transaction_id']}
            obsolete = [n for n in sorted(remote) if re.fullmatch(r'v6/receipts/[0-9a-f]{64}\.json', n)
                and n.split('/')[-1][:-5] not in protected][:32]
            if len(obsolete) < 2:
                raise ds.StoreIntegrityError('No safe metadata headroom for evidence packing; no active artifact was removed.')
            state_path = ds._write_json(staging / 'unchanged_state.json', store.state)
            info = store._mutate({ds.STATE_REMOTE: state_path}, obsolete, proof_name=ds.STATE_REMOTE,
                proof_value=store.state, message='Retain historical receipts in immutable commits; free evidence-pack headroom', parent_info=info)
            remote = ds._files(info)
        group = {}; size = 0
        for name, (logical, entry) in sorted(candidates.items()):
            if group and (len(group) >= MAX_MEMBERS or size + entry['size'] > MAX_CONTENT_BYTES):
                break
            group[name] = {'logical': logical, 'descriptor': {k: entry[k] for k in ('size', 'sha256', 'git_blob_sha1')}, 'member': name}
            size += entry['size']
        archive_path = staging / 'evidence.tar'
        with tarfile.open(archive_path, 'w:', format=tarfile.PAX_FORMAT) as archive:
            for name, record in group.items():
                logical, entry = record['logical'], record['descriptor']
                if name in remote and not ds._remote_matches(remote[name],entry,name):
                    raise ds.StoreIntegrityError('Existing content-addressed evidence has mismatched bytes.')
                local = ds._owned(store.output, logical)
                if local.is_file() and local.stat().st_size == entry['size'] and ds.hub._sha256(local) == entry['sha256']:
                    source = local
                elif name in remote and ds._remote_matches(remote[name], entry, name):
                    source = store._read_retry(lambda name=name: store.publisher.download(repo_id=store.repo_id,
                        repo_type='model', filename=name, revision=ds._commit_id(ds.hub._field(info, 'sha'))), 'read pinned evidence for packing')
                else:
                    raise ds.StoreIntegrityError('Evidence packing lacks exact source bytes: ' + logical)
                verified = copy_verified(source, staging / 'member.bin', entry)
                member = tarfile.TarInfo(name); member.size = entry['size']; member.mode = 0o644; member.mtime = 0
                with verified.open('rb') as stream:
                    archive.addfile(member, stream)
        verify_archive(archive_path, group, content=True)
        descriptor = ds._inventory_file(archive_path)
        if descriptor['size'] > MAX_ARCHIVE_BYTES:
            raise ds.StoreIntegrityError('Evidence archive exceeded its bounded size.')
        pack_name = PREFIX + descriptor['sha256'] + '.tar'
        next_index = copy.deepcopy(index)
        next_index['packs'][pack_name] = descriptor
        for name, record in group.items():
            next_index['objects'][name] = dict(record, pack=pack_name)
        next_index['last_migration'] = {'source_commit': ds.hub._field(info, 'sha'),
            'pending_transaction_id': plan['transaction_id'], 'state_sha256_unchanged': store.state_sha256,
            'history_rewritten': False, 'native_checkpoints_packed': False}
        raw = ds._json_bytes(next_index)
        if len(raw) > ds.MAX_STATE_BYTES:
            raise ds.StoreIntegrityError('Evidence pack index exceeds its bounded size.')
        index_path = ds._write_json(staging / 'index.json', next_index)
        deleted = sorted(set(group) & set(remote))
        info = store._mutate({pack_name: archive_path, INDEX: index_path}, deleted, proof_name=INDEX,
            proof_value=next_index, message='Pack verified small evidence; preserve exact state and all Git history', parent_info=info)
        current, current_hash = store._read_state(info)
        if current != store.state or current_hash != store.state_sha256:
            raise ds.StoreConflictError('Evidence packing must not advance or change scientific state.')
        index = copy.deepcopy(load_index(store, info))
        for name in group:
            pending.pop(name, None); existing.pop(name, None)
        store._emit('[V6 evidence packs] verified ' + str(len(group)) + ' members; current files=' + str(len(ds._files(info)))
            + '; scientific state and pending transaction unchanged', flush=True)
    return info
