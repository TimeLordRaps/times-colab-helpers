"""Experiment-owned Drive checkpoints with complete byte inventories and resume.

The Drive mount is the only durable checkpoint destination. Readback proves the
mounted filesystem returned the saved bytes; it is not an independent Drive API
remote durability attestation. Existing campaign files are never removed.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import threading
import time
import uuid

SCHEMA = 'rl43d-rsi-checkpoint.v1'


class CheckpointProgress:
    """Report observed filesystem bytes and current stage, never a fake percent."""
    def __init__(self):
        self.folder=None
        self.stage='preparing checkpoint transaction'
        self.started=time.monotonic()
        self.stop=threading.Event()
        self.thread=None

    def emit(self):
        count=total=0
        try:
            if self.folder is not None and self.folder.is_dir():
                for path in self.folder.rglob('*'):
                    if path.is_file():
                        count+=1
                        total+=path.stat().st_size
            print('[rlvr checkpoint] %s; %.2f GB visible in %d files; elapsed %.0f s.' %
                  (self.stage,total/1e9,count,time.monotonic()-self.started),flush=True)
        except OSError as exc:
            print('[rlvr checkpoint] %s; progress stat unavailable (%s); elapsed %.0f s.' %
                  (self.stage,type(exc).__name__,time.monotonic()-self.started),flush=True)

    def set_stage(self,stage,folder=None):
        self.stage=stage
        if folder is not None:self.folder=Path(folder)
        self.emit()

    def __enter__(self):
        def heartbeat():
            while not self.stop.wait(15):self.emit()
        self.thread=threading.Thread(target=heartbeat,name='rlvr-checkpoint-progress',daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*unused):
        self.stop.set()
        self.thread.join(timeout=1)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.pending-'+uuid.uuid4().hex[:8])
    with temporary.open('xb') as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if json.loads(path.read_bytes()) != value:
        raise RuntimeError('JSON checkpoint readback differs: '+str(path))


def inventory(folder, *, excluded=()):
    folder = Path(folder)
    records = {}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            raise ValueError('Checkpoint must not contain symlinks.')
        if path.is_file() and path.name not in excluded:
            name = path.relative_to(folder).as_posix()
            records[name] = {'size': path.stat().st_size, 'sha256': sha256(path)}
    return records


def verify_checkpoint(folder, expected_experiment, *, verify_bytes=True):
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError('Checkpoint root must not be a symlink.')
    manifest = json.loads((folder/'checkpoint_manifest.json').read_bytes())
    if manifest.get('schema') != SCHEMA or manifest.get('experiment_id') != expected_experiment:
        raise ValueError('Checkpoint experiment/schema differs.')
    if verify_bytes:
        actual = inventory(folder, excluded=('checkpoint_manifest.json',))
        if not actual or actual != manifest.get('files'):
            raise RuntimeError('Checkpoint byte inventory differs; previous committed checkpoint remains valid.')
    else:
        # Terminal-run lookup verifies the authenticated manifest plus current
        # paths/sizes. A later *training resume* still rehashes all weight bytes.
        actual={}
        for path in folder.rglob('*'):
            if path.is_symlink(): raise ValueError('Checkpoint contains a symlink.')
            if path.is_file() and path.name!='checkpoint_manifest.json':
                actual[path.relative_to(folder).as_posix()]=path.stat().st_size
        if not actual or actual!={k:v['size'] for k,v in manifest.get('files',{}).items()}:
            raise RuntimeError('Checkpoint current file paths/sizes differ.')
    return manifest


class DriveStore:
    def __init__(self, root, experiment_id, *, keep=2):
        if not isinstance(experiment_id, str) or len(experiment_id) != 64 or any(c not in '0123456789abcdef' for c in experiment_id):
            raise ValueError('Experiment ID must be its full SHA256.')
        if type(keep) is not int or keep < 2:
            raise ValueError('Keep at least the previous and current complete checkpoint.')
        self.root = Path(root)/experiment_id
        self.experiment_id, self.keep = experiment_id, keep
        if self.root.is_symlink():
            raise ValueError('Experiment destination must not be a symlink.')
        self.root.mkdir(parents=True, exist_ok=True)
        identity = self.root/'experiment_owner.json'
        owner = {'schema': 'rl43d-rsi-owned-storage.v1', 'experiment_id': experiment_id}
        if identity.exists() and json.loads(identity.read_bytes()) != owner:
            raise ValueError('Existing experiment storage has a different owner.')
        if not identity.exists():
            atomic_json(identity, owner)

    def save_json(self, relative, value):
        parts = Path(relative).parts
        if Path(relative).is_absolute() or any(x in ('..', '.', '') for x in parts):
            raise ValueError('Unsafe experiment-relative path.')
        target = self.root/relative
        if not target.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('Experiment path escapes its owned directory.')
        atomic_json(target, value)
        return {'path': str(target), 'size': target.stat().st_size, 'sha256': sha256(target)}

    def latest(self, *, verify_bytes=True):
        pointer = self.root/'latest.json'
        if not pointer.is_file():
            return None
        value = json.loads(pointer.read_bytes())
        name = value.get('checkpoint_name', '')
        if not name.startswith('step-') or Path(name).name != name:
            raise ValueError('Unsafe latest checkpoint pointer.')
        folder = self.root/'checkpoints'/name
        manifest = verify_checkpoint(folder, self.experiment_id,verify_bytes=verify_bytes)
        if sha256(folder/'checkpoint_manifest.json') != value.get('manifest_sha256'):
            raise RuntimeError('Latest pointer and checkpoint manifest disagree.')
        return folder, manifest

    def save_checkpoint(self, model, processor, optimizer, state, *, torch):
        with CheckpointProgress() as progress:
            return self._save_checkpoint(model,processor,optimizer,state,torch=torch,progress=progress)

    def _save_checkpoint(self, model, processor, optimizer, state, *, torch,progress):
        checkpoint_root = self.root/'checkpoints'
        checkpoint_root.mkdir(exist_ok=True)
        step = state['updates']
        # Exact experiment-owned incomplete writes are safe to retire before a
        # new transaction. They were never committed through latest.json.
        for old in checkpoint_root.glob('.pending-*'):
            marker = old/'pending_owner.json'
            if old.is_dir() and not old.is_symlink() and marker.is_file():
                if json.loads(marker.read_bytes()).get('experiment_id') == self.experiment_id:
                    shutil.rmtree(old)
        pending = checkpoint_root/('.pending-'+uuid.uuid4().hex)
        pending.mkdir()
        atomic_json(pending/'pending_owner.json', {'experiment_id': self.experiment_id})
        started = time.monotonic()
        print('[rlvr] Saving complete step %d directly to Drive; previous complete checkpoint is retained.' % step, flush=True)
        progress.set_stage('writing native model shards',pending)
        model.save_pretrained(pending, safe_serialization=True, max_shard_size='2GB')
        progress.set_stage('writing processor and tokenizer')
        processor.save_pretrained(pending)
        payload = {'schema': SCHEMA, 'experiment_id': self.experiment_id, 'state': state,
                   'optimizer': optimizer.state_dict(), 'python_rng': random.getstate(),
                   'torch_rng': torch.get_rng_state(),
                   'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        progress.set_stage('writing optimizer and RNG state')
        torch.save(payload, pending/'optimizer_rng.pt')
        atomic_json(pending/'state.json', state)
        progress.set_stage('hashing complete file inventory')
        files = inventory(pending)
        manifest = {'schema': SCHEMA, 'experiment_id': self.experiment_id, 'step': step,
                    'files': files, 'complete_optimizer_and_rng': True,
                    'verification': 'mounted_filesystem_sha256_readback',
                    'independent_drive_api_attestation': False}
        atomic_json(pending/'checkpoint_manifest.json', manifest)
        progress.set_stage('independent filesystem SHA256 readback of every file')
        verify_checkpoint(pending, self.experiment_id)
        name = 'step-%06d-%s' % (step, uuid.uuid4().hex[:8])
        committed = checkpoint_root/name
        pending.rename(committed)
        progress.set_stage('committing latest pointer and retaining two complete checkpoints',committed)
        pointer = {'checkpoint_name': name, 'manifest_sha256': sha256(committed/'checkpoint_manifest.json'), 'step': step}
        self.save_json('latest.json', pointer)
        # Only ordinary directories whose manifests prove this exact experiment
        # may be pruned, after the new pointer and every byte have been verified.
        complete = []
        for folder in checkpoint_root.glob('step-*'):
            if folder.is_dir() and not folder.is_symlink():
                entry = json.loads((folder/'checkpoint_manifest.json').read_bytes())
                if entry.get('schema') == SCHEMA and entry.get('experiment_id') == self.experiment_id:
                    complete.append((int(entry['step']), folder))
        for _, folder in sorted(complete, key=lambda x: (x[0],x[1].name))[:-self.keep]:
            if folder != committed:
                shutil.rmtree(folder)
        print('[rlvr] Drive checkpoint readback verified in %.1f s.' % (time.monotonic()-started), flush=True)
        progress.set_stage('checkpoint committed and verified')
        return {'path': str(committed), **pointer, 'seconds': time.monotonic()-started,
                'bytes': sum(x['size'] for x in files.values())}

    def restore_optimizer(self, folder, optimizer, *, torch):
        verify_checkpoint(folder, self.experiment_id)
        # The only pickle load is our own fully inventoried experiment file.
        value = torch.load(Path(folder)/'optimizer_rng.pt', map_location='cpu', weights_only=False)
        if value.get('schema') != SCHEMA or value.get('experiment_id') != self.experiment_id:
            raise RuntimeError('Optimizer checkpoint identity mismatch.')
        optimizer.load_state_dict(value['optimizer'])
        random.setstate(value['python_rng'])
        torch.set_rng_state(value['torch_rng'])
        if torch.cuda.is_available() and value['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(value['cuda_rng'])
        return value['state']
