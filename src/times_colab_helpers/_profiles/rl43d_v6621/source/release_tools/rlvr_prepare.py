"""Download and byte-verify the one frozen MiMo base used for this experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil

from .publish_extensions import progress, _write

BASE = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
SUFFIXES = {'.json', '.jinja', '.safetensors', '.model', '.txt'}


def prepare(destination):
    from huggingface_hub import HfApi, snapshot_download
    folder = Path(destination).expanduser().resolve()
    if Path(destination).is_symlink():
        raise RuntimeError('Frozen-base destination must not be a symbolic link.')
    folder.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ.get('HF_TOKEN'))
    info = api.model_info(BASE, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError('The base repository did not return the pinned commit.')
    inventory = {}
    for item in info.siblings:
        name = item.rfilename
        p = PurePosixPath(name)
        if p.suffix not in SUFFIXES or '/' in name:
            continue
        if p.is_absolute() or '..' in p.parts or '\\' in name:
            raise RuntimeError('Unsafe base repository path.')
        lfs = getattr(item, 'lfs', None)
        digest = (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None
        size = getattr(item, 'size', None)
        if not isinstance(size, int) or size < 1:
            raise RuntimeError('Missing immutable size for base file: ' + name)
        if p.suffix == '.safetensors' and not digest:
            raise RuntimeError('A base weight has no immutable LFS SHA256: ' + name)
        blob = getattr(item, 'blob_id', None)
        if not digest and (not isinstance(blob, str) or len(blob) != 40):
            raise RuntimeError('A base metadata file has no immutable Git blob identity: ' + name)
        inventory[name] = {'size': size, 'expected_sha256': digest, 'expected_git_blob_sha1': blob}
    if not {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'} <= inventory.keys():
        raise RuntimeError('Frozen MiMo base has an incomplete model/tokenizer inventory.')
    missing = sum(spec['size'] for name, spec in inventory.items()
                  if not (folder / name).is_file() or (folder / name).stat().st_size != spec['size'])
    if shutil.disk_usage(folder).free < missing + 4 * 1024**3:
        raise RuntimeError('Insufficient local disk for missing frozen-base files and a 4 GiB margin.')
    with progress(print, 'Downloading/reusing the frozen MiMo judge and base comparison weights'):
        snapshot_download(BASE, revision=REVISION, local_dir=str(folder), allow_patterns=sorted(inventory),
                          token=os.environ.get('HF_TOKEN'), max_workers=4)
    observed = {}
    for name, spec in sorted(inventory.items()):
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != spec['size']:
            raise RuntimeError('Frozen-base download differs: ' + name)
        with progress(print, 'Verifying frozen-base bytes: ' + name):
            digest = hashlib.sha256()
            git = hashlib.sha1(('blob %d\0' % spec['size']).encode()) if not spec['expected_sha256'] else None
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b''):
                    digest.update(block)
                    if git is not None:
                        git.update(block)
        value = digest.hexdigest()
        if spec['expected_sha256'] and value != spec['expected_sha256']:
            raise RuntimeError('Frozen base weight SHA256 differs: ' + name)
        if git is not None and git.hexdigest() != spec['expected_git_blob_sha1']:
            raise RuntimeError('Frozen base metadata Git blob identity differs: ' + name)
        observed[name] = {'size': spec['size'], 'sha256': value}
    index = json.loads((folder / 'model.safetensors.index.json').read_text())
    weights = {name for name in observed if name.endswith('.safetensors')}
    if set(index.get('weight_map', {}).values()) != weights:
        raise RuntimeError('Frozen-base shard inventory does not match its model index.')
    receipt = {'schema': 'rl43d-frozen-mimo-base.v1', 'repo_id': BASE, 'revision': REVISION,
               'files': observed, 'weights_checked_against_remote_lfs_sha256': True,
               'model_loaded': False}
    _write(folder / 'rlvr_base_source.json', receipt)
    print('[rlvr] Frozen MiMo source verified; %d files.' % len(observed), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    prepare(args.destination)


if __name__ == '__main__':
    main()
