"""Exact consumer code, documentation and assets stored as readable UTF-8 files.

This explicit transport amendment replaces the original encoded payload table.
The consumer byte inventory and publication manifest remain unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath

RESOURCE_ROOT = Path(__file__).with_name("consumer_harness_v1")

HARNESS_SCHEMA = 'rl43d-consumer-harness.v1'

HARNESS_VERSION = '1.0.0'

HARNESS_MANIFEST_PATH = 'harness_manifest.json'

HARNESS_MANIFEST_SHA256 = 'f3211eeeca6922c0a2c905b5dc7f010e07653154a182d3d7f301171265990dd0'

MAX_FILE_BYTES = 8388608

HARNESS_FILES = {'.gitignore': {'sha256': 'b0a06e6089231e391e7ec265389cfd93ceb7b9a1e4a5531130df28bee03fdd83', 'size': 80},
 'AGENTS.md': {'sha256': '4a4733655d8e7aaf70260c6309c5ef2c12e0fce1516f224a8191a57e8aadbda6', 'size': 4883},
 'LICENSE-HARNESS.txt': {'sha256': 'efe39a1ca60430b900bd38b7dc25f6f102e314f7be3ad90711db3736a1560e13',
                         'size': 1270},
 'QUICKSTART.md': {'sha256': 'ee829b89559eb9530a2afe0d8f46656ebc5828929d4d46315ee316dbe9f3bf50',
                   'size': 7493},
 'THIRD_PARTY_NOTICES.md': {'sha256': 'd13f39c845b8843413160390e4649324da8fbd1a55e948fd10c2de02d3b2d0cb',
                            'size': 1815},
 'examples/island.txt': {'sha256': '9622d772e19c18dfc4c6be6438c8ff079c93451dda3e1433a1bdd1128413c0ec',
                         'size': 641},
 'examples/kinetic_sculpture.txt': {'sha256': '960fbab9e6a27c4f0a2fed60fe7f6b1a77fe5b6e4c2a247a7830853fb1c70d4a',
                                    'size': 576},
 'harness/__init__.py': {'sha256': 'f75b5e95caa202a002a7525026322ef7ce5f39da059246ba5f8a3ba93482d2f5',
                         'size': 92},
 'harness/assets/THREE_LICENSE.txt': {'sha256': '852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d',
                                      'size': 1081},
 'harness/assets/three_0.160.0.module.js': {'sha256': '76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495',
                                            'size': 1272972},
 'harness/browser_setup.py': {'sha256': '8f6fe46e51b29ef72600738cc5afb3d3e1d4f4b4a5c71db3c3e444bc65b32b6b',
                              'size': 12411},
 'harness/cli.py': {'sha256': '579bf64058dd9ad8fc864bf62841453d0d0446d8b2f0538c2827b9b91fd756a8',
                    'size': 12260},
 'harness/contracts.py': {'sha256': 'f7bf88abb0fd012033ca4ffe487518bcdbbd9a3d5fb458aef1f10b50c94d06e2',
                          'size': 6774},
 'harness/inference.py': {'sha256': 'c7156635ca13ee7958bc929a0e810d05fb81b167800c5fec9f320350aaabb1bb',
                          'size': 16530},
 'harness/rendering.py': {'sha256': 'ba0db6762586aeacf0e204f8c2daa082f4bd52e0fbaae6e645b5ec4b1c8636e2',
                          'size': 21590},
 'requirements-inference.txt': {'sha256': '95f05c9017513b229ae1d9dbfcfa905342645f62db3300576a6fdbde88f48025',
                                'size': 216},
 'requirements-render.txt': {'sha256': 'c889cd6fc810ee6f754e0a0f97d2ab76c04d08f5f11f99502ff0aa285d7b8638',
                             'size': 94},
 'run_harness.py': {'sha256': '7446bd3c15307a0320ba04ea6e305acf0509e1294edf78f7bc3a636deaa79c53',
                    'size': 771},
 'setup_harness.py': {'sha256': '73700b4a6249565d6e67034110b277e2bfa8d0d8911feb4bac93ec6248da3b74',
                      'size': 9751},
 'tests/test_runtime.py': {'sha256': '9a1c8773c6396dde8b435d8c38f9a4d0fd7e4b9f16d7ec59bb00b03e721edfb4',
                           'size': 15943}}

HARNESS_MANIFEST = {'consumer_files_location': 'same_model_repository',
 'files': {'.gitignore': {'sha256': 'b0a06e6089231e391e7ec265389cfd93ceb7b9a1e4a5531130df28bee03fdd83',
                          'size': 80},
           'AGENTS.md': {'sha256': '4a4733655d8e7aaf70260c6309c5ef2c12e0fce1516f224a8191a57e8aadbda6',
                         'size': 4883},
           'LICENSE-HARNESS.txt': {'sha256': 'efe39a1ca60430b900bd38b7dc25f6f102e314f7be3ad90711db3736a1560e13',
                                   'size': 1270},
           'QUICKSTART.md': {'sha256': 'ee829b89559eb9530a2afe0d8f46656ebc5828929d4d46315ee316dbe9f3bf50',
                             'size': 7493},
           'THIRD_PARTY_NOTICES.md': {'sha256': 'd13f39c845b8843413160390e4649324da8fbd1a55e948fd10c2de02d3b2d0cb',
                                      'size': 1815},
           'examples/island.txt': {'sha256': '9622d772e19c18dfc4c6be6438c8ff079c93451dda3e1433a1bdd1128413c0ec',
                                   'size': 641},
           'examples/kinetic_sculpture.txt': {'sha256': '960fbab9e6a27c4f0a2fed60fe7f6b1a77fe5b6e4c2a247a7830853fb1c70d4a',
                                              'size': 576},
           'harness/__init__.py': {'sha256': 'f75b5e95caa202a002a7525026322ef7ce5f39da059246ba5f8a3ba93482d2f5',
                                   'size': 92},
           'harness/assets/THREE_LICENSE.txt': {'sha256': '852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d',
                                                'size': 1081},
           'harness/assets/three_0.160.0.module.js': {'sha256': '76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495',
                                                      'size': 1272972},
           'harness/browser_setup.py': {'sha256': '8f6fe46e51b29ef72600738cc5afb3d3e1d4f4b4a5c71db3c3e444bc65b32b6b',
                                        'size': 12411},
           'harness/cli.py': {'sha256': '579bf64058dd9ad8fc864bf62841453d0d0446d8b2f0538c2827b9b91fd756a8',
                              'size': 12260},
           'harness/contracts.py': {'sha256': 'f7bf88abb0fd012033ca4ffe487518bcdbbd9a3d5fb458aef1f10b50c94d06e2',
                                    'size': 6774},
           'harness/inference.py': {'sha256': 'c7156635ca13ee7958bc929a0e810d05fb81b167800c5fec9f320350aaabb1bb',
                                    'size': 16530},
           'harness/rendering.py': {'sha256': 'ba0db6762586aeacf0e204f8c2daa082f4bd52e0fbaae6e645b5ec4b1c8636e2',
                                    'size': 21590},
           'requirements-inference.txt': {'sha256': '95f05c9017513b229ae1d9dbfcfa905342645f62db3300576a6fdbde88f48025',
                                          'size': 216},
           'requirements-render.txt': {'sha256': 'c889cd6fc810ee6f754e0a0f97d2ab76c04d08f5f11f99502ff0aa285d7b8638',
                                       'size': 94},
           'run_harness.py': {'sha256': '7446bd3c15307a0320ba04ea6e305acf0509e1294edf78f7bc3a636deaa79c53',
                              'size': 771},
           'setup_harness.py': {'sha256': '73700b4a6249565d6e67034110b277e2bfa8d0d8911feb4bac93ec6248da3b74',
                                'size': 9751},
           'tests/test_runtime.py': {'sha256': '9a1c8773c6396dde8b435d8c38f9a4d0fd7e4b9f16d7ec59bb00b03e721edfb4',
                                     'size': 15943}},
 'model_repo_id': 'TimeLordRaps/Qwen3.5-9B-3D-AGENT',
 'native_source_manifest_sha256': 'a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44',
 'schema': 'rl43d-consumer-harness.v1',
 'version': '1.0.0'}


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def manifest_bytes():
    raw = _canonical(HARNESS_MANIFEST)
    if hashlib.sha256(raw).hexdigest() != HARNESS_MANIFEST_SHA256:
        raise RuntimeError('Readable consumer manifest identity changed.')
    if (HARNESS_MANIFEST.get('schema') != HARNESS_SCHEMA
            or HARNESS_MANIFEST.get('version') != HARNESS_VERSION
            or HARNESS_MANIFEST.get('files') != HARNESS_FILES):
        raise RuntimeError('Readable consumer manifest and inventory differ.')
    if RESOURCE_ROOT.is_symlink() or not RESOURCE_ROOT.is_dir():
        raise RuntimeError('Readable consumer resource directory is missing or linked.')
    actual = set()
    for path in RESOURCE_ROOT.rglob('*'):
        if path.is_symlink():
            raise RuntimeError('Readable consumer resource tree contains a symlink.')
        if path.is_file():
            actual.add(path.relative_to(RESOURCE_ROOT).as_posix())
        elif not path.is_dir():
            raise RuntimeError('Readable consumer resource is not an ordinary file or directory.')
    if actual != set(HARNESS_FILES):
        raise RuntimeError('Readable consumer resource file set changed.')
    return raw


def payload_bytes(name):
    manifest_bytes()
    expected = HARNESS_FILES[name]
    size = expected.get('size')
    if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
        raise RuntimeError('Invalid readable consumer payload size.')
    path = _target(RESOURCE_ROOT, name)
    if not path.is_file() or path.stat().st_size != size:
        raise RuntimeError('Readable consumer file size differs: ' + name)
    raw = path.read_bytes()
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise RuntimeError('Readable consumer bytes differ from their exact manifest: ' + name)
    raw.decode('utf-8', errors='strict')
    return raw


def _target(root, name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name
            or PurePosixPath(name).is_absolute() or any(p in ('', '.', '..') for p in name.split('/'))):
        raise RuntimeError('Noncanonical consumer publication path.')
    path = root / name
    current = root
    for part in PurePosixPath(name).parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError('Consumer publication staging contains a symlink.')
    return path

def materialize(directory):
    """Write exact small consumer payloads under owned publication staging."""
    root = Path(directory)
    if root.is_symlink():
        raise RuntimeError('Consumer publication staging must not be a symlink.')
    root.mkdir(parents=True, exist_ok=True)
    manifest = manifest_bytes()
    raw_files = {name: payload_bytes(name) for name in HARNESS_FILES}
    raw_files[HARNESS_MANIFEST_PATH] = manifest
    paths = {}
    for name, raw in raw_files.items():
        target = _target(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.read_bytes() == raw:
            paths[name] = target
            continue
        temporary = target.with_name(target.name + '.harness.tmp')
        if temporary.is_symlink():
            raise RuntimeError('Consumer temporary path must not be a symlink.')
        temporary.write_bytes(raw)
        temporary.replace(target)
        if target.read_bytes() != raw:
            raise RuntimeError('Consumer publication staging failed byte verification.')
        paths[name] = target
    return {'schema': HARNESS_SCHEMA, 'version': HARNESS_VERSION,
            'manifest_path': HARNESS_MANIFEST_PATH, 'manifest_sha256': HARNESS_MANIFEST_SHA256,
            'file_count': len(HARNESS_FILES), 'inventory': copy.deepcopy(HARNESS_FILES),
            'manifest': copy.deepcopy(HARNESS_MANIFEST), 'files': paths}
