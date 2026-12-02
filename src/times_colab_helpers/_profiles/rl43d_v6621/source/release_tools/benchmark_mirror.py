"""Read-only import and portable verification of the original V6 benchmark.

This module never runs a policy, a judge, training, or a Hub/Drive mutation.
Original evidence bytes are preserved. Portable path mappings are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
import math
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import statistics
import sys

SCHEMA = 'rl43d-original-benchmark-mirror.v1'
CAMPAIGN = '48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6'
CHECKPOINT = 'fbffac30c6d3b8ad53ea3cdbeae2ae89bd04337c900756e393f89cc0d8773ef1'
MODEL_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
BASE_ID = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
NATIVE_MANIFEST_SHA256 = 'a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44'
# Owner destination is supplied at runtime; never shipped in a public wheel.
CAMPAIGN_FOLDER_ID = os.environ.get('RL43D_CAMPAIGN_DRIVE_FOLDER_ID', '')
CACHE_REPO = 'TimeLordRaps/rl43d-v6-top512-48b8a6630f42a328'
SUITES = ('threejs-heldout-v1', 'threejs-visual-paired-v1', 'general-code-retention-v1')
SHA256 = re.compile(r'^[a-f0-9]{64}$')
MAX_BYTES = 2 * 1024 ** 3
REQUIRED_NATIVE = {f'model-{i:05d}-of-00010.safetensors' for i in range(1, 11)} | {
    'config.json', 'generation_config.json', 'chat_template.jinja', 'processor_config.json',
    'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'}


class EvidenceError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def strict_json(raw):
    def pairs(items):
        value = {}
        for key, child in items:
            if key in value:
                raise EvidenceError('Duplicate JSON key: ' + key)
            value[key] = child
        return value
    def bad(value):
        raise EvidenceError('Non-finite JSON number: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def read_json(path, maximum=64 * 1024 ** 2):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > maximum:
        raise EvidenceError('Missing, linked, or oversized JSON file: ' + str(path))
    return strict_json(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(canonical(value) + b'\n')
    temporary.replace(path)


def relative(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise EvidenceError('Unsafe relative evidence path.')
    path = PurePosixPath(name)
    if path.is_absolute() or any(x in ('', '.', '..') for x in name.split('/')):
        raise EvidenceError('Unsafe relative evidence path.')
    return name


def contained(root, name):
    root = Path(root).resolve(); target = root / relative(name)
    if not target.resolve().is_relative_to(root) or any(p.is_symlink() for p in (target, *target.parents) if p != root and p.is_relative_to(root)):
        raise EvidenceError('Evidence path escapes its directory or traverses a symlink.')
    return target


def describe(path):
    path = Path(path)
    return {'size': path.stat().st_size, 'sha256': file_sha(path)}


def _content(value):
    return {'size': value.get('size', value.get('size_bytes')), 'sha256': value.get('sha256')}


def _verify_file(path, expected):
    path = Path(path)
    expected = _content(expected)
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != expected['size']
            or not SHA256.fullmatch(str(expected['sha256'])) or file_sha(path) != expected['sha256']):
        raise EvidenceError('Evidence bytes do not match their inventory: ' + path.name)


def _portable(name):
    """Translate only known original benchmark paths; never dereference old roots."""
    if not isinstance(name, str) or '\\' in name:
        raise EvidenceError('Invalid original evidence path.')
    parts = PurePosixPath(name).parts
    if parts.count('v6_benchmarks') != 1:
        raise EvidenceError('Referenced evidence is outside the benchmark tree.')
    return relative('/'.join(parts[parts.index('v6_benchmarks'):]))


def record_path(category, *identity):
    return 'v6_benchmarks/' + relative(category) + '/' + digest(list(identity)) + '.json'


def _record(root, name, protocol_sha=None, *, missing=False):
    name = relative(name)
    path = contained(root, name)
    if missing and not path.exists():
        return None
    value = read_json(path)
    sidecar = path.with_name(path.name + '.sha256')
    if not sidecar.is_file() or sidecar.is_symlink() or sidecar.read_text().strip() != file_sha(path):
        raise EvidenceError('Original record checksum failed: ' + name)
    if protocol_sha and value.get('protocol_sha256') != protocol_sha:
        raise EvidenceError('Original record belongs to another protocol: ' + name)
    for item in value.get('referenced_evidence', []):
        _verify_file(contained(root, _portable(item['path'])), item)
    return value


def aggregate_positions(directions, minimum_confidence=.6):
    """Match the original two-position rule; a disagreement is never a tie."""
    if set(map(str, directions)) != {'0', '1'}:
        return {'valid': False, 'preference': None, 'reason': 'two_positions_required'}
    preferences = []
    for orientation in (0, 1):
        item = directions.get(str(orientation), directions.get(orientation))
        value = item.get('value') or {}
        if item.get('valid') is not True:
            return {'valid': False, 'preference': None, 'reason': 'invalid_position_judgment'}
        confidence = value.get('confidence')
        if (type(confidence) not in (int, float) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1 or value.get('winner') not in {'A', 'B', 'tie', 'unknown'}):
            raise EvidenceError('A claimed valid pair direction has an invalid schema.')
        if confidence < minimum_confidence or value['winner'] == 'unknown':
            return {'valid': False, 'preference': None, 'reason': 'low_confidence_or_unknown'}
        position = 'B' if orientation == 0 else 'A'
        preferences.append('tie' if value['winner'] == 'tie' else
            'candidate' if value['winner'] == position else 'reference')
    if preferences[0] != preferences[1]:
        return {'valid': False, 'preference': None, 'reason': 'position_disagreement'}
    return {'valid': True, 'preference': preferences[0], 'reason': None}


def preference_summary(rows, *, planned, bootstrap=2000, seed=3407):
    """Task-cluster bootstrap conditional on valid comparisons, with full coverage."""
    if type(bootstrap) is not int or not 100 <= bootstrap <= 100000:
        raise EvidenceError('Bootstrap draws must be between 100 and 100000.')
    counts = Counter(); groups = {}
    for row in rows:
        result = row['result']
        if result.get('valid') is True:
            preference = result.get('preference')
            if preference not in {'candidate', 'reference', 'tie'}:
                raise EvidenceError('Invalid claimed comparison preference.')
            counts[preference] += 1
            groups.setdefault(row['task_id'], []).append({'candidate': 1., 'reference': 0., 'tie': .5}[preference])
        else:
            counts['invalid'] += 1
            counts['reason:' + str(result.get('reason', 'unknown'))] += 1
    valid = sum(counts[k] for k in ('candidate', 'reference', 'tie'))
    means = [statistics.mean(groups[k]) for k in sorted(groups)]
    estimate = statistics.mean(means) if means else None
    interval = None
    if means:
        rng = random.Random(seed)
        estimates = sorted(statistics.mean(rng.choices(means, k=len(means))) for _ in range(bootstrap))
        interval = [estimates[int(.025 * (bootstrap - 1))], estimates[int(.975 * (bootstrap - 1))]]
    return {'planned_pairs': planned, 'observed_pairs': len(rows), 'missing_pairs': max(0, planned - len(rows)),
        'valid_pairs': valid, 'candidate_wins': counts['candidate'], 'base_wins': counts['reference'],
        'ties': counts['tie'], 'invalid_pairs': counts['invalid'],
        'invalid_reasons': {k[7:]: v for k, v in sorted(counts.items()) if k.startswith('reason:')},
        'coverage_of_planned': valid / planned if planned else None, 'tasks_with_valid_pairs': len(means),
        'candidate_preference': estimate, 'candidate_preference_ci95': interval,
        'candidate_minus_neutral': estimate - .5 if estimate is not None else None,
        'interval_method': 'Paired bootstrap clustered by task; repeated seeds averaged within task.',
        'bootstrap_samples': bootstrap, 'bootstrap_seed': seed,
        'interpretation': 'Conditional on valid judgments; candidate=1, tie=0.5, base=0. Missing/invalid outcomes are not zeros.',
        'small_panel_limitation': 'Intervals on a small fixed task panel do not measure human agreement or all model/judge uncertainty.'}


def _native(path):
    if file_sha(path) != NATIVE_MANIFEST_SHA256:
        raise EvidenceError('Wrong native model release manifest.')
    value = read_json(path)
    if value.get('campaign_hash') != CAMPAIGN or value.get('checkpoint_sha256') != CHECKPOINT:
        raise EvidenceError('Native release belongs to another campaign/checkpoint.')
    return value


def _protocol(root, native):
    protocol = _record(root, 'v6_benchmarks/protocol.json', missing=True)
    if protocol is None:
        return None
    sha = protocol.get('protocol_sha256')
    if (protocol.get('schema') != 'rl43d-v6-benchmark-protocol.v1'
            or digest({k: v for k, v in protocol.items() if k != 'protocol_sha256'}) != sha):
        raise EvidenceError('Original protocol identity is invalid.')
    if protocol.get('base') != {'repo_id': BASE_ID, 'revision': BASE_REVISION}:
        raise EvidenceError('Original benchmark uses another immediate base.')
    candidate = protocol.get('candidate', {})
    files = candidate.get('files', {})
    if (candidate.get('repo_id') != MODEL_ID or not REQUIRED_NATIVE <= set(files)
            or not set(files) <= set(native['files']) or digest(files) != candidate.get('inference_artifact_sha256')):
        raise EvidenceError('Original candidate inference inventory is incomplete or inconsistent.')
    if any(_content(value) != _content(native['files'][name]) for name, value in files.items()):
        raise EvidenceError('Original candidate bytes differ from the released native checkpoint.')
    revision = candidate.get('revision', '')
    if candidate.get('storage_backend') == 'google_drive':
        if (candidate.get('revision_kind') != 'drive_release_manifest_sha256'
                or candidate.get('drive_manifest_sha256') != revision or not SHA256.fullmatch(revision)):
            raise EvidenceError('Original Drive candidate revision is not immutable.')
    elif not re.fullmatch('[a-f0-9]{40}', revision):
        raise EvidenceError('Original candidate lacks an immutable model revision.')
    design = protocol.get('design', {})
    if (design.get('test_used_for_checkpoint_selection') is not False
            or design.get('rubrics_frozen_before_outputs') is not True
            or design.get('repair_attempts_per_output') != 0 or design.get('same_policy_budgets') is not True):
        raise EvidenceError('The original held-out comparison design changed.')
    split = protocol.get('split_integrity', {})
    if split.get('verified') is not True or split.get('source_split_preserved') is not True:
        raise EvidenceError('Original split-integrity receipt is missing.')
    tasks = protocol.get('threejs_tasks', [])
    if len(tasks) != 16 or len({x.get('task_id') for x in tasks}) != 16:
        raise EvidenceError('This mirror requires the original fixed 16-task panel.')
    if protocol.get('settings', {}).get('benchmark_seeds') != [3407, 3408, 3409]:
        raise EvidenceError('This mirror requires the original three seeds (48 pairs).')
    for task in tasks:
        if (task.get('partition') != 'test' or task.get('source_split') != 'validation'
                or any(not task.get(k) for k in ('source_id', 'component_id', 'prompt_sha256', 'reference_sha256', 'prompt_text'))):
            raise EvidenceError('Held-out task provenance is incomplete.')
    if digest({'threejs': tasks, 'general': protocol.get('general_tasks')}) != protocol.get('task_manifest_sha256'):
        raise EvidenceError('Original frozen task manifest changed.')
    return protocol


def _verify_full_suite_completion(root, protocol, receipt):
    """A final receipt cannot substitute for the actual measured record inventory."""
    sha = protocol['protocol_sha256']; seeds = protocol['settings']['benchmark_seeds']
    general = protocol.get('general_tasks', [])
    if len(general) != 164 or len({x.get('task_id') for x in general}) != 164:
        raise EvidenceError('Completed original retention suite needs all 164 frozen JavaScript tasks.')
    inventory = {item['path'] for item in receipt['full_evidence_inventory']}
    actual = {p.relative_to(root).as_posix() for p in (Path(root) / 'v6_benchmarks').rglob('*')
        if p.is_file() and p.name not in {'benchmark_receipt.json', 'benchmark_receipt.json.sha256'}}
    if inventory != actual or len(inventory) != len(receipt['full_evidence_inventory']):
        raise EvidenceError('Final original inventory omits, duplicates, or adds evidence files.')
    for suite in SUITES:
        name = 'v6_benchmarks/suites/' + suite + '.json'
        value = _record(root, name, sha)
        bound = receipt.get('suites', {}).get(suite, {})
        if (bound.get('artifact_sha256') != file_sha(Path(root) / name)
                or any(bound.get(key) != item for key, item in value.items())
                or value.get('n') != (164 if suite == SUITES[2] else 16)
                or value.get('status') != 'completed'):
            raise EvidenceError('A required suite is incomplete or differs from its exact artifact.')
    for policy in ('base', 'candidate'):
        parity = _record(root, 'v6_benchmarks/likelihood_runtime_' + policy + '.json', sha)
        if parity.get('native_parity', {}).get('parity', {}).get('passed') is not True:
            raise EvidenceError('Original native likelihood parity is not verified.')
    for task in protocol['threejs_tasks']:
        losses = [_record(root, record_path('loss', p, task['task_id']), sha) for p in ('base', 'candidate')]
        if (any(type(x.get('tokens')) is not int or x['tokens'] <= 0 or x.get('truncated') is not False for x in losses)
                or losses[0]['tokens'] != losses[1]['tokens']):
            raise EvidenceError('Original held-out likelihood coverage is incomplete.')
        for seed in seeds:
            for policy in ('base', 'candidate'):
                execution = _record(root, record_path('execution', policy, 'threejs', task['task_id'], seed), sha)
                score = _record(root, record_path('visual', policy, task['task_id'], seed), sha)
                if score.get('execution_sha256') != digest(execution):
                    raise EvidenceError('Original visual score is not bound to the actual execution.')
    for task in general:
        control = _record(root, record_path('general_controls', task['task_id']), sha)
        if control.get('result', {}).get('passed') is not True:
            raise EvidenceError('Original general-code canonical control is not passing.')
        for seed in seeds:
            for policy in ('base', 'candidate'):
                generation = _record(root, record_path('generations', policy, 'javascript', task['task_id'], seed), sha)
                execution = _record(root, record_path('execution', policy, 'javascript', task['task_id'], seed), sha)
                if (generation.get('model') != protocol[policy] or execution.get('generation_sha256') != digest(generation)
                        or execution.get('result', {}).get('valid') is not True
                        or type(execution['result'].get('passed')) is not bool):
                    raise EvidenceError('Original retention generation/execution evidence is incomplete.')


def inspect_original(root, native_manifest_path):
    root = Path(root).resolve()
    native = _native(native_manifest_path)
    protocol = _protocol(root, native)
    if protocol is None:
        return {'protocol': None, 'completed': False, 'visual_inputs_verified': False,
            'pending_reasons': ['Original benchmark protocol has not been found.'], 'path_map': {}, 'comparison': None}
    sha = protocol['protocol_sha256']; path_map = {}; missing = []; pairs = []; planned = 48
    # Check every checksummed scientific record, including raw evidence references.
    categories = {'rubrics', 'generations', 'execution', 'visual', 'pairs', 'loss', 'general_controls', 'suites'}
    for path in sorted((root / 'v6_benchmarks').rglob('*')):
        if path.is_symlink():
            raise EvidenceError('Symlinks are not accepted in benchmark evidence.')
        if path.is_file() and path.suffix == '.json':
            name = path.relative_to(root).as_posix()
            direct = len(path.relative_to(root / 'v6_benchmarks').parts) == 1
            if direct or path.parent.name in categories:
                value = _record(root, name, None if path.name == 'protocol.json' else sha)
                for item in value.get('referenced_evidence', []):
                    path_map[item['path']] = _portable(item['path'])
    for task in protocol['threejs_tasks']:
        ident = task['task_id']
        rubric = _record(root, record_path('rubrics', ident), sha, missing=True)
        if not rubric or rubric.get('valid') is not True:
            missing.append('rubric:' + ident)
        for seed in protocol['settings']['benchmark_seeds']:
            eligible = True
            for policy in ('base', 'candidate'):
                generation = _record(root, record_path('generations', policy, 'threejs', ident, seed), sha, missing=True)
                execution = _record(root, record_path('execution', policy, 'threejs', ident, seed), sha, missing=True)
                if generation is None or execution is None:
                    missing.append('%s:%s:%s' % (policy, ident, seed)); eligible = False; continue
                if (generation.get('model') != protocol[policy] or generation.get('policy') != policy
                        or generation.get('task_id') != ident or generation.get('seed') != seed
                        or execution.get('policy') != policy or execution.get('task_id') != ident
                        or execution.get('seed') != seed or generation.get('runtime', {}).get('precision') != 'bfloat16'
                        or generation.get('runtime', {}).get('uses_peft') is not False):
                    raise EvidenceError('Native generation/execution identity differs from the frozen protocol.')
                if execution.get('generation_sha256') != digest(generation):
                    raise EvidenceError('Execution no longer matches its original generation.')
                render = execution.get('render', {})
                if render.get('success'):
                    frames = render.get('frame_paths', [])
                    if len(frames) != 3:
                        raise EvidenceError('Successful render lacks its three captures.')
                    for frame in frames:
                        portable = _portable(frame)
                        if frame not in {x['path'] for x in execution.get('referenced_evidence', [])}:
                            raise EvidenceError('Rendered frame lacks an original byte identity.')
                        path_map[frame] = portable
                else:
                    eligible = False
            pair = _record(root, record_path('pairs', ident, seed), sha, missing=True)
            if pair is None:
                continue
            if eligible:
                result = aggregate_positions(pair.get('directions', {}), protocol['settings']['benchmark_judge_minimum_confidence'])
                original = pair.get('result', {})
                if result['valid'] != original.get('valid') or result['preference'] != original.get('preference'):
                    raise EvidenceError('Original aggregate differs from its two blind positions.')
            else:
                result = {'valid': False, 'preference': None, 'reason': 'one_or_both_renders_failed'}
                if pair.get('result', {}).get('valid') is True:
                    raise EvidenceError('A failed/missing render was presented as a valid quality pair.')
            pairs.append({'task_id': ident, 'seed': seed, 'result': result})
    receipt = _record(root, 'v6_benchmarks/benchmark_receipt.json', sha, missing=True)
    completed = False
    if receipt:
        inventory = receipt.get('full_evidence_inventory')
        if not isinstance(inventory, list) or digest(inventory) != receipt.get('full_evidence_inventory_sha256'):
            raise EvidenceError('Original final evidence inventory is invalid.')
        for item in inventory:
            name = relative(item['path'])
            if not name.startswith('v6_benchmarks/'):
                raise EvidenceError('Final inventory points outside the benchmark tree.')
            _verify_file(root / name, item)
        if (receipt.get('base_model_id') != BASE_ID or receipt.get('base_model_revision') != BASE_REVISION
                or receipt.get('candidate_inference_artifact_sha256') != protocol['candidate']['inference_artifact_sha256']
                or receipt.get('candidate_commit_sha') != protocol['candidate']['revision']):
            raise EvidenceError('Original final receipt has another model identity.')
        completed = (receipt.get('verified') is True and receipt.get('status') == 'completed'
            and receipt.get('held_out_test_verified') is True and set(receipt.get('required_suites', [])) == set(SUITES)
            and all(receipt.get('suites', {}).get(k, {}).get('status') == 'completed' for k in SUITES)
            and not missing and len(pairs) == planned)
        if completed:
            _verify_full_suite_completion(root, protocol, receipt)
            calibration = _record(root, 'v6_benchmarks/visual_calibration.json', sha)
            if calibration.get('passed') is not True:
                raise EvidenceError('Original judge calibration did not pass.')
    reasons = [] if completed else ['Original full benchmark receipt is absent or incomplete.']
    if missing:
        reasons.append('%d required rubric/generation/execution records are missing.' % len(missing))
    comparison = preference_summary(pairs, planned=planned,
        bootstrap=protocol['settings']['benchmark_bootstrap_samples'], seed=3407) if completed else None
    return {'protocol': protocol, 'completed': completed, 'visual_inputs_verified': not missing,
        'pending_reasons': reasons, 'path_map': path_map, 'comparison': comparison,
        'original_receipt': receipt, 'present_pair_records': len(pairs), 'missing_input_records': missing}


def prepare(source_output=None, output_dir=None, *, observation=None, native_manifest_path=None):
    """Create a publishable original-evidence mirror or an honest pending report."""
    if output_dir is None:
        raise EvidenceError('An output directory is required.')
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    native_manifest_path = Path(native_manifest_path or Path(__file__).resolve().parents[1] / 'native_release_manifest.json')
    native = _native(native_manifest_path)
    observation = dict(observation or {})
    inspection = inspect_original(source_output, native_manifest_path) if source_output is not None else {
        'protocol': None, 'completed': False, 'visual_inputs_verified': False, 'path_map': {},
        'pending_reasons': ['Original benchmark storage has not been inspected by this invocation.'], 'comparison': None}
    protocol = inspection['protocol']; protocol_sha = protocol['protocol_sha256'] if protocol else None
    status = 'verified' if inspection['completed'] else 'pending'
    inspection_status = ('inspection_error' if source_output is None and observation.get('inspection_status') == 'inspection_error' else
        'not_inspected' if source_output is None else
        'observed_complete' if inspection['completed'] else 'observed_incomplete')
    if inspection_status == 'inspection_error':
        inspection['pending_reasons'] = ['The requested original benchmark inspection failed; no completion or numeric score is inferred.']
    receipt = {'schema': SCHEMA, 'status': status, 'verified': status == 'verified',
        'inspection_status': inspection_status, 'campaign_hash': CAMPAIGN, 'checkpoint_sha256': CHECKPOINT,
        'source_native_manifest_sha256': NATIVE_MANIFEST_SHA256, 'base_model_id': BASE_ID, 'base_revision': BASE_REVISION,
        'original_protocol_sha256': protocol_sha, 'original_protocol_preserved': bool(protocol),
        'original_candidate': protocol['candidate'] if protocol else None,
        'native_byte_equivalence_verified': bool(protocol),
        'native_equivalence_scope': 'Exact SHA256 and size of every original candidate inference file against the pinned native release inventory; no model execution.',
        'visual_inputs_verified': inspection['visual_inputs_verified'],
        'planned_threejs_pairs': 48, 'planned_tasks': 16, 'seeds': [3407, 3408, 3409],
        'comparison': inspection['comparison'], 'pending_reasons': inspection['pending_reasons'],
        'source_observation': observation, 'policy_or_judge_execution_performed': False,
        'benchmark_protocol_changed': False, 'training_or_gradient_study_completion_claimed': False,
        'limitations': ['A mirror verifies recorded bytes and accounting; it does not repeat inference or establish human agreement.',
            'The original independent judge is a proxy. Static screenshots do not prove interaction or hidden geometry.',
            'Original split checks do not establish absence of upstream pretraining contamination.']}
    suffix = protocol_sha or 'observations/' + digest({'observation': observation, 'inspection_status': inspection_status})
    prefix = 'benchmarks/original/' + suffix
    bundle = output / prefix
    bundle.mkdir(parents=True, exist_ok=True)
    if source_output is not None and (Path(source_output) / 'v6_benchmarks').is_dir():
        total = 0
        for path in sorted((Path(source_output) / 'v6_benchmarks').rglob('*')):
            if path.is_symlink():
                raise EvidenceError('Refusing linked original evidence.')
            if not path.is_file():
                continue
            total += path.stat().st_size
            if total > MAX_BYTES:
                raise EvidenceError('Benchmark mirror exceeds the explicit 2 GiB evidence budget; no weight files are requested.')
            name = relative(path.relative_to(Path(source_output)).as_posix())
            target = bundle / name; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and describe(target) != describe(path):
                raise EvidenceError('Existing immutable mirror has different bytes: ' + name)
            if not target.exists():
                shutil.copyfile(path, target)
    shutil.copyfile(native_manifest_path, bundle / 'native_release_manifest.json')
    write_json(bundle / 'report.json', receipt)
    records = {p.relative_to(bundle).as_posix(): describe(p) for p in sorted(bundle.rglob('*'))
        if p.is_file() and p.name != 'mirror_manifest.json'}
    mirror = {'schema': SCHEMA, 'original_protocol_sha256': protocol_sha,
        'native_source_manifest_sha256': NATIVE_MANIFEST_SHA256, 'campaign_hash': CAMPAIGN,
        'files': records, 'original_absolute_path_map': inspection['path_map']}
    write_json(bundle / 'mirror_manifest.json', mirror)
    files = {prefix + '/' + p.relative_to(bundle).as_posix(): {'local_path': str(p), **describe(p)}
        for p in sorted(bundle.rglob('*')) if p.is_file()}
    result = {**receipt, 'bundle_dir': str(bundle), 'mirror_manifest_sha256': file_sha(bundle / 'mirror_manifest.json'), 'files': files}
    write_json(output / 'benchmark_mirror_receipt.json', result)
    return result


def verify_bundle(bundle):
    """Consumer verification uses only this downloaded model-repository directory."""
    bundle = Path(bundle).resolve(); manifest = read_json(bundle / 'mirror_manifest.json')
    if manifest.get('schema') != SCHEMA or manifest.get('campaign_hash') != CAMPAIGN:
        raise EvidenceError('Not the expected original benchmark mirror.')
    files = manifest.get('files', {})
    if not isinstance(files, dict) or not files or len(files) > 50000:
        raise EvidenceError('Invalid benchmark mirror inventory.')
    for name, record in files.items():
        _verify_file(contained(bundle, name), record)
    report = read_json(bundle / 'report.json')
    if report.get('original_protocol_sha256') != manifest.get('original_protocol_sha256'):
        raise EvidenceError('Mirror report and manifest disagree.')
    if manifest.get('original_protocol_sha256') is None:
        return {'report': report, 'inspection': None, 'manifest': manifest}
    inspected = inspect_original(bundle, bundle / 'native_release_manifest.json')
    if (inspected['completed'] != report.get('verified')
            or inspected['visual_inputs_verified'] != report.get('visual_inputs_verified')
            or inspected['path_map'] != manifest.get('original_absolute_path_map')):
        raise EvidenceError('Mirror verification disagrees with its stored report.')
    return {'report': report, 'inspection': inspected, 'manifest': manifest}


def collect_drive(service, campaign_folder_id, output_dir, *, max_bytes=MAX_BYTES, emit=print):
    """Read one campaign's immutable catalog and benchmark objects; never write remotely.

    `service` is an already-authenticated Drive v3 service or an object with
    `.service`. Authorization belongs to the caller/main notebook thread.
    """
    if campaign_folder_id != CAMPAIGN_FOLDER_ID:
        raise EvidenceError('Only the explicitly selected top512 campaign folder is allowed.')
    service = getattr(service, 'service', service)
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    fields = 'id,name,mimeType,size,md5Checksum,sha256Checksum,parents,appProperties,trashed,modifiedTime'
    def metadata(ident):
        return service.files().get(fileId=ident, fields=fields).execute(num_retries=1)
    def children(parent):
        result = []; token = None
        while True:
            page = service.files().list(q="'%s' in parents and trashed=false" % parent,
                spaces='drive', pageSize=1000, pageToken=token,
                fields='nextPageToken,incompleteSearch,files(' + fields + ')').execute(num_retries=1)
            if page.get('incompleteSearch'):
                raise EvidenceError('The selected Drive folder inventory is incomplete.')
            result.extend(page.get('files', [])); token = page.get('nextPageToken')
            if not token:
                return result
    def fetch(record, target):
        if record.get('provider') != 'google_drive':
            raise EvidenceError('A required benchmark object is not available in this Drive snapshot.')
        stored = record['stored']; current = metadata(stored['file_id']); props = current.get('appProperties', {})
        if (current.get('trashed') or record['parent'] not in current.get('parents', [])
                or props.get('rl43d_kind') != record['kind'] or props.get('rl43d_key') != record['key']
                or int(current.get('size', -1)) != stored['size']
                or current.get('md5Checksum') != stored['md5']
                or (current.get('sha256Checksum') and current['sha256Checksum'] != stored['sha256'])):
            raise EvidenceError('Drive object metadata differs from the committed identity.')
        target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and not target.is_symlink() and describe(target) == _content(record):
            return
        from googleapiclient.http import MediaIoBaseDownload
        packed = target.with_name(target.name + '.download')
        try:
            with packed.open('wb') as stream:
                transfer = MediaIoBaseDownload(stream, service.files().get_media(fileId=stored['file_id']), chunksize=8 * 1024 ** 2)
                done = False
                while not done:
                    _, done = transfer.next_chunk(num_retries=1)
                    if stream.tell() > stored['size']:
                        raise EvidenceError('Drive transfer exceeded its declared size.')
            _verify_file(packed, stored)
            md5 = hashlib.md5()
            with packed.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
                    md5.update(block)
            if md5.hexdigest() != stored['md5']:
                raise EvidenceError('Drive stored MD5 mismatch.')
            if record.get('codec') == 'identity':
                _verify_file(packed, record); packed.replace(target)
            elif record.get('codec') == 'gzip':
                unpacked = target.with_name(target.name + '.unpack')
                with gzip.open(packed, 'rb') as src, unpacked.open('wb') as dst:
                    count = 0
                    for block in iter(lambda: src.read(8 * 1024 ** 2), b''):
                        count += len(block)
                        if count > record['size']:
                            raise EvidenceError('Decoded Drive object exceeds its declared size.')
                        dst.write(block)
                _verify_file(unpacked, record); unpacked.replace(target)
            else:
                raise EvidenceError('Unsupported original evidence encoding.')
        finally:
            packed.unlink(missing_ok=True)
            target.with_name(target.name + '.unpack').unlink(missing_ok=True)
    folder = metadata(campaign_folder_id)
    if (folder.get('mimeType') != 'application/vnd.google-apps.folder'
            or folder.get('appProperties', {}).get('rl43d_key') != CAMPAIGN):
        raise EvidenceError('Unexpected Drive campaign identity.')
    folders = [r for r in children(campaign_folder_id) if r.get('appProperties', {}).get('rl43d_kind') == 'manifests'
        and r.get('appProperties', {}).get('rl43d_key') == CAMPAIGN]
    if len(folders) != 1:
        raise EvidenceError('Expected exactly one managed manifest folder.')
    commits = [r for r in children(folders[0]['id']) if r.get('appProperties', {}).get('rl43d_kind') == 'commit']
    generations = {}
    for row in commits:
        p = row['appProperties']; key = p.get('rl43d_key', '')
        if not SHA256.fullmatch(key) or not str(p.get('generation', '')).isdigit():
            raise EvidenceError('Malformed original manifest metadata.')
        generations.setdefault(int(p['generation']), set()).add(key)
    if not generations or any(len(v) != 1 for v in generations.values()):
        raise EvidenceError('Missing or forked original Drive manifest chain.')
    generation = max(generations)
    if set(generations) != set(range(generation + 1)):
        raise EvidenceError('The original Drive manifest metadata chain has a gap.')
    head = next(r for r in commits if int(r['appProperties']['generation']) == generation)
    p = head['appProperties']; revision = p['rl43d_key']
    source = output / 'original_source' / revision
    source.mkdir(parents=True, exist_ok=True)
    record = {'provider': 'google_drive', 'parent': folders[0]['id'], 'kind': 'commit', 'key': revision,
        'codec': 'gzip', 'size': int(p['raw_size']), 'sha256': revision,
        'stored': {'file_id': head['id'], 'size': int(head['size']), 'md5': head['md5Checksum'],
                   'sha256': head.get('sha256Checksum') or p.get('stored_sha256')}}
    if record['size'] > 64 * 1024 ** 2 or record['stored']['size'] > 64 * 1024 ** 2:
        raise EvidenceError('Unexpectedly large Drive metadata manifest.')
    emit('[benchmark mirror] Reading the selected campaign manifest; no model weights or account-wide inventory.')
    manifest_path = output / ('manifest_' + revision + '.json'); fetch(record, manifest_path)
    manifest = read_json(manifest_path)
    if (digest(manifest) != revision or manifest.get('schema') != 'rl43d-google-drive-recovery.v1'
            or manifest.get('campaign_hash') != CAMPAIGN or manifest.get('repo_id') != CACHE_REPO
            or manifest.get('generation') != generation
            or (generation and {manifest.get('previous')} != generations[generation - 1])):
        raise EvidenceError('Verified Drive manifest has a different campaign or chain identity.')
    state_record = manifest['files'].get('v6/state.json')
    if not state_record or state_record['size'] > 64 * 1024 ** 2:
        raise EvidenceError('Missing or oversized exact campaign state.')
    state_path = output / ('state_' + state_record['sha256'] + '.json'); fetch(state_record, state_path)
    state = read_json(state_path)
    if state.get('campaign_hash') != CAMPAIGN:
        raise EvidenceError('Drive state belongs to another campaign.')
    chosen = {name: item for name, item in state.get('files', {}).items() if name.startswith('v6_benchmarks/')}
    total = sum(item['size'] for item in chosen.values())
    if total > max_bytes:
        raise EvidenceError('Original benchmark evidence exceeds the explicit download budget.')
    for index, (name, item) in enumerate(sorted(chosen.items())):
        name = relative(name); remote = manifest['files'].get(item['remote_path'])
        if not remote or _content(remote) != _content(item):
            raise EvidenceError('Benchmark state and Drive object identities disagree.')
        emit('[benchmark mirror] Reading evidence %d/%d: %s' % (index + 1, len(chosen), name))
        fetch(remote, source / name)
    observation = {'inspection_status': 'inspected', 'observed_at_utc': datetime.now(timezone.utc).isoformat(),
        'campaign_folder_id': campaign_folder_id, 'drive_manifest_sha256': revision,
        'drive_manifest_file_id': head['id'], 'drive_manifest_generation': generation,
        'state_sha256': state_record['sha256'], 'state_sequence': state.get('sequence'),
        'benchmark_file_count': len(chosen), 'benchmark_decoded_bytes': total,
        'scope': 'One selected campaign, its manifest metadata, exact state, and v6_benchmarks objects only.',
        'remote_mutations_performed': False, 'model_weight_downloads_performed': False}
    write_json(output / 'drive_observation.json', observation)
    return {'source_output': str(source), 'observation': observation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-output', help='Local original campaign output; omit for a not-inspected pending report.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--native-manifest', default=None)
    parser.add_argument('--collect-drive', action='store_true', help='Read the fixed original campaign with existing Google ADC; never open an authorization prompt.')
    parser.add_argument('--observation-json', help='Optional local storage-observation JSON accompanying --source-output.')
    parser.add_argument('--verify-bundle', action='store_true', help='Verify --output as an existing portable bundle.')
    args = parser.parse_args(argv)
    observation = read_json(args.observation_json) if args.observation_json else None
    source_output = args.source_output
    if args.collect_drive and not CAMPAIGN_FOLDER_ID:
        raise EvidenceError('Set RL43D_CAMPAIGN_DRIVE_FOLDER_ID to the original campaign folder before Drive collection.')
    if args.collect_drive:
        if args.source_output or args.verify_bundle:
            raise EvidenceError('Choose Drive collection, local source input, or bundle verification separately.')
        try:
            import google.auth
            import google_auth_httplib2
            from googleapiclient.discovery import build
            from googleapiclient.http import build_http
            credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive.readonly'])
            http = build_http(); http.timeout = 60
            service = build('drive', 'v3', http=google_auth_httplib2.AuthorizedHttp(credentials, http=http), cache_discovery=False)
            collected = collect_drive(service, CAMPAIGN_FOLDER_ID, Path(args.output) / 'drive_collection',
                emit=lambda message: print(message, file=sys.stderr, flush=True))
            source_output, observation = collected['source_output'], collected['observation']
        except Exception as exc:
            source_output = None
            observation = {'inspection_status': 'inspection_error', 'observed_at_utc': datetime.now(timezone.utc).isoformat(),
                'campaign_folder_id': CAMPAIGN_FOLDER_ID, 'error_type': type(exc).__name__,
                'http_status': getattr(getattr(exc, 'resp', None), 'status', None),
                'remote_mutations_performed': False, 'numeric_results_inferred': False}
    result = (verify_bundle(args.output)['report'] if args.verify_bundle else
        prepare(source_output, args.output, observation=observation, native_manifest_path=args.native_manifest))
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except EvidenceError as exc:
        print('Benchmark evidence verification failed: ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
