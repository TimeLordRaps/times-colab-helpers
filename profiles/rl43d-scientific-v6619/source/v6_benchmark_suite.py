"""Frozen, resumable paired benchmarks for a full-parameter Three.js release.

This is additive to the original V5 gradient study. It never rewrites its
protocol, presents an adapter as a full fine-tune, or infers a score from an
upload. GPU generation and grading require actual runtime execution. The
JavaScript retention runner uses a fresh isolated V8 context, no host bindings,
per-example time/memory limits, and passing canonical-solution controls.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import replace
import hashlib
from html.parser import HTMLParser
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import subprocess
import tempfile
import time

BASE_ID = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
MODEL_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
GENERAL_DATASET = 'bigcode/humanevalpack'
SCHEMA = 'rl43d-v6-benchmark-suite.v1'
PROTOCOL_SCHEMA = 'rl43d-v6-benchmark-protocol.v1'
SUITES = ('threejs-heldout-v1', 'threejs-visual-paired-v1', 'general-code-retention-v1')
COMMIT = re.compile(r'^[a-f0-9]{40}(?:[a-f0-9]{24})?$')
SHA256 = re.compile(r'^[a-f0-9]{64}$')
DEFAULTS = {'benchmark_seeds': [3407, 3408, 3409], 'benchmark_max_new_tokens': 65536,
    'benchmark_max_generation_seconds': 7200, 'benchmark_general_max_new_tokens': 8192,
    'benchmark_general_max_generation_seconds': 900, 'benchmark_bootstrap_samples': 2000,
    'benchmark_minimum_judge_coverage': .8, 'benchmark_judge_minimum_confidence': .6,
    'benchmark_rubric_max_items': 6, 'benchmark_js_timeout_seconds': 5,
    'benchmark_js_memory_bytes': 256 * 1024 * 1024, 'benchmark_hourly_cost_usd': None,
    'head_chunk_tokens': 128, 'max_seq_length': 262144, 'enable_thinking': True}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): sha.update(block)
    return sha.hexdigest()


def _references(value):
    """Bind raw judge responses and rendered image/HTML bytes to each record."""
    refs = {}
    def add(path, expected=None):
        path = Path(path)
        if not path.is_file(): raise RuntimeError('Referenced benchmark evidence is missing: ' + str(path))
        sha = file_digest(path)
        if expected and expected != sha: raise RuntimeError('Referenced visual evidence changed: ' + str(path))
        refs[str(path)] = {'path': str(path), 'sha256': sha, 'size_bytes': path.stat().st_size}
    def walk(obj):
        if isinstance(obj, dict):
            for key, child in obj.items():
                if key == 'referenced_evidence': continue
                if key in ('raw_path', 'html_path') and isinstance(child, str) and child: add(child)
                elif key == 'frame_paths' and isinstance(child, list):
                    for name in child: add(name)
                elif key == 'path' and isinstance(child, str) and obj.get('source_sha256'): add(child, obj['source_sha256'])
                else: walk(child)
        elif isinstance(obj, list):
            for child in obj: walk(child)
    walk(value)
    return sorted(refs.values(), key=lambda item: item['path'])


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict) and path.name != 'protocol.json':
        references = _references(value)
        if references: value['referenced_evidence'] = references
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path); checksum = path.with_name(path.name + '.sha256'); checksum.write_text(file_digest(path) + '\n')
    return [path, checksum]


def _read(path, expected_protocol=None):
    path = Path(path)
    if not path.is_file(): return None
    checksum = path.with_name(path.name + '.sha256')
    if not checksum.is_file() or checksum.read_text().strip() != file_digest(path):
        raise RuntimeError('Benchmark artifact checksum failed: ' + str(path))
    value = json.loads(path.read_text())
    for item in value.get('referenced_evidence', []):
        ref = Path(item['path'])
        if not ref.is_file() or ref.stat().st_size != item['size_bytes'] or file_digest(ref) != item['sha256']:
            raise RuntimeError('Raw benchmark evidence changed or is absent: ' + str(ref))
    if expected_protocol and value.get('protocol_sha256') != expected_protocol:
        raise RuntimeError('Cached benchmark record belongs to a different protocol: ' + str(path))
    return value


def _persist(store, output, paths, message):
    if store is None: return
    import v5_student as legacy
    files = [Path(path) for path in paths if Path(path).is_file()]
    if files: legacy.verified_receipt(store.save(files, {'v6_benchmark_progress': {'message': message}}, message))


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha(value, name):
    if not SHA256.fullmatch(str(value)): raise ValueError(name + ' must be a full SHA-256.')
    return value


def _commit(value, name):
    if not COMMIT.fullmatch(str(value)): raise ValueError(name + ' must be an immutable commit.')
    return value


def candidate_storage_identity(candidate):
    """Keep the existing logical model ID while identifying its actual provider."""
    backend = candidate.get('storage_backend', 'huggingface')
    if backend == 'huggingface':
        if candidate.get('revision_kind') not in (None, 'git_commit'):
            raise ValueError('A Hub candidate cannot claim a Drive revision namespace.')
        return {}
    if backend != 'google_drive':
        raise ValueError('Unknown benchmark candidate storage provider.')
    from v6_drive_release import REVISION_KIND
    if (candidate.get('revision_kind') != REVISION_KIND
            or candidate.get('drive_manifest_sha256') != candidate.get('revision')
            or not SHA256.fullmatch(str(candidate.get('revision', '')))):
        raise ValueError('Drive benchmark candidate requires its exact verified release-manifest identity.')
    for key in ('drive_manifest_file_id', 'drive_folder_id'):
        if re.fullmatch(r'[A-Za-z0-9_-]+', str(candidate.get(key, ''))) is None:
            raise ValueError('Drive benchmark candidate is missing ' + key + '.')
    return {key: candidate[key] for key in ('storage_backend', 'revision_kind',
        'drive_manifest_sha256', 'drive_manifest_file_id', 'drive_folder_id')}


def validate_partitions(train_rows, dev_rows, test_rows):
    """Require original source provenance and all three transitive split keys."""
    pools = {'train': list(train_rows), 'dev': list(dev_rows), 'test': list(test_rows)}
    if any(not rows for rows in pools.values()): raise ValueError('Train, dev, and test must all be nonempty.')
    seen = {key: {} for key in ('source_id', 'component_id', 'prompt_sha256', 'reference_sha256')}
    for split, rows in pools.items():
        ids = set()
        for row in rows:
            if row.get('partition') != split: raise ValueError('Partition label mismatch in ' + split)
            if row.get('source_split') != ('train' if split == 'train' else 'validation'):
                raise ValueError('Original source split mismatch in ' + split)
            ident = row.get('task_id')
            if not ident or ident in ids: raise ValueError('Task IDs must be present and unique within each split.')
            ids.add(ident)
            for key in seen:
                value = row.get(key)
                if not isinstance(value, str) or not value: raise ValueError('Missing split provenance: ' + key)
                previous = seen[key].get(value)
                if previous and previous != split: raise ValueError('Cross-split leakage: ' + key)
                seen[key][value] = split
    return {'verified': True, 'checks': list(seen), 'source_split_preserved': True,
        'train_count': len(pools['train']), 'dev_count': len(pools['dev']), 'test_count': len(pools['test']),
        'partition_sha256': {split: digest([{key: row[key] for key in ('task_id', *seen)} for row in rows])
                             for split, rows in pools.items()},
        'upstream_pretraining_contamination_checked': False}


def software_versions():
    packages = ('torch', 'transformers', 'datasets', 'playwright', 'mini-racer')
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions['python'] = '.'.join(str(x) for x in sys.version_info[:3])
    versions['node'] = subprocess.run(['node', '--version'], check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    return versions


def load_general_panel(revision=None):
    from huggingface_hub import HfApi
    from datasets import load_dataset
    revision = revision or HfApi().dataset_info(GENERAL_DATASET).sha
    _commit(revision, 'General coding dataset revision')
    rows = list(load_dataset(GENERAL_DATASET, 'js', split='test', revision=revision))
    if not rows: raise RuntimeError('General coding test split is empty.')
    return rows, revision


def prepare_protocol(cfg, output, train_rows, dev_rows, test_rows, candidate,
                     general_rows=None, general_revision=None, store=None):
    """Freeze exact tasks before any candidate outputs. Return the protocol.

    candidate requires repo_id, immutable revision, local folder and the complete
    verified inference-file inventory. The candidate upload happens before this
    benchmark; later card-only commits may reuse byte-identical inference files.
    """
    cfg = {**DEFAULTS, **dict(cfg)}; output = Path(output).resolve(); root = output / 'v6_benchmarks'
    train_rows, dev_rows, test_rows = list(train_rows), list(dev_rows), list(test_rows)
    split = validate_partitions(train_rows, dev_rows, test_rows)
    if candidate.get('repo_id') != MODEL_ID: raise ValueError('Wrong candidate model repository.')
    _commit(candidate.get('revision'), 'Candidate model revision')
    storage_identity = candidate_storage_identity(candidate)
    if not candidate.get('files'): raise ValueError('Candidate requires verified native inference files.')
    from v6_full_training import validate_files
    validate_files(candidate['folder'], candidate['files'])
    inventory_hash = digest(candidate['files'])
    if candidate.get('inference_artifact_sha256', inventory_hash) != inventory_hash:
        raise ValueError('Candidate inference inventory digest mismatch.')
    prior = _read(root / 'protocol.json')
    if prior:
        if (prior['candidate']['revision'] != candidate['revision'] or
                prior['candidate']['inference_artifact_sha256'] != inventory_hash or prior['split_integrity'] != split or
                prior['settings'] != {key: cfg[key] for key in DEFAULTS}):
            raise ValueError('Resume changed the candidate, protocol settings, or held-out split. Use a new output directory.')
        if {key: prior['candidate'].get(key) for key in storage_identity} != storage_identity:
            raise ValueError('Resume changed the candidate publication provider or immutable Drive identity.')
        if prior['candidate'].get('storage_backend', 'huggingface') != candidate.get('storage_backend', 'huggingface'):
            raise ValueError('Resume changed the candidate publication provider.')
        if general_revision is not None and prior['general_dataset']['revision'] != general_revision:
            raise ValueError('Resume changed the general coding dataset revision.')
        if general_rows is not None:
            supplied = sorted([dict(row) for row in general_rows], key=lambda row: row['task_id'])
            expected = prior['general_tasks']
            for got, wanted in zip(supplied, expected):
                if any(got.get(key) != value for key, value in wanted.items()):
                    raise ValueError('Resume changed a general coding test, prompt, or canonical solution.')
            if len(supplied) != len(expected): raise ValueError('Resume changed general coding panel coverage.')
        _verify_protocol(prior)
        return prior
    if general_rows is None: general_rows, general_revision = load_general_panel(general_revision)
    _commit(general_revision, 'General dataset revision')
    general = []
    for row in general_rows:
        required = ('task_id', 'prompt', 'declaration', 'canonical_solution', 'test')
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError('General coding row lacks a canonical prompt, declaration, solution, or test.')
        general.append({key: row[key] for key in required} | {'instruction': row.get('instruction'), 'entry_point': row.get('entry_point')})
    if len({row['task_id'] for row in general}) != len(general): raise ValueError('Duplicate general coding task IDs.')
    if len(general) != 164: raise ValueError('The comprehensive JavaScript retention panel must contain all 164 HumanEvalPack test tasks.')
    seeds = cfg['benchmark_seeds']
    if not isinstance(seeds, list) or not seeds or len(seeds) != len(set(seeds)) or any(type(x) is not int for x in seeds):
        raise ValueError('Benchmark seeds must be a nonempty fixed unique integer list.')
    import v5_student as legacy
    tasks = []
    for row in test_rows:
        item = copy.deepcopy(row); item['prompt_messages'] = legacy.canonical_messages(row, False)
        if not isinstance(item.get('prompt_text'), str): raise ValueError('Every held-out task needs its original prompt text.')
        tasks.append(item)
    tasks.sort(key=lambda x: x['task_id']); general.sort(key=lambda x: x['task_id'])
    settings = {key: cfg[key] for key in DEFAULTS}
    for key in ('benchmark_max_new_tokens', 'benchmark_general_max_new_tokens', 'benchmark_bootstrap_samples'):
        if type(settings[key]) is not int or settings[key] <= 0: raise ValueError('Invalid ' + key)
    if cfg['enable_thinking'] is not True or cfg['max_seq_length'] != 262144:
        raise ValueError('Preserve the reasoning and complete context contract.')
    from v5_generation import DIRECT_PROFILE
    sampling = replace(DIRECT_PROFILE, name='v6_matched_base_candidate', temperature=.6, top_p=.9, top_k=20).to_dict()
    sources = {name: file_digest(Path(__file__).parent / name) for name in (
        'v6_benchmark_suite.py', 'v5_generation.py', 'v5_renderer.py', 'v5_judge.py',
        'v5_gradient_evaluation.py', 'v5_student.py', 'v4_training.py', 'v5_export.py',
        'v6_full_training.py', 'v5_native_kernels.py', 'v6_javascript_support.py')}
    if storage_identity:
        sources['v6_drive_release.py'] = file_digest(Path(__file__).parent / 'v6_drive_release.py')
    from v6_javascript_support import DEPENDENCY
    payload = {'schema': PROTOCOL_SCHEMA, 'candidate': {'repo_id': MODEL_ID, 'revision': candidate['revision'],
            'inference_artifact_sha256': inventory_hash, 'files': candidate['files'], **storage_identity},
        'base': {'repo_id': BASE_ID, 'revision': BASE_REVISION}, 'split_integrity': split,
        'required_suites': list(SUITES), 'settings': settings, 'sampling': sampling,
        'software_versions': software_versions(), 'source_hashes': sources, 'threejs_tasks': tasks, 'general_tasks': general,
        'javascript_dependencies': [DEPENDENCY],
        'general_dataset': {'repo_id': GENERAL_DATASET, 'revision': general_revision, 'config': 'js', 'split': 'test'},
        'task_manifest_sha256': digest({'threejs': tasks, 'general': general}),
        'renderer': {'width': 640, 'height': 480, 'frames': 3, 'settle_ms': 1500,
                     'actions': ['initial_canvas', 'pointer_drag', 'pointer_drag_and_wheel']},
        'judge': {'model_id': 'Qwen/Qwen3.8-27B', 'revision': '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0',
                  'precision': cfg.get('judge_precision', 'nf4'), 'counterbalanced_positions': 2,
                  'grading_policy': copy.deepcopy(cfg.get('grading_policy')),
                  'rubric_bound_scope': 'items per call; complete source ledger is paged when grading_policy is set'},
        'design': {'test_used_for_checkpoint_selection': False, 'rubrics_frozen_before_outputs': True,
            'repair_attempts_per_output': 0, 'generations_per_task': len(seeds), 'same_policy_budgets': True,
            'unknowns_imputed_as_zero': False, 'official_leaderboard_score_claimed': False,
            'original_gradient_study': 'Separate retained protocol; this suite does not replace it.'}}
    payload['protocol_sha256'] = digest(payload)
    paths = _write(root / 'protocol.json', payload)
    _persist(store, output, paths, 'V6 benchmark protocol and exact held-out cohorts frozen')
    return payload


def _verify_protocol(protocol):
    if protocol.get('schema') != PROTOCOL_SCHEMA: raise ValueError('Wrong benchmark protocol schema.')
    if digest({key: value for key, value in protocol.items() if key != 'protocol_sha256'}) != protocol.get('protocol_sha256'):
        raise ValueError('Frozen benchmark protocol changed.')
    if protocol.get('software_versions') != software_versions():
        raise RuntimeError('Benchmark dependency versions changed; do not mix execution environments.')
    for name, sha in protocol['source_hashes'].items():
        if file_digest(Path(__file__).parent / name) != sha: raise RuntimeError('Benchmark implementation changed: ' + name)
    return protocol['protocol_sha256']


def _record_path(root, category, *identity):
    return Path(root) / category / (digest(list(identity)) + '.json')


def _save_record(path, value, store, output, message):
    files = _write(path, value); _persist(store, output, files, message); return value


def _base_record(protocol, **values):
    return {'schema': SCHEMA, 'protocol_sha256': protocol['protocol_sha256'], **values}


def freeze_rubrics(cfg, output, protocol, store=None):
    sha = _verify_protocol(protocol); output = Path(output); root = output / 'v6_benchmarks'
    if any((root / 'generations').glob('*.json')):
        for task in protocol['threejs_tasks']:
            value = _read(_record_path(root, 'rubrics', task['task_id']), sha)
            if not value or value.get('valid') is not True: raise RuntimeError('Cannot create or repair rubrics after policy outputs exist.')
        return
    from v5_gradient_evaluation import _rubric_call
    from v5_judge import ExternalVisualJudge
    judge = None
    try:
        for task in protocol['threejs_tasks']:
            path = _record_path(root, 'rubrics', task['task_id']); value = _read(path, sha)
            if value:
                if value.get('valid') is not True: raise RuntimeError('Frozen task rubric is invalid: ' + task['task_id'])
                continue
            if judge is None:
                judge = ExternalVisualJudge(cfg, root / 'judge_rubrics'); judge.initialize()
            folder = root / 'rubric_evidence' / digest(task['task_id'])
            result = _rubric_call(judge, task, folder, sha, protocol['settings']['benchmark_rubric_max_items'])
            value = _base_record(protocol, **result)
            files = _write(path, value) + [p for p in folder.rglob('*') if p.is_file()]
            _persist(store, output, files, 'V6 task-only rubric ' + task['task_id'])
            if value.get('valid') is not True: raise RuntimeError('Task-only rubric failed validation; no policy outputs were generated.')
    finally:
        if judge is not None: judge.close()


def _general_messages(task):
    return [{'role': 'system', 'content': 'Implement the requested JavaScript function. Return only a complete JavaScript implementation, including the function declaration. Use standard JavaScript. The only available package is require("js-md5") when needed. Do not include tests, other imports, Markdown, or browser APIs.'},
        {'role': 'user', 'content': task['prompt']}]


def generate_policy(cfg, output, protocol, policy, candidate_folder=None, store=None):
    sha = _verify_protocol(protocol); output = Path(output); root = output / 'v6_benchmarks'
    if policy not in ('base', 'candidate'): raise ValueError('Policy must be base or candidate.')
    for task in protocol['threejs_tasks']:
        rubric = _read(_record_path(root, 'rubrics', task['task_id']), sha)
        if not rubric or not rubric.get('valid'): raise RuntimeError('Freeze every task rubric before generation.')
    import v5_student as legacy
    from v5_export import _load_base_native, _load_full_local, _release_memory
    from v5_generation import SceneGenerator, SamplingProfile
    from v6_full_training import validate_files
    settings = protocol['settings']; cfg = {**cfg, **settings}; model = processor = tokenizer = torch = None
    identity = protocol[policy]
    if policy == 'candidate':
        if not candidate_folder: raise ValueError('Candidate local checkpoint folder is required.')
        validate_files(candidate_folder, identity['files'])
    tasks = [('threejs', row) for row in protocol['threejs_tasks']] + [('javascript', row) for row in protocol['general_tasks']]
    pending = [(kind, task, seed) for kind, task in tasks for seed in settings['benchmark_seeds']
               if _read(_record_path(root, 'generations', policy, kind, task['task_id'], seed), sha) is None]
    loss_pending = [task for task in protocol['threejs_tasks']
                    if _read(_record_path(root, 'loss', policy, task['task_id']), sha) is None]
    if not pending and not loss_pending: return
    try:
        loaded = _load_base_native(cfg) if policy == 'base' else _load_full_local(cfg, candidate_folder)
        model, processor, tokenizer, torch = loaded[:4]
        runtime = {'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
            'cuda': str(torch.version.cuda), 'transformers': importlib.metadata.version('transformers'),
            'precision': 'bfloat16', 'attention_implementation': 'sdpa', 'uses_peft': False}
        generation_cfg = {**cfg, 'model_id': identity['repo_id'], 'checkpoint_id': identity['revision'],
            'max_new_tokens': settings['benchmark_max_new_tokens'], 'generation_progress': True,
            'chunk_size': 0, 'max_generation_seconds': max(settings['benchmark_max_generation_seconds'], settings['benchmark_general_max_generation_seconds'])}
        generator = SceneGenerator(model, tokenizer, generation_cfg, torch_module=torch,
            provenance_provider=lambda: {'model_id': identity['repo_id'], 'revision': identity['revision'],
                'inference_artifact_sha256': identity.get('inference_artifact_sha256'),
                **({'storage_backend': identity['storage_backend'], 'revision_kind': identity['revision_kind']}
                    if identity.get('storage_backend') == 'google_drive' else {}),
                'protocol_sha256': sha, 'uses_peft': False})
        for kind, task, seed in pending:
            tokens = settings['benchmark_max_new_tokens' if kind == 'threejs' else 'benchmark_general_max_new_tokens']
            seconds = settings['benchmark_max_generation_seconds' if kind == 'threejs' else 'benchmark_general_max_generation_seconds']
            messages = task['prompt_messages'] if kind == 'threejs' else _general_messages(task)
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            record = generator.generate(messages, seed=seed, mode='direct', profile=SamplingProfile(**protocol['sampling']),
                candidate_id=digest([policy, kind, task['task_id'], seed]), max_new_tokens=tokens, max_seconds=seconds)
            torch.cuda.synchronize()
            value = _base_record(protocol, policy=policy, task_kind=kind, task_id=task['task_id'], seed=seed,
                model=identity, runtime=runtime, generation=record,
                peak_allocated_gpu_bytes=int(torch.cuda.max_memory_allocated(0)),
                peak_reserved_gpu_bytes=int(torch.cuda.max_memory_reserved(0)))
            _save_record(_record_path(root, 'generations', policy, kind, task['task_id'], seed), value, store, output,
                'V6 benchmark generation ' + policy + ' ' + task['task_id'] + ' seed=' + str(seed))
        from v4_training import ChunkedPolicyLogprobs
        engine = ChunkedPolicyLogprobs({'model': model}, int(settings['head_chunk_tokens']))
        examples, rejected = legacy.encode_rows(protocol['threejs_tasks'], tokenizer, {**cfg, 'max_training_sequence_tokens': 262144})
        if rejected or len(examples) != len(protocol['threejs_tasks']):
            raise RuntimeError('Complete held-out NLL cannot silently omit or truncate reference targets.')
        parity = engine.verify_native(examples[0])
        _save_record(root / ('likelihood_runtime_' + policy + '.json'),
            _base_record(protocol, policy=policy, model=identity, native_parity=parity), store, output,
            'V6 native/chunked likelihood parity ' + policy)
        by_id = {x['task_id']: x for x in examples}
        with torch.no_grad():
            for task in loss_pending:
                started = time.monotonic(); example = by_id[task['task_id']]
                logps = engine.for_labels(example, False)
                value = _base_record(protocol, policy=policy, task_id=task['task_id'], model=identity,
                    nll_sum=float(-logps.sum().item()), tokens=int(logps.numel()),
                    elapsed_seconds=time.monotonic()-started, truncated=False)
                del logps
                if not _numeric(value['nll_sum']) or value['tokens'] != example['supervised_token_count']:
                    raise RuntimeError('Invalid or incomplete held-out token likelihood.')
                _save_record(_record_path(root, 'loss', policy, task['task_id']), value, store, output, 'V6 complete held-out NLL ' + policy + ' ' + task['task_id'])
    finally:
        if model is not None: _release_memory(torch, model)
        del model, processor, tokenizer


class _Scripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False); self.scripts = []; self.current = None; self.external = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() != 'script': return
        attrs = dict(attrs); kind = attrs.get('type', '').lower()
        if attrs.get('src'): self.external.append(attrs['src']); return
        if kind in ('importmap', 'application/json', 'application/ld+json'): return
        if kind not in ('', 'module', 'text/javascript', 'application/javascript'): return
        self.current = {'module': kind == 'module', 'code': ''}
    def handle_data(self, data):
        if self.current is not None: self.current['code'] += data
    def handle_endtag(self, tag):
        if tag.lower() == 'script' and self.current is not None:
            self.scripts.append(self.current); self.current = None


def compile_html(html):
    parser = _Scripts(); parser.feed(html or '')
    results = []
    with tempfile.TemporaryDirectory(prefix='v6_js_parse_') as directory:
        for index, script in enumerate(parser.scripts):
            path = Path(directory) / (str(index) + ('.mjs' if script['module'] else '.cjs'))
            path.write_text(script['code'])
            result = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True, timeout=30)
            results.append({'script': index, 'valid': result.returncode == 0, 'stderr': result.stderr[-6000:]})
    return {'valid': bool(results) and all(x['valid'] for x in results), 'scripts': results,
        'inline_script_count': len(results), 'external_scripts': parser.external,
        'scope': 'Node syntax-only parse of inline JavaScript; modules/dependencies are exercised by the browser renderer.'}


def extract_javascript(raw, task):
    raw = re.sub(r'^.*?</think>', '', raw or '', flags=re.S).strip()
    blocks = re.findall(r'```(?:javascript|js)?\s*\n(.*?)```', raw, re.S | re.I)
    code = blocks[-1].strip() if blocks else raw
    # The declared contract asks for a whole function. Do not try multiple
    # reparsed candidates or append a hidden repair to improve pass rates.
    return code


def execute_javascript(code, test, *, timeout_seconds=5, memory_bytes=256*1024*1024):
    from py_mini_racer import MiniRacer
    from v6_javascript_support import javascript_prelude, DEPENDENCY
    calls = test.count('console.assert(')
    if calls < 1: raise RuntimeError('Unsupported retention test: no console.assert calls to audit.')
    ident = '__v6_assert_' + hashlib.sha256(test.encode()).hexdigest()[:24]
    counter = ident + '_count'; failure = ident + '_failed'
    rewritten = test.replace('console.assert(', ident + '(')
    harness = f'''(() => {{
let {counter}=0, {failure}=0;
const {ident} = (value) => {{ {counter}++; if (!value) {{ {failure}++; throw new Error("assertion_failed"); }} }};
const console = Object.freeze({{log:()=>{{}},error:()=>{{}},warn:()=>{{}},assert:{ident}}});
{code}
{rewritten}
return JSON.stringify({{assertions:{counter},failed:{failure}}});
}})()'''
    started = time.monotonic()
    harness = javascript_prelude() + harness
    try:
        with MiniRacer() as context:
            result = context.eval(harness, timeout_sec=timeout_seconds, max_memory=memory_bytes)
            result = json.loads(result)
        if result.get('assertions', 0) < 1: return {'valid': False, 'passed': False, 'reason': 'no_assertions_executed', 'elapsed_seconds': time.monotonic()-started}
        return {'valid': True, 'passed': result['failed'] == 0, 'assertions': result['assertions'],
            'elapsed_seconds': time.monotonic()-started, 'harness_sha256': digest({'code': code, 'test': rewritten, 'dependencies': [DEPENDENCY]})}
    except Exception as exc:
        name = type(exc).__name__
        if name not in {'JSTimeoutException', 'JSParseException', 'JSEvalException', 'JSOOMException'}:
            raise
        return {'valid': True, 'passed': False, 'reason': name, 'error': str(exc)[-4000:],
            'elapsed_seconds': time.monotonic()-started, 'harness_sha256': digest({'code': code, 'test': rewritten, 'dependencies': [DEPENDENCY]})}


def evaluate_execution(cfg, output, protocol, store=None):
    sha = _verify_protocol(protocol); output = Path(output); root = output / 'v6_benchmarks'; settings = protocol['settings']
    from v5_campaign import renderer, render_checked
    engine = renderer(cfg, root / 'renders')
    health = asyncio.run(engine.preflight())
    if health.get('valid') is not True: raise RuntimeError('Independent renderer canaries failed; this is an infrastructure error.')
    _save_record(root / 'renderer_health.json', _base_record(protocol, **health), store, output, 'V6 renderer canaries verified')
    for task in protocol['general_tasks']:
        path = _record_path(root, 'general_controls', task['task_id']); record = _read(path, sha)
        if record is None:
            control = execute_javascript(task['declaration'] + task['canonical_solution'], task['test'],
                timeout_seconds=settings['benchmark_js_timeout_seconds'], memory_bytes=settings['benchmark_js_memory_bytes'])
            record = _base_record(protocol, task_id=task['task_id'], canonical_solution_sha256=digest(task['canonical_solution']),
                test_sha256=digest(task['test']), result=control)
            _save_record(path, record, store, output, 'V6 canonical JavaScript control ' + task['task_id'])
        if record['result'].get('passed') is not True:
            raise RuntimeError('Canonical solution failed the frozen V8 harness: ' + task['task_id'])
    for kind, tasks in (('threejs', protocol['threejs_tasks']), ('javascript', protocol['general_tasks'])):
        for task in tasks:
            for seed in settings['benchmark_seeds']:
                for policy in ('base', 'candidate'):
                    path = _record_path(root, 'execution', policy, kind, task['task_id'], seed)
                    if _read(path, sha) is not None: continue
                    gen = _read(_record_path(root, 'generations', policy, kind, task['task_id'], seed), sha)
                    if gen is None: raise RuntimeError('Execution requires the exact frozen generation.')
                    g = gen['generation']; record = _base_record(protocol, policy=policy, task_kind=kind, task_id=task['task_id'], seed=seed,
                        generation_sha256=digest(gen))
                    files = []
                    if kind == 'threejs':
                        html = g.get('html_code', g.get('html', '')); record['compilation'] = compile_html(html)
                        if not g.get('complete_html'):
                            record['render'] = {'success': False, 'status': 'model_output_incomplete', 'failure_scope': 'model',
                                'frame_paths': [], 'reason': 'No complete HTML document in this one generation.'}
                        else:
                            record['render'] = render_checked(engine, html, digest([policy, task['task_id'], seed]))
                            if record['render'].get('failure_scope') == 'infrastructure': raise RuntimeError('Renderer infrastructure failure requires reconciliation.')
                            for attempt in record['render'].get('attempts', [record['render']]):
                                if attempt.get('html_path'):
                                    folder = Path(attempt['html_path']).parent; files.extend(p for p in folder.rglob('*') if p.is_file())
                    else:
                        code = extract_javascript(g.get('raw_response', g.get('response', '')), task)
                        record['code'] = code
                        record['result'] = execute_javascript(code, task['test'], timeout_seconds=settings['benchmark_js_timeout_seconds'], memory_bytes=settings['benchmark_js_memory_bytes'])
                    files += _write(path, record); _persist(store, output, files, 'V6 benchmark execution ' + policy + ' ' + task['task_id'])


def _calibrate_judge(cfg, root, protocol, judge):
    from PIL import Image
    from v5_campaign import renderer, render_checked, CALIBRATION_HTML
    from v5_gradient_evaluation import _pair_call, aggregate_positions
    folder = root / 'judge_calibration'; folder.mkdir(parents=True, exist_ok=True); engine = renderer(cfg, folder / 'renders')
    if not asyncio.run(engine.preflight()).get('valid'): raise RuntimeError('Visual calibration renderer failed.')
    rendered = render_checked(engine, CALIBRATION_HTML, 'controlled_scene')
    if not rendered.get('success') or len(rendered.get('frame_paths', [])) != 3: raise RuntimeError('Visual control scene incomplete.')
    blank = folder / 'blank.png'; Image.new('RGB', (640, 480), (219,234,254)).save(blank)
    task = {'task_id':'v6_calibration', 'prompt_text':'Show one clearly visible solid red cube resting on a flat light gray floor. Use a three-quarter camera view and clear lighting.', 'expected_objects':['red cube','floor'], 'level':1, 'prompt_messages':[]}
    rubric = {'items':[{'id':'R1','source_quote':'solid red cube','criterion':'A clearly visible solid red cube is present.','evidence_kind':'visual'},
        {'id':'R2','source_quote':'flat light gray floor','criterion':'The cube rests on a visible flat light gray floor.','evidence_kind':'visual'}], 'coverage_note':'Fixed positive/negative controls.'}
    warmup = judge.warmup(task, rendered['frame_paths'], [str(blank)], folder / 'warmup', include_preview_batches=False)
    scale = judge.calibrate(task, rendered['frame_paths'], [str(blank)], folder / 'five_axis', good_render=rendered)
    identical = {}; contrast = {}
    for orientation in (0,1):
        identical[orientation] = _pair_call(judge, task, rubric, rendered['frame_paths'], rendered['frame_paths'],
            folder / ('identical_' + str(orientation)), contract_hash=protocol['protocol_sha256'], orientation=orientation, pair_key='identical')
        a,b = ([str(blank)]*3, rendered['frame_paths']) if orientation==0 else (rendered['frame_paths'], [str(blank)]*3)
        contrast[orientation] = _pair_call(judge, task, rubric, a,b, folder / ('contrast_'+str(orientation)),
            contract_hash=protocol['protocol_sha256'], orientation=orientation, pair_key='known_blank_vs_scene')
    confidence = protocol['settings']['benchmark_judge_minimum_confidence']
    tie = aggregate_positions(identical, confidence); separate = aggregate_positions(contrast, confidence)
    passed = bool(scale.get('passed') and tie.get('valid') and tie.get('preference')=='tie' and separate.get('valid') and separate.get('preference')=='candidate')
    return _base_record(protocol, passed=passed, warmup=warmup, five_axis=scale, identical=tie, contrast=separate,
        judge_fingerprint=judge.fingerprint, directions={'identical':identical,'contrast':contrast})


def evaluate_visual(cfg, output, protocol, store=None):
    sha = _verify_protocol(protocol); output=Path(output); root=output/'v6_benchmarks'; settings=protocol['settings']
    complete_paths = [_record_path(root, 'visual', policy, task['task_id'], seed)
        for task in protocol['threejs_tasks'] for seed in settings['benchmark_seeds'] for policy in ('base', 'candidate')]
    complete_paths += [_record_path(root, 'pairs', task['task_id'], seed)
        for task in protocol['threejs_tasks'] for seed in settings['benchmark_seeds']]
    calibration = _read(root/'visual_calibration.json', sha)
    if calibration and calibration.get('passed') and all(_read(path, sha) is not None for path in complete_paths): return
    from v5_judge import ExternalVisualJudge
    from v5_gradient_evaluation import _pair_call, aggregate_positions
    judge = ExternalVisualJudge(cfg, root/'judge_visual'); judge.initialize()
    try:
        calibration = _calibrate_judge(cfg, root, protocol, judge)
        files = _write(root/'visual_calibration.json', calibration) + [p for p in (root/'judge_calibration').rglob('*') if p.is_file()]
        _persist(store, output, files, 'V6 independent judge calibration')
        if not calibration['passed']: raise RuntimeError('Independent visual judge controls failed.')
        for task in protocol['threejs_tasks']:
            rubric = _read(_record_path(root,'rubrics',task['task_id']),sha)['value']
            for seed in settings['benchmark_seeds']:
                executions = {p:_read(_record_path(root,'execution',p,'threejs',task['task_id'],seed),sha) for p in ('base','candidate')}
                if any(x is None for x in executions.values()): raise RuntimeError('Visual grading requires both generation/execution records.')
                for policy, execution in executions.items():
                    path = _record_path(root,'visual',policy,task['task_id'],seed)
                    if _read(path,sha) is not None: continue
                    render = execution['render']; folder=root/'visual_evidence'/digest([policy,task['task_id'],seed])
                    if render.get('success'):
                        score = judge.score({k:task.get(k) for k in ('task_id','prompt_text','expected_objects','level')},
                            render['frame_paths'],folder,evidence_kind='executed',render=render)
                    else: score={'valid':False,'status':'not_eligible','reason':'render_failed','quality_100':None,'confidence':None}
                    record=_base_record(protocol,policy=policy,task_id=task['task_id'],seed=seed,
                        execution_sha256=digest(execution),score=score)
                    files=_write(path,record)+[p for p in folder.rglob('*') if p.is_file()]
                    _persist(store,output,files,'V6 independent visual score '+policy+' '+task['task_id'])
                path=_record_path(root,'pairs',task['task_id'],seed)
                if _read(path,sha) is not None: continue
                record=_base_record(protocol,task_id=task['task_id'],seed=seed,rubric_sha256=digest(rubric),directions={})
                if all(x['render'].get('success') for x in executions.values()):
                    frames={p:x['render']['frame_paths'] for p,x in executions.items()}; directions={}
                    folder=root/'pair_evidence'/digest([task['task_id'],seed])
                    for orientation in (0,1):
                        a,b=(frames['base'],frames['candidate']) if orientation==0 else (frames['candidate'],frames['base'])
                        directions[orientation]=_pair_call(judge,task,rubric,a,b,folder/str(orientation),
                            contract_hash=sha,orientation=orientation,pair_key=digest([task['task_id'],seed]))
                    record['directions']=directions; record['result']=aggregate_positions(directions,settings['benchmark_judge_minimum_confidence'])
                    files=[p for p in folder.rglob('*') if p.is_file()]
                else: record['result']={'valid':False,'status':'not_eligible','reason':'one_or_both_renders_failed','preference':None}; files=[]
                files+=_write(path,record); _persist(store,output,files,'V6 counterbalanced visual pair '+task['task_id'])
    finally: judge.close()


def wilson(successes, n, z=1.959963984540054):
    if not n: return None
    p=successes/n; denominator=1+z*z/n; center=(p+z*z/(2*n))/denominator
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [max(0.,center-radius),min(1.,center+radius)]


def cluster_mean(records):
    groups={}
    for task,value in records:
        if _numeric(value): groups.setdefault(task,[]).append(float(value))
    return {key:statistics.mean(value) for key,value in groups.items()}


def paired_metric(records, *, bootstrap=2000, seed=3407):
    """records=(task_id, base, candidate); seeds are averaged within task."""
    usable=[(task,float(a),float(b)) for task,a,b in records if _numeric(a) and _numeric(b)]
    a=cluster_mean([(task,x) for task,x,y in usable]); b=cluster_mean([(task,y) for task,x,y in usable])
    keys=sorted(set(a)&set(b))
    if not keys: return {'base':None,'candidate':None,'delta':None,'n':0,'observations':0,'delta_ci95':None}
    delta=[b[k]-a[k] for k in keys]; rng=random.Random(seed)
    if type(bootstrap) is not int or bootstrap < 100: raise ValueError('At least 100 task-bootstrap samples are required.')
    estimates=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(bootstrap))
    return {'base':statistics.mean(a[k] for k in keys),'candidate':statistics.mean(b[k] for k in keys),
        'delta':statistics.mean(delta),'n':len(keys),'observations':len(usable),
        'delta_ci95':[estimates[int(.025*(bootstrap-1))],estimates[int(.975*(bootstrap-1))]],
        'interval_method':'paired bootstrap clustered by task; within-task seeds averaged'}


def _binary(records, **kwargs):
    records=list(records)
    usable=[(task,float(a),float(b)) for task,a,b in records if type(a) is bool and type(b) is bool]
    metric=paired_metric(usable,**kwargs)
    for policy,index in (('base',1),('candidate',2)):
        values=[row[index] for row in records if type(row[index]) is bool]
        metric[policy+'_successes']=sum(values); metric[policy+'_trials']=len(values)
        metric[policy+'_wilson_ci95']=wilson(sum(values),len(values))
    metric['wilson_scope']='Descriptive trial-level interval; paired task-cluster bootstrap handles repeated-seed dependence.'
    return metric


def aggregate_results(output, protocol, store=None):
    sha=_verify_protocol(protocol); output=Path(output); root=output/'v6_benchmarks'; settings=protocol['settings']
    seeds=settings['benchmark_seeds']; options={'bootstrap':settings['benchmark_bootstrap_samples'],'seed':seeds[0]}
    metrics={}; binary={k:[] for k in ('complete_html','javascript_syntax','render_success','runtime_error_free')}
    numerical={k:[] for k in ('latency_seconds','tokens_per_second','completion_tokens','peak_allocated_gpu_gib')}
    quality=[]; adherence=[]; pairs=[]; eligible_pairs=valid_pairs=eligible_scores=valid_scores=0; evidence=[]; strata={}
    other_axes={axis:[] for axis in ('geometry','spatial_coherence','materials_lighting','composition')}
    domain_strata={}; voxel_strata={}; stop_reasons={p:{} for p in ('base','candidate')}
    def read(category,*identity):
        path=_record_path(root,category,*identity); value=_read(path,sha)
        if value is None: raise RuntimeError('Benchmark observations remain incomplete: '+category+' '+str(identity))
        evidence.append({'path':path.relative_to(output).as_posix(),'sha256':file_digest(path)})
        return value
    for task in protocol['threejs_tasks']:
        rubric=read('rubrics',task['task_id'])
        if rubric.get('valid') is not True: raise RuntimeError('Missing frozen task-only rubric.')
        strata_refs=[]
        for table, key in ((strata,str(task.get('level','unknown'))),(domain_strata,str(task.get('domain','unknown'))),(voxel_strata,str(task.get('voxel','unknown')))):
            table.setdefault(key,{'tasks':0,'base_renders':0,'candidate_renders':0,'trials_per_policy':0}); table[key]['tasks']+=1; strata_refs.append(table[key])
        for seed in seeds:
            gens={p:read('generations',p,'threejs',task['task_id'],seed) for p in ('base','candidate')}
            executions={p:read('execution',p,'threejs',task['task_id'],seed) for p in ('base','candidate')}
            scores={p:read('visual',p,task['task_id'],seed)['score'] for p in ('base','candidate')}
            values={}
            for p in ('base','candidate'):
                gen=gens[p]['generation']; ex=executions[p]; render=ex['render']; score=scores[p]
                ok=bool(render.get('success'))
                for stratum in strata_refs: stratum[p+'_renders']+=int(ok)
                stop=str(gen.get('stop_reason','unknown')); stop_reasons[p][stop]=stop_reasons[p].get(stop,0)+1
                score_ok=bool(ok and score.get('valid') is True and _numeric(score.get('confidence')) and score['confidence']>=settings['benchmark_judge_minimum_confidence'])
                eligible_scores+=int(ok); valid_scores+=int(score_ok)
                axes=score.get('axes', {})
                values[p]={'complete_html':bool(gen.get('complete_html')),'javascript_syntax':bool(ex['compilation']['valid']),
                    'render_success':ok,'runtime_error_free':bool(ok and not render.get('page_errors') and not render.get('console_errors')),
                    'latency_seconds':gen.get('elapsed_seconds'),'tokens_per_second':gen.get('tokens_per_second'),
                    'completion_tokens':gen.get('completion_tokens'),'peak_allocated_gpu_gib':gens[p]['peak_allocated_gpu_bytes']/2**30,
                    'quality':score.get('quality_100') if score_ok else None,
                    'adherence':axes.get('prompt_adherence',score.get('prompt_adherence')) if score_ok and isinstance(axes,dict) else None,
                    **{axis:axes.get(axis) if score_ok and isinstance(axes,dict) else None for axis in other_axes}}
            for stratum in strata_refs: stratum['trials_per_policy']+=1
            for key in binary: binary[key].append((task['task_id'],values['base'][key],values['candidate'][key]))
            for key in numerical:
                comparable = key == 'completion_tokens' or gens['base']['runtime'] == gens['candidate']['runtime']
                numerical[key].append((task['task_id'], values['base'][key] if comparable else None, values['candidate'][key] if comparable else None))
            quality.append((task['task_id'],values['base']['quality'],values['candidate']['quality']))
            adherence.append((task['task_id'],values['base']['adherence'],values['candidate']['adherence']))
            for axis in other_axes: other_axes[axis].append((task['task_id'],values['base'][axis],values['candidate'][axis]))
            pair=read('pairs',task['task_id'],seed); eligible=all(executions[p]['render'].get('success') for p in ('base','candidate'))
            eligible_pairs+=int(eligible); valid_pairs+=int(pair['result'].get('valid') is True)
            pref=pair['result'].get('preference')
            if pair['result'].get('valid'): pairs.append((task['task_id'], {'reference':0.,'tie':.5,'candidate':1.}[pref]))
    metrics.update({key:_binary(rows,**options) for key,rows in binary.items()}); metrics.update({key:paired_metric(rows,**options) for key,rows in numerical.items()})
    losses=[]; loss_totals={p:{'nll_sum':0.,'tokens':0} for p in ('base','candidate')}
    for task in protocol['threejs_tasks']:
        both={p:read('loss',p,task['task_id']) for p in ('base','candidate')}
        if both['base']['tokens']!=both['candidate']['tokens']: raise RuntimeError('Base/candidate held-out token coverage differs.')
        if any(type(x.get('tokens')) is not int or x['tokens'] <= 0 or not _numeric(x.get('nll_sum')) for x in both.values()):
            raise RuntimeError('Invalid held-out likelihood totals.')
        for policy, value in both.items():
            loss_totals[policy]['nll_sum'] += value['nll_sum']; loss_totals[policy]['tokens'] += value['tokens']
        losses.append((task['task_id'],both['base']['nll_sum']/both['base']['tokens'],both['candidate']['nll_sum']/both['candidate']['tokens']))
    metrics['heldout_example_mean_nll']=paired_metric(losses,**options)
    token_nll={p:t['nll_sum']/t['tokens'] for p,t in loss_totals.items()}
    metrics['heldout_token_weighted_nll']={**token_nll,'delta':token_nll['candidate']-token_nll['base'],
        'n':len(losses),'tokens':loss_totals['base']['tokens'],'delta_ci95':None,
        'interpretation':'Pooled complete reference tokens; example-mean paired interval is reported separately.'}
    ppl={p:math.exp(v) if v<700 else None for p,v in token_nll.items()}
    metrics['heldout_token_weighted_perplexity']={**ppl,'delta':ppl['candidate']-ppl['base'] if all(_numeric(v) for v in ppl.values()) else None,
        'n':len(losses),'tokens':loss_totals['base']['tokens'],'delta_ci95':None}
    general=[]
    for task in protocol['general_tasks']:
        if read('general_controls',task['task_id'])['result'].get('passed') is not True: raise RuntimeError('Missing passing canonical control.')
        for seed in seeds:
            records={p:read('execution',p,'javascript',task['task_id'],seed) for p in ('base','candidate')}
            for p in records:
                read('generations',p,'javascript',task['task_id'],seed)
                if records[p]['result'].get('valid') is not True: raise RuntimeError('Unresolved general test harness failure.')
            general.append((task['task_id'],records['base']['result']['passed'],records['candidate']['result']['passed']))
    for policy in ('base','candidate'):
        parity=_read(root/('likelihood_runtime_'+policy+'.json'),sha)
        if not parity or parity.get('native_parity',{}).get('parity',{}).get('passed') is not True:
            raise RuntimeError('Native/chunked likelihood parity is missing or failed.')
    calibration=_read(root/'visual_calibration.json',sha)
    if not calibration or calibration.get('passed') is not True: raise RuntimeError('Visual judge calibration is not verified.')
    evidence.append({'path':(root/'visual_calibration.json').relative_to(output).as_posix(),'sha256':file_digest(root/'visual_calibration.json')})
    pair_coverage=valid_pairs/eligible_pairs if eligible_pairs else 1.
    score_coverage=valid_scores/eligible_scores if eligible_scores else 1.
    visual_complete=min(pair_coverage,score_coverage)>=settings['benchmark_minimum_judge_coverage']
    preferences=cluster_mean(pairs)
    preference_metric=paired_metric([(key,.5,value) for key,value in preferences.items()],**options)
    preference_metric['interpretation']='Candidate preference with ties=0.5 among valid counterbalanced matched-render pairs; base field is the neutral 0.5 reference, not a separately observed win rate.'
    suite_evidence={
        SUITES[0]:{'metrics':metrics,'strata_by_source_complexity':strata,'strata_by_source_domain':domain_strata,'strata_by_voxel_flag':voxel_strata,'generation_stop_reasons':stop_reasons,'observations_per_policy':len(protocol['threejs_tasks'])*len(seeds)},
        SUITES[1]:{'metrics':{'quality_100':paired_metric(quality,**options),'prompt_adherence_10':paired_metric(adherence,**options),
            'candidate_preference':preference_metric,**{axis+'_10':paired_metric(values,**options) for axis,values in other_axes.items()}},'eligible_pairs':eligible_pairs,'valid_pairs':valid_pairs,
            'eligible_scores':eligible_scores,'valid_scores':valid_scores,'conditional_pair_coverage':pair_coverage,'conditional_score_coverage':score_coverage},
        SUITES[2]:{'metrics':{'single_sample_pass_rate':_binary(general,**options)},'canonical_controls_passed':len(protocol['general_tasks']),
            'dataset':protocol['general_dataset'],'harness':'isolated V8; console.assert translated to a counted throwing assertion',
            'official_leaderboard_claim':False}}
    suites={}
    for ident,details in suite_evidence.items():
        count=len(protocol['general_tasks']) if ident==SUITES[2] else len(protocol['threejs_tasks'])
        complete=(visual_complete if ident==SUITES[1] else True)
        body=_base_record(protocol,suite_id=ident,status='completed' if complete else 'incomplete',n=count,**details)
        path=root/'suites'/(ident+'.json'); _save_record(path,body,store,output,'V6 benchmark aggregate '+ident)
        suites[ident]={**body,'artifact_sha256':file_digest(path),'coverage':{'observations':1.,
            'eligible_pair_judge_coverage':pair_coverage if ident==SUITES[1] else None}}
    receipt=_base_record(protocol,status='completed' if visual_complete else 'incomplete',verified=visual_complete,
        held_out_test_verified=True,base_model_id=BASE_ID,base_model_revision=BASE_REVISION,
        candidate_repo_id=MODEL_ID,candidate_commit_sha=protocol['candidate']['revision'],
        candidate_inference_artifact_sha256=protocol['candidate']['inference_artifact_sha256'],
        candidate_artifact_matches_release_verified=False,results_commit_sha=None,
        task_manifest_sha256=protocol['task_manifest_sha256'],split_integrity=protocol['split_integrity'],
        required_suites=list(SUITES),suites=suites,evidence_files=evidence,
        full_evidence_inventory=[{'path':p.relative_to(output).as_posix(),'sha256':file_digest(p),'size_bytes':p.stat().st_size}
            for p in sorted(root.rglob('*')) if p.is_file() and p.name not in ('benchmark_receipt.json','benchmark_receipt.json.sha256')],
        currency_cost={'status':'not_priced','reason':'No billed compute receipt is inferred from generation timing.'},
        limitations=['Static views and recorded actions do not exhaust interaction or geometry.',
            'Visual quality and preference are conditional on disclosed matched-render and judge coverage.',
            'Timing/throughput/memory comparisons include only pairs with identical recorded hardware/software runtime.',
            'The general coding protocol is an adapted V8 harness, not an official leaderboard submission.',
            'Direct split/component checks do not establish absence of upstream pretraining contamination.',
            'Original gradient study remains a separately required experimental protocol.'])
    receipt['full_evidence_inventory_sha256']=digest(receipt['full_evidence_inventory'])
    if protocol['candidate'].get('storage_backend') == 'google_drive':
        receipt.update(candidate_storage_backend='google_drive',
            candidate_revision_kind=protocol['candidate']['revision_kind'],
            candidate_drive_manifest_file_id=protocol['candidate']['drive_manifest_file_id'])
    rate=settings['benchmark_hourly_cost_usd']
    if _numeric(rate) and rate>=0:
        total=sum(row[1]+row[2] for row in numerical['latency_seconds'] if _numeric(row[1]) and _numeric(row[2]))
        receipt['currency_cost']={'status':'partial_estimate','generation_only_usd':total/3600*rate,
            'hourly_rate_usd':rate,'excludes':['training','judge','loading','renderer','idle','storage'],
            'is_billed_invoice':False}
    _save_record(root/'benchmark_receipt.json',receipt,store,output,'V6 benchmark receipt '+receipt['status'])
    return receipt


def run_benchmark_suite(cfg, output, store, candidate, train_rows, dev_rows, test_rows,
                        *, general_rows=None, general_revision=None):
    """Run every phase in order; resume uses exact protocol and artifact checksums."""
    protocol=prepare_protocol(cfg,output,train_rows,dev_rows,test_rows,candidate,general_rows,general_revision,store)
    freeze_rubrics(cfg,output,protocol,store)
    generate_policy(cfg,output,protocol,'base',store=store)
    generate_policy(cfg,output,protocol,'candidate',candidate_folder=candidate['folder'],store=store)
    evaluate_execution(cfg,output,protocol,store)
    evaluate_visual(cfg,output,protocol,store)
    return aggregate_results(output,protocol,store)
