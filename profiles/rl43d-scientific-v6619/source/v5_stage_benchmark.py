"""Durable DEV benchmarks at verified SFT boundaries, separate from final test.

This observational extension never changes training selection, data, or final
release indexes. Intermediate adapters are safely merged into a fresh native
BF16 base in memory. The final standalone model evaluation stays separate.
"""
from __future__ import annotations
import copy, csv, gc, io, json, re, statistics, time, traceback
from pathlib import Path
import v5_student as student
from v5_campaign import (VerifiedArtifacts, _record_paths, _small_task, calibrate,
    paired_summary, renderer, render_checked, verify_judge_evidence, verify_render_evidence)

SCHEMA = 'rl43d-v5.1.1-stage-development-benchmark.v1'
SOURCE_MODULES = ('v5_stage_benchmark.py', 'v5_generation.py', 'v4_generation.py',
    'v5_student.py', 'v5_campaign.py', 'v5_judge.py', 'v5_renderer.py',
    'v4_render_judge.py', 'v5_export.py', 'v5_release_generation.py', 'v5_native_kernels.py')

def _relative(output, path):
    return Path(path).resolve().relative_to(Path(output).resolve()).as_posix()

def _save(store, paths, protocol_hash, value, label):
    update = {'stage_benchmarks': {'active_protocol_hash': protocol_hash,
        'protocols': {protocol_hash: value}}}
    return student.verified_receipt(store.save(paths, update, label))

def _dev_tasks(cfg, output, store):
    reader = VerifiedArtifacts(store, output)
    registered = reader.json('data/benchmark_tasks.json')
    population = reader.json('data/tasks.json')
    if not isinstance(registered, list) or not isinstance(population, list):
        raise RuntimeError('A verified preregistered panel and source population are required.')
    ids = [t.get('task_id') for t in registered]
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
        raise RuntimeError('The preregistered panel has duplicate or missing task IDs.')
    tasks = [t for t in registered if t.get('benchmark_split') == 'dev']
    if len(tasks) != int(cfg.get('dev_panel_size', 8)) or not tasks:
        raise RuntimeError('The complete fixed development panel is required; it was not silently shortened.')
    if any(t.get('source_split') != 'validation' or t.get('partition') != 'dev'
           or t.get('benchmark_split') != 'dev' for t in tasks):
        raise RuntimeError('Stage benchmarks accept only development tasks from official validation.')
    forbidden = [t for t in population if t.get('partition') == 'train'] + [
        t for t in registered if t.get('benchmark_split') == 'test']
    def keys(rows, name):
        return {str(t[name]) for t in rows if t.get(name) is not None}
    for field in ('task_id', 'component_id'):
        if keys(tasks, field) & keys(forbidden, field):
            raise RuntimeError('Development benchmark overlaps a training/test ' + field + '.')
    prompts = [student.json_sha256(student.canonical_messages(t, False)) for t in tasks]
    forbidden_prompts = {student.json_sha256(student.canonical_messages(t, False)) for t in forbidden}
    if len(set(prompts)) != len(prompts) or set(prompts) & forbidden_prompts:
        raise RuntimeError('Development benchmark has duplicate or training/test-overlapping prompts.')
    clean = []
    for t in tasks:
        row = {k: copy.deepcopy(t.get(k)) for k in ('task_id', 'source_id', 'component_id',
            'source_split', 'partition', 'benchmark_split', 'prompt_text', 'expected_objects', 'level', 'domain', 'voxel')}
        row['prompt_messages'] = student.canonical_messages(t, False)
        clean.append(row)
    return clean

def ensure_protocol(cfg, output, store):
    """Bind a reusable DEV protocol without changing the training identity."""
    output = Path(output).resolve(); tasks = _dev_tasks(cfg, output, store)
    selected = {name: cfg.get('source_hashes', {}).get(name) for name in SOURCE_MODULES}
    if any(not isinstance(h, str) or re.fullmatch(r'[0-9a-f]{64}', h) is None for h in selected.values()):
        raise RuntimeError('Stage benchmarks require hashes of all actual evaluation source modules.')
    from v5_judge import ExternalVisualJudge
    from v5_config import PACKAGES
    judge = ExternalVisualJudge(cfg, output / 'stage_benchmarks' / 'protocol_description')
    contract = {'schema': SCHEMA, 'campaign_hash': cfg['campaign_hash'],
        'source_revision': cfg['dataset_revision'], 'source_hashes': selected, 'packages': copy.deepcopy(PACKAGES),
        'partition': 'dev', 'official_source_split': 'validation', 'base_model_id': student.BASE_MODEL,
        'base_revision': student.BASE_REVISION, 'precision': 'bfloat16', 'backend': 'transformers_native_sdpa',
        'intermediate_policy_representation': 'verified_adapter_safely_merged_into_native_base_in_memory',
        'max_seq_length': 262144, 'enable_thinking': True, 'max_new_tokens': cfg['generation_max_new_tokens'],
        'max_seconds': cfg['max_generation_seconds'], 'sampling': student._generation_profile().to_dict(),
        'seed': cfg['seed'], 'attempts_per_task_and_policy': 1, 'no_benchmark_repairs': True,
        'judge_fingerprint': judge.fingerprint, 'judge_config': copy.deepcopy(judge.config),
        'render_contract': {'width': 640, 'height': 480, 'frames': 3, 'settle_ms': 1500,
                            'runtime': 'pinned shared Three.js/Chromium harness'},
        'tasks': [{'task_id': t['task_id'], 'source_id': t['source_id'], 'component_id': t['component_id'],
            'prompt_sha256': student.json_sha256(t['prompt_messages']), 'seed': cfg['seed'] + i}
            for i, t in enumerate(tasks)],
        'checkpoint_selection_uses_these_scores': False, 'test_panel_used': False,
        'baseline_reuse': 'same pinned weights, prompts, seeds, runtime and protocol only',
        'quality_condition': 'both policies rendered and have valid matched-runtime judgments',
        'unknown_is_quality_zero': False}
    protocol_hash = student.json_sha256(contract)
    directory = output / 'stage_benchmarks' / protocol_hash
    prior = store.state.get('stage_benchmarks', {}).get('protocols', {}).get(protocol_hash, {})
    if prior:
        if prior.get('schema') != SCHEMA or prior.get('contract') != contract:
            raise RuntimeError('Stage benchmark protocol metadata changed after registration.')
        if VerifiedArtifacts(store, output).json(directory / 'protocol.json') != contract:
            raise RuntimeError('Stage benchmark protocol differs from its verified file.')
    else:
        student.write_json(directory / 'protocol.json', contract)
        _save(store, [directory / 'protocol.json'], protocol_hash,
            {'schema': SCHEMA, 'contract': contract}, 'register fixed development stage benchmark')
    return protocol_hash, contract, tasks, directory

def receipt_adapter_digest(receipt):
    if not isinstance(receipt, dict) or receipt.get('verified') is not True:
        raise RuntimeError('Stage benchmark requires a verified checkpoint receipt.')
    files = receipt.get('files', {})
    weights = {name: value.get('sha256') for name, value in files.items()
               if name.startswith('adapter') and name.endswith('.safetensors')}
    if not weights or 'adapter_config.json' not in files or any(
            not isinstance(v, str) or re.fullmatch(r'[0-9a-f]{64}', v) is None for v in weights.values()):
        raise RuntimeError('Stage checkpoint receipt lacks exact adapter weight checksums.')
    if re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(receipt.get('commit_sha', ''))) is None:
        raise RuntimeError('Stage checkpoint receipt must identify an immutable commit.')
    return student.json_sha256(dict(sorted(weights.items())))

def _policies(cfg, output, store):
    """Discover durable boundary registrations and the selected endpoint only."""
    reader = VerifiedArtifacts(store, output)
    boundaries = copy.deepcopy(store.state.get('stage_training', {}).get('boundaries', {}))
    if not isinstance(boundaries, dict): raise RuntimeError('Invalid stage boundary registry.')
    training = store.state.get('training', {})
    receipts = reader.json('hub/checkpoint_receipts.json', [], required=False)
    if not isinstance(receipts, list): raise RuntimeError('Invalid verified checkpoint ledger.')
    if training.get('selected_step', 0) > 0 and (training.get('status') in
        {'completed', 'completed_with_quarantines', 'early_stopped'} or
        store.state.get('phase_statuses', {}).get('train') == 'completed'):
        selected_tag = 'best_step_' + f"{training['selected_step']:06d}"
        candidates = [r for r in receipts if r.get('stage') == 'sft_selected' and r.get('tag') == selected_tag
                      and receipt_adapter_digest(r) == training.get('selected_adapter_sha256')]
        if not candidates: raise RuntimeError('Selected SFT endpoint lacks a matching immutable verified receipt.')
        boundaries.setdefault('sft_selected', {'id': 'sft_selected', 'label': 'Selected SFT checkpoint',
            'global_step': training['selected_step'], 'epoch': None, 'receipt': candidates[0],
            'adapter_sha256': training['selected_adapter_sha256'], 'kind': 'selected_by_dev_nll'})
    policies = {'base': {'id': 'base', 'adapter_sha256': None, 'receipt': None,
        'aliases': {'base': {'id': 'base', 'label': 'Base model', 'global_step': 0, 'epoch': 0,
                             'kind': 'untrained_baseline'}}}}
    for key, boundary in sorted(boundaries.items()):
        if not isinstance(boundary, dict) or boundary.get('id', key) != key:
            raise RuntimeError('Invalid stage boundary identity.')
        step = boundary.get('global_step')
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise RuntimeError('A trained benchmark boundary requires a positive optimizer step.')
        receipt = boundary.get('receipt')
        if receipt not in receipts or receipt.get('repo_id') != cfg.get('hf_cache_repo_id'):
            raise RuntimeError('Stage boundary is absent from this campaign verified checkpoint ledger.')
        if cfg.get('run_id') and receipt.get('run_id') != cfg['run_id']:
            raise RuntimeError('Stage boundary receipt belongs to another campaign run.')
        digest = receipt_adapter_digest(receipt)
        if digest != boundary.get('adapter_sha256'):
            raise RuntimeError('Stage boundary digest differs from the immutable receipt.')
        ident = 'weights_' + digest
        alias = {k: copy.deepcopy(v) for k, v in boundary.items() if k not in ('receipt', 'adapter_sha256')}
        alias.update(id=key, receipt_commit_sha=receipt['commit_sha'])
        policies.setdefault(ident, {'id': ident, 'adapter_sha256': digest, 'receipt': receipt, 'aliases': {}})
        policies[ident]['aliases'][key] = alias
    return policies

def _register_policies(cfg, output, store, protocol_hash, directory):
    current = _policies(cfg, output, store)
    prior = store.state['stage_benchmarks']['protocols'][protocol_hash].get('policies', {})
    if not isinstance(prior, dict) or set(prior) - set(current):
        raise RuntimeError('A previously registered checkpoint disappeared from verified state.')
    for ident, previous in prior.items():
        if previous.get('adapter_sha256') != current[ident]['adapter_sha256']:
            raise RuntimeError('A registered checkpoint changed its weight identity.')
        if set(previous.get('aliases', {})) - set(current[ident]['aliases']):
            raise RuntimeError('A registered benchmark milestone disappeared.')
        for alias, value in previous.get('aliases', {}).items():
            if current[ident]['aliases'][alias] != value:
                raise RuntimeError('A registered benchmark milestone changed its provenance.')
        current[ident]['receipt'] = previous.get('receipt')
    if current != prior:
        student.write_json(directory / 'policies.json', current)
        _save(store, [directory / 'policies.json'], protocol_hash, {'policies': current},
              'register verified SFT benchmark weights')
    elif VerifiedArtifacts(store, output).json(directory / 'policies.json') != current:
        raise RuntimeError('Stage policy index differs from verified state.')
    return current

def _jobs(tasks, policies, cfg, protocol_hash):
    jobs = {}
    for policy in policies:
        for i, task in enumerate(tasks):
            key = student.json_sha256({'protocol': protocol_hash, 'policy': policy, 'task_id': task['task_id']})
            jobs[key] = {'key': key, 'policy': policy, 'task': task, 'task_id': task['task_id'], 'seed': cfg['seed'] + i}
    return jobs

def _restore_generations(output, store, protocol_hash, directory, jobs, policies):
    items = copy.deepcopy(store.state['stage_benchmarks']['protocols'][protocol_hash].get('generations', {}))
    if not isinstance(items, dict) or set(items) - set(jobs):
        raise RuntimeError('Stage generation cache contains unregistered tasks or policies.')
    reader = VerifiedArtifacts(store, output)
    for key, item in items.items():
        job = jobs[key]; raw = reader.json(item['path'], expected_sha256=item['sha256'])
        for field, expected in (('schema', SCHEMA), ('protocol_hash', protocol_hash), ('job_key', key),
            ('policy', job['policy']), ('task_id', job['task_id']), ('seed', job['seed']),
            ('adapter_sha256', policies[job['policy']]['adapter_sha256']),
            ('prompt_sha256', student.json_sha256(job['task']['prompt_messages']))):
            if raw.get(field) != expected: raise RuntimeError('Cached stage generation identity mismatch: ' + field)
        if raw.get('attempt') != 1 or raw.get('uses_peft_during_generation') is not False:
            raise RuntimeError('Cached generation violates the one-attempt native-model contract.')
        for field in ('status', 'complete_html', 'policy', 'task_id', 'job_key'):
            if raw.get(field) != item.get(field): raise RuntimeError('Stage generation index differs from its raw attempt.')
        comparable = raw.get('status') != 'generation_error' and not raw.get('context_reduced_budget', False)
        if item.get('comparable_generation') is not comparable:
            raise RuntimeError('Stage generation comparability differs from the recorded attempt.')
    if reader.json(directory / 'generation_index.json', {}, required=False) != items:
        raise RuntimeError('Verified stage generation index differs from committed jobs.')
    return items

def _load_policy(cfg, output, store, descriptor, directory):
    from v5_export import _load_base_native, _assert_full_model, _probe, _compare_probes
    model, processor, tokenizer, torch, fast = _load_base_native(cfg)
    evidence = {'representation': 'native_pinned_base', 'uses_peft_during_generation': False}
    if descriptor['receipt'] is not None:
        path = directory / 'restored_adapters' / descriptor['adapter_sha256']
        path.mkdir(parents=True, exist_ok=True)
        store.download_checkpoint(descriptor['receipt'], path)
        if student._adapter_digest(path) != descriptor['adapter_sha256']:
            raise RuntimeError('Downloaded benchmark adapter differs from its registered tensors.')
        adapter_config = json.loads((path / 'adapter_config.json').read_text())
        if adapter_config.get('base_model_name_or_path') != student.BASE_MODEL or adapter_config.get('revision') != student.BASE_REVISION:
            raise RuntimeError('Benchmark adapter names a different base model/revision.')
        if int(adapter_config.get('r', 0)) != cfg['lora_r'] or int(adapter_config.get('lora_alpha', 0)) != cfg['lora_alpha']:
            raise RuntimeError('Benchmark adapter configuration differs from the campaign.')
        kernel_evidence = getattr(model, '_rl43d_native_kernel_evidence', None)
        from peft import PeftModel
        adapter = PeftModel.from_pretrained(model, str(path), is_trainable=False, local_files_only=True)
        before = _probe(adapter, tokenizer, torch)
        model = adapter.merge_and_unload(safe_merge=True)
        del adapter
        model._rl43d_native_kernel_evidence = kernel_evidence
        model.eval()
        after = _probe(model, tokenizer, torch, before['input_ids'], before['sample_columns'])
        comparison = _compare_probes(before, after, merge=True)
        comparison['backend_transition'] = 'native_transformers_with_peft_to_native_transformers_merged_in_memory'
        comparison['backend_transition'] = 'Native Transformers BF16 adapter to native Transformers merged BF16'
        evidence = {'representation': 'verified_adapter_safely_merged_into_native_base_in_memory',
            'adapter_sha256': descriptor['adapter_sha256'], 'checkpoint_commit_sha': descriptor['receipt']['commit_sha'],
            'merge_probe': comparison, 'uses_peft_during_generation': False, 'standalone_release_reload_performed': False}
    _assert_full_model(model)
    for parameter in model.parameters(): parameter.requires_grad_(False)
    model.eval()
    return model, processor, tokenizer, torch, evidence

def run_generation(cfg, output, store):
    """Generate pending baseline/boundary attempts, saving each one immediately."""
    cfg = student.resolve_config(cfg); output = Path(output).resolve()
    protocol_hash, contract, tasks, directory = ensure_protocol(cfg, output, store)
    policies = _register_policies(cfg, output, store, protocol_hash, directory)
    jobs = _jobs(tasks, policies, cfg, protocol_hash)
    items = _restore_generations(output, store, protocol_hash, directory, jobs, policies)
    gpu_error = False
    for ident, descriptor in policies.items():
        pending = [job for job in jobs.values() if job['policy'] == ident and job['key'] not in items]
        if not pending: continue
        if not student._time_available(cfg, cfg['max_generation_seconds']): break
        model = processor = tokenizer = torch = generator = None
        try:
            model, processor, tokenizer, torch, model_evidence = _load_policy(cfg, output, store, descriptor, directory)
            from v5_generation import SceneGenerator
            from v5_release_generation import _runtime
            runtime = _runtime(cfg, torch, model)
            generator = SceneGenerator(model, tokenizer, {'model_id': student.BASE_MODEL,
                'checkpoint_id': ident, 'max_seq_length': 262144, 'enable_thinking': True,
                'max_new_tokens': cfg['generation_max_new_tokens'], 'max_generation_seconds': cfg['max_generation_seconds'],
                'chunk_size': 0, 'generation_progress': True},
                provenance_provider=lambda: {'protocol_hash': protocol_hash, 'base_revision': student.BASE_REVISION,
                    'policy': ident, 'adapter_sha256': descriptor['adapter_sha256'], **model_evidence})
            for number, job in enumerate(pending):
                if not student._time_available(cfg, cfg['max_generation_seconds']): break
                print('[generation] stage benchmark ' + ident[:22] + ' ' + str(number + 1) + '/' + str(len(pending)) +
                      '; task=' + job['task_id'] + '; unchanged full allowance', flush=True)
                started = time.monotonic()
                try:
                    raw = generator.generate(job['task']['prompt_messages'], job['seed'], mode='direct',
                        profile=student._generation_profile(), candidate_id=job['key'][:24],
                        max_new_tokens=cfg['generation_max_new_tokens'], max_seconds=cfg['max_generation_seconds'])
                    status = 'generated' if raw.get('complete_html') else 'incomplete_generation'
                except Exception as exc:
                    oom = student._is_oom(exc); gpu_error = oom or 'cuda' in str(exc).lower()
                    status = 'generation_error'
                    raw = {'complete_html': False, 'html_code': '', 'raw_response': '', 'prompt_ids': [],
                        'completion_ids': [], 'token_ids_available': False, 'performance_score': None,
                        'error': {'type': type(exc).__name__, 'message': student.safe_error(exc),
                                  'traceback': student.safe_error(traceback.format_exc())},
                        'stop_reason': 'cuda_oom' if oom else 'cuda_runtime_error' if gpu_error else 'generation_error',
                        'elapsed_seconds': time.monotonic() - started,
                        'requested_max_new_tokens': cfg['generation_max_new_tokens'],
                        'max_generation_seconds': cfg['max_generation_seconds']}
                raw.update(schema=SCHEMA, protocol_hash=protocol_hash, job_key=job['key'], policy=ident,
                    task_id=job['task_id'], status=status, complete_html=bool(raw.get('complete_html')),
                    seed=job['seed'], attempt=1, adapter_sha256=descriptor['adapter_sha256'],
                    base_revision=student.BASE_REVISION, uses_peft_during_generation=False,
                    model_evidence=model_evidence, benchmark_split='dev', source_split='validation',
                    prompt_sha256=student.json_sha256(job['task']['prompt_messages']),
                    generation_runtime=runtime, session_id=cfg.get('session_id'))
                path = directory / 'generations' / (job['key'] + '.json'); student.write_json(path, raw)
                item = {'path': _relative(output, path), 'sha256': student.file_sha256(path),
                    'job_key': job['key'], 'policy': ident, 'task_id': job['task_id'], 'status': status,
                    'complete_html': raw['complete_html'], 'completion_tokens': len(raw.get('completion_ids', [])),
                    'elapsed_seconds': raw['elapsed_seconds'],
                    'comparable_generation': status != 'generation_error' and not raw.get('context_reduced_budget', False)}
                next_items = {**items, job['key']: item}
                student.write_json(directory / 'generation_index.json', next_items)
                _save(store, [path, directory / 'generation_index.json'], protocol_hash,
                    {'generations': {job['key']: item}}, 'stage benchmark generation ' + job['task_id'])
                items = next_items
                if gpu_error: break
        finally:
            if torch is not None and model is not None: student._clear_memory(torch, model)
            del generator, model, processor, tokenizer
            gc.collect()
        if gpu_error: break
    remaining = [key for key in jobs if key not in items]
    status = 'partial_gpu_error' if gpu_error else 'partial_time_budget' if remaining else 'completed'
    report = {'schema': SCHEMA, 'status': status, 'protocol_hash': protocol_hash,
        'expected_candidates': len(jobs), 'attempted_candidates': len(items), 'pending_candidates': len(remaining),
        'generation_errors': sum(v['status'] == 'generation_error' for v in items.values()),
        'test_panel_used': False, 'full_allowance_preserved': True}
    student.write_json(directory / 'generation_report.json', report)
    _save(store, [directory / 'generation_report.json'], protocol_hash, {'generation_report': report},
          'stage benchmark generation report')
    return report

def _restore_judgments(output, store, protocol_hash, directory, jobs, generations, contract):
    records = copy.deepcopy(store.state['stage_benchmarks']['protocols'][protocol_hash].get('judgments', {}))
    if not isinstance(records, dict) or set(records) - set(generations):
        raise RuntimeError('Stage judgment index contains ungenerated attempts.')
    reader = VerifiedArtifacts(store, output)
    for key, value in records.items():
        job = jobs[key]
        if value.get('task_id') != job['task_id'] or value.get('policy') != job['policy'] or value.get('protocol_hash') != protocol_hash:
            raise RuntimeError('Stage judgment changed task, policy, or protocol.')
        folder = directory / 'judgments' / key
        if reader.json(folder / 'candidate.json') != value:
            raise RuntimeError('Stage judgment index differs from its committed evidence.')
        if value.get('generation_sha256') != generations[key]['sha256'] or value.get('generation_path') != generations[key]['path']:
            raise RuntimeError('Stage judgment points to another generated attempt.')
        verify_render_evidence(reader, value['render'])
        if verify_judge_evidence(reader, folder / 'judge' / 'judge.json', contract['judge_fingerprint']) != value['judge']:
            raise RuntimeError('Stage judgment differs from its verified raw VLM assessment.')
    if reader.json(directory / 'judgment_index.json', {}, required=False) != records:
        raise RuntimeError('Verified stage judgment index differs from committed judgments.')
    return records

def _policy_order(policies):
    def key(value):
        ident, p = value
        if ident == 'base': return (0, 0, ident)
        selected_only = all(a.get('kind') == 'selected_by_dev_nll' or a['id'] == 'sft_selected'
                            for a in p['aliases'].values())
        return (2 if selected_only else 1, min(a['global_step'] for a in p['aliases'].values()), ident)
    return [ident for ident, _ in sorted(policies.items(), key=key)]

def _compare(records, left, right, expected):
    rows = []
    for r in records.values():
        if r['policy'] not in (left, right): continue
        item = copy.deepcopy(r); item['policy'] = 'base' if r['policy'] == left else 'trained'
        if not isinstance(item.get('generation_runtime'), dict): item['comparable_generation'] = False
        rows.append(item)
    result = paired_summary(rows, expected)
    result.update(reference_policy=left, candidate_policy=right, repeated_dev_monitoring=True,
                  confirmatory_significance_claimed=False)
    return result

def build_summary(protocol_hash, contract, policies, records, generations):
    expected = len(contract['tasks']); order = _policy_order(policies); rows = []; previous = None
    for ident in order:
        items = [r for r in records.values() if r['policy'] == ident]
        attempts = [r for r in generations.values() if r['policy'] == ident]
        grades = [r['judge']['quality_100'] for r in items if r['render'].get('success') is True and r['judge'].get('valid')]
        against_base = _compare(records, 'base', ident, expected) if ident != 'base' else None
        against_previous = _compare(records, previous, ident, expected) if previous is not None else None
        aliases = policies[ident]['aliases']
        rows.append({'policy': ident, 'labels': [a.get('label', a['id']) for a in aliases.values()],
            'aliases': copy.deepcopy(aliases), 'global_step': min(a['global_step'] for a in aliases.values()),
            'expected_tasks': expected, 'generated_attempts': len(attempts), 'judged_attempts': len(items),
            'complete_html': sum(bool(r.get('complete_html')) for r in attempts),
            'generation_errors': sum(r['status'] == 'generation_error' for r in attempts),
            'render_successes': sum(r['render'].get('success') is True for r in items),
            'program_errors': sum(r['render'].get('status') == 'program_error' for r in items),
            'render_unknowns': sum(r['render'].get('status') not in ('ok', 'program_error') for r in items),
            'valid_judgments': len(grades), 'mean_quality_on_valid_outputs': statistics.mean(grades) if grades else None,
            'comparison_to_base': against_base, 'comparison_to_previous': against_previous,
            'checkpoint_receipt': policies[ident]['receipt'],
            'representation': 'native_pinned_base' if ident == 'base' else contract['intermediate_policy_representation']})
        previous = ident
    status = 'completed' if len(records) == expected * len(policies) else 'partial_time_budget'
    return {'schema': SCHEMA, 'status': status, 'protocol_hash': protocol_hash, 'partition': 'dev',
        'expected_tasks_per_policy': expected, 'milestones': rows, 'test_panel_used': False,
        'used_to_select_checkpoint': False, 'unknown_imputed_as_zero': False,
        'limitations': ['Fixed development monitoring is exploratory and repeatedly observed.',
            'Quality deltas require paired successful renders, valid grades, and identical recorded generation runtime.',
            'All-task HTML/render/error counts must be read alongside conditional quality.',
            'The fixed 27B judge also screens training data and proposes repairs; its scores are proxy evidence.',
            'One sampled generation per policy/task; bootstrap intervals omit judge and systematic uncertainty.',
            'Browser animation and procedural randomness are not guaranteed deterministic.',
            'Intermediate weights are safely merged in memory; the final standalone full-model test remains separate.']}

def _write_reports(output, directory, summary):
    directory.mkdir(parents=True, exist_ok=True)
    fields = ['milestone', 'step', 'expected', 'generated', 'judged', 'complete_html', 'render_successes',
        'program_errors', 'generation_errors', 'render_unknowns', 'valid_judgments', 'valid_pairs_vs_base',
        'mean_quality_valid_outputs', 'quality_delta_vs_base', 'quality_delta_vs_previous', 'base_delta_ci95']
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=fields); writer.writeheader()
    lines = ['# SFT development benchmarks', '', 'Protocol: `' + summary['protocol_hash'] + '`', '',
        '**Fixed development panel; these scores do not select the checkpoint. Test results remain separate.**', '',
        '| Milestone | Step | Renders / tasks | Mean valid quality / 100 | Valid pairs vs base | Δ quality vs base | 95% bootstrap interval | Δ vs previous |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(value): return 'pending / unknown' if value is None else f'{value:+.2f}'
    for r in summary['milestones']:
        base, prev = r['comparison_to_base'] or {}, r['comparison_to_previous'] or {}
        label = ' / '.join(r['labels'])
        row = {'milestone': label, 'step': r['global_step'], 'expected': r['expected_tasks'],
            'generated': r['generated_attempts'], 'judged': r['judged_attempts'], 'complete_html': r['complete_html'],
            'render_successes': r['render_successes'], 'program_errors': r['program_errors'],
            'generation_errors': r['generation_errors'], 'render_unknowns': r['render_unknowns'],
            'valid_judgments': r['valid_judgments'], 'valid_pairs_vs_base': base.get('valid_quality_pairs'),
            'mean_quality_valid_outputs': r['mean_quality_on_valid_outputs'],
            'quality_delta_vs_base': base.get('quality_delta_mean_on_valid_pairs'),
            'quality_delta_vs_previous': prev.get('quality_delta_mean_on_valid_pairs'),
            'base_delta_ci95': json.dumps(base.get('paired_bootstrap_95_percent_interval'))}
        writer.writerow(row)
        interval = base.get('paired_bootstrap_95_percent_interval')
        interval_text = '—' if r['policy'] == 'base' else 'unavailable' if interval is None else '[' + ', '.join(fmt(v) for v in interval) + ']'
        lines.append('| ' + label.replace('|', '/') + ' | ' + str(r['global_step']) + ' | ' +
            str(r['render_successes']) + '/' + str(r['expected_tasks']) + ' | ' +
            ('unknown' if r['mean_quality_on_valid_outputs'] is None else f"{r['mean_quality_on_valid_outputs']:.2f}") + ' | ' +
            str(base.get('valid_quality_pairs', '—')) + ' | ' +
            ('—' if r['policy'] == 'base' else fmt(row['quality_delta_vs_base'])) + ' | ' + interval_text + ' | ' +
            ('—' if r['policy'] == 'base' else fmt(row['quality_delta_vs_previous'])) + ' |')
    lines += ['', '## Reliability on the full fixed panel', '',
        '| Milestone | Tasks | Generated / judged | Complete HTML | Successful renders | Program errors | Generation errors | Render unknowns | Valid judgments |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['milestones']:
        lines.append('| ' + ' / '.join(r['labels']).replace('|', '/') + ' | ' + str(r['expected_tasks']) + ' | ' +
            str(r['generated_attempts']) + ' / ' + str(r['judged_attempts']) + ' | ' +
            ' | '.join(str(r[k]) for k in ('complete_html', 'render_successes', 'program_errors',
                'generation_errors', 'render_unknowns', 'valid_judgments')) + ' |')
    lines += ['', '## Interpretation', ''] + ['- ' + value for value in summary['limitations']]
    paths = []
    for name in ('learning_curve', 'stage_benchmark_report'):
        student.write_json(directory / (name + '.json'), summary)
        (directory / (name + '.md')).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        (directory / (name + '.csv')).write_text(buffer.getvalue(), encoding='utf-8')
        paths.extend(directory / (name + '.' + ext) for ext in ('json', 'md', 'csv'))
    return paths

def run_evaluation(cfg, output, store):
    """Render/judge pending DEV attempts in a separate 27B worker."""
    cfg = student.resolve_config(cfg); output = Path(output).resolve()
    protocol_hash, contract, tasks, directory = ensure_protocol(cfg, output, store)
    policies = _register_policies(cfg, output, store, protocol_hash, directory)
    jobs = _jobs(tasks, policies, cfg, protocol_hash)
    generations = _restore_generations(output, store, protocol_hash, directory, jobs, policies)
    records = _restore_judgments(output, store, protocol_hash, directory, jobs, generations, contract)
    pending = [key for key in generations if key not in records]
    pending.sort(key=lambda key: student.json_sha256([protocol_hash, key, 'blind_order']))
    judge = None
    try:
        if pending and student._time_available(cfg, 1800):
            from v5_judge import ExternalVisualJudge
            judge = ExternalVisualJudge(cfg, directory / 'judge_runtime')
            if judge.fingerprint != contract['judge_fingerprint']:
                raise RuntimeError('The stage judge differs from the registered protocol.')
            engine = renderer(cfg, directory / 'renders'); judge.initialize()
            calibrate(cfg, output, store, judge, engine, 'stage_' + protocol_hash[:16] + '_' + str(cfg['session_id']))
            for key in pending:
                if not student._time_available(cfg, 400): break
                job, entry = jobs[key], generations[key]
                raw = VerifiedArtifacts(store, output).json(entry['path'], expected_sha256=entry['sha256'])
                opaque = student.json_sha256([protocol_hash, key, 'visual_evidence'])[:24]
                folder = directory / 'judgments' / key
                if raw['status'] == 'generation_error':
                    rendered = {'status': 'infrastructure_error', 'success': False,
                        'reason': 'generation_failed_before_usable_artifact', 'frame_paths': [],
                        'generation_error': raw.get('error'), 'failure_scope': 'generation', 'failure_category': 'unknown'}
                else: rendered = render_checked(engine, raw.get('html_code', ''), opaque)
                task = {**_small_task(job['task']), 'task_id': opaque}
                score = judge.score(task, rendered.get('frame_paths', []), folder / 'judge',
                    evidence_kind='executed', render=rendered)
                record = {'schema': SCHEMA, 'protocol_hash': protocol_hash, 'task_id': job['task_id'],
                    'policy': job['policy'], 'opaque_id': opaque, 'split': 'dev',
                    'generation_path': entry['path'], 'generation_sha256': entry['sha256'],
                    'complete_html': raw['complete_html'], 'comparable_generation': entry['comparable_generation'],
                    'render': rendered, 'judge': score, 'generation_runtime': raw.get('generation_runtime'),
                    'no_output_repair': True, 'level': job['task'].get('level'), 'domain': job['task'].get('domain')}
                student.write_json(folder / 'candidate.json', record)
                next_records = {**records, key: record}
                student.write_json(directory / 'judgment_index.json', next_records)
                summary = build_summary(protocol_hash, contract, policies, next_records, generations)
                reports = _write_reports(output, directory, summary)
                _save(store, [folder, directory / 'judgment_index.json', *_record_paths(rendered), *reports],
                    protocol_hash, {'judgments': {key: record}, 'report': summary,
                    'report_path': _relative(output, directory / 'learning_curve.json')},
                    'stage benchmark visual judgment ' + job['task_id'])
                records = next_records
                print('[evaluation] stage benchmark ' + str(len(records)) + '/' + str(len(jobs)) +
                      '; render=' + rendered['status'] + '; quality=' + str(score.get('quality_100')), flush=True)
    finally:
        if judge is not None: judge.close()
    summary = build_summary(protocol_hash, contract, policies, records, generations)
    paths = _write_reports(output, directory, summary)
    _save(store, paths, protocol_hash, {'report': summary,
        'report_path': _relative(output, directory / 'learning_curve.json')}, 'stage benchmark learning curve')
    for line in (directory / 'learning_curve.md').read_text().splitlines():
        print('[evaluation] ' + line, flush=True)
    return summary
