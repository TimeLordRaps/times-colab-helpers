"""One invocation, fresh-process phases, and a verified whole-experiment gate.

Notebook setup owns installation, explicit authentication and the unchanged
legacy configuration resolver. This module never imports a GPU library in the
supervisor process and never treats a local stage marker as completed science.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import threading
import uuid

SCHEMA = 'rl43d-v6-complete-workflow.v1'
PHASES = (
    'storage_preflight', 'hardware_smoke', 'freeze_source', 'curate', 'publish_dataset', 'train',
    'export', 'publish_initial_model', 'benchmark_prepare', 'benchmark_rubrics',
    'benchmark_base', 'benchmark_candidate', 'benchmark_execution', 'benchmark_visual',
    'benchmark_aggregate', 'publish_core_benchmarks', 'publish_core_card', 'verify_core', 'release_local_training_cache',
    'gradient_prepare', 'gradient_rubrics', 'gradient_probes', 'gradient_audit_generate',
    'gradient_audit_judge', 'gradient_search', 'gradient_arms', 'gradient_confirm_generate',
    'gradient_confirm_judge', 'gradient_report', 'publish_study_benchmarks', 'publish_study_card')
MODEL_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
DATASET_ID = 'TimeLordRaps/ThreeJS-3D-Scenes-Filtered'
BASE_ID = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
SOURCE_ID = 'ccore/ThreeJS-3D-Scenes'
SOURCE_REVISION = '103af5209f88ce1db0c409593513639a44b6e39c'
JUDGE_ID = 'Qwen/Qwen3.8-27B'
JUDGE_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


def verify_sources(sources, directory):
    root = Path(directory).resolve()
    for name, expected in sources.items():
        if Path(name).name != name or not re.fullmatch(r'[0-9a-f]{64}', str(expected)):
            raise RuntimeError('Invalid exact source inventory.')
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Executing module differs from its registered source: ' + name)
    return True


def configure(*, legacy_cfg, config=None, output, source_directory=None):
    """Return serializable independent config; no GPU/auth/remote action occurs."""
    from v6_full_training import resolve_config, _scientific_config
    from v6_curation import QualityPolicy
    from v5_resume_guard import CAMPAIGN_HASH
    old, overrides = copy.deepcopy(dict(legacy_cfg)), copy.deepcopy(dict(config or {}))
    if old.get('campaign_hash') != CAMPAIGN_HASH or len(old.get('source_hashes', {})) != 43:
        raise RuntimeError('Use the unchanged v5_stage_workflow.resolve_campaign result for the exact old43 source campaign.')
    drive_storage = overrides.pop('drive_storage', None)
    # Publication location is operational, and must not manufacture a new
    # training campaign or invalidate its already completed step-256 receipt.
    release_backend = overrides.pop('release_backend', 'huggingface')
    drive_release_folder_id = overrides.pop('drive_release_folder_id', None)
    if release_backend not in ('huggingface', 'google_drive'):
        raise ValueError('Unknown model/results publication backend.')
    ranked_requested = overrides.pop('ranked_selection', False)
    if ranked_requested not in (True, False): raise ValueError('ranked_selection must be an explicit boolean.')
    root = Path(source_directory or Path(__file__).parent).resolve()
    from v6_execution_compat import legacy_execution_sources
    verify_sources(legacy_execution_sources(old['source_hashes']), root)
    sources = overrides.pop('source_hashes', None) or {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.glob('*.py'))}
    required = set(old['source_hashes']) | {'v6_workflow.py', 'v6_worker.py', 'v6_full_training.py',
        'v6_durable_store.py', 'v6_publish.py', 'v6_curation.py', 'v6_benchmark_suite.py',
        'v6_checkpoint_retention.py', 'v6_storage_account.py',
        'v6_gradient_protocol.py', 'v6_gradient_study.py', 'v6_gradient_evaluation.py'}
    if not required <= set(sources): raise RuntimeError('The complete V6 source registry is required.')
    verify_sources(sources, root)
    from v6_execution_compat import identity_sources, execution_record
    registered_sources = identity_sources(sources)
    cfg = {**old, **overrides, 'experiment_version': 'rl43d-v6-native-full-parameter-whole-study',
        'training_method': 'full_parameter', 'adapter_training': False,
        'precision': 'bfloat16', 'gradient_checkpointing': True, 'load_in_4bit': False, 'load_in_8bit': False,
        'minimum_data_quality': 90, 'checkpoint_every_steps': 25, 'checkpoint_every_seconds': 900,
        'checkpoint_reserve_seconds': 900, 'source_hashes': sources,
        'v6_session_deadline_unix': overrides.get('v6_session_deadline_unix'),
        'session_deadline_unix': overrides.get('v6_session_deadline_unix'),
        'deadline_unix': overrides.get('v6_session_deadline_unix'),
        'gradient_study': {'enabled': True, 'schema': 'rl43d-gradient-study-v6-full-parameter-1',
                           **overrides.get('gradient_study', {})},
        'native_checkpoint_retention': {
            'schema': 'rl43d-v6-native-checkpoint-retention.v1', 'enabled': True,
            'authorized': True, 'exclusive_writer_confirmed': True,
            'account_private_capacity_bytes': None, 'observe_account_storage': True,
            'noncampaign_private_reserve_bytes': 0, 'minimum_free_margin_bytes': 2_000_000_000,
            'maximum_objects_per_pass': 100, **overrides.get('native_checkpoint_retention', {})},
        'required_gradient_study': True, 'output_dir': str(Path(output).resolve())}
    cfg.update(model_id=BASE_ID, model_revision=BASE_REVISION, student_model_id=BASE_ID, student_revision=BASE_REVISION)
    pins = {'model_id': BASE_ID, 'model_revision': BASE_REVISION,
        'student_model_id': BASE_ID, 'student_revision': BASE_REVISION,
        'dataset_id': SOURCE_ID, 'dataset_revision': SOURCE_REVISION,
        'judge_model_id': JUDGE_ID, 'judge_revision': JUDGE_REVISION, 'judge_precision': 'nf4',
        'hf_repo_id': MODEL_ID, 'hf_dataset_repo_id': DATASET_ID, 'hf_owner': 'TimeLordRaps',
        'max_seq_length': 262144, 'max_training_sequence_tokens': 262144, 'enable_thinking': True}
    if any(cfg.get(key) != value for key, value in pins.items()):
        raise RuntimeError('V6 must retain the exact base, source, judge, destination and complete-context pins.')
    for key in ('stage_benchmark_extension', 'training_recovery_execution_hash', 'durable_resume',
                'selective_restore', 'incremental_storage', 'storage_maintenance', 'checkpoint_retention'):
        cfg.pop(key, None)
    from v6_grading import VERSION, POLICY
    cfg.update(grading_revision=VERSION, grading_policy=dict(POLICY),
        judge_max_new_tokens=POLICY['initial_output_tokens'], judge_max_seconds=POLICY['initial_seconds'],
        judge_max_input_tokens=POLICY['input_tokens'],
        grading_parent_campaign='470e42f1bc53a908cf8d7b180dde766b4ccdcb989ff0fb8ab99d8f3579fc51e6',
        grading_parent_repo='TimeLordRaps/rl43d-v6-full-cache-470e42f1bc53a908')
    # ``reference_batch`` is derived from the active judge allowances.  V5's
    # resolved policy cannot survive the V6 32,768 / 4,096 / 300 contract.
    from v5_reference_batch import resolve_policy as resolve_reference_batch_policy
    cfg.pop('reference_batch', None)
    cfg['reference_batch'] = resolve_reference_batch_policy(cfg)
    cfg = resolve_config(cfg)
    operational = {'campaign_hash','run_id','hf_cache_repo_id','output_dir','source_hashes','session_id',
        'session_started_at_unix','session_deadline_unix','deadline_unix','v6_session_deadline_unix',
        'hardware','reference_autotune','hub_transport','stage_benchmarks_enabled','worker_timeout_seconds',
        'worker_phase_timeout_seconds','runall_policy','curation_provenance',
        'native_checkpoint_retention','estimated_new_evidence_reserve_bytes'}
    science = {key: value for key, value in cfg.items() if key not in operational}
    identity = {'schema': SCHEMA, 'parent_campaign_hash': old['campaign_hash'],
        'scientific_config': science, 'native_training_config': _scientific_config(cfg),
        'quality_policy': QualityPolicy().to_dict(), 'sources': dict(sorted(registered_sources.items())),
        'required_phases': list(PHASES), 'core_panels': {'original_dev': 8, 'original_test': 16},
        'completion_requires_original_gradient_study': True}
    campaign = digest(identity)
    cfg.update(campaign_hash=campaign, run_id='v6_full_' + campaign[:16],
        hf_cache_repo_id='TimeLordRaps/rl43d-v6-full-cache-' + campaign[:16])
    cfg['output_dir'] = str(Path(output).resolve() / 'grading_v65' / campaign[:16])
    cfg['execution_provenance'] = execution_record(sources)
    if cfg['campaign_hash'] == old['campaign_hash'] or cfg['hf_cache_repo_id'] == old['hf_cache_repo_id']:
        raise RuntimeError('The new full-parameter campaign must not reuse the old experiment store.')
    if ranked_requested:
        from v6_topk import POLICY as RANKED_POLICY, PARENT as RANKED_PARENT, VERSION as RANKED_VERSION
        if campaign != RANKED_PARENT['campaign_hash']:
            raise RuntimeError('Ranked selection parent no longer matches the completed grading campaign.')
        parent_output = cfg['output_dir']
        identity = {'schema': RANKED_VERSION, 'parent_grade_snapshot': copy.deepcopy(RANKED_PARENT),
            'parent_campaign_definition': identity, 'selection_policy': copy.deepcopy(RANKED_POLICY),
            'sources': __import__('v6_execution_compat').ranked_identity_sources(sources), 'required_phases': list(PHASES),
            'regular_sft_training_count': 512, 'separate_study_control_count': 64,
            'heldout_policy': 'preserve existing development/test cohorts; no score-based heldout selection',
            'old_optimizer_state_reused': False}
        campaign = digest(identity)
        cfg.update(campaign_hash=campaign, run_id='v6_top512_' + campaign[:16],
            hf_cache_repo_id='TimeLordRaps/rl43d-v6-top512-' + campaign[:16],
            ranked_selection=copy.deepcopy(RANKED_POLICY), ranked_parent=copy.deepcopy(RANKED_PARENT),
            ranked_parent_output=parent_output, output_dir=str(Path(output).resolve()/'ranked512'/campaign[:16]),
            minimum_train_examples=512)
        cfg['execution_provenance'].update(schema=RANKED_VERSION,
            scientific_campaign_identity_preserved=False, campaign_identity_is_continuity_key_for_amendment=False,
            ranked_selection=copy.deepcopy(RANKED_POLICY), parent_grade_snapshot=copy.deepcopy(RANKED_PARENT),
            previous_judgments_rewritten=False, new_judge_calls_for_selection=0,
            memory_and_storage_execution_amendment='V6.6.11',
            exact_ranked_identity_source_inventory_preserved=True,
            admission_policy_changed=True, numeric_score_aggregation_changed=False,
            scope='New user-authorized ranked corpus/training identity; completed grading parent is read-only.')
    if drive_storage is not None:
        from v6_drive_store import ROOT_ID, VERSION as DRIVE_VERSION
        if (not ranked_requested or not isinstance(drive_storage, dict)
                or drive_storage != {'enabled': True, 'root_folder_id': ROOT_ID}):
            raise ValueError('Drive recovery must target the explicitly authorized private folder and existing ranked campaign.')
        cfg['drive_storage'] = copy.deepcopy(drive_storage)
        # Operational checkpoint cadence only; evaluation boundaries still save.
        cfg.update(checkpoint_every_steps=50, checkpoint_every_seconds=3600)
        cfg['execution_provenance']['drive_storage_amendment'] = {
            'revision': DRIVE_VERSION, 'root_folder_id': ROOT_ID,
            'scientific_identity_preserved': True, 'training_objective_and_optimizer_unchanged': True,
            'checkpoint_every_steps': 50, 'checkpoint_active_training_seconds': 3600,
            'retained_native_checkpoints': 'latest and selected-best, plus one incoming',
            'original_hf_payloads_read_only': True, 'final_hf_publication_unchanged': release_backend == 'huggingface',
            'hot_switch_of_running_workers': False, 'drive_live_transfer_tested_by_author': False,
            'deletion_scope': 'only superseded checkpoint binaries newly created by this Drive backend'}
    if release_backend == 'google_drive':
        if not cfg.get('drive_storage', {}).get('enabled'):
            raise ValueError('Drive publication requires the authorized Drive recovery backend.')
        if drive_release_folder_id is not None and not re.fullmatch(r'[A-Za-z0-9_-]+', str(drive_release_folder_id)):
            raise ValueError('Invalid Drive model release folder ID.')
        cfg.update(release_backend='google_drive', hf_read_only=True,
                   drive_release_folder_id=drive_release_folder_id)
        cfg['execution_provenance']['drive_release_amendment'] = {
            'revision': 'V6.6.17-drive-model-and-results',
            'model_dataset_benchmarks_and_study_destination': 'google_drive',
            'hf_writes_required': False, 'hf_publication_optional': True,
            'scientific_campaign_identity_preserved': True,
            'completed_training_reused_after_receipt_verification': True,
            'completed_export_exact_bytes_reused': True,
            'live_end_to_end_execution_verified_by_local_tests': False}
    return {'schema': SCHEMA, 'config': cfg, 'legacy_config': old, 'definition': identity,
            'source_directory': str(root), 'output': cfg['output_dir']}


class WorkerFailure(RuntimeError):
    pass


def invoke_worker(bundle_path, phase, context, *, pause=None, emit=print):
    """Fresh process, forwarded diagnostics, bounded heartbeat; no GPU in notebook."""
    from v6_runall_controller import RetryableStepError
    from v5_notebook_support import stop_owned_process
    bundle_path = Path(bundle_path).resolve()
    bundle = json.loads(bundle_path.read_text())
    output = Path(bundle['output'])
    stamp = uuid.uuid4().hex
    request = output / 'workflow' / 'requests' / (stamp + '.json')
    response = output / 'workflow' / 'responses' / (stamp + '.json')
    write_json(request, {'phase': phase, 'context': context, 'pause': pause, 'response': str(response)})
    command = [sys.executable, '-u', str(Path(bundle['source_directory']) / 'v6_worker.py'),
               str(bundle_path), str(request)]
    cfg = bundle['config']
    limit = cfg.get('worker_phase_timeout_seconds', {}).get(phase, cfg.get('worker_timeout_seconds'))
    if phase == 'hardware_smoke': limit = limit or 1500
    if limit is not None and (type(limit) not in (float,int) or limit <= 0):
        raise ValueError('An explicit worker timeout must be a positive number.')
    deadline = cfg.get('v6_session_deadline_unix')
    started = time.monotonic()
    from v6_training_memory import allocator_environment
    worker_environment = allocator_environment(dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1', TQDM_DISABLE='1'))
    with subprocess.Popen(command, cwd=bundle['source_directory'], start_new_session=True, env=worker_environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1) as worker:
        def forward_output():
            from v5_notebook_support import safe_text
            for line in iter(worker.stdout.readline, ''):
                emit(safe_text(line.rstrip('\n')), flush=True)
        forwarding=threading.Thread(target=forward_output, name='phase-output', daemon=True)
        forwarding.start()
        try:
            while True:
                if ((limit is not None and time.monotonic()-started >= limit) or
                    (deadline is not None and time.time() >= deadline)):
                    raise WorkerFailure('The explicitly configured worker/session budget ended; this phase remains incomplete: ' + phase)
                try:
                    code = worker.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    emit('[V6 run all] ' + phase + ' is active (' + str(int(time.monotonic()-started)) +
                         's); this invocation continues automatically.', flush=True)
        finally:
            # This owned session includes the independent export verifier and
            # renderer/compiler children. A dead parent may still have live
            # descendants, so cleanup also runs after normal parent exit.
            stop_owned_process(worker)
            forwarding.join(timeout=5)
    if not response.is_file():
        raise WorkerFailure('Worker exited without a verified result: ' + phase + ' (exit ' + str(code) + ')')
    envelope = json.loads(response.read_text())
    if envelope.get('kind') == 'retryable': raise RetryableStepError(envelope['record'])
    if envelope.get('kind') != 'result' or code:
        if envelope.get('traceback'):
            emit('[V6 worker diagnostic]\n' + str(envelope['traceback'])[-3000:], flush=True)
        raise WorkerFailure('Phase ' + phase + ' failed: ' + str(envelope.get('error', 'unknown worker error')))
    return envelope['result']


def run(*, legacy_cfg, config=None, output, source_directory=None, worker=None, controller_factory=None):
    """Run core release and the required original gradient study in one call."""
    from v6_runall_controller import RunAllController, RunAllPolicy, ReleaseContract
    bundle = configure(legacy_cfg=legacy_cfg, config=config, output=output, source_directory=source_directory)
    output = bundle['output']
    path = write_json(Path(output) / 'workflow' / 'invocation_config.json', bundle)
    cfg = bundle['config']
    policy = RunAllPolicy(**cfg.get('runall_policy', {'maximum_wall_seconds': None}))
    controller = (controller_factory or RunAllController)(Path(output) / 'workflow', cfg['run_id'], policy=policy)
    execute = worker or invoke_worker
    reconcile = lambda context, pause: execute(path, 'reconcile', context, pause=pause)
    for phase in PHASES:
        print('[run all] BEGIN ' + phase, flush=True)
        try:
            controller.run_step(phase, lambda context, phase=phase: execute(path, phase, context),
                reconcile=reconcile, resume_after_unknown_mutation=True)
        except BaseException:
            print('[run all] FAILED ' + phase, flush=True)
            raise
        print('[run all] COMPLETE ' + phase, flush=True)
    contract = ReleaseContract(model_repo_id=MODEL_ID, base_model_id=BASE_ID, base_model_revision=BASE_REVISION,
        dataset_repo_id=DATASET_ID, source_dataset_id=SOURCE_ID, source_dataset_revision=SOURCE_REVISION,
        required_benchmark_suites=('threejs-heldout-v1','threejs-visual-paired-v1','general-code-retention-v1'))
    def final(context):
        value = execute(path, 'verify_everything', context)
        gradient = value.get('gradient_study', {})
        if (gradient.get('status') != 'completed' or gradient.get('verified') is not True or
            gradient.get('evidence_published_verified') is not True):
            raise WorkerFailure('The requested original gradient study is incomplete; final disconnect confirmation is blocked.')
        return value
    return controller.finish(final, contract, reconcile=reconcile, resume_after_unknown_mutation=True)
