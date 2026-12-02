"""Pure-stdlib preregistration for the native full-parameter V6 gradient study.

Selection, panels, matched-dose arms and statistics are retained from the
immutable V5 protocol. Native training changes the scientific identity."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import random
from pathlib import Path
import sys
from statistics import mean

IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
EXECUTION_SOURCES = (
    'v6_gradient_protocol.py', 'v6_gradient_study.py', 'v6_gradient_evaluation.py',
    'v6_full_training.py', 'v6_checkpoint_io.py', 'v6_native_smoke.py',
    'v5_generation.py', 'v4_generation.py', 'v5_student.py', 'v5_campaign.py',
    'v5_judge.py', 'v5_renderer.py', 'v4_render_judge.py', 'v5_export.py',
    'v5_release_generation.py', 'v5_native_kernels.py', 'v5_runtime_assets.py',
    'v4_training.py', 'v5_hub.py', 'v5_storage.py', 'v5_data.py')

SCHEMA = 'rl43d-gradient-study-v6-full-parameter-1'
CONTEXT_LIMIT = 262144
SEEDS = (3407, 3408, 3409)
BASE_MODEL = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
JUDGE_MODEL = 'Qwen/Qwen3.8-27B'
JUDGE_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
STRATA = ('domain', 'complexity_band', 'voxel', 'length_band')
DEFAULTS = {
    'seed': 3407, 'selection_seed': 3407, 'seeds': list(SEEDS),
    'candidate_count': 500, 'control_count': 64, 'selected_count': 50,
    'group_sizes': [64] * 7 + [52], 'group_quotas': [6] * 7 + [5], 'global_spillover': 3,
    'search_loss_count': 16, 'search_probe_count': 8, 'confirm_test_count': 16,
    'existing_dev_count': 8, 'existing_test_count': 16,
    'visual_audit_count': 12, 'visual_audit_probe_count': 4, 'rubric_max_items': 6, 'pair_max_images': 6,
    'beam_width': 3, 'beam_max_depth': 13, 'beam_expansions_per_node': 4,
    'beam_patience': 2, 'beam_min_delta': 0.0, 'gradient_accumulation_steps': 4, 'arm_epochs': 1,
    'bootstrap_samples': 2000, 'confidence_level': .95, 'minimum_complete_task_fraction': .8,
}


class ProtocolError(ValueError):
    """Declared experiment cannot be conducted with these inputs."""


def digest(value):
    """Canonical SHA-256; NaN/Infinity and non-JSON inputs are rejected."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProtocolError(label + ' must be a positive integer.')
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(label + ' must be a nonempty string.')
    return value


def _tie(seed, label, ident):
    return digest([int(seed), label, str(ident)])


def build_protocol(cfg, *, parent_campaign_hash=None, source_hashes=None, overrides=None):
    """Freeze scientific definition; transient runtime fields are excluded.

    Only DEFAULTS settings are configurable. enabled/schema routing flags in
    cfg.gradient_study are ignored. Parent may attach regular_sft_baseline with
    exact immutable checkpoint identity before preregister_study; final manifest
    identity includes it. No GPU execution or upload occurs in this module.
    """
    settings = deepcopy(DEFAULTS)
    changes = {k: v for k, v in cfg.get('gradient_study', {}).items() if k not in {'enabled', 'schema'}}
    changes.update(overrides or {})
    unknown = set(changes) - set(settings)
    if unknown: raise ProtocolError('Unknown study settings: ' + ', '.join(sorted(unknown)))
    settings.update(changes)
    for key, value in DEFAULTS.items():
        if isinstance(value, int) and key not in {'seed', 'selection_seed'}: _positive(settings[key], key)
    for key in ('candidate_count', 'control_count', 'selected_count', 'group_sizes', 'group_quotas',
                'global_spillover', 'gradient_accumulation_steps', 'arm_epochs', 'beam_width',
                'beam_max_depth', 'beam_expansions_per_node'):
        if settings[key] != DEFAULTS[key]: raise ProtocolError('Fixed design setting differs: ' + key)
    if not _number(settings['beam_min_delta']) or settings['beam_min_delta'] < 0:
        raise ProtocolError('beam_min_delta must be finite and nonnegative.')
    for key in ('confidence_level', 'minimum_complete_task_fraction'):
        if not _number(settings[key]) or not 0 < settings[key] < 1: raise ProtocolError('Invalid ' + key)
    seeds = settings['seeds']
    if not isinstance(seeds, (list, tuple)) or len(seeds) != 3 or any(
        isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds) or len(set(seeds)) != 3:
        raise ProtocolError('Exactly three distinct nonnegative integer seeds are required.')
    settings['seeds'] = list(seeds)
    if settings['seed'] not in seeds or settings['selection_seed'] not in seeds:
        raise ProtocolError('Registration and selection seeds must be registered study seeds.')
    if settings['visual_audit_probe_count'] > settings['search_probe_count']:
        raise ProtocolError('Audit probe panel must fit the search probe panel.')
    pins = {'student_model_id': BASE_MODEL, 'student_revision': BASE_REVISION,
        'judge_model_id': JUDGE_MODEL, 'judge_revision': JUDGE_REVISION,
        'max_seq_length': CONTEXT_LIMIT, 'max_training_sequence_tokens': CONTEXT_LIMIT,
        'gradient_accumulation_steps': 4, 'training_method': 'full_parameter',
        'adapter_training': False}
    for key, value in pins.items():
        if cfg.get(key, value) != value: raise ProtocolError('Pinned campaign setting differs: ' + key)
    if cfg.get('training_method', 'full_parameter') != 'full_parameter' or cfg.get('adapter_training', False) is not False:
        raise ProtocolError('V6 gradient comparisons require native full-parameter training.')
    if cfg.get('load_in_4bit', False) or cfg.get('load_in_8bit', False):
        raise ProtocolError('Learner weights must remain native BF16.')
    if cfg.get('gradient_checkpointing', True) is not True:
        raise ProtocolError('Full-parameter activation checkpointing is required.')
    if cfg.get('precision', 'bfloat16') != 'bfloat16':
        raise ProtocolError('Native learner precision must be bfloat16.')
    if str(cfg.get('optimizer', 'adamw8bit')).lower() != 'adamw8bit':
        raise ProtocolError('Study requires campaign AdamW8bit optimizer.')
    parent = _text(parent_campaign_hash or cfg.get('campaign_hash'), 'parent_campaign_hash')
    hashes = dict(source_hashes if source_hashes is not None else cfg.get('source_hashes', {}))
    if not hashes or any(not isinstance(k, str) or not isinstance(v, str) or len(v) != 64
                        or any(c not in '0123456789abcdef' for c in v) for k, v in hashes.items()):
        raise ProtocolError('Source module SHA-256 hashes are required.')
    definition = {'schema': SCHEMA, 'parent_campaign_hash': parent, 'source_hashes': hashes, 'settings': settings,
        'student': {**pins, 'precision': 'bfloat16', 'optimizer': 'adamw8bit',
            'all_native_parameters_optimizer_enabled': True,
            'vision_encoder_frozen': False, 'pixel_conditioned_training': False,
            'learning_rate': float(cfg.get('sft_learning_rate', 2e-5)),
            'sft_min_learning_rate': float(cfg.get('sft_min_learning_rate', 2e-6)),
            'warmup_ratio': float(cfg.get('warmup_ratio', .05)),
            'head_chunk_tokens': int(cfg.get('head_chunk_tokens', 128)),
            'native_parity_tolerance': float(cfg.get('native_parity_tolerance', .06)),
            'learning_rate_schedule': 'v5_student.learning_rate: linear warmup then cosine decay; primary arms share registered13-step prefix; quality500 uses125steps.',
            'weight_decay': float(cfg.get('weight_decay', .01)), 'max_grad_norm': float(cfg.get('max_grad_norm', 1.)),
            'whole_examples': True, 'truncate': False, 'gradient_checkpointing': True,
            'attention_implementation': str(cfg.get('attention_implementation', 'sdpa')),
            'initialization': 'Same pinned native pretrained weights; identical native parameters, optimizer and RNG state within each training seed.'},
        'judge': {'model_id': JUDGE_MODEL, 'revision': JUDGE_REVISION, 'precision': 'nf4',
            'fresh_render_required': True, 'maximum_images_per_scene': int(cfg.get('judge_max_images', 3)),
            'rubric_max_items': settings['rubric_max_items'], 'pair_max_images': settings['pair_max_images'],
            'grading_policy': deepcopy(cfg.get('grading_policy')),
            'rubric_bound_scope': 'items per call; complete source ledger is paged when grading_policy is set',
            'rubric_rule': 'Generate task-only quoted-evidence rubric before any candidate output; freeze and reuse.',
            'comparison': 'Blinded candidate/reference render pairs; retain exact image identities.'}}
    definition.update(_scientific_contract(settings))
    from v6_full_training import resolve_config, _scientific_config
    definition['native_training_config'] = _scientific_config(resolve_config(cfg))
    definition['curation_provenance'] = deepcopy(cfg.get('curation_provenance'))
    definition['native_state_evidence'] = {
        'rollback': 'Pinned base or complete native disk snapshot, including optimizer, model buffers and RNG.',
        'transient_witness': 'At most 64 deterministic values per tensor, complete execution recipe, optimizer samples and full RNG; not an all-tensor digest.',
        'native_update_proof': 'Full tensor digests before and after the first actual native optimizer update.',
        'retained_checkpoint': 'Exact serialized native weight files and segmented optimizer/RNG payload hashes.',
        'materialization': 'One native policy at a time; recorded full weight files must match and resumed generation cannot mix different inference bundles.',
        'replay_measurement_guard': 'Replayed selected probes and promoted nodes must reproduce complete registered search-loss measurements; a mismatch blocks that comparison.',
        'replay_compute': 'Disk retention and runtime recovery can add executions and forward-only verification beyond the scientific 1629-update bound; count actual work separately.',
        'local_snapshot_slots': 2,
        'ordinary_arm_snapshot_cadence': '25 updates or 15 minutes, plus final endpoints; each completed update still has verified compact evidence.',
        'no_claim_of_every_transient_tensor_being_hashed': True}
    definition['definition_hash'] = digest(definition)
    return definition


def verify_execution(cfg, definition, *, directory=None):
    """Check source bytes and the complete native scientific config on resume."""
    _validate_definition(definition)
    registered = definition['source_hashes']
    supplied = cfg.get('source_hashes', {})
    if set(EXECUTION_SOURCES) - set(registered):
        raise ProtocolError('The execution protocol does not bind every native study dependency.')
    root = Path(directory) if directory is not None else Path(__file__).resolve().parent
    for name, expected in registered.items():
        if Path(name).name != name or name in ('.', '..'):
            raise ProtocolError('Unsafe source inventory name.')
        if supplied.get(name) != expected:
            raise ProtocolError('Supplied source inventory differs from the registered study: ' + name)
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ProtocolError('Executing source bytes differ from the registered study: ' + name)
        loaded = sys.modules.get(name[:-3]) if name.endswith('.py') else None
        imported = getattr(loaded, 'IMPORTED_SOURCE_SHA256', None)
        if imported is not None and imported != expected:
            raise ProtocolError('An already-imported module predates the registered source bytes: ' + name)
    from v6_full_training import resolve_config, _scientific_config
    if definition.get('native_training_config') != _scientific_config(resolve_config(cfg)):
        raise ProtocolError('Native precision, attention, optimizer, dose or other scientific settings changed.')
    if definition.get('curation_provenance') != cfg.get('curation_provenance'):
        raise ProtocolError('Immutable curation ancestry changed across study execution.')
    return True


def _scientific_contract(settings):
    return {
        'selection': {
            'quality_rank': 'Descending accepted fresh-render quality_100; seeded hash breaks ties.',
            'utility': 'before_loss - after_loss; positive means improvement.',
            'loss_reduction': 'Mean per-task supervised-token-normalized NLL on fixed search-loss panel.',
            'candidate_update': 'Actual optimizer update from exactly restored initial state at selection_seed only.',
            'selection_seed_limitation': 'Candidate screening is performed at one selection seed. All seeds start from identical pretrained native weights; order/RNG seeds do not constitute independent pretrained initializations.',
            'search_data_only': True, 'confirmation_outcomes_may_select_candidates': False,
            'control_universe': 'Accepted eligible original/repaired targets outside top500.',
            'control_limit': 'Does not compare against rejected, unknown, unrendered, or all source examples.',
            'group_rule': '6 per64 group, 5 per52 group, then3 global spillover =50.',
            'unknown_rule': 'Unknown is missing evidence, never zero or evidence of inferiority.',
            'beam_rule': 'Recompute actual updates at each restored branch; top4 expansions plus cached no-op; width3.',
            'beam_stop': 'No-op/shorter branch wins ties; stop after patience without sufficient search-loss gain.',
            'audit_rule': '3 each from low/middle/high candidate utility and outside controls, before visual outcomes.'},
        'arms': {
            'random50': {'pool': 'top500', 'example_cap': 50, 'order': 'seeded shuffle'},
            'quality50': {'pool': 'highest fresh-quality rows', 'example_cap': 50, 'order': 'seeded shuffle'},
            'gradient50': {'pool': 'exact realized backtracking support', 'example_cap': 50, 'order': 'seeded shuffle'},
            'backtracking50': {'pool': 'utility-selected50', 'example_cap': 50, 'order': 'actual beam search; possible early stop'},
            'quality500': {'pool': 'top500', 'examples': 500, 'order': 'seeded shuffle', 'descriptive_unmatched_dose': True}},
        'dose': {'epochs': 1, 'accumulation': 4, 'nominal_updates_50': 13, 'nominal_updates_500': 125,
            'final_window_examples_50': 2, 'window_loss_normalization': 'supervised tokens',
            'learning_rate_prefix': 'All primary arms use the same first n optimizer steps of the registered13-step schedule; do not rescale cosine after early stop.',
            'early_stop_matching': 'After search realizes n<=50, random and quality use n; gradient shuffles the exact n support; n=0 is no update.',
            'limit': 'Primary arms match realized example exposures and nominal updates, not necessarily tokens. quality500 and existing regular SFT have larger unmatched doses.',
            'selection_cost_separate': True},
        'evaluation': {
            'primary_metric': 'paired per-task quality_100 difference on fresh confirmation renders',
            'primary_comparison': 'backtracking50 minus random50',
            'secondary_comparisons': ['backtracking50 minus quality50', 'backtracking50 minus gradient50', 'gradient50 minus quality50'],
            'same_fresh_panel_baselines': ['base', 'completed_regular_sft'],
            'prior_stage_dev_test': 'Contextual only; do not replace fresh confirmation.',
            'interval': 'Task bootstrap after averaging paired seed differences; all seeds required per primary task.',
            'secondary_intervals': 'Exploratory, unadjusted for multiple comparisons.',
            'unknown_is_visual_zero': False, 'judge_confidence_is_statistical_ci': False,
            'save_raw_generations_renders_rubrics_ratings': True, 'global_optimality_proof': False,
            'independent_human_judge_validation': False,
            'vision_preservation': 'Text-only full-parameter training supplies no image supervision; optimizer-enabled vision weights may receive no gradient, and preserved image-conditioned behavior is not established.'},
        'compute_budgets': {
            'candidate_updates': 564,
            'candidate_updates_definition': 'Unique scored single-example probes; additional materialization replays are counted below.',
            'beam_update_trials_per_training_seed_max': 4 * (1 + 12 * 3),
            'beam_update_trials_all_training_seeds_max': 3 * 4 * (1 + 12 * 3),
            'beam_trial_definition': 'New scored parent/window candidates; a selected candidate is replayed once to persist its exact checkpoint.',
            'audit_materialization_replay_updates_max': settings['visual_audit_count'],
            'beam_materialization_replay_updates_per_seed_max': 13 * 3,
            'beam_optimizer_executions_per_seed_max': 4 * (1 + 12 * 3) + 13 * 3,
            'beam_optimizer_executions_all_seeds_max': 3 * (4 * (1 + 12 * 3) + 13 * 3),
            'primary_control_arm_optimizer_updates_all_seeds_max': 3 * 3 * 13,
            'quality500_optimizer_updates_all_seeds': 3 * 125,
            'planned_optimizer_executions_max_excluding_interrupted_replays':
                564 + settings['visual_audit_count'] + 3 * (4 * (1 + 12 * 3) + 13 * 3) + 3 * 3 * 13 + 3 * 125,
            'examples_per_beam_update_max': 4,
            'loss_tasks_per_score': settings['search_loss_count'],
            'visual_audit_policies_max': settings['visual_audit_count'],
            'visual_audit_tasks_per_policy': settings['visual_audit_probe_count'],
            'confirmation_arm_generations_max': 5 * 3 * settings['confirm_test_count'],
            'confirmation_baseline_generations_max': 2 * settings['confirm_test_count'],
            'confirmation_generation_seed_rule': 'One fixed matched generation seed per task, shared by all policies and training seeds; each baseline is generated once per task.',
            'confirmation_generations_max': (5 * 3 + 2) * settings['confirm_test_count'],
            'visual_audit_baseline_generations_max': 2 * settings['visual_audit_probe_count'],
            'visual_audit_generations_max': (settings['visual_audit_count'] + 2) * settings['visual_audit_probe_count'],
            'confirmation_pairs_max': (1 + 2 * 5 * 3 + 4 * 3) * settings['confirm_test_count'],
            'audit_pairs_max': (1 + settings['visual_audit_count']) * settings['visual_audit_probe_count'],
            'pair_position_calls_per_eligible_pair': 2,
            'legacy_budget_correction': 'V5 planned up to96 baseline confirmation generations, while its actual shared-seed evaluator generated32. V6 declares the preserved evaluator workload explicitly.',
            'no_op_uses_cached_score': True,
            'limit': 'Nominal planned bounds include intentional checkpoint-materialization replays. Interrupted/uncommitted work may repeat and is not covered by these counts; setup, calibration, forward-only loss/generation, IO, seconds and GPU memory are separate.'}}


def _validate_definition(protocol):
    body = {k: v for k, v in protocol.items() if k not in {'definition_hash', 'regular_sft_baseline'}}
    if protocol.get('schema') != SCHEMA or digest(body) != protocol.get('definition_hash'):
        raise ProtocolError('Study definition identity mismatch.')


def strata(task):
    """Source annotations describe coverage, not observed model difficulty."""
    return {k: str(bool(task.get(k))) if k == 'voxel' else str(task.get(k, 'unmeasured')) for k in STRATA}


def task_identity(task):
    """Bind canonical prompt, component, exact target and reasoning content."""
    ident = _text(task.get('task_id'), 'task_id')
    result = {key: _text(task.get(key), ident + '.' + key)
              for key in ('task_id', 'component_id', 'prompt_sha256', 'reference_sha256')}
    for field, hash_field in (('prompt_text', 'prompt_sha256'), ('reference_html', 'reference_sha256'),
                             ('target_response', 'target_response_sha256'), ('reasoning_content', 'reasoning_sha256')):
        value = task.get(field)
        if value is not None:
            if not isinstance(value, str): raise ProtocolError(ident + ': nontext ' + field)
            computed = _text_hash(value)
            if task.get(hash_field) is not None and task[hash_field] != computed:
                raise ProtocolError(ident + ': content hash mismatch for ' + field)
            result[hash_field] = computed
        elif hash_field not in result: result[hash_field] = task.get(hash_field)
    result.update({key: task.get(key) for key in ('source_id', 'source_split', 'partition',
                    'target_kind', 'reasoning_kind', 'source_revision')})
    result['strata'] = strata(task)
    return result


def _population_identity(task):
    """Bind normalization-failure audit rows without making them eligible tasks.

    campaign.prepare intentionally retains rows lacking target/component hashes
    for the full source denominator. Only its explicit quarantine schema gets
    this exception. Incomplete eligible or ordinary normalized rows still fail.
    """
    if (task.get('partition') == 'quarantine' and task.get('is_training_eligible') is False
            and task.get('quarantine_reason') == 'source_normalization_failed'):
        ident = _text(task.get('task_id'), 'audit.task_id')
        source = _text(task.get('source_id'), 'audit.source_id')
        prompt = task.get('prompt_text')
        if task.get('source_split') not in {'train', 'validation'} or not isinstance(prompt, str):
            raise ProtocolError('Malformed normalization-failure source audit record.')
        return {'task_id': ident, 'source_id': source, 'source_split': task['source_split'],
            'partition': 'quarantine', 'is_training_eligible': False, 'audit_only': True,
            'quarantine_reason': 'source_normalization_failed',
            'prompt_sha256': _text_hash(prompt) if prompt.strip() else None,
            'record_sha256': digest(task)}
    return task_identity(task)


def _unique(rows, label):
    ids = [_text(t.get('task_id'), label + '.task_id') for t in rows]
    if len(ids) != len(set(ids)): raise ProtocolError(label + ' contains duplicate task IDs.')


def assert_panel_disjoint(panels):
    """Reject cross-panel AND within-panel duplicate component/prompt/reference/ID."""
    for key in ('task_id', 'component_id', 'prompt_sha256', 'reference_sha256'):
        seen = {}
        for panel, tasks in panels.items():
            for task in tasks:
                value = _text(task.get(key), str(panel) + '.' + key)
                if value in seen: raise ProtocolError(f'Leakage or duplicate by {key}: {seen[value]} / {panel}.')
                seen[value] = panel
    return True


def _excluded_keys(tasks):
    return {key: {t.get(key) for t in tasks if t.get(key) is not None}
            for key in ('task_id', 'component_id', 'prompt_sha256', 'reference_sha256')}


def _overlaps(task, excluded):
    return any(task.get(k) in values for k, values in excluded.items() if task.get(k) is not None)


def stratified_sample(tasks, count, *, seed=3407, label='sample'):
    """Hamilton proportional joint-stratum allocation, then seeded hash sampling.

    No score access. Proportions are preserved up to rounding; rare-stratum
    coverage is not guaranteed. Insufficient population raises, never shrinks.
    """
    _positive(count, 'count'); tasks = list(tasks); _unique(tasks, label)
    if len(tasks) < count: raise ProtocolError(f'{label} needs {count} eligible tasks; only {len(tasks)} exist. No shrinking.')
    buckets = defaultdict(list)
    for task in tasks: buckets[tuple(strata(task).values())].append(task)
    quotas = {k: len(rows) * count // len(tasks) for k, rows in buckets.items()}
    remainder = sorted(buckets, key=lambda k: (-(len(buckets[k]) * count % len(tasks)), _tie(seed, label + ':quota', k)))
    for key in remainder[:count - sum(quotas.values())]: quotas[key] += 1
    selected = []
    for key, rows in buckets.items():
        selected.extend(sorted(rows, key=lambda t: (_tie(seed, label + ':within', t['task_id']), t['task_id']))[:quotas[key]])
    return sorted(selected, key=lambda t: (_tie(seed, label + ':order', t['task_id']), t['task_id']))


def coverage_report(tasks):
    tasks = list(tasks)
    return {'count': len(tasks), 'marginals': {k: dict(sorted(Counter(strata(t)[k] for t in tasks).items())) for k in STRATA}}


def _accepted_record(task):
    record = task_identity(task)
    if task.get('source_split') != 'train' or task.get('partition') != 'train' or task.get('is_training_eligible') is not True:
        raise ProtocolError(record['task_id'] + ': not an eligible training target.')
    if task.get('duplicate_representative') is False or task.get('quarantine_reason'):
        raise ProtocolError(record['task_id'] + ': quarantined/nonrepresentative target.')
    if task.get('length_admission', {}).get('accepted') is False or task.get('provenance', {}).get('truncation_applied') is True:
        raise ProtocolError(record['task_id'] + ': rejected or truncated complete target.')
    tokens = task.get('sequence_tokens')
    if tokens is not None and (not isinstance(tokens, int) or isinstance(tokens, bool) or not 0 < tokens <= CONTEXT_LIMIT):
        raise ProtocolError(record['task_id'] + ': invalid complete sequence length.')
    admission = task.get('quality_admission') or {}
    decision = admission.get('decision') or {}
    quality = decision.get('quality_100')
    if decision.get('accepted') is not True or decision.get('fresh_render_verified') is not True or not _number(quality) or not 0 <= quality <= 100:
        raise ProtocolError(record['task_id'] + ': accepted fresh-render quality evidence required.')
    supplied = task.get('fresh_quality_score100', quality)
    if not _number(supplied) or not math.isclose(supplied, quality, abs_tol=1e-8):
        raise ProtocolError(record['task_id'] + ': verified quality differs from selected-target admission.')
    for key in ('record_path', 'judge_fingerprint', 'original_id'):
        _text(admission.get(key), record['task_id'] + '.quality_admission.' + key)
    record.update(quality_100=float(supplied), quality_admission=deepcopy(admission),
        quality_evidence=deepcopy(task.get('quality_evidence')),
        repair_lineage_sha256=digest(task['repair_lineage']) if task.get('repair_lineage') else None,
        sequence_tokens=tokens)
    return record


def preregister_study(protocol, accepted_tasks, population_tasks, benchmark_tasks, *,
                      dev_loss_tasks=(), excluded_tasks=()):
    """Bind immutable study BEFORE outcomes; callers verify source artifacts first.

    Fresh quality ranks accepted originals/repairs, never previews. Unused
    validation/dev supplies loss16 and probe8; unused validation/test supplies
    confirmation16. Prior DEV8/TEST16 and regular loss32 are excluded by
    component/prompt/reference/ID. Insufficient data raises, never shrinks.
    task_records contains FULL rows; panels[name] has task_ids and identity
    records. Optional definition.regular_sft_baseline is bound by the final hash.
    """
    _validate_definition(protocol); settings = protocol['settings']
    accepted_tasks, population_tasks, benchmark_tasks = map(list, (accepted_tasks, population_tasks, benchmark_tasks))
    dev_loss_tasks, excluded_tasks = list(dev_loss_tasks), list(excluded_tasks)
    for name, rows in (('accepted', accepted_tasks), ('population', population_tasks), ('benchmark', benchmark_tasks)):
        _unique(rows, name)
    accepted = [_accepted_record(t) for t in accepted_tasks]
    assert_panel_disjoint({'accepted_train': accepted})
    if len(accepted) < 564:
        raise ProtocolError(f'Need at least564 fresh accepted targets; only {len(accepted)} exist.')
    seed = settings['seed']
    ranked = sorted(accepted, key=lambda t: (-t['quality_100'], _tie(seed, 'quality', t['task_id']), t['task_id']))
    if protocol.get('ranked_selection'):
        ranked = sorted(accepted, key=lambda t: t['quality_admission']['rank'])
    candidates = ranked[:500]; candidate_ids = [t['task_id'] for t in candidates]
    by_accepted = {t['task_id']: t for t in accepted_tasks}
    outside = [by_accepted[t['task_id']] for t in ranked[500:]]
    if protocol.get('ranked_selection'):
        outside = [t for t in outside if t.get('quality_admission',{}).get('selection_role') == 'study_control']
        if len(outside) != 64 or any(by_accepted[i].get('quality_admission',{}).get('selection_role') != 'train' for i in candidate_ids):
            raise ProtocolError('Top512 study controls must be64 separately ranked rows outside regular SFT.')
    controls_full = stratified_sample(outside, 64, seed=seed, label='outside_top500_controls')
    controls = [_accepted_record(t) for t in controls_full]
    existing = {name: [task_identity(t) for t in benchmark_tasks if t.get('benchmark_split', t.get('partition')) == name]
                for name in ('dev', 'test')}
    for name, rows in existing.items():
        if len(rows) != settings['existing_' + name + '_count']:
            raise ProtocolError('Existing ' + name + ' panel has an unexpected size.')
        if any(t['source_split'] != 'validation' or t['partition'] != name for t in rows):
            raise ProtocolError('Existing benchmark is outside its declared official validation partition.')
    assert_panel_disjoint(existing)
    prior_records = [task_identity(t) for t in benchmark_tasks + dev_loss_tasks + excluded_tasks]
    population_records = [_population_identity(t) for t in population_tasks]
    by_population = {t['task_id']: t for t in population_tasks}
    for target in accepted:
        original = by_population.get(target['quality_admission']['original_id'])
        if original is None or any(target.get(k) != original.get(k) for k in ('component_id', 'source_id', 'source_split', 'prompt_sha256')):
            raise ProtocolError('Accepted target does not bind its original source population identity.')
    train_population = [t for t in population_records if t.get('source_split') == 'train']
    exclusions = _excluded_keys(prior_records + train_population + accepted)
    eligible = [t for t in population_tasks if t.get('source_split') == 'validation'
        and t.get('partition') in {'dev', 'test'} and t.get('is_training_eligible') is False
        and t.get('duplicate_representative') is not False and not t.get('quarantine_reason')
        and t.get('length_admission', {}).get('accepted') is not False and not _overlaps(t, exclusions)]
    dev = [t for t in eligible if t['partition'] == 'dev']
    test = [t for t in eligible if t['partition'] == 'test']
    loss = stratified_sample(dev, settings['search_loss_count'], seed=seed, label='search_loss')
    loss_exclusions = _excluded_keys(loss)
    probe = stratified_sample([t for t in dev if not _overlaps(t, loss_exclusions)],
        settings['search_probe_count'], seed=seed, label='search_probe')
    confirm = stratified_sample(test, settings['confirm_test_count'], seed=seed, label='confirm_test')
    panels_full = {'search_loss': loss, 'search_dev_probe': probe, 'confirm_test': confirm}
    return _bind_registration(protocol, accepted, candidates, controls, outside, controls_full,
        population_records, prior_records, existing, panels_full, by_accepted)


def _bind_registration(protocol, accepted, candidates, controls, outside, controls_full,
                       population_records, prior_records, existing, panels_full, by_accepted):
    settings = protocol['settings']; candidate_ids = [t['task_id'] for t in candidates]
    panels = {name: {'task_ids': [t['task_id'] for t in rows], 'records': [task_identity(t) for t in rows]}
              for name, rows in panels_full.items()}
    assert_panel_disjoint({'candidates': candidates, 'controls': controls, 'existing_dev': existing['dev'],
        'existing_test': existing['test'], **{name: p['records'] for name, p in panels.items()}})
    prior_exclusions = _excluded_keys(prior_records)
    if any(_overlaps(t, prior_exclusions) for rows in panels_full.values() for t in rows):
        raise ProtocolError('New holdout overlaps previously used evaluation or selection data.')
    groups, offset = [], 0
    for index, (size, quota) in enumerate(zip(settings['group_sizes'], settings['group_quotas'])):
        groups.append({'group_id': f'group_{index:02d}', 'size': size, 'quota': quota,
                       'task_ids': candidate_ids[offset:offset + size]})
        offset += size
    records = {t['task_id']: deepcopy(t) for rows in (
        [by_accepted[i] for i in candidate_ids], controls_full, *panels_full.values()) for t in rows}
    body = {'schema': SCHEMA, 'definition': deepcopy(protocol), 'registration_before_study_outcomes': True,
        'accepted_pool_count': len(accepted), 'outside_top500_count': len(outside),
        'source_population_counts': {'total': len(population_records),
            'normalization_failure_audit_only': sum(t.get('audit_only') is True for t in population_records),
            'normalized': sum(t.get('audit_only') is not True for t in population_records)},
        'accepted_pool_sha256': digest(sorted(accepted, key=lambda t: t['task_id'])),
        'source_population_sha256': digest(sorted(population_records, key=lambda t: t['task_id'])),
        'prior_evaluation_sha256': digest(sorted(prior_records, key=lambda t: (t['task_id'], digest(t)))),
        'candidate_ids': candidate_ids, 'control_ids': [t['task_id'] for t in controls],
        'groups': groups, 'panels': panels, 'existing_panels': existing,
        'audit_probe_task_ids': panels['search_dev_probe']['task_ids'][:settings['visual_audit_probe_count']],
        'task_records': records, 'candidate_records': candidates, 'control_records': controls,
        'coverage': {'candidates': coverage_report([by_accepted[i] for i in candidate_ids]),
                     'controls': coverage_report(controls_full), 'outside_pool': coverage_report(outside)},
        'limitations': [protocol['selection']['control_limit'], protocol['dose']['limit'],
            'Fixed-cohort base/optimizer-specific utility is not proof of globally best gradients.',
            'Visual quality does not verify original reasoning traces.',
            'Unrecorded prior external use of holdout prompts cannot be ruled out by this manifest.']}
    protocol_hash = digest(body)
    return {**body, 'protocol_hash': protocol_hash, 'study_dir': 'gradient_studies/' + protocol_hash}


def validate_manifest(manifest):
    """Reject mutations of registered data, evidence, settings or source hashes."""
    _validate_definition(manifest['definition'])
    body = {k: v for k, v in manifest.items() if k not in {'protocol_hash', 'study_dir'}}
    if digest(body) != manifest.get('protocol_hash') or manifest.get('study_dir') != 'gradient_studies/' + manifest.get('protocol_hash', ''):
        raise ProtocolError('Study identity mismatch; do not reuse outcomes or checkpoints.')
    return True


def assert_resume_identity(saved, expected):
    validate_manifest(saved); validate_manifest(expected)
    if saved['protocol_hash'] != expected['protocol_hash']:
        raise ProtocolError('Resume refused: data, panels, sources or settings differ.')
    return True


def normalize_utility(row):
    """Positive measured utility is before_loss minus after_loss.

    status='ok' requires finite nonnegative per-task-mean before/after NLLs.
    Failed/unknown terminal rows preserve reasons and receive utility=None.
    Worker remains responsible for proving actual update/state-restoration.
    """
    result = deepcopy(row); _text(result.get('task_id'), 'utility.task_id')
    # Preserve invalid numeric diagnostics as explicit strings; JSON NaN/Inf
    # cannot enter a resumable identity or masquerade as a measured utility.
    for key in ('before_loss', 'after_loss', 'utility'):
        value = result.get(key)
        if value is not None and not _number(value):
            result.setdefault('invalid_numeric_diagnostics', {})[key] = repr(value)[:160]
            result[key] = None
    if result.get('status') != 'ok':
        result['utility'] = None; result.setdefault('reason', 'not_a_valid_measured_update')
        return result
    before, after = result.get('before_loss'), result.get('after_loss')
    if not _number(before) or not _number(after) or min(before, after) < 0:
        result.update(status='unknown', utility=None, reason='missing_or_invalid_before_after_loss')
        return result
    utility = float(before - after)
    supplied = result.get('utility')
    if supplied is not None and (not _number(supplied) or not math.isclose(supplied, utility, rel_tol=1e-10, abs_tol=1e-12)):
        raise ProtocolError('Recorded utility disagrees with before_loss minus after_loss.')
    result['utility'] = utility
    return result


def _utility_index(manifest, utility_rows, seed, require_candidates=True):
    rows = [normalize_utility(r) for r in utility_rows]; _unique(rows, 'utility')
    allowed = set(manifest['candidate_ids'] + manifest['control_ids'])
    for row in rows:
        if row['task_id'] not in allowed or (row.get('seed') is not None and row['seed'] != seed):
            raise ProtocolError('Utility row belongs to another pool or seed.')
        if row.get('protocol_hash') is not None and row['protocol_hash'] != manifest['protocol_hash']:
            raise ProtocolError('Utility row belongs to another study identity.')
    for key in ('parent_state_identity', 'parent_parameter_sha256'):
        supplied = [row.get(key) for row in rows if row.get(key) is not None]
        if len({digest(value) for value in supplied}) > 1:
            raise ProtocolError('Candidate utilities do not share an identical initial ' + key + '.')
    before_losses = [row['before_loss'] for row in rows if row.get('utility') is not None]
    if before_losses and not all(math.isclose(value, before_losses[0], rel_tol=1e-8, abs_tol=1e-10) for value in before_losses):
        raise ProtocolError('Candidate utilities used different initial held-out losses.')
    by_id = {r['task_id']: r for r in rows}
    missing = set(manifest['candidate_ids']) - set(by_id)
    if require_candidates and missing:
        raise ProtocolError(f'Candidate probing unfinished: {len(missing)} terminal records missing.')
    return rows, by_id


def select_gradient_top50(manifest, utility_rows, *, seed=3407):
    """Select7x6+5 quota winners plus3 global remaining winners, exactly50.

    Every candidate needs a terminal row, including explicit unknowns. Unknown
    candidates are unresolved, not inferior. Negative utilities remain negative;
    exact50 does not promise50 individually beneficial examples.
    """
    validate_manifest(manifest)
    if seed != manifest['definition']['settings']['selection_seed']:
        raise ProtocolError('Utility selection must use the registered selection seed.')
    rows, by_id = _utility_index(manifest, utility_rows, seed)
    def rank(ident): return (-by_id[ident]['utility'], _tie(seed, 'utility', ident), ident)
    selected, groups = [], []
    for group in manifest['groups']:
        valid = sorted([i for i in group['task_ids'] if by_id[i]['utility'] is not None], key=rank)
        if len(valid) < group['quota']:
            raise ProtocolError(group['group_id'] + ': insufficient valid utility measurements for fixed quota.')
        chosen = valid[:group['quota']]; selected.extend(chosen)
        groups.append({'group_id': group['group_id'], 'quota_selected_ids': chosen,
                       'valid_count': len(valid), 'unknown_count': group['size'] - len(valid)})
    chosen_set = set(selected)
    remaining = sorted([i for i in manifest['candidate_ids'] if i not in chosen_set and by_id[i]['utility'] is not None], key=rank)
    if len(remaining) < 3: raise ProtocolError('Insufficient valid remaining candidates for3 spillover slots.')
    spillover = remaining[:3]; selected += spillover
    if len(selected) != 50 or len(set(selected)) != 50: raise ProtocolError('Expected exactly50 distinct selections.')
    valid_count = sum(by_id[i]['utility'] is not None for i in manifest['candidate_ids'])
    result = {'protocol_hash': manifest['protocol_hash'], 'seed': seed, 'selection_seed': seed,
        'selected_ids': sorted(selected, key=rank), 'group_selections': groups, 'global_spillover_ids': spillover,
        'candidate_count': 500, 'valid_utility_count': valid_count, 'unknown_utility_count': 500 - valid_count,
        'selected_positive_utility_count': sum(by_id[i]['utility'] > 0 for i in selected),
        'utility_rows_sha256': digest(sorted(rows, key=lambda r: r['task_id'])),
        'unknowns_were_scored_as_zero': False,
        'claim': 'Quota-constrained selection among valid measurements; unknown candidates remain unresolved.'}
    result['selection_hash'] = digest(result)
    return result


def visual_audit_ids(manifest, utility_rows, count=12, *, seed=3407):
    """Choose balanced audit strata before observing candidate visual outcomes.

    Returns list of {task_id,stratum,reason,utility,selection_seed}. Equal counts
    come from low/middle/high valid-utility candidate rank terciles and valid
    outside-top500 controls; source joint strata guide sampling inside each.
    All candidate/control probes must have terminal records. Unknowns cannot
    be sampled as zero utility. This is a bounded diagnostic sample, not a
    probability sample estimating global gradient optimality.
    """
    validate_manifest(manifest); _positive(count, 'visual audit count')
    if count != manifest['definition']['settings']['visual_audit_count'] or count % 4:
        raise ProtocolError('Audit count must equal registered count and divide into four equal strata.')
    if seed != manifest['definition']['settings']['selection_seed']:
        raise ProtocolError('Visual audit uses registered selection seed.')
    _, by_id = _utility_index(manifest, utility_rows, seed)
    if set(manifest['control_ids']) - set(by_id): raise ProtocolError('Outside-control probing is unfinished.')
    valid = sorted([i for i in manifest['candidate_ids'] if by_id[i]['utility'] is not None],
        key=lambda i: (by_id[i]['utility'], _tie(seed, 'audit:rank', i), i))
    thirds = {'low_utility': valid[:len(valid) // 3],
              'middle_utility': valid[len(valid) // 3:2 * len(valid) // 3],
              'high_utility': valid[2 * len(valid) // 3:],
              'outside_top500_control': [i for i in manifest['control_ids'] if by_id[i]['utility'] is not None]}
    result = []
    for label, ids in thirds.items():
        selected = stratified_sample([manifest['task_records'][i] for i in ids], count // 4,
            seed=seed, label='visual_audit:' + label)
        for task in selected:
            result.append({'task_id': task['task_id'], 'stratum': label,
                'reason': 'Seeded proportional source-stratum sample from ' + label + ' before any audit visual outcomes.',
                'utility': by_id[task['task_id']]['utility'], 'selection_seed': seed,
                'eligible_stratum_count': len(ids)})
    return result


def arm_orders(manifest, selection, *, seed=3407, backtracking_order=None):
    """Return one-pass orders, matching realized backtracking exposure count.

    Without actual backtracking_order, nominal plans contain50 and beam order is
    None. With actual prefix n<=50, random/quality have n; gradient shuffles the
    identical realized support. n=0 is explicitly empty/no-update, never padded.
    quality500 remains one-pass descriptive larger-dose arm. Its name does not
    imply a dose-matched result. No branch search is simulated here.
    """
    validate_manifest(manifest)
    body = {k: v for k, v in selection.items() if k != 'selection_hash'}
    if selection.get('selection_hash') != digest(body) or selection.get('protocol_hash') != manifest['protocol_hash']:
        raise ProtocolError('Selection identity differs from this study.')
    settings = manifest['definition']['settings']
    if seed not in settings['seeds'] or selection.get('seed') != settings['selection_seed']:
        raise ProtocolError('Selection/training seed was not preregistered.')
    candidates, selected = list(manifest['candidate_ids']), list(selection['selected_ids'])
    chosen = None if backtracking_order is None else list(backtracking_order)
    if chosen is not None and (len(chosen) > 50 or len(chosen) != len(set(chosen)) or not set(chosen) <= set(selected)):
        raise ProtocolError('Backtracking order must be a distinct prefix/order of utility-selected50.')
    n = 50 if chosen is None else len(chosen)
    def order(ids, label): return sorted(ids, key=lambda i: (_tie(seed, label, i), i))
    return {'random50': order(order(candidates, 'random50:sample')[:n], 'random50:order'),
            'quality50': order(candidates[:n], 'quality50:order'),
            'gradient50': order(selected if chosen is None else chosen, 'gradient50:order'),
            'backtracking50': chosen, 'quality500': order(candidates, 'quality500:order')}


def optimizer_windows(task_ids, accumulation_steps=4):
    """Actual optimizer groups; final partial window is retained without padding."""
    _positive(accumulation_steps, 'accumulation_steps'); ids = list(task_ids)
    return [ids[i:i + accumulation_steps] for i in range(0, len(ids), accumulation_steps)]


def beam_update_bound(protocol):
    """Return preregistered trial bounds, not fabricated timing or GPU estimates."""
    _validate_definition(protocol)
    return deepcopy(protocol['compute_budgets'])


def dose_report(task_ids, task_metrics, *, accumulation_steps=4, actual_optimizer_steps=None):
    """Report exact whole-example dose; unknown tokens stay unknown.

    task_metrics maps task_id to measured sequence_tokens and
    supervised_token_count. Pass actual executed prefix after early stop. OOM
    or failed windows cannot silently count as successful optimizer updates.
    """
    ids = list(task_ids); windows = optimizer_windows(ids, accumulation_steps)
    sequence_sum, supervised_sum = 0, 0; missing_sequence, missing_supervised = [], []
    for ident in ids:
        metric = task_metrics.get(ident, {})
        if metric.get('truncated') is True or metric.get('truncation_applied') is True:
            raise ProtocolError('Truncated example violates complete-target study protocol.')
        sequence, supervised = metric.get('sequence_tokens'), metric.get('supervised_token_count')
        if sequence is None: missing_sequence.append(ident)
        elif not isinstance(sequence, int) or isinstance(sequence, bool) or not 0 < sequence <= CONTEXT_LIMIT:
            raise ProtocolError('Invalid complete sequence length for ' + ident)
        else: sequence_sum += sequence
        if supervised is None: missing_supervised.append(ident)
        elif not isinstance(supervised, int) or isinstance(supervised, bool) or supervised <= 0 or (sequence is not None and supervised > sequence):
            raise ProtocolError('Invalid supervised token count for ' + ident)
        else: supervised_sum += supervised
    if actual_optimizer_steps is not None and (not isinstance(actual_optimizer_steps, int) or isinstance(actual_optimizer_steps, bool)
        or not 0 <= actual_optimizer_steps <= len(windows)):
        raise ProtocolError('Actual optimizer updates do not fit declared executed example order.')
    return {'example_exposures': len(ids), 'unique_examples': len(set(ids)),
        'nominal_optimizer_steps': len(windows), 'actual_optimizer_steps': actual_optimizer_steps,
        'optimizer_window_sizes': [len(w) for w in windows],
        'sequence_tokens': sequence_sum if not missing_sequence else None,
        'supervised_tokens': supervised_sum if not missing_supervised else None,
        'known_sequence_token_subtotal': sequence_sum, 'known_supervised_token_subtotal': supervised_sum,
        'missing_sequence_token_ids': missing_sequence, 'missing_supervised_token_ids': missing_supervised,
        'order_sha256': digest(ids), 'token_matching_established': False}


def _percentile(values, q):
    ordered = sorted(values); index = (len(ordered) - 1) * q
    lo, hi = int(math.floor(index)), int(math.ceil(index))
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _metric_value(row, metric):
    if not isinstance(row, dict) or row.get('valid') is False or row.get('status') not in {'ok', 'valid', 'completed', 'scored'}:
        return None
    value = row.get(metric)
    if not _number(value) or (metric == 'quality_100' and not 0 <= value <= 100): return None
    return float(value)


def paired_comparison(reference, candidate, task_ids, *, seeds=SEEDS, metric='quality_100',
                      seed=3407, bootstrap_samples=2000, confidence=.95, minimum_complete_fraction=.8):
    """Paired candidate-minus-reference mean and task-bootstrap interval.

    Rows have task_id, seed, status and metric. No unregistered/duplicate pair
    is allowed. A primary task contributes only with ALL registered seed pairs.
    Bootstrap resamples task means, retaining seed dependence within each task.
    Unknown/infrastructure results stay missing, with original denominator and
    status. Interval is conditional on valid complete pairs, not judge confidence
    or a global-optimality certificate. Report execution failures separately.
    """
    ids, seeds = list(task_ids), list(seeds)
    if not ids or len(ids) != len(set(ids)) or not seeds or len(seeds) != len(set(seeds)):
        raise ProtocolError('Register nonempty distinct task IDs and seeds.')
    _positive(bootstrap_samples, 'bootstrap_samples')
    if not _number(confidence) or not 0 < confidence < 1 or not _number(minimum_complete_fraction) or not 0 < minimum_complete_fraction <= 1:
        raise ProtocolError('Invalid confidence/coverage requirement.')
    registered = {(ident, s) for ident in ids for s in seeds}
    def index(rows):
        result = {}
        for row in rows:
            key = (row.get('task_id'), row.get('seed'))
            if key not in registered or key in result: raise ProtocolError('Unexpected or duplicate task/seed evaluation record.')
            result[key] = row
        return result
    left, right = index(reference), index(candidate)
    tasks, all_deltas, unavailable = [], [], []
    for ident in ids:
        deltas = []
        for study_seed in seeds:
            key = (ident, study_seed)
            before, after = _metric_value(left.get(key), metric), _metric_value(right.get(key), metric)
            if before is None or after is None:
                unavailable.append({'task_id': ident, 'seed': study_seed,
                    'reference_status': left.get(key, {}).get('status', 'missing'),
                    'candidate_status': right.get(key, {}).get('status', 'missing')})
            else:
                deltas.append(after - before); all_deltas.append(after - before)
        complete = len(deltas) == len(seeds)
        tasks.append({'task_id': ident, 'valid_seed_pairs': len(deltas), 'complete': complete,
            'paired_mean_delta': mean(deltas) if complete else None,
            'observed_seed_pair_mean_delta': mean(deltas) if deltas else None})
    values = [t['paired_mean_delta'] for t in tasks if t['complete']]
    minimum = math.ceil(len(ids) * minimum_complete_fraction)
    interval = None
    if len(values) >= 2:
        rng = random.Random(seed)
        means = [mean(values[rng.randrange(len(values))] for _ in values) for _ in range(bootstrap_samples)]
        tail = (1 - confidence) / 2
        interval = [_percentile(means, tail), _percentile(means, 1 - tail)]
    return {'metric': metric, 'direction': 'candidate minus reference',
        'status': 'ok' if len(values) >= minimum else 'insufficient_complete_pairs',
        'registered_tasks': len(ids), 'registered_seed_pairs': len(registered),
        'valid_seed_pairs': len(all_deltas), 'unknown_seed_pairs': len(unavailable),
        'complete_tasks': len(values), 'minimum_complete_tasks': minimum,
        'paired_mean_delta': mean(values) if values else None,
        'observed_seed_pair_mean_delta': mean(all_deltas) if all_deltas else None,
        'confidence_interval': interval, 'confidence_level': confidence,
        'bootstrap_unit': 'task after averaging complete paired seeds', 'bootstrap_samples': bootstrap_samples,
        'per_task': tasks, 'unavailable_pairs': unavailable, 'unknowns_scored_as_zero': False,
        'interpretation': 'Conditional on valid complete pairs; report missingness and execution success alongside visual quality.'}


def _average_ranks(values):
    ordered = sorted(range(len(values)), key=lambda i: values[i]); ranks = [None] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]: end += 1
        rank = (start + 1 + end) / 2
        for index in ordered[start:end]: ranks[index] = rank
        start = end
    return ranks


def rank_agreement(first, second, *, task_ids=None, top_k=50, seed=3407):
    """Tie-aware Spearman and exact-k overlap on finite paired score mappings.

    Larger scores are better. Missing/nonfinite values remain unknown. If fewer
    than k valid pairs exist, overlap=None; k is never silently reduced.
    """
    _positive(top_k, 'top_k')
    ids = sorted(set(task_ids) if task_ids is not None else set(first) | set(second))
    paired = [i for i in ids if _number(first.get(i)) and _number(second.get(i))]
    rho = None
    if len(paired) >= 2:
        x, y = _average_ranks([first[i] for i in paired]), _average_ranks([second[i] for i in paired])
        mx, my = mean(x), mean(y)
        xx, yy = sum((v - mx) ** 2 for v in x), sum((v - my) ** 2 for v in y)
        if xx and yy: rho = sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(xx * yy)
    overlap = None
    if len(paired) >= top_k:
        def order(values): return sorted(paired, key=lambda i: (-values[i], _tie(seed, 'rank', i), i))[:top_k]
        overlap = len(set(order(first)) & set(order(second)))
    return {'registered_count': len(ids), 'paired_valid_count': len(paired), 'unknown_pair_count': len(ids) - len(paired),
        'spearman_rho': rho, 'tie_method': 'average ranks', 'top_k': top_k,
        'top_k_overlap_count': overlap, 'top_k_overlap_fraction': overlap / top_k if overlap is not None else None,
        'limitation': 'Association within valid pairs is not proof of globally most useful gradients.'}


def utility_coverage_report(manifest, utility_rows, *, seed=3407):
    """Report quality/utility association and outside-control coverage explicitly."""
    validate_manifest(manifest); _, by_id = _utility_index(manifest, utility_rows, seed)
    quality = {t['task_id']: t['quality_100'] for t in manifest['candidate_records'] + manifest['control_records']}
    utility = {i: by_id.get(i, {}).get('utility') for i in quality}
    groups = {}
    for name, ids in (('top500', manifest['candidate_ids']), ('outside64', manifest['control_ids'])):
        values = [utility[i] for i in ids if _number(utility[i])]
        groups[name] = {'registered_count': len(ids), 'valid_count': len(values),
            'unknown_count': len(ids) - len(values), 'mean_utility': mean(values) if values else None,
            'positive_utility_count': sum(v > 0 for v in values)}
    return {'groups': groups, 'quality_vs_measured_utility': rank_agreement(quality, utility, top_k=50, seed=seed),
        'control_limitation': manifest['definition']['selection']['control_limit'],
        'claim': 'Descriptive utility enrichment in accepted pool, conditional on fixed base/optimizer/panel and valid outcomes.'}
