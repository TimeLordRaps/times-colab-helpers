"""Observe unchanged V5 SFT and yield verified epoch checkpoints for monitoring.

Only an isolated training worker may use this extension. Restore/checkpoint
calls are delegated unchanged. At the next loop budget check after an epoch,
the observer can decline another window. The original trainer then follows
its normal checkpoint-and-return path, preserving optimizer, RNG, data order,
objective, and fixed-development-loss selection. The supervisor completes the
pending development benchmark before invoking this wrapper again.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re
import threading

import v5_campaign as campaign
import v5_student as student


SCHEMA = 'rl43d-v5.1.1-stage-training-observer.v1'
REGISTRY = 'stage_training/boundaries.json'
_WORKER_LOCK = threading.Lock()


def _nonnegative(value, field):
    if type(value) is not int or value < 0:
        raise RuntimeError('Invalid verified training ' + field + '.')
    return value


def receipt_adapter_sha256(receipt):
    """Reproduce the trainer's adapter digest from verified receipt hashes."""
    if not isinstance(receipt, dict) or receipt.get('verified') is not True:
        raise RuntimeError('A verified adapter receipt is required for a stage benchmark.')
    files = receipt.get('files')
    if not isinstance(files, dict) or not {'adapter_config.json', 'adapter_model.safetensors'} <= set(files):
        raise RuntimeError('Stage checkpoint receipt lacks adapter configuration or weights.')
    weights = {}
    for name, metadata in sorted(files.items()):
        if not isinstance(name, str) or '/' in name or not name.startswith('adapter') or not name.endswith('.safetensors'):
            continue
        if (not isinstance(metadata, dict) or type(metadata.get('size')) is not int or metadata['size'] <= 0 or
                not isinstance(metadata.get('sha256'), str) or re.fullmatch(r'[0-9a-f]{64}', metadata['sha256']) is None):
            raise RuntimeError('Stage checkpoint receipt has invalid adapter checksum metadata.')
        weights[name] = metadata['sha256']
    if not weights:
        raise RuntimeError('Stage checkpoint receipt has no supported adapter weights.')
    return student.json_sha256(weights)


def _receipts(cfg, output, store):
    values = campaign.VerifiedArtifacts(store, output).json('hub/checkpoint_receipts.json')
    if not isinstance(values, list):
        raise RuntimeError('Verified checkpoint receipt history must be a list.')
    repo_id = cfg.get('hf_cache_repo_id') or cfg.get('hf_repo_id')
    run_id = cfg.get('run_id')
    for receipt in values:
        if (not isinstance(receipt, dict) or receipt.get('verified') is not True or
                receipt.get('repo_id') != repo_id or receipt.get('run_id') != run_id or
                not isinstance(receipt.get('commit_sha'), str) or
                re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', receipt['commit_sha']) is None):
            raise RuntimeError('Checkpoint history contains an unverified or foreign campaign receipt.')
        receipt_adapter_sha256(receipt)
    return values


def _matching_receipt(receipts, *, stage, step, digest):
    tag = ('best_step_' if stage == 'sft_selected' else 'step_') + f'{step:06d}'
    matches = [r for r in receipts if r.get('stage') == stage and r.get('tag') == tag and
               receipt_adapter_sha256(r) == digest]
    if not matches:
        raise RuntimeError('No immutable verified receipt matches the exact ' + stage + ' step and adapter digest.')
    return copy.deepcopy(matches[-1])


def _metadata(output, store, relative, digest, step):
    if not isinstance(relative, str) or not relative:
        raise RuntimeError('Stage checkpoint is missing its verified adapter path.')
    reader = campaign.VerifiedArtifacts(store, output)
    metadata = reader.json(relative + '/training_metadata.json')
    if not isinstance(metadata, dict) or metadata.get('global_step') != step:
        raise RuntimeError('Stage checkpoint metadata does not describe the selected step.')
    root = reader.file(relative + '/adapter_config.json').parent
    for name in sorted(root.glob('adapter*.safetensors')):
        reader.file(name)
    if student._adapter_digest(root) != digest:
        raise RuntimeError('Stage checkpoint bytes differ from their verified training digest.')
    return metadata


def _complete_epoch(metadata, training=None):
    epoch = _nonnegative(metadata.get('epoch'), 'epoch')
    cursor = _nonnegative(metadata.get('cursor'), 'cursor')
    step = _nonnegative(metadata.get('global_step'), 'global_step')
    complete = epoch > 0 and cursor == 0 and step > 0
    if training is not None:
        complete = complete and training.get('last_eval_step') == step
    return complete


def _entry(receipt, digest, metadata, kind, *, retrospective, training=None):
    step = _nonnegative(metadata.get('global_step'), 'global_step')
    epoch = _nonnegative(metadata.get('epoch'), 'epoch')
    complete = _complete_epoch(metadata, training)
    if kind == 'completed_epoch' and not complete:
        raise RuntimeError('An epoch benchmark requires a verified completed-epoch checkpoint.')
    if kind == 'selected_sft':
        label = 'Selected SFT checkpoint'
    elif kind == 'completed_epoch':
        label = f'SFT epoch {epoch} · step {step}'
    elif kind == 'sft_terminal':
        label = f'SFT endpoint · step {step}'
    elif kind == 'partial_session_checkpoint':
        label = f'SFT session checkpoint · step {step}'
    else:
        label = f'Recovered SFT checkpoint · step {step}'
    return {
        'id': 'sft_selected' if kind == 'selected_sft' else f'sft_step_{step:06d}_{digest[:12]}',
        'label': label, 'global_step': step, 'epoch': epoch, 'cursor': metadata['cursor'],
        'receipt': receipt, 'adapter_sha256': digest, 'boundary_kind': kind,
        'kind': 'selected_by_dev_nll' if kind == 'selected_sft' else kind,
        'true_completed_epoch': complete, 'retrospective': bool(retrospective),
        'training_status': training.get('status') if training is not None else None,
        'selection_uses_visual_benchmark': False,
    }


def register_existing_checkpoints(cfg, output, store, *, latest_kind='retrospective_checkpoint',
                                  retrospective=True, observer=None):
    """Register exact current/latest and distinct selected verified adapters.

    Historical intermediate receipts may also exist, but this function makes no
    unsupported epoch claims about them. Current verified training state and
    adapter metadata establish the checkpoints registered here.
    """
    output = Path(output).resolve()
    previous = store.state.get('stage_training', {})
    if previous and previous.get('schema') != SCHEMA:
        raise RuntimeError('Stage-training registry schema changed across resume.')
    boundaries = copy.deepcopy(previous.get('boundaries', {}))
    if not isinstance(boundaries, dict):
        raise RuntimeError('Invalid stage-training boundary registry.')
    training = store.state.get('training', {})
    if not isinstance(training, dict):
        raise RuntimeError('Invalid verified training state.')
    step = _nonnegative(training.get('global_step', 0), 'global_step')
    if step == 0:
        return boundaries
    receipts = _receipts(cfg, output, store)
    digest = training.get('latest_adapter_sha256')
    latest_receipt = _matching_receipt(receipts, stage='sft', step=step, digest=digest)
    latest_metadata = _metadata(output, store, training.get('latest_adapter_path'), digest, step)
    for field in ('epoch', 'cursor'):
        if latest_metadata.get(field) != training.get(field):
            raise RuntimeError('Latest adapter metadata disagrees with verified resume ' + field + '.')
    latest = _entry(latest_receipt, digest, latest_metadata, latest_kind,
                    retrospective=retrospective, training=training)
    additions = [latest]
    selected_step = training.get('selected_step', 0)
    if selected_step:
        _nonnegative(selected_step, 'selected_step')
        selected_digest = training.get('selected_adapter_sha256')
        if selected_digest != digest:
            selected_receipt = _matching_receipt(receipts, stage='sft_selected', step=selected_step, digest=selected_digest)
            selected_metadata = _metadata(output, store, training.get('selected_adapter_path'), selected_digest, selected_step)
            additions.append(_entry(selected_receipt, selected_digest, selected_metadata, 'selected_sft',
                                    retrospective=retrospective))
    changed = False
    for value in additions:
        existing = boundaries.get(value['id'])
        if existing is not None:
            # Re-publication can produce another commit for identical weights.
            # Retain the first registered identity and completed evaluation.
            if (existing.get('adapter_sha256') != value['adapter_sha256'] or
                    existing.get('global_step') != value['global_step'] or
                    receipt_adapter_sha256(existing.get('receipt')) != value['adapter_sha256']):
                raise RuntimeError('Stage boundary identity changed across resume.')
            continue
        boundaries[value['id']] = value
        changed = True
    updates = {'schema': SCHEMA, 'boundaries': boundaries,
               'training_checkpoint_selection': 'unchanged fixed development NLL',
               'test_tasks_used': False}
    if observer is not None:
        updates['last_observer'] = copy.deepcopy(observer)
    if changed or observer is not None:
        path = output / REGISTRY
        student.write_json(path, updates)
        student.verified_receipt(store.save([path], {'stage_training': updates},
            'registered verified SFT benchmark checkpoints'))
        print('[stage training] verified benchmark checkpoints: ' + str(len(boundaries)), flush=True)
    return boundaries


def run_training_until_boundary(cfg, output, store):
    """Run the original campaign trainer until its next completed epoch or exit."""
    if not _WORKER_LOCK.acquire(blocking=False):
        raise RuntimeError('Stage-training observers require one isolated training worker.')
    original_checkpoint = student._checkpoint_training
    original_restore = student._restore_training_payload
    original_time = student._time_available
    live = None
    paused = False
    latest_receipt = None
    original_result = None
    try:
        prior = copy.deepcopy(store.state.get('training', {}))
        if not isinstance(prior, dict):
            raise RuntimeError('Invalid verified training state before benchmark scheduling.')
        start_epoch = _nonnegative(prior.get('epoch', 0), 'epoch')
        start_step = _nonnegative(prior.get('global_step', 0), 'global_step')
        target_epoch = start_epoch + 1

        def observe_checkpoint(cfg_arg, output_arg, state, report, model, processor, optimizer,
                               torch, store_arg, **kwargs):
            nonlocal live, latest_receipt
            live = state
            receipt = original_checkpoint(cfg_arg, output_arg, state, report, model, processor,
                                          optimizer, torch, store_arg, **kwargs)
            latest_receipt = copy.deepcopy(receipt)
            return receipt

        def observe_restore(path, state, optimizer, torch):
            nonlocal live
            live = state
            return original_restore(path, state, optimizer, torch)

        def next_window_available(cfg_arg, needed=0):
            nonlocal paused
            available = original_time(cfg_arg, needed)
            if not available:
                return False
            # The final-development check uses needed=0. Only admission for
            # another training window can cause the deliberate epoch yield.
            if (needed > 0 and live is not None and live.get('epoch', 0) >= target_epoch and
                    live.get('cursor') == 0 and live.get('global_step', 0) > 0):
                paused = True
                return False
            return available

        student._checkpoint_training = observe_checkpoint
        student._restore_training_payload = observe_restore
        student._time_available = next_window_available
        original_result = campaign.train(cfg, output, store)
    finally:
        student._checkpoint_training = original_checkpoint
        student._restore_training_payload = original_restore
        student._time_available = original_time
        _WORKER_LOCK.release()

    if not isinstance(original_result, dict):
        raise RuntimeError('Original training phase returned no structured result.')
    state = store.state.get('training', {})
    status = original_result.get('status')
    if paused:
        if (status != 'partial_time_budget' or state.get('status') != 'partial_time_budget' or
                state.get('epoch') != target_epoch or state.get('cursor') != 0 or
                state.get('last_eval_step') != state.get('global_step') or
                not isinstance(latest_receipt, dict) or latest_receipt.get('verified') is not True):
            raise RuntimeError('Epoch observer did not receive the required original verified checkpoint exit.')
        kind = 'completed_epoch'
    elif status == 'completed':
        kind = 'retrospective_checkpoint' if live is None else 'sft_terminal'
    elif status == 'partial_time_budget':
        kind = 'partial_session_checkpoint'
    else:
        kind = 'retrospective_checkpoint'
    observer = {
        'schema': SCHEMA, 'start_epoch': start_epoch, 'start_global_step': start_step,
        'target_epoch': target_epoch, 'epoch_pause_triggered': paused,
        'original_phase_status': status, 'persisted_training_status': state.get('status'),
        'end_epoch': state.get('epoch'), 'end_global_step': state.get('global_step'),
        'original_checkpoint_and_restore_functions_delegated': True,
        'original_wall_clock_budget_preserved': True,
        'visual_scores_used_for_training_or_selection': False,
    }
    boundaries = register_existing_checkpoints(cfg, output, store, latest_kind=kind,
        retrospective=live is None, observer=observer)
    return {**original_result,
            'status': 'paused_for_stage_benchmark' if paused else status,
            'stage_training': {**observer, 'registered_boundaries': list(boundaries)}}
