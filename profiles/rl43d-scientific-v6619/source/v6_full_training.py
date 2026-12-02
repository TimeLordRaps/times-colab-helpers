"""Native full-parameter Qwen3.5 training, with a separate V6 scientific identity.

This module never imports PEFT, constructs adapters, or merges adapter weights.
Legacy modules are used only for unchanged conversation encoding, ordering,
chunked cross-entropy and native-file validation. Their source files stay intact.
A text-only objective provides no image/vision supervision; that limitation is
recorded even though every native floating-point parameter is optimizer-enabled.

GPU validation is mandatory at execution time. CPU contract tests do not certify
that a particular complete long example fits on the target accelerator.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import uuid

import v5_student as legacy

IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

BASE_MODEL = legacy.BASE_MODEL
BASE_REVISION = legacy.BASE_REVISION
SCHEMA = 'rl43d-full-parameter-training.v1'
RECEIPT_SCHEMA = 'rl43d-full-parameter-training-receipt.v1'
EXPORT_SCHEMA = 'rl43d-full-parameter-export-receipt.v1'
STATE_KEY = 'full_parameter_training'
DEFAULTS = {
    'training_method': 'full_parameter', 'adapter_training': False,
    'seed': 3407, 'max_seq_length': 262144, 'max_training_sequence_tokens': 262144,
    'sft_epochs': 2, 'gradient_accumulation_steps': 4,
    'sft_learning_rate': 2e-5, 'sft_min_learning_rate': 2e-6,
    'warmup_ratio': .05, 'weight_decay': .01, 'max_grad_norm': 1.,
    'sft_eval_every_steps': 50, 'early_stopping_patience': 2,
    'early_stopping_min_delta': 0., 'dev_loss_samples': 32,
    'head_chunk_tokens': 128, 'native_parity_tolerance': .06,
    'optimizer': 'adamw8bit', 'gradient_checkpointing': True,
    'precision': 'bfloat16', 'attention_implementation': 'sdpa',
    'checkpoint_every_steps': 25, 'checkpoint_every_seconds': 900,
    'checkpoint_reserve_seconds': 900, 'max_shard_size': '2GB',
    'minimum_train_examples': 512, 'minimum_gpu_memory_gib': 70,
    'minimum_gradient_parameter_fraction': .80,
    'generation_max_new_tokens': 65536, 'max_generation_seconds': 7200,
}
SCIENTIFIC_KEYS = tuple(k for k in DEFAULTS if k not in {
    'checkpoint_every_steps', 'checkpoint_every_seconds', 'checkpoint_reserve_seconds',
    'max_shard_size', 'minimum_gpu_memory_gib'})


def resolve_config(cfg):
    result = {**DEFAULTS, **dict(cfg)}
    if 'v6_session_deadline_unix' in cfg:
        deadline = cfg['v6_session_deadline_unix']
        if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or
                                     not math.isfinite(deadline) or deadline <= 0):
            raise ValueError('The explicit V6 session deadline must be a positive finite timestamp or None.')
        # A deliberately supplied V6 schedule supersedes a copied V5 window.
        # Absence of this key preserves the caller's existing deadline policy.
        result['session_deadline_unix'] = deadline
    if result['training_method'] != 'full_parameter' or result['adapter_training'] is not False:
        raise ValueError('V6 requires full_parameter training and adapter_training=False.')
    if result.get('model_id', BASE_MODEL) != BASE_MODEL or result.get('model_revision', BASE_REVISION) != BASE_REVISION:
        raise ValueError('The requested native base model/revision changed.')
    if result['max_seq_length'] != 262144 or result['max_training_sequence_tokens'] != 262144:
        raise ValueError('Preserve the requested 262144-token ceiling; complete examples are never truncated.')
    if result['precision'] != 'bfloat16' or result['optimizer'] != 'adamw8bit':
        raise ValueError('This single A100 route requires BF16 native weights and AdamW8bit state.')
    if result['gradient_checkpointing'] is not True:
        raise ValueError('Activation checkpointing is mandatory for this full-parameter route.')
    if result.get('load_in_4bit', False) or result.get('load_in_8bit', False):
        raise ValueError('Quantized learner weights are not part of this training contract.')
    if result.get('enable_thinking', True) is not True:
        raise ValueError('The original reasoning-plus-code target contract requires thinking enabled.')
    for key in ('seed', 'sft_epochs', 'gradient_accumulation_steps', 'head_chunk_tokens',
                'sft_eval_every_steps', 'early_stopping_patience', 'checkpoint_every_steps',
                'minimum_train_examples'):
        if type(result[key]) is not int or result[key] < (0 if key == 'seed' else 1):
            raise ValueError(key + ' must be an integer in range.')
    for key in ('sft_learning_rate', 'sft_min_learning_rate', 'max_grad_norm',
                'checkpoint_every_seconds', 'checkpoint_reserve_seconds'):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be finite and positive.')
    if not 0 <= result['warmup_ratio'] < 1 or not 0 < result['minimum_gradient_parameter_fraction'] <= 1:
        raise ValueError('Invalid warmup or gradient coverage requirement.')
    if result['sft_min_learning_rate'] > result['sft_learning_rate']:
        raise ValueError('Learning-rate floor exceeds peak.')
    if result['dev_loss_samples'] is not None and (type(result['dev_loss_samples']) is not int or result['dev_loss_samples'] < 1):
        raise ValueError('dev_loss_samples must be positive or None.')
    # These inherited keys are deliberately absent from the V6 scientific
    # configuration. They cannot alter this module's optimizer or model.
    result.pop('lora_r', None)
    result.pop('lora_alpha', None)
    return result


def _scientific_config(cfg):
    return {key: cfg[key] for key in SCIENTIFIC_KEYS}


def source_hash():
    return legacy.file_sha256(__file__)


def training_identity(cfg, train_rows, dev_rows, tokenizer_fingerprint, runtime):
    cfg = resolve_config(cfg)
    ancestry = copy.deepcopy(cfg.get('curation_provenance'))
    if not isinstance(ancestry, dict) or not ancestry.get('campaign_hash') or not ancestry.get('commit_sha'):
        raise ValueError('V6 requires an exact immutable legacy curation campaign and commit.')
    if not re.fullmatch(r'[0-9a-f]{64}', str(ancestry['campaign_hash'])) or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(ancestry['commit_sha'])):
        raise ValueError('Curation ancestry requires complete immutable hashes.')
    value = {'schema': SCHEMA, 'method': 'full_parameter', 'adapter_training': False,
             'model_id': BASE_MODEL, 'model_revision': BASE_REVISION,
             'tokenizer_revision': BASE_REVISION, 'tokenizer_fingerprint': tokenizer_fingerprint,
             'curation_provenance': ancestry, 'config': _scientific_config(cfg),
             'corpus_fingerprint': legacy.corpus_fingerprint(train_rows),
             'dev_fingerprint': legacy.corpus_fingerprint(dev_rows),
             'source_sha256': __import__('v6_execution_compat').registered_training_source_sha256(__file__),
             'checkpoint_io_source_sha256': legacy.file_sha256(Path(__file__).with_name('v6_checkpoint_io.py')),
             'dependencies_sha256': {name: legacy.file_sha256(Path(__file__).with_name(name))
                 for name in ('v5_student.py', 'v4_training.py', 'v5_export.py', 'v5_hub.py', 'v5_native_kernels.py')},
             'runtime': runtime}
    value['config_fingerprint'] = legacy.json_sha256(value['config'])
    value['training_identity_sha256'] = legacy.json_sha256(value)
    if cfg.get('campaign_hash') == ancestry['campaign_hash']:
        raise ValueError('A full-parameter experiment cannot reuse the legacy LoRA campaign identity.')
    return value


def memory_estimate(parameter_count, *, bf16_parameter_bytes=2, bf16_gradient_bytes=2, optimizer_state_bytes=2):
    """Persistent estimate assuming all native parameters receive gradients/state."""
    if type(parameter_count) is not int or parameter_count <= 0:
        raise ValueError('A positive observed native parameter count is required.')
    elements = parameter_count
    values = {'parameter_bytes': elements * bf16_parameter_bytes,
              'gradient_bytes': elements * bf16_gradient_bytes,
              'optimizer_state_lower_bound_bytes': elements * optimizer_state_bytes}
    values['persistent_lower_bound_bytes'] = sum(values.values())
    return {**values, 'persistent_lower_bound_gib': values['persistent_lower_bound_bytes'] / 2**30,
            'excludes': ['activations', 'FP32 states for small tensors', 'quantization metadata',
                         'attention/kernel workspace', 'checkpoint and save buffers'],
            'assumption': 'All native parameters materialize gradients and optimizer states; text-only vision tensors may not.',
            'full_context_fit_verified': False}


def _native_parameter(name):
    lowered = name.lower()
    return not any(part in lowered for part in ('lora_', 'adapter_', 'modules_to_save.'))


def parameter_audit(model, optimizer=None):
    parameters = list(model.named_parameters())
    if not parameters or any(not _native_parameter(name) for name, _ in parameters):
        raise RuntimeError('Missing native parameters or forbidden adapter parameter names.')
    if getattr(model, 'peft_config', None) or type(model).__name__.startswith('PeftModel'):
        raise RuntimeError('A PEFT wrapper cannot enter full-parameter training.')
    if getattr(model, 'is_loaded_in_4bit', False) or getattr(model, 'is_loaded_in_8bit', False):
        raise RuntimeError('Native full-parameter training requires unquantized weights.')
    frozen = [name for name, value in parameters if not value.requires_grad]
    if frozen:
        raise RuntimeError('Native parameters are frozen: ' + ', '.join(frozen[:12]))
    if any(not value.is_floating_point() for _, value in parameters):
        raise RuntimeError('A trainable native parameter has a non-floating dtype.')
    count = sum(int(value.numel()) for _, value in parameters)
    report = {'method': 'full_parameter', 'adapter_training': False,
              'all_native_parameters_optimizer_enabled': True,
              'native_parameter_count': count, 'trainable_parameter_count': count,
              'native_parameter_tensor_count': len(parameters), 'frozen_parameter_tensor_count': 0,
              'names_shapes_dtypes_sha256': legacy.json_sha256([
                  {'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in parameters]),
              'objective_modalities': ['text'], 'pixel_conditioned_training': False,
              'vision_supervision': 'No image inputs in this corpus; vision tensors may have no gradients.'}
    if optimizer is not None:
        registered = [value for group in optimizer.param_groups for value in group['params']]
        if len(registered) != len({id(value) for value in registered}):
            raise RuntimeError('Optimizer contains duplicate parameter registrations.')
        if {id(value) for value in registered} != {id(value) for _, value in parameters}:
            raise RuntimeError('Optimizer does not cover every native parameter exactly once.')
        report['optimizer_parameter_coverage_verified'] = True
    return report


def _runtime(torch):
    result = {'torch': str(torch.__version__), 'cuda': str(torch.version.cuda),
              'device': str(torch.cuda.get_device_name()),
              'device_capability': list(torch.cuda.get_device_capability())}
    for name in ('transformers', 'bitsandbytes', 'safetensors', 'tokenizers', 'fla-core'):
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = 'unavailable'
    return result


def _seed(torch, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def load_native_model(cfg, checkpoint_path=None, *, trainable=True):
    """Standard Transformers architecture: no low-rank layers or PEFT dependency."""
    cfg = resolve_config(cfg)
    from v5_native_kernels import require_native_kernels
    native_kernels = require_native_kernels()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with native BF16 support is required for full-parameter training.')
    if trainable:
        capacity = torch.cuda.get_device_properties(0).total_memory / 2**30
        if capacity < cfg['minimum_gpu_memory_gib']:
            raise RuntimeError(f'Full-parameter route requires at least {cfg["minimum_gpu_memory_gib"]} GiB; observed {capacity:.1f}.')
    source = str(checkpoint_path) if checkpoint_path else BASE_MODEL
    kwargs = {'local_files_only': True} if checkpoint_path else {'revision': BASE_REVISION, 'token': os.environ.get('HF_TOKEN')}
    processor = AutoProcessor.from_pretrained(source, trust_remote_code=False, **kwargs)
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.bfloat16,
        attn_implementation=cfg['attention_implementation'], device_map={'': 0},
        low_cpu_mem_usage=True, trust_remote_code=False, **kwargs)
    from v5_export import _assert_full_model
    _assert_full_model(model)
    model._rl43d_native_kernel_evidence = native_kernels
    tokenizer = getattr(processor, 'tokenizer', processor)
    tokenizer.model_max_length = cfg['max_seq_length']
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    if checkpoint_path is None:
        observed = getattr(model.config, '_commit_hash', None)
        if observed is not None and observed != BASE_REVISION:
            raise RuntimeError('Downloaded learner revision differs from the pinned base.')
    for value in model.parameters(): value.requires_grad_(bool(trainable))
    if trainable:
        model.config.use_cache = False
        if hasattr(model.config, 'text_config'): model.config.text_config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if not getattr(model, 'is_gradient_checkpointing', False):
            raise RuntimeError('Native model did not enable activation checkpointing.')
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout): layer.p = 0.
        from v4_training import _tr_attention_dropout_guard
        _tr_attention_dropout_guard(model)
        model.train()
        audit = parameter_audit(model)
        estimate = memory_estimate(audit['native_parameter_count'])
        if estimate['persistent_lower_bound_gib'] + 8 > torch.cuda.get_device_properties(0).total_memory / 2**30:
            raise RuntimeError('Native parameters, gradients and 8bit Adam leave insufficient minimum activation headroom.')
        model._full_parameter_audit = audit
    else:
        model.eval()
    return model, processor, tokenizer, torch


def _optimizer(model, cfg):
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(list(model.parameters()), lr=cfg['sft_learning_rate'],
                                  weight_decay=cfg['weight_decay'])
    parameter_audit(model, optimizer)
    return optimizer


def _tensor_digest(value, torch, chunk_elements=4 * 1024 * 1024):
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode() + b'\0' + json.dumps(list(value.shape)).encode() + b'\0')
    flat = value.detach().reshape(-1)
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start:start + chunk_elements].contiguous().cpu()
        digest.update(chunk.view(torch.uint8).numpy().tobytes())
        del chunk
    return digest.hexdigest()


def _update_evidence_before(model, torch):
    return {name: {'sha256_before': _tensor_digest(value, torch), 'elements': int(value.numel()),
                   'dtype': str(value.dtype), 'had_gradient': value.grad is not None,
                   'component': 'vision' if ('visual.' in name or 'vision_model.' in name) else 'text'}
            for name, value in model.named_parameters()}


def _update_evidence_after(model, torch, before, cfg, step):
    rows = []
    for name, value in model.named_parameters():
        item = {**before[name], 'name': name, 'sha256_after': _tensor_digest(value, torch)}
        item['changed'] = item['sha256_before'] != item['sha256_after']
        rows.append(item)
    total = sum(row['elements'] for row in rows)
    gradients = sum(row['elements'] for row in rows if row['had_gradient'])
    changed = sum(row['elements'] for row in rows if row['changed'] and row['had_gradient'])
    if gradients / total < cfg['minimum_gradient_parameter_fraction'] or changed <= 0:
        raise RuntimeError('Full-parameter gradient/update coverage was not established; no successful-training claim is permitted.')
    return {'schema': 'rl43d-native-parameter-update-evidence.v1', 'method': 'full_parameter',
            'adapter_training': False, 'optimizer_step': int(step),
            'all_native_parameters_optimizer_enabled': True,
            'native_parameter_count': total, 'parameters_with_gradient': gradients,
            'gradient_parameter_fraction': gradients / total,
            'elements_in_changed_native_tensors_with_gradient': changed,
            'counts_are_tensor_elements_not_a_count_of_individually_changed_scalars': True,
            'tensors_without_gradient': [row['name'] for row in rows if not row['had_gradient']],
            'vision_tensors_updated': sum(row['changed'] for row in rows if row['component'] == 'vision'),
            'pixel_conditioned_training': False, 'tensor_evidence': rows,
            'verification': 'Exact full tensor byte digests before and after a real optimizer step.'}


def gradient_window(examples, engine, optimizer, model, torch, cfg, *, step, total_steps, audit_update=False):
    """Token-weighted whole-example accumulation; OOM never skips or clips a row."""
    if not examples: raise ValueError('Empty accumulation window.')
    optimizer.zero_grad(set_to_none=True)
    total = sum(example['supervised_token_count'] for example in examples)
    if total <= 0: raise RuntimeError('The update has no supervised target tokens.')
    lr = legacy.learning_rate(step, total_steps, cfg)
    for group in optimizer.param_groups: group['lr'] = lr
    nll = 0.
    try:
        from v6_parallel_training import backward_window
        _started = time.perf_counter()
        nll, execution = backward_window(examples, engine, optimizer, model, torch, cfg)
        norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), cfg['max_grad_norm'],
                                                  error_if_nonfinite=True).item())
        if not math.isfinite(norm) or norm <= 0: raise RuntimeError('Invalid full-parameter gradient norm.')
        before = _update_evidence_before(model, torch) if audit_update else None
        # A partial optimizer mutation is never treated as a harmless example OOM.
        optimizer.step()
        evidence = _update_evidence_after(model, torch, before, cfg, step) if audit_update else None
        if torch.cuda.is_available(): torch.cuda.synchronize()
        execution['production_optimizer_step_completed'] = True
        execution['update_wall_seconds'] = time.perf_counter() - _started
        execution['target_tokens_per_second_including_tuning'] = total / max(execution['update_wall_seconds'], 1e-9)
        from v6_parallel_execution import execution_snapshot
        execution['resources_after_update'] = execution_snapshot(torch)
        print('[training parallel update] ' + json.dumps(execution, sort_keys=True), flush=True)
        return {'updated': True, 'optimizer_step': step, 'task_ids': [e['task_id'] for e in examples],
                'supervised_tokens': total, 'nll_sum': nll, 'grad_norm': norm, 'learning_rate': lr,
                'parallel_execution': execution,
                'maximum_sequence_tokens': max(len(e['input_ids']) for e in examples),
                'parameter_update_evidence': evidence, 'truncated': False}
    finally:
        optimizer.zero_grad(set_to_none=True)


def _scheduler_state(cfg, step, total):
    return {'kind': 'linear_warmup_cosine_decay_with_floor', 'position': int(step), 'total_steps': int(total),
            'learning_rate_for_last_step': None if step == 0 else legacy.learning_rate(step, total, cfg),
            'config_sha256': legacy.json_sha256({key: cfg[key] for key in
                ('sft_learning_rate', 'sft_min_learning_rate', 'warmup_ratio')})}


def _record_paths(folder):
    return sorted(path for path in Path(folder).rglob('*') if path.is_file())


def _files(folder, *, exclude=()):
    folder = Path(folder)
    return {path.relative_to(folder).as_posix(): {'size': path.stat().st_size, 'sha256': legacy.file_sha256(path)}
            for path in _record_paths(folder) if path.relative_to(folder).as_posix() not in exclude}


def validate_files(folder, inventory):
    folder = Path(folder).resolve()
    if not isinstance(inventory, dict) or not inventory: raise RuntimeError('Empty checkpoint inventory.')
    for name, value in inventory.items():
        if not isinstance(name, str) or Path(name).is_absolute(): raise RuntimeError('Invalid checkpoint file name.')
        raw = folder / name
        if any(part in ('', '.', '..') for part in name.split('/')) or '\\' in name:
            raise RuntimeError('Noncanonical checkpoint file name.')
        if any(parent.is_symlink() for parent in (raw, *raw.parents) if parent != folder.parent):
            raise RuntimeError('Symlink in checkpoint file path.')
        path = raw.resolve()
        path.relative_to(folder)
        if not path.is_file() or path.stat().st_size != value.get('size') or legacy.file_sha256(path) != value.get('sha256'):
            raise RuntimeError('Checkpoint file missing or changed: ' + name)
    return True


def artifact_reader(store, output):
    """Use the child store's verified lazy reader, never legacy ZIP hooks."""
    reader = getattr(store, 'reader', None)
    if reader is None:
        from v5_campaign import VerifiedArtifacts
        reader = VerifiedArtifacts(store, output)
    if Path(reader.output).resolve() != Path(output).resolve():
        raise RuntimeError('Artifact reader belongs to a different output directory.')
    if not all(callable(getattr(reader, name, None)) for name in ('file', 'json')):
        raise RuntimeError('The durable store does not provide a verified artifact reader.')
    return reader


def _verified_store_save(store, paths, updates, label):
    """Persistence retries must not advance the learner's Python/NumPy/CUDA RNG."""
    torch = sys.modules.get('torch')
    rng = legacy._capture_rng(torch) if torch is not None and torch.cuda.is_initialized() else None
    python_rng = random.getstate()
    numpy = sys.modules.get('numpy')
    numpy_rng = numpy.random.get_state() if numpy is not None else None
    try:
        return legacy.verified_receipt(store.save(paths, updates, label))
    finally:
        random.setstate(python_rng)
        if numpy_rng is not None: numpy.random.set_state(numpy_rng)
        if rng is not None: legacy._restore_rng(torch, rng)


def _save(store, output, state, paths, label):
    if store is None:
        raise RuntimeError('A verified durable store is required; local files alone are not a successful publication.')
    state_path = Path(output) / 'v6_training' / 'state.json'
    legacy.write_json(state_path, state)
    receipt = _verified_store_save(store, [*paths, state_path], {STATE_KEY: copy.deepcopy(state)}, label)
    return receipt


def _checkpoint_probe(model, tokenizer, torch):
    from v5_export import _probe
    rng = legacy._capture_rng(torch)
    was_training = model.training
    try:
        model.eval()
        return _probe(model, tokenizer, torch)
    finally:
        model.train(was_training)
        legacy._restore_rng(torch, rng)


def save_checkpoint(cfg, output, state, model, processor, tokenizer, optimizer, torch, store):
    rng = legacy._capture_rng(torch)
    try:
        return _save_checkpoint_impl(cfg, output, state, model, processor, tokenizer, optimizer, torch, store, rng)
    finally:
        legacy._restore_rng(torch, rng)


def _save_checkpoint_impl(cfg, output, state, model, processor, tokenizer, optimizer, torch, store, rng):
    """Content-addressed full state in a protected rolling slot; pointer commits last."""
    output = Path(output).resolve()
    root = output / 'v6_training' / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    step = int(state['global_step'])
    protected = {item.get('path') for item in (state.get('latest_checkpoint', {}), state.get('selected_checkpoint', {}))}
    slots = [root / ('slot_' + name) for name in ('a', 'b', 'c')]
    available = [slot for slot in slots if slot.relative_to(output).as_posix() not in protected]
    if not available: raise RuntimeError('No unreferenced full-checkpoint slot is available.')
    folder = available[0]
    # Reclaim an inactive local slot before constructing the pending snapshot.
    # Latest and selected remain intact; no fourth full copy is needed.
    if folder.exists(): shutil.rmtree(folder)
    required = int(state['parameter_audit']['native_parameter_count'] * 5 + 8 * 2**30)
    if shutil.disk_usage(root).free < required:
        raise RuntimeError('Insufficient local disk for protected native checkpoints plus one pending checkpoint.')
    pending = root / ('.pending_' + folder.name + '_' + uuid.uuid4().hex[:12])
    pending.mkdir()
    model_dir = pending / 'model'
    try:
        model.save_pretrained(model_dir, safe_serialization=True, max_shard_size=cfg['max_shard_size'])
        processor.save_pretrained(model_dir)
        from v5_export import _inventory
        native_files, native_inventory = _inventory(model_dir, state['parameter_audit']['native_parameter_count'])
        probe = _checkpoint_probe(model, tokenizer, torch)
        legacy.write_json(pending / 'native_probe.json', probe)
        cursor = {key: copy.deepcopy(state[key]) for key in
                  ('global_step', 'epoch', 'cursor', 'order', 'planned_steps', 'supervised_token_presentations',
                   'training_identity_sha256', 'tokenized_train_sha256', 'tokenized_dev_sha256')}
        scheduler = _scheduler_state(cfg, step, state['planned_steps'])
        payload = {'schema': SCHEMA, 'metadata': cursor, 'optimizer': optimizer.state_dict(),
                   'optimizer_flags': {key: copy.deepcopy(getattr(optimizer, key)) for key in
                     ('initialized', '_step_count') if hasattr(optimizer, key)},
                   'scheduler': scheduler, 'rng': rng,
                   'model_buffers': dict(model.named_buffers()),
                   'model_training': bool(model.training)}
        from v6_checkpoint_io import SegmentedWriter
        with SegmentedWriter(pending / 'optimizer_rng') as sink:
            torch.save(payload, sink)
            sink.finish()
        manifest = {'schema': SCHEMA, 'method': 'full_parameter', 'adapter_training': False,
                    'model_revision': BASE_REVISION, 'cursor': cursor, 'scheduler': scheduler,
                    'model_files': native_files, 'native_inventory': native_inventory,
                    'training_process': {'pid': os.getpid(), 'session_id': cfg.get('session_id')},
                    'files': _files(pending)}
        manifest['checkpoint_sha256'] = legacy.json_sha256(manifest)
        legacy.write_json(pending / 'checkpoint_manifest.json', manifest)
        pending.replace(folder)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    from v6_storage_guard import before_checkpoint_upload
    before_checkpoint_upload(store, folder, manifest)
    from v6_checkpoint_io import bounded_batches
    for index, batch in enumerate(bounded_batches(_record_paths(folder))):
        _verified_store_save(store, batch, None, f'V6 native checkpoint {step} files batch {index + 1}')
    state['latest_checkpoint'] = {'path': folder.relative_to(output).as_posix(),
                                   'checkpoint_sha256': manifest['checkpoint_sha256'], 'step': step, 'verified_commit': None}
    evidence = [Path(output) / 'v6_training' / name for name in
                ('parameter_update_evidence.json', 'admission.json', 'steps.jsonl')]
    receipt = _save(store, output, state, [path for path in evidence if path.is_file()],
                    'V6 native full-parameter checkpoint pointer ' + str(step))
    state['latest_checkpoint']['verified_commit'] = receipt.get('commit_sha')
    prune_checkpoint_slots(output, state, store)
    return state['latest_checkpoint']


def prune_checkpoint_slots(output, state, store):
    """Keep current latest/selected roots only after their pointer was committed.

    The store's remove method verifies authoritative roots and controls remote
    retention. This helper never squashes history or deletes evidence outside
    native checkpoint slots. Local-only cleanup is explicit if no hook exists.
    """
    output = Path(output).resolve()
    authoritative = store.state.get(STATE_KEY, {})
    active = set()
    for key in ('latest_checkpoint', 'selected_checkpoint'):
        value = state.get(key) or {}
        current = authoritative.get(key) or {}
        if value.get('path') != current.get('path') or value.get('checkpoint_sha256') != current.get('checkpoint_sha256'):
            raise RuntimeError('Native checkpoint retention requires the authoritative committed pointers.')
        if value.get('path'): active.add(value['path'])
    receipt_root = (authoritative.get('receipt') or {}).get('checkpoint_path')
    if receipt_root: active.add(receipt_root)
    prefix = 'v6_training/checkpoints/'
    allowed = {prefix + 'slot_' + name for name in ('a', 'b', 'c')}
    if active - allowed: raise RuntimeError('Native checkpoint retention encountered an unknown root.')
    obsolete = [name for name in store.state.get('files', {}) if name.startswith(prefix) and
                not any(name == root or name.startswith(root + '/') for root in active)]
    remote = getattr(store, 'remove', None)
    if obsolete and callable(remote):
        # Reuse the RNG-preserving persistence wrapper for a verified removal.
        class Removal:
            def save(self, paths, updates, label): return remote(paths, label=label)
        _verified_store_save(Removal(), sorted(obsolete), None, 'Remove unreferenced native checkpoint files after verified pointer')
    removed = []
    for name in sorted(allowed - active):
        folder = legacy._within(output, name)
        if folder.exists():
            shutil.rmtree(folder)
            removed.append(name)
    return {'local_slots_removed': removed, 'remote_remove_supported': callable(remote),
            'remote_files_removed': len(obsolete) if callable(remote) else 0,
            'retained_roots': sorted(active), 'repository_history_squashed': False}


def _checkpoint_manifest(output, descriptor, store=None):
    folder = legacy._within(output, descriptor['path'])
    reader = artifact_reader(store, output) if store is not None else None
    if reader is not None: reader.file(folder / 'checkpoint_manifest.json')
    value = json.loads((folder / 'checkpoint_manifest.json').read_text())
    expected = legacy.json_sha256({key: item for key, item in value.items() if key != 'checkpoint_sha256'})
    if value.get('schema') != SCHEMA or value.get('checkpoint_sha256') != expected or expected != descriptor.get('checkpoint_sha256'):
        raise RuntimeError('Native checkpoint identity mismatch.')
    if reader is not None:
        for name, item in value['files'].items():
            reader.file(folder / name, expected_sha256=item['sha256'])
    validate_files(folder, value['files'])
    return folder, value


def restore_checkpoint(output, state, optimizer, torch, cfg, model=None):
    folder, manifest = _checkpoint_manifest(output, state['latest_checkpoint'])
    from v6_checkpoint_io import SegmentedReader
    with SegmentedReader(folder / 'optimizer_rng') as source:
        payload = torch.load(source, map_location='cpu', weights_only=True)
    if payload.get('schema') != SCHEMA or payload.get('metadata') != manifest['cursor']:
        raise RuntimeError('Native weights and optimizer/cursor were not saved together.')
    for key, value in manifest['cursor'].items():
        if state.get(key) != value: raise RuntimeError('Resume cursor/identity mismatch: ' + key)
    expected = _scheduler_state(cfg, state['global_step'], state['planned_steps'])
    if payload.get('scheduler') != expected or manifest['scheduler'] != expected:
        raise RuntimeError('Saved learning-rate schedule state differs from the checkpoint.')
    optimizer.load_state_dict(payload['optimizer'])
    for key in ('initialized', '_step_count'):
        if key in payload['optimizer_flags']: setattr(optimizer, key, payload['optimizer_flags'][key])
        elif hasattr(optimizer, key): delattr(optimizer, key)
    if 'model_buffers' not in payload or 'model_training' not in payload:
        raise RuntimeError('Native checkpoint lacks exact model buffer/mode state.')
    if model is None:
        if payload['model_buffers']:
            raise RuntimeError('Restoring model buffers requires the existing native model.')
    else:
        buffers = dict(model.named_buffers())
        if set(buffers) != set(payload['model_buffers']):
            raise RuntimeError('Native model buffer identities changed across resume.')
        with torch.no_grad():
            for name, value in buffers.items():
                saved = payload['model_buffers'][name]
                if value.shape != saved.shape or value.dtype != saved.dtype:
                    raise RuntimeError('Native model buffer shape/dtype changed across resume: ' + name)
                value.copy_(saved.to(value.device))
        model.train(payload['model_training'])
    legacy._restore_rng(torch, payload['rng'])
    del payload
    gc.collect()
    return manifest


def _tokenized_hash(examples):
    return legacy.json_sha256([{'task_id': e['task_id'], 'input_ids': e['input_ids'], 'labels': e['labels']}
                              for e in examples])


def _within_budget(cfg, needed=0):
    deadline = cfg.get('session_deadline_unix', cfg.get('deadline_unix'))
    return deadline is None or time.time() + float(needed) + cfg['checkpoint_reserve_seconds'] < float(deadline)


def _validate_partitions(train_rows, dev_rows):
    train = [legacy.row_id(row, i) for i, row in enumerate(train_rows)]
    dev = [legacy.row_id(row, i) for i, row in enumerate(dev_rows)]
    if len(set(train)) != len(train) or len(set(dev)) != len(dev) or set(train) & set(dev):
        raise RuntimeError('Training/development IDs overlap or are duplicated.')
    train_components = {row['component_id'] for row in train_rows if row.get('component_id')}
    dev_components = {row['component_id'] for row in dev_rows if row.get('component_id')}
    if train_components & dev_components: raise RuntimeError('Duplicate components cross the training/development boundary.')
    if any(row.get('source_split') != 'train' for row in train_rows):
        raise RuntimeError('Every optimized example must come from the official training source split.')
    if any(row.get('source_split') != 'validation' for row in dev_rows):
        raise RuntimeError('Checkpoint selection must use the official validation source split.')


def _fixed_loss(cfg, output, state, model, engine, examples, torch, store):
    """Persist individual rows, but report NLL only after the entire fixed cohort."""
    weight_identity = state.get('latest_checkpoint', {}).get('checkpoint_sha256') or BASE_REVISION
    cohort = legacy.json_sha256({'weights': weight_identity, 'tokens': _tokenized_hash(examples),
                                'training_identity': state['training_identity_sha256']})
    directory = Path(output) / 'v6_training' / 'dev_loss' / cohort
    directory.mkdir(parents=True, exist_ok=True)
    registry = state.setdefault('dev_loss_rows', {}).setdefault(cohort, {})
    was_training = model.training
    rng = legacy._capture_rng(torch)
    model.eval()
    nll, tokens = 0., 0
    try:
        for index, example in enumerate(examples):
            key = str(index)
            if key in registry:
                record = registry[key]
                if record.get('task_id') != example['task_id'] or record.get('weights') != weight_identity:
                    raise RuntimeError('Durable development-loss row has a different identity.')
            else:
                if not _within_budget(cfg, state.get('last_dev_row_seconds', 0)):
                    return {'status': 'partial_time_budget', 'nll': None, 'completed_examples': index}
                started = time.monotonic()
                logps = engine.for_labels(example, False)
                record = {'task_id': example['task_id'], 'weights': weight_identity,
                          'nll_sum': float(-logps.sum().item()), 'tokens': int(logps.numel()),
                          'elapsed_seconds': time.monotonic() - started}
                del logps
                if not math.isfinite(record['nll_sum']) or record['tokens'] != example['supervised_token_count']:
                    raise RuntimeError('Invalid complete development loss.')
                path = directory / f'{index:04d}.json'
                legacy.write_json(path, record)
                registry[key] = record
                state['last_dev_row_seconds'] = record['elapsed_seconds']
                _save(store, output, state, [path], 'V6 complete development-loss row ' + str(index))
            nll += record['nll_sum']
            tokens += record['tokens']
        return {'status': 'valid', 'nll': nll / tokens, 'tokens': tokens,
                'examples': len(examples), 'cohort_sha256': state['dev_cohort_sha256']}
    finally:
        model.train(was_training)
        legacy._restore_rng(torch, rng)


def validate_training_receipt(receipt):
    if not isinstance(receipt, dict) or receipt.get('schema') != RECEIPT_SCHEMA or receipt.get('verified') is not True:
        raise RuntimeError('Missing verified V6 training receipt.')
    if receipt.get('method') != 'full_parameter' or receipt.get('adapter_training') is not False:
        raise RuntimeError('Receipt does not establish full-parameter training.')
    if type(receipt.get('optimizer_steps')) is not int or receipt['optimizer_steps'] <= 0:
        raise RuntimeError('Training receipt has no positive optimizer step.')
    for key in ('parameter_update_evidence_sha256', 'training_identity_sha256', 'checkpoint_sha256'):
        if not re.fullmatch(r'[0-9a-f]{64}', str(receipt.get(key, ''))):
            raise RuntimeError('Training receipt lacks exact ' + key + '.')
    if receipt.get('status') not in ('completed', 'early_stopped'):
        raise RuntimeError('Incomplete training cannot satisfy the completed-run contract.')
    return True


def _training_receipt_fields(state):
    """The unchanged scientific receipt, independent of a storage transaction."""
    selected = state['selected_checkpoint']
    return {'schema': RECEIPT_SCHEMA, 'verified': True, 'method': 'full_parameter', 'adapter_training': False,
               'status': state['status'], 'optimizer_steps': state['global_step'], 'selected_step': selected['step'],
               'checkpoint_path': selected['path'], 'checkpoint_sha256': selected['checkpoint_sha256'],
               'model_revision': BASE_REVISION, 'tokenizer_revision': BASE_REVISION,
               'training_identity_sha256': state['training_identity_sha256'],
               'corpus_fingerprint': state['identity']['corpus_fingerprint'],
               'config_fingerprint': state['identity']['config_fingerprint'],
               'parameter_update_evidence_sha256': state['parameter_update_evidence_sha256'],
               'actual_parameter_update_evidence_sha256': state['parameter_update_evidence_sha256'],
               'parameter_update_evidence_path': state['parameter_update_evidence_path'],
               'parameter_audit': state['parameter_audit'], 'selected_dev_nll': state['best_dev_nll'],
               'initial_dev_nll': state['initial_dev_nll'],
               'selected_beats_initial_dev_loss': state['best_dev_nll'] < state['initial_dev_nll'],
               'maximum_admitted_sequence_tokens': state['maximum_admitted_sequence_tokens'],
               'maximum_attempted_training_sequence_tokens': state['maximum_attempted_training_sequence_tokens'],
               'maximum_successfully_trained_sequence_tokens': state['maximum_successfully_trained_sequence_tokens'],
               'truncated': False, 'pixel_conditioned_training': False}


def _verify_update_evidence(state, evidence):
    if (evidence.get('method') != 'full_parameter' or evidence.get('adapter_training') is not False or
        evidence.get('training_identity_sha256') != state['training_identity_sha256'] or
        evidence.get('optimizer_step', 0) <= 0 or
        evidence.get('gradient_parameter_fraction', 0) < state['identity']['config']['minimum_gradient_parameter_fraction'] or
        evidence.get('elements_in_changed_native_tensors_with_gradient', 0) <= 0):
        raise RuntimeError('Native update evidence does not establish this full-parameter experiment.')


def _complete_receipt(output, state, store):
    selected = state.get('selected_checkpoint')
    if not isinstance(selected, dict) or selected.get('step', 0) <= 0:
        raise RuntimeError('No positive-step native checkpoint has been selected by complete development NLL.')
    folder, _ = _checkpoint_manifest(output, selected, store)
    evidence_path = artifact_reader(store, output).file(state['parameter_update_evidence_path'],
        expected_sha256=state['parameter_update_evidence_sha256'])
    if legacy.file_sha256(evidence_path) != state['parameter_update_evidence_sha256']:
        raise RuntimeError('Actual native parameter-update evidence is missing or changed.')
    _verify_update_evidence(state, json.loads(evidence_path.read_text()))
    receipt = _training_receipt_fields(state)
    validate_training_receipt(receipt)
    path = Path(output) / 'v6_training' / 'training_receipt.json'
    legacy.write_json(path, receipt)
    state['receipt'] = receipt
    durable = _save(store, output, state, [path, evidence_path], 'V6 full-parameter training verified complete')
    return {**receipt, 'durability_receipt': durable}


def _saved_checkpoint_metadata(output, state, store):
    """Verify a selected checkpoint's immutable inventory without loading tensors."""
    selected = state.get('selected_checkpoint')
    if (not isinstance(selected, dict) or type(selected.get('step')) is not int or selected['step'] <= 0
            or not re.fullmatch(r'v6_training/checkpoints/slot_[abc]', str(selected.get('path', '')))):
        raise RuntimeError('Completed training lacks a valid selected checkpoint.')
    if state.get('best_step') != selected['step'] or state.get('global_step', 0) < selected['step']:
        raise RuntimeError('Completed training selection differs from its development-loss selection.')
    reader = artifact_reader(store, output)
    folder = legacy._within(output, selected['path'])
    manifest = reader.json(folder / 'checkpoint_manifest.json')
    expected = legacy.json_sha256({key: item for key, item in manifest.items() if key != 'checkpoint_sha256'})
    if (manifest.get('schema') != SCHEMA or manifest.get('method') != 'full_parameter'
            or manifest.get('adapter_training') is not False or manifest.get('model_revision') != BASE_REVISION
            or manifest.get('checkpoint_sha256') != expected or selected.get('checkpoint_sha256') != expected):
        raise RuntimeError('Completed checkpoint identity mismatch.')
    cursor = manifest.get('cursor', {})
    if (cursor.get('global_step') != selected['step']
            or any(cursor.get(key) != state.get(key) for key in
                   ('training_identity_sha256', 'tokenized_train_sha256', 'tokenized_dev_sha256', 'planned_steps'))
            or manifest.get('scheduler') != _scheduler_state(
                state['identity']['config'], selected['step'], state['planned_steps'])):
        raise RuntimeError('Completed checkpoint cursor or schedule differs from its training state.')
    files, model_files = manifest.get('files'), manifest.get('model_files')
    if not isinstance(files, dict) or not files or not isinstance(model_files, dict) or not model_files:
        raise RuntimeError('Completed checkpoint has no complete native inventory.')
    for name, item in files.items():
        if (not isinstance(name, str) or Path(name).is_absolute() or '\\' in name
                or any(part in ('', '.', '..') for part in name.split('/'))
                or not isinstance(item, dict) or type(item.get('size')) is not int or item['size'] < 0
                or not re.fullmatch(r'[0-9a-f]{64}', str(item.get('sha256', '')))):
            raise RuntimeError('Completed checkpoint inventory is malformed.')
        tracked = store.state.get('files', {}).get(selected['path'] + '/' + name, {})
        if any(tracked.get(key) != item[key] for key in ('size', 'sha256')):
            raise RuntimeError('Completed checkpoint payload is absent or changed in durable state: ' + name)
    if any(files.get('model/' + name) != item for name, item in model_files.items()):
        raise RuntimeError('Completed native model inventory differs from its checkpoint payload.')
    return folder, manifest


def reuse_completed_training(cfg, output, train_rows, dev_rows, store):
    """Reuse exact historical proof before any GPU, optimizer, or tokenizer load.

    A completed experiment is checked against its recorded training runtime.
    This is artifact reuse, not permission to resume optimizer updates under a
    different runtime. The incomplete-training path retains its existing checks.
    """
    state = copy.deepcopy(store.state.get(STATE_KEY, {}))
    if state.get('status') not in ('completed', 'early_stopped'):
        return None
    cfg = resolve_config(cfg)
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    _validate_partitions(train_rows, dev_rows)
    reader = artifact_reader(store, output)
    saved_state = reader.json('v6_training/state.json')
    if saved_state != state or state.get('schema') != SCHEMA:
        raise RuntimeError('Completed training state differs from its verified artifact.')
    identity = state.get('identity', {})
    if (not isinstance(identity, dict) or not isinstance(identity.get('runtime'), dict)
            or not re.fullmatch(r'[0-9a-f]{64}', str(identity.get('tokenizer_fingerprint', '')))):
        raise RuntimeError('Completed training identity is incomplete.')
    expected = training_identity(cfg, train_rows, dev_rows, identity['tokenizer_fingerprint'], identity['runtime'])
    if expected != identity or state.get('training_identity_sha256') != expected['training_identity_sha256']:
        raise RuntimeError('Completed training proof belongs to a different model, corpus, source or scientific configuration.')
    _saved_checkpoint_metadata(output, state, store)
    evidence = reader.json(state['parameter_update_evidence_path'],
                           expected_sha256=state['parameter_update_evidence_sha256'])
    _verify_update_evidence(state, evidence)
    receipt = reader.json('v6_training/training_receipt.json')
    validate_training_receipt(receipt)
    if receipt != state.get('receipt') or receipt != _training_receipt_fields(state):
        raise RuntimeError('Completed training receipt differs from its selected checkpoint and recorded evidence.')
    phase = reader.json('workflow/results/train.json', None, required=False)
    if phase is None:
        # A crash after saving the completion proof but before its phase record
        # is recoverable without regenerating a storage receipt or optimizer step.
        if ('train' in store.state.get('workflow', {}).get('phases', {})
                or 'v6_training/export_receipt.json' in store.state.get('files', {})):
            raise RuntimeError('Completed phase/export exists without its original training phase receipt.')
        return copy.deepcopy(receipt)
    value = phase.get('value')
    if (phase.get('schema') != 'rl43d-v6-complete-workflow.v1' or phase.get('phase') != 'train'
            or phase.get('status') != 'completed' or not isinstance(value, dict)
            or {key: item for key, item in value.items() if key != 'durability_receipt'} != receipt):
        raise RuntimeError('Saved training phase does not match the immutable scientific receipt.')
    if 'durability_receipt' in value:
        legacy.verified_receipt(value['durability_receipt'])
    print('[V6 resume] Completed training proof verified; reusing selected step '
          + str(receipt['selected_step']) + ' without model or optimizer loading.', flush=True)
    return copy.deepcopy(value)


def run_training(cfg, output, train_rows, dev_rows, store, *, on_epoch=None):
    """Run/resume the native SFT stage; never return complete for a partial budget."""
    cfg = resolve_config(cfg)
    output = Path(output).resolve()
    directory = output / 'v6_training'
    directory.mkdir(parents=True, exist_ok=True)
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    _validate_partitions(train_rows, dev_rows)
    completed = reuse_completed_training(cfg, output, train_rows, dev_rows, store)
    if completed is not None:
        return completed
    prior = copy.deepcopy(store.state.get(STATE_KEY, {}))
    if prior.get('status') not in ('completed', 'early_stopped'):
        from v6_storage_guard import before_training
        before_training(store)
    reader = artifact_reader(store, output)
    # Preserve append-only history and first-update evidence across metadata-only
    # cold restores before any checkpoint or step can overwrite their paths.
    for name in ('v6_training/steps.jsonl', 'v6_training/parameter_update_evidence.json'):
        reader.file(name, required=False)
    checkpoint = prior.get('latest_checkpoint')
    if checkpoint:
        folder, _ = _checkpoint_manifest(output, checkpoint, store)
        model_source = folder / 'model'
    else:
        model_source = None
    model = processor = tokenizer = torch = optimizer = engine = None
    state = prior
    try:
        model, processor, tokenizer, torch = load_native_model(cfg, model_source, trainable=True)
        _seed(torch, cfg['seed'])
        runtime = _runtime(torch)
        from v5_export import _template, _native_config
        tokenizer_fingerprint = legacy.json_sha256({'revision': BASE_REVISION,
            'chat_template_sha256': _template(processor, tokenizer), 'vocab': tokenizer.get_vocab(),
            'special_tokens': tokenizer.special_tokens_map})
        identity = training_identity(cfg, train_rows, dev_rows, tokenizer_fingerprint, runtime)
        examples, rejected = legacy.encode_rows(train_rows, tokenizer, cfg)
        dev_all, dev_rejected = legacy.encode_rows(dev_rows, tokenizer, cfg)
        if len(examples) < cfg['minimum_train_examples'] or not dev_all:
            raise RuntimeError('Too few complete admitted training/development examples; no truncated substitute is allowed.')
        dev_order = sorted(dev_all, key=lambda e: legacy.json_sha256([cfg['seed'], e['task_id']]))
        cohort = dev_order if cfg['dev_loss_samples'] is None else dev_order[:cfg['dev_loss_samples']]
        admitted_hash, dev_hash = _tokenized_hash(examples), _tokenized_hash(cohort)
        if prior:
            if (prior.get('training_identity_sha256') != identity['training_identity_sha256'] or
                prior.get('tokenized_train_sha256') != admitted_hash or prior.get('tokenized_dev_sha256') != dev_hash):
                raise RuntimeError('Resume would mix a different model, tokenizer, corpus, runtime, code or training configuration.')
        else:
            state = {'schema': SCHEMA, 'identity': identity,
                'training_identity_sha256': identity['training_identity_sha256'],
                'tokenized_train_sha256': admitted_hash, 'tokenized_dev_sha256': dev_hash,
                'dev_cohort_sha256': legacy.json_sha256([e['task_id'] for e in cohort]),
                'status': 'running', 'global_step': 0, 'epoch': 0, 'cursor': 0,
                'order': legacy.balanced_order(examples, 0, cfg['seed']),
                'planned_steps': cfg['sft_epochs'] * math.ceil(len(examples) / cfg['gradient_accumulation_steps']),
                'planned_epochs': cfg['sft_epochs'], 'supervised_token_presentations': 0,
                'maximum_admitted_sequence_tokens': max(len(e['input_ids']) for e in examples),
                'maximum_attempted_training_sequence_tokens': 0, 'maximum_successfully_trained_sequence_tokens': 0,
                'best_dev_nll': None, 'best_step': 0, 'bad_evaluations': 0, 'last_eval_step': -1,
                'dev_history': [], 'pending_dev_loss_step': 0,
                'native_config_sha256': legacy.json_sha256(_native_config(model.config))}
        optimizer = _optimizer(model, cfg)
        state['parameter_audit'] = parameter_audit(model, optimizer)
        state['memory_estimate'] = memory_estimate(state['parameter_audit']['native_parameter_count'])
        from v4_training import ChunkedPolicyLogprobs
        engine = ChunkedPolicyLogprobs({'model': model}, cfg['head_chunk_tokens'])
        parity_rng = legacy._capture_rng(torch)
        state['native_loss_parity'] = engine.verify_native(examples[0], cfg['native_parity_tolerance'])
        legacy._restore_rng(torch, parity_rng)
        if checkpoint: restore_checkpoint(output, state, optimizer, torch, cfg, model=model)
        admission = {'training': len(examples), 'dev_loss': len(cohort), 'train_rejected': rejected,
                     'dev_rejected': dev_rejected, 'tokenized_train_sha256': admitted_hash,
                     'tokenized_dev_sha256': dev_hash, 'context_ceiling': 262144, 'truncated': False}
        legacy.write_json(directory / 'admission.json', admission)
        if state.get('status') in ('completed', 'early_stopped'):
            return _complete_receipt(output, state, store)
        state['status'] = 'running'
        _save(store, output, state, [directory / 'admission.json'], 'V6 full-parameter training admitted')
        active_training_seconds_since_save = 0.

        def checkpoint_now():
            nonlocal active_training_seconds_since_save
            value = save_checkpoint(cfg, output, state, model, processor, tokenizer, optimizer, torch, store)
            active_training_seconds_since_save = 0.
            return value

        def evaluate():
            step = state['global_step']
            state['pending_dev_loss_step'] = step
            if step > 0 and state.get('latest_checkpoint', {}).get('step') != step: checkpoint_now()
            result = _fixed_loss(cfg, output, state, model, engine, cohort, torch, store)
            if result.get('status') != 'valid':
                state['status'] = result['status']
                _save(store, output, state, [], 'V6 development loss incomplete')
                return False
            state['dev_history'].append({'step': step, **result})
            state['last_eval_step'] = step
            state['pending_dev_loss_step'] = None
            if step == 0:
                state['initial_dev_nll'] = result['nll']
            else:
                improved = state['best_step'] == 0 or result['nll'] < state['best_dev_nll'] - cfg['early_stopping_min_delta']
                if improved:
                    state.update(best_dev_nll=result['nll'], best_step=step, bad_evaluations=0,
                                 selected_checkpoint=copy.deepcopy(state['latest_checkpoint']))
                else:
                    state['bad_evaluations'] += 1
                    if state['bad_evaluations'] >= cfg['early_stopping_patience']: state['status'] = 'early_stopped'
            _save(store, output, state, [], 'V6 complete fixed development evaluation')
            prune_checkpoint_slots(output, state, store)
            return True

        if state.get('initial_dev_nll') is None or state.get('pending_dev_loss_step') is not None:
            if not evaluate(): return {'status': state['status'], 'verified': False, 'training': state}
        while state['status'] == 'running' and state['epoch'] < cfg['sft_epochs']:
            if sorted(state['order']) != list(range(len(examples))) or not 0 <= state['cursor'] <= len(examples):
                raise RuntimeError('Saved native trainer order/cursor is invalid.')
            if not _within_budget(cfg, state.get('last_window_seconds', 0)):
                state['status'] = 'partial_time_budget'
                if state.get('latest_checkpoint', {}).get('step') != state['global_step'] and state['global_step'] > 0: checkpoint_now()
                _save(store, output, state, [], 'V6 paused at a verified training boundary')
                return {'status': state['status'], 'verified': False, 'training': state}
            indexes = state['order'][state['cursor']:state['cursor'] + cfg['gradient_accumulation_steps']]
            window = [examples[i] for i in indexes]
            state['maximum_attempted_training_sequence_tokens'] = max(state['maximum_attempted_training_sequence_tokens'], max(len(e['input_ids']) for e in window))
            started = time.monotonic()
            try:
                result = gradient_window(window, engine, optimizer, model, torch, cfg,
                    step=state['global_step'] + 1, total_steps=state['planned_steps'],
                    audit_update=not bool(state.get('parameter_update_evidence_sha256')))
            except Exception as exc:
                event = {'schema': SCHEMA, 'status': 'blocked_memory' if legacy._is_oom(exc) else 'training_failed',
                         'error': legacy.safe_error(exc), 'task_ids': [e['task_id'] for e in window],
                         'sequence_tokens': [len(e['input_ids']) for e in window], 'truncated': False,
                         'last_verified_checkpoint': copy.deepcopy(state.get('latest_checkpoint')),
                         'failed_update_not_committed': True}
                legacy.write_json(directory / 'failure.json', event)
                # Do not persist the mutable cursor as a resumable checkpoint;
                # an optimizer failure may already have changed some tensors.
                _verified_store_save(store, [directory / 'failure.json'], {'full_parameter_training_failure': event}, 'V6 training failure evidence')
                raise
            state['last_window_seconds'] = time.monotonic() - started
            active_training_seconds_since_save += state['last_window_seconds']
            state['global_step'] += 1
            state['cursor'] += len(indexes)
            state['supervised_token_presentations'] += result['supervised_tokens']
            state['maximum_successfully_trained_sequence_tokens'] = max(state['maximum_successfully_trained_sequence_tokens'], result['maximum_sequence_tokens'])
            evidence = result.pop('parameter_update_evidence')
            if evidence is not None:
                evidence['training_identity_sha256'] = state['training_identity_sha256']
                evidence['names_shapes_dtypes_sha256'] = state['parameter_audit']['names_shapes_dtypes_sha256']
                path = directory / 'parameter_update_evidence.json'
                legacy.write_json(path, evidence)
                state['parameter_update_evidence_path'] = path.relative_to(output).as_posix()
                state['parameter_update_evidence_sha256'] = legacy.file_sha256(path)
            legacy._append_event(directory / 'steps.jsonl', result)
            epoch_ended = state['cursor'] == len(examples)
            if epoch_ended:
                state['epoch'] += 1
                state['cursor'] = 0
                state['order'] = legacy.balanced_order(examples, state['epoch'], cfg['seed'])
            evaluate_now = state['global_step'] % cfg['sft_eval_every_steps'] == 0 or epoch_ended
            if evaluate_now: state['pending_dev_loss_step'] = state['global_step']
            if (evaluate_now or state['global_step'] % cfg['checkpoint_every_steps'] == 0 or
                active_training_seconds_since_save >= cfg['checkpoint_every_seconds']):
                checkpoint_now()
            if evaluate_now and not evaluate(): return {'status': state['status'], 'verified': False, 'training': state}
            if epoch_ended and callable(on_epoch): on_epoch(copy.deepcopy(state), store)
            print(f'[V6 full-parameter SFT] step={state["global_step"]}/{state["planned_steps"]} epoch={state["epoch"]} complete_tokens={result["supervised_tokens"]}', flush=True)
        if state['global_step'] <= 0: raise RuntimeError('No native optimizer update completed.')
        if state['last_eval_step'] != state['global_step'] and not evaluate():
            return {'status': state['status'], 'verified': False, 'training': state}
        if state['status'] == 'running': state['status'] = 'completed'
        return _complete_receipt(output, state, store)
    finally:
        if torch is not None and model is not None: legacy._clear_memory(torch, model, optimizer)
        engine = optimizer = tokenizer = processor = model = None
        gc.collect()
        if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()


def _validate_saved_export_folder(folder, files):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir() or any(path.is_symlink() for path in folder.rglob('*')):
        raise RuntimeError('Verified native export must be an ordinary directory without symbolic links.')
    actual = {path.relative_to(folder).as_posix() for path in _record_paths(folder)}
    if actual != set(files):
        raise RuntimeError('Local native export inventory differs from the saved verified export.')
    validate_files(folder, files)


def restore_verified_export(cfg, output, training_receipt, store):
    """Restore exact already-verified inference bytes; no GPU or optimizer load.

    The original training phase value is deliberately retained, including any
    historical durability metadata embedded in the original inference bundle.
    Reissuing a storage receipt here would alter that bundle's verified hash.
    """
    output = Path(output).resolve()
    reader = artifact_reader(store, output)
    old = reader.json('v6_training/export_receipt.json', None, required=False)
    exported_state = store.state.get('full_parameter_export', {})
    if old is None:
        if (exported_state.get('status') == 'verified'
                or 'export' in store.state.get('workflow', {}).get('phases', {})):
            raise RuntimeError('A completed export has no verified durable export receipt.')
        return None
    saved_training = reuse_completed_training(cfg, output,
        reader.json('curation/accepted_train.json'), reader.json('data/dev_loss_rows.json'), store)
    if saved_training is None or training_receipt != saved_training:
        raise RuntimeError('Export recovery requires the exact original completed training receipt.')
    state = store.state[STATE_KEY]
    if (not isinstance(old, dict) or old.get('schema') != EXPORT_SCHEMA
            or old.get('method') != 'full_parameter' or old.get('adapter_training') is not False
            or old.get('artifact_kind') != 'complete_full_finetune' or old.get('requires_peft_to_load') is not False
            or old.get('verified') is not True or old.get('standalone_reload_verified') is not True
            or old.get('full_weight_files_verified') is not True
            or old.get('reload_verification', {}).get('verified') is not True
            or old.get('model_id') != BASE_MODEL or old.get('base_revision') != BASE_REVISION
            or any(old.get(key) != saved_training.get(key) for key in
                   ('checkpoint_sha256', 'training_identity_sha256', 'parameter_update_evidence_sha256'))
            or exported_state.get('receipt') != old or exported_state.get('status') != 'verified'
            or exported_state.get('checkpoint_sha256') != old['checkpoint_sha256']):
        raise RuntimeError('Saved export proof does not bind this completed native checkpoint.')
    old_phase = reader.json('workflow/results/export.json', None, required=False)
    if old_phase is not None and (old_phase.get('schema') != 'rl43d-v6-complete-workflow.v1'
            or old_phase.get('phase') != 'export' or old_phase.get('status') != 'completed'
            or old_phase.get('value', {}).get('receipt') != old):
        raise RuntimeError('Saved export phase differs from its independent reload proof.')
    checkpoint, manifest = _saved_checkpoint_metadata(output, state, store)
    if old.get('inventory') != manifest.get('native_inventory'):
        raise RuntimeError('Saved export tensor inventory differs from the selected native checkpoint.')
    files = old.get('files')
    native = manifest['model_files']
    extras = {'full_parameter_training_receipt.json', 'parameter_update_evidence.json'}
    if not isinstance(files, dict) or set(files) != set(native) | extras:
        raise RuntimeError('Saved inference inventory differs from selected native checkpoint files.')
    if any(files[name] != item for name, item in native.items()):
        raise RuntimeError('Saved export weights or model assets differ from the selected checkpoint.')
    evidence_name = state['parameter_update_evidence_path']
    evidence_entry = store.state['files'].get(evidence_name, {})
    if files['parameter_update_evidence.json'] != {key: evidence_entry.get(key) for key in ('size', 'sha256')}:
        raise RuntimeError('Saved export parameter-update evidence changed.')
    # Match v5_student.write_json exactly, using the original durable phase
    # object's key order, before downloading any large inference payloads.
    receipt_bytes = json.dumps(saved_training, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')
    receipt_descriptor = {'size': len(receipt_bytes), 'sha256': hashlib.sha256(receipt_bytes).hexdigest()}
    if receipt_descriptor != files['full_parameter_training_receipt.json']:
        raise RuntimeError('Original training receipt cannot reproduce the exact verified export bytes.')
    target = output / 'v6_full_model'
    if target.exists() or target.is_symlink():
        _validate_saved_export_folder(target, files)
    else:
        temporary = output / ('.v6_full_model_restore_' + uuid.uuid4().hex)
        temporary.mkdir()
        try:
            for name, item in native.items():
                source = reader.file(checkpoint / 'model' / name, expected_sha256=item['sha256'])
                destination = temporary / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                try: os.link(source, destination)
                except OSError: shutil.copy2(source, destination)
            (temporary / 'full_parameter_training_receipt.json').write_bytes(receipt_bytes)
            evidence = reader.file(evidence_name, expected_sha256=state['parameter_update_evidence_sha256'])
            shutil.copy2(evidence, temporary / 'parameter_update_evidence.json')
            _validate_saved_export_folder(temporary, files)
            if target.exists() or target.is_symlink():
                raise RuntimeError('An export directory appeared during verified recovery; concurrent writer refused.')
            temporary.replace(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    print('[V6 resume] Original verified full-model export bytes restored; prior standalone reload proof retained.', flush=True)
    return {'folder': str(target), 'receipt': copy.deepcopy(old)}


def prepare_export(cfg, output, receipt, store):
    """Materialize native selected weights. No merge operation exists in V6."""
    validate_training_receipt(receipt)
    output = Path(output).resolve()
    descriptor = {'path': receipt['checkpoint_path'], 'checkpoint_sha256': receipt['checkpoint_sha256']}
    checkpoint, manifest = _checkpoint_manifest(output, descriptor, store)
    evidence_path = artifact_reader(store, output).file(receipt['parameter_update_evidence_path'],
        expected_sha256=receipt['parameter_update_evidence_sha256'])
    target = output / 'v6_full_model'
    if target.exists():
        existing = target / 'full_parameter_training_receipt.json'
        if not existing.is_file() or json.loads(existing.read_text()).get('checkpoint_sha256') != receipt['checkpoint_sha256']:
            raise RuntimeError('An unrelated export already occupies v6_full_model.')
    else:
        temporary = output / ('.v6_full_model_' + uuid.uuid4().hex)
        temporary.mkdir()
        try:
            for path in _record_paths(checkpoint / 'model'):
                relative = path.relative_to(checkpoint / 'model')
                destination = temporary / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Hard links preserve bytes without another 18GB local copy.
                # Later metadata writers must use atomic replacement.
                try: os.link(path, destination)
                except OSError: shutil.copy2(path, destination)
            legacy.write_json(temporary / 'full_parameter_training_receipt.json', receipt)
            shutil.copy2(evidence_path, temporary / 'parameter_update_evidence.json')
            temporary.replace(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    from v5_export import _inventory
    files, inventory = _inventory(target, receipt['parameter_audit']['native_parameter_count'])
    contract = {'schema': EXPORT_SCHEMA, 'method': 'full_parameter', 'adapter_training': False,
                'artifact_kind': 'complete_full_finetune', 'requires_peft_to_load': False,
                'model_id': BASE_MODEL, 'base_revision': BASE_REVISION,
                'checkpoint_sha256': receipt['checkpoint_sha256'],
                'training_identity_sha256': receipt['training_identity_sha256'],
                'parameter_update_evidence_sha256': receipt['parameter_update_evidence_sha256'],
                'files': files, 'inventory': inventory, 'verified': False,
                'source_training_process': manifest['training_process'],
                'export_process': {'pid': os.getpid(), 'session_id': cfg.get('session_id')},
                'probe_path': str(checkpoint / 'native_probe.json')}
    legacy.write_json(output / 'v6_training' / 'export_contract.json', contract)
    legacy.verified_receipt(store.save([output / 'v6_training' / 'export_contract.json'],
        {'full_parameter_export': {'status': 'prepared', 'checkpoint_sha256': receipt['checkpoint_sha256']}},
        'V6 native export prepared; independent reload still required'))
    return {'folder': str(target), 'contract_path': str(output / 'v6_training' / 'export_contract.json'), 'contract': contract}


def verify_export(cfg, folder, contract_path, output_path):
    """Invoke in a new process after the learner process exits."""
    cfg = resolve_config(cfg)
    folder = Path(folder).resolve()
    contract = json.loads(Path(contract_path).read_text())
    if contract.get('schema') != EXPORT_SCHEMA or contract.get('method') != 'full_parameter':
        raise RuntimeError('Export verification received the wrong artifact kind.')
    # A prior training process can belong to an earlier runtime whose PID was
    # reused. The fresh preparer is the process this verifier must be separate from.
    if os.getpid() == contract['export_process']['pid']:
        raise RuntimeError('Standalone reload must run in an independent process.')
    validate_files(folder, contract['files'])
    model = processor = tokenizer = torch = None
    try:
        model, processor, tokenizer, torch = load_native_model(cfg, folder, trainable=False)
        from v5_export import _probe, _compare_probes, _inventory
        before = json.loads(Path(contract['probe_path']).read_text())
        after = _probe(model, tokenizer, torch, before['input_ids'], before['sample_columns'])
        comparison = _compare_probes(before, after, merge=False)
        comparison['backend_transition'] = 'Native Transformers BF16 checkpoint to independently reloaded native Transformers BF16'
        files, inventory = _inventory(folder, contract['inventory']['tensor_elements'])
        if files != contract['files']: raise RuntimeError('Export bytes changed during independent verification.')
        receipt = {**contract, 'verified': True, 'standalone_reload_verified': True,
                   'full_weight_files_verified': True, 'reload_verification': comparison,
                   'reload_process': {'pid': os.getpid(), 'time_unix': time.time()},
                   'inventory': inventory, 'scope': 'Native completeness and reload equivalence; quality metrics come from separate benchmarks.'}
        legacy.write_json(output_path, receipt)
        return receipt
    finally:
        if torch is not None and model is not None: legacy._clear_memory(torch, model)
        model = processor = tokenizer = None
        gc.collect()
        if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()


def run_export_verification(cfg, prepared, output, store):
    """Subprocess wait belongs to the notebook controller, which can show progress."""
    output = Path(output).resolve()
    config_path = output / 'v6_training' / 'verification_config.json'
    # Only scientific/nonsecret settings are needed by the isolated reader.
    legacy.write_json(config_path, {**_scientific_config(resolve_config(cfg)),
                                    'minimum_train_examples': cfg.get('minimum_train_examples', 512)})
    path = output / 'v6_training' / 'export_receipt.json'
    command = [sys.executable, str(Path(__file__).resolve()), 'verify-export', str(config_path),
               prepared['folder'], prepared['contract_path'], str(path)]
    timeout = float(cfg.get('export_verification_timeout_seconds', 3600))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Export verification timeout must be positive and finite.')
    started = time.monotonic()
    with subprocess.Popen(command) as worker:
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                worker.terminate()
                try: worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=30)
                raise RuntimeError('Independent native reload exceeded its time limit; export remains unverified.')
            try:
                code = worker.wait(timeout=min(30, remaining))
                if code: raise subprocess.CalledProcessError(code, command)
                break
            except subprocess.TimeoutExpired:
                print('[V6 native export] independent reload verification is running; completion is not yet established.', flush=True)
    receipt = json.loads(path.read_text())
    if receipt.get('verified') is not True or receipt.get('standalone_reload_verified') is not True:
        raise RuntimeError('Independent native reload did not complete.')
    legacy.verified_receipt(store.save([path], {'full_parameter_export': {'status': 'verified', 'receipt': receipt}},
                                     'V6 standalone native model reload verified'))
    return receipt


if __name__ == '__main__':
    if len(sys.argv) != 6 or sys.argv[1] != 'verify-export':
        raise SystemExit('Usage: v6_full_training.py verify-export CONFIG FOLDER CONTRACT OUTPUT')
    verify_export(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3], sys.argv[4], sys.argv[5])
