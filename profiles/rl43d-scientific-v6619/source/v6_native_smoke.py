"""Bounded, unpublished synthetic native-training probe for the actual GPU.

Run in a separate process with an external timeout. This is a hardware/kernel
and checkpoint exercise, never a training receipt or a model-quality result.
No Hub publisher, CampaignStore, PEFT loader or network write is imported.
"""
from __future__ import annotations
import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

import v6_full_training as full
from v6_checkpoint_io import SegmentedReader, SegmentedWriter

SCHEMA = 'rl43d-v6-unpublished-native-smoke.v1'


def _equal_tree(left, right, torch):
    """Compare populated optimizer/RNG state without cloning the whole model."""
    if torch.is_tensor(left):
        return (torch.is_tensor(right) and left.dtype == right.dtype and
                tuple(left.shape) == tuple(right.shape) and
                bool(torch.equal(left.detach().cpu(), right.detach().cpu())))
    if type(left) is not type(right): return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal_tree(left[k], right[k], torch) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal_tree(a, b, torch) for a, b in zip(left, right))
    return left == right


def _synthetic_example(tokenizer, length):
    # Deliberately synthetic repeated tokens. This tests allocations and native
    # autograd, not complete-scene supervision or long-example admissibility.
    motif = tokenizer.encode('A red cube rests on a gray floor. The scene has one camera and one light. ',
                             add_special_tokens=False)
    if not motif: raise RuntimeError('Tokenizer produced an empty synthetic motif.')
    ids = (motif * math.ceil(length / len(motif)))[:length]
    if tokenizer.eos_token_id is not None: ids[-1] = int(tokenizer.eos_token_id)
    prompt = min(32, length // 4)
    labels = [-100] * prompt + ids[prompt:]
    return {'task_id': 'synthetic-smoke-only', 'input_ids': ids, 'labels': labels,
            'supervised_token_count': sum(v != -100 for v in labels[1:]),
            'messages_sha256': full.legacy.json_sha256(['synthetic repeated token allocation probe', length])}


def _copy_native_weights(folder, model, torch):
    """Stream one safetensors shard/tensor at a time into the existing model."""
    from safetensors import safe_open
    current = model.state_dict()
    seen = set()
    with torch.no_grad():
        for path in sorted(Path(folder).glob('*.safetensors')):
            with safe_open(str(path), framework='pt', device='cpu') as source:
                for name in source.keys():
                    if name not in current or name in seen:
                        raise RuntimeError('Unexpected or duplicated native checkpoint tensor: ' + name)
                    saved, target = source.get_tensor(name), current[name]
                    if tuple(saved.shape) != tuple(target.shape) or saved.dtype != target.dtype:
                        raise RuntimeError('Native checkpoint shape/dtype mismatch: ' + name)
                    target.copy_(saved.to(device=target.device))
                    seen.add(name)
                    del saved
    # Qwen3.5-9B has untied embeddings; refuse any omitted model tensor rather
    # than guessing which incomplete export should be accepted.
    if set(current) != seen:
        raise RuntimeError('Native checkpoint is missing model tensors: ' + ', '.join(sorted(set(current) - seen)[:8]))
    torch.cuda.synchronize()


def _deadline(signum, frame):
    raise TimeoutError('Synthetic smoke probe reached its declared wall-clock bound.')


def run(output, *, sequence_tokens=512, maximum_seconds=1200, keep_checkpoint=False):
    if type(sequence_tokens) is not int or not 64 <= sequence_tokens <= 8192:
        raise ValueError('This synthetic probe accepts only 64 through 8192 tokens.')
    if not 60 <= maximum_seconds <= 3600:
        raise ValueError('This probe requires an explicit 60 through 3600 second bound.')
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Use a new empty output directory for this isolated probe.')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'schema': SCHEMA, 'status': 'running', 'verified_smoke': False,
              'synthetic_only': True, 'is_training_run': False, 'published': False,
              'sequence_tokens': sequence_tokens, 'maximum_seconds': maximum_seconds,
              'full_context_fit_verified': False, 'real_corpus_fit_verified': False,
              'base_model': full.BASE_MODEL, 'base_revision': full.BASE_REVISION,
              'training_method': 'full_parameter', 'adapter_training': False,
              'source_hashes': {name: full.legacy.file_sha256(Path(__file__).with_name(name)) for name in
                  ('v6_native_smoke.py', 'v6_full_training.py', 'v6_checkpoint_io.py',
                   'v4_training.py', 'v5_student.py', 'v5_export.py', 'v5_native_kernels.py')},
              'imported_full_training_source_sha256': full.IMPORTED_SOURCE_SHA256,
              'pid': os.getpid(), 'limitations': [
                  'Synthetic token allocation probe only; no scene-quality result.',
                  'A short sequence does not establish 262144-token or real-example memory fit.',
                  'No synthetic update is published or reused as learner initialization.']}
    checkpoint = output / 'unpublished_checkpoint'
    model = processor = tokenizer = torch = optimizer = engine = None
    prior_alarm = None
    try:
        if hasattr(signal, 'SIGALRM'):
            prior_alarm = signal.signal(signal.SIGALRM, _deadline)
            signal.alarm(int(maximum_seconds))
        cfg = full.resolve_config({'seed': 3407, 'minimum_train_examples': 1})
        print('[native smoke] loading pinned native BF16 model; synthetic/unpublished probe', flush=True)
        model, processor, tokenizer, torch = full.load_native_model(cfg, trainable=True)
        full._seed(torch, cfg['seed'])
        optimizer = full._optimizer(model, cfg)
        report['parameter_audit'] = full.parameter_audit(model, optimizer)
        report['runtime'] = full._runtime(torch)
        report['gpu'] = torch.cuda.get_device_name(0)
        report['gpu_capacity_gib'] = torch.cuda.get_device_properties(0).total_memory / 2**30
        from v4_training import ChunkedPolicyLogprobs
        engine = ChunkedPolicyLogprobs({'model': model}, cfg['head_chunk_tokens'])
        example = _synthetic_example(tokenizer, sequence_tokens)
        report['native_loss_parity'] = engine.verify_native(example, cfg['native_parity_tolerance'])
        torch.cuda.reset_peak_memory_stats()
        phase = time.monotonic()
        print('[native smoke] one actual full-parameter forward/backward/AdamW8bit update', flush=True)
        update = full.gradient_window([example], engine, optimizer, model, torch, cfg,
                                      step=1, total_steps=13, audit_update=True)
        torch.cuda.synchronize()
        report['update_seconds'] = time.monotonic() - phase
        report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        report['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
        report['update'] = update
        evidence = update['parameter_update_evidence']
        count = report['parameter_audit']['native_parameter_count']
        if shutil.disk_usage(output).free < count * 4 + 8 * 2**30:
            raise RuntimeError('Insufficient disk for the unpublished populated native checkpoint.')
        print('[native smoke] saving native weights plus populated optimizer/RNG locally', flush=True)
        checkpoint.mkdir()
        rng = full.legacy._capture_rng(torch)
        payload = {'optimizer': optimizer.state_dict(), 'rng': rng, 'training': bool(model.training),
                   'buffers': {name: value for name, value in model.named_buffers()},
                   'optimizer_flags': {key: copy.deepcopy(getattr(optimizer, key))
                                       for key in ('initialized', '_step_count') if hasattr(optimizer, key)}}
        try:
            model.save_pretrained(checkpoint / 'model', safe_serialization=True, max_shard_size='2GB')
            processor.save_pretrained(checkpoint / 'model')
            with SegmentedWriter(checkpoint / 'optimizer_rng') as sink:
                torch.save(payload, sink)
                sink.finish()
        finally:
            full.legacy._restore_rng(torch, rng)
        del payload
        from v5_export import _inventory
        files, inventory = _inventory(checkpoint / 'model', count)
        report['unpublished_checkpoint_inventory'] = inventory
        report['unpublished_checkpoint_files'] = files
        # Deliberate local perturbations ensure rollback tests actual changes.
        with torch.no_grad():
            first = next(model.parameters())
            first.view(-1)[0].add_(.25)
            changed_optimizer = False
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value) and value.numel():
                        flat = value.view(-1)
                        flat[0] = flat[0] + (1 if value.dtype == torch.uint8 else .25)
                        changed_optimizer = True
                        break
                if changed_optimizer: break
            if not changed_optimizer: raise RuntimeError('The real update did not populate optimizer tensors.')
        random.random(); torch.rand(1, device='cuda')
        print('[native smoke] restoring weights, optimizer, buffers and RNG after controlled perturbation', flush=True)
        full.validate_files(checkpoint / 'model', files)
        _copy_native_weights(checkpoint / 'model', model, torch)
        with SegmentedReader(checkpoint / 'optimizer_rng') as source:
            payload = torch.load(source, map_location='cpu', weights_only=True)
        optimizer.load_state_dict(payload['optimizer'])
        for key in ('initialized', '_step_count'):
            if key in payload['optimizer_flags']: setattr(optimizer, key, payload['optimizer_flags'][key])
            elif hasattr(optimizer, key): delattr(optimizer, key)
        with torch.no_grad():
            for name, value in model.named_buffers(): value.copy_(payload['buffers'][name].to(value.device))
        model.train(payload['training'])
        full.legacy._restore_rng(torch, payload['rng'])
        optimizer_exact = _equal_tree(payload['optimizer'], optimizer.state_dict(), torch)
        rng_exact = _equal_tree(payload['rng'], full.legacy._capture_rng(torch), torch)
        buffers_exact = _equal_tree(payload['buffers'], dict(model.named_buffers()), torch)
        expected = {row['name']: row['sha256_after'] for row in evidence['tensor_evidence']}
        parameters_exact = all(full._tensor_digest(value, torch) == expected[name]
                               for name, value in model.named_parameters())
        if not (optimizer_exact and rng_exact and buffers_exact and parameters_exact):
            raise RuntimeError('Exact synthetic checkpoint rollback verification failed.')
        report['rollback'] = {'verified': True, 'all_native_parameter_bytes': parameters_exact,
                              'populated_optimizer_state': optimizer_exact, 'rng': rng_exact,
                              'all_model_buffers': buffers_exact, 'controlled_perturbation': True}
        report.update(status='completed', verified_smoke=True)
        del payload
    except BaseException as exc:
        report.update(status='failed', error={'type': type(exc).__name__, 'message': full.legacy.safe_error(exc)})
        raise
    finally:
        if prior_alarm is not None:
            signal.alarm(0); signal.signal(signal.SIGALRM, prior_alarm)
        report['elapsed_seconds'] = time.monotonic() - started
        report['checkpoint_retained_locally'] = bool(keep_checkpoint and checkpoint.exists())
        full.legacy.write_json(output / 'smoke_report.json', report)
        if not keep_checkpoint: shutil.rmtree(checkpoint, ignore_errors=True)
        if torch is not None and model is not None: full.legacy._clear_memory(torch, model, optimizer)
        engine = optimizer = model = processor = tokenizer = None
        gc.collect()
        if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()
        print('[native smoke] ' + report['status'] + '; report=' + str(output / 'smoke_report.json'), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--max-seconds', type=int, default=1200)
    parser.add_argument('--keep-checkpoint', action='store_true')
    args = parser.parse_args()
    run(args.output, sequence_tokens=args.tokens, maximum_seconds=args.max_seconds,
        keep_checkpoint=args.keep_checkpoint)
