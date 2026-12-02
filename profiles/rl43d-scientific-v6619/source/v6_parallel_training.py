"""Measured microbatch execution with an unchanged optimizer-window objective.

No packing, truncation, loss reweighting, learning-rate change or additional
optimizer steps. All trial backwards are discarded, including RNG state. A
failed backward replays the ENTIRE logical window; optimizer failures are never
retried here because an optimizer may already have mutated its parameters.
"""
from __future__ import annotations
import gc
import hashlib
import math
import time
from pathlib import Path
from v6_parallel_execution import REVISION


def groups(examples, maximum, padding_ratio=2.):
    if not examples or maximum < 1: raise ValueError('Nonempty window and positive microbatch required.')
    output, current = [], []
    for example in examples:
        proposal = current + [example]
        lengths = [len(x['input_ids'])-1 for x in proposal]
        if current and (len(proposal) > maximum or len(proposal)*max(lengths) > padding_ratio*sum(lengths)):
            output.append(current); current = []
        current.append(example)
    if current: output.append(current)
    return output


class BatchedObjective:
    """Separate batch rows with explicit masks; output projection stays chunked."""
    def __init__(self, engine):
        self.engine = engine
        self.torch = engine.torch

    def for_batch(self, examples, differentiable=True):
        if len(examples) == 1:
            return [self.engine.for_labels(examples[0], differentiable)]
        torch, engine = self.torch, self.engine
        widths = [len(e['input_ids'])-1 for e in examples]
        if min(widths) < 1: raise ValueError('Complete examples need at least two tokens.')
        width = max(widths)
        pad = getattr(getattr(engine.model, 'config', None), 'pad_token_id', None)
        if pad is None: pad = 0
        ids = torch.full((len(examples), width), int(pad), dtype=torch.long)
        mask = torch.zeros_like(ids)
        positions, target_values, counts = [], [], []
        for row, example in enumerate(examples):
            if len(example['input_ids']) != len(example['labels']):
                raise ValueError('Input and label lengths differ.')
            where = [i for i in range(1, len(example['labels'])) if example['labels'][i] != -100]
            if len(where) != example['supervised_token_count'] or not where:
                raise RuntimeError('Complete supervised-token accounting changed.')
            ids[row, :widths[row]] = torch.tensor(example['input_ids'][:-1], dtype=torch.long)
            mask[row, :widths[row]] = 1
            positions.append([p-1 for p in where]); counts.append(len(where))
            target_values.extend(example['labels'][p] for p in where)
        if torch.cuda.is_available() and str(engine.device).startswith('cuda'):
            ids, mask = ids.pin_memory(), mask.pin_memory()
        ids, mask = ids.to(engine.device, non_blocking=True), mask.to(engine.device, non_blocking=True)
        targets = torch.tensor(target_values, dtype=torch.long, device=engine.device)
        with torch.set_grad_enabled(differentiable):
            result = engine.backbone(input_ids=ids, attention_mask=mask, use_cache=False,
                return_dict=True, output_hidden_states=False)
            hidden = getattr(result, 'last_hidden_state', None)
            if hidden is None and isinstance(result, (tuple, list)): hidden = result[0]
            if not torch.is_tensor(hidden) or hidden.shape[:2] != ids.shape:
                raise RuntimeError('Unexpected batched backbone shape.')
            selected = torch.cat([hidden[r].index_select(0, torch.tensor(pos, device=engine.device))
                                  for r, pos in enumerate(positions)], dim=0)
            pieces = []
            for start in range(0, len(target_values), engine.chunk):
                h, y = selected[start:start+engine.chunk], targets[start:start+engine.chunk]
                if differentiable:
                    from torch.utils.checkpoint import checkpoint
                    part = checkpoint(engine._head_logps, h, y, use_reentrant=False)
                else:
                    part = engine._head_logps(h, y)
                pieces.append(part)
            logps = torch.cat(pieces)
            if not torch.isfinite(logps).all(): raise RuntimeError('Nonfinite batched target log-probabilities.')
            if differentiable and not logps.requires_grad: raise RuntimeError('Batched objective detached gradients.')
            return list(logps.split(counts))


def verify_batch(engine, examples, tolerance=.06):
    """Bounded padding/row-isolation check; never used as training data."""
    torch = engine.torch
    if len(examples) < 2: return {'passed': False, 'reason': 'one_example_window'}
    probes = []
    for i, ex in enumerate(examples[:2]):
        ids = list(ex['input_ids'][:32 if i == 0 else 23])
        if len(ids) < 4: return {'passed': False, 'reason': 'probe_too_short'}
        probes.append({'task_id': 'numerical_probe_'+str(i), 'input_ids': ids,
            'labels': [-100] + ids[1:], 'supervised_token_count': len(ids)-1})
    mode = engine.model.training
    engine.model.eval()
    try:
        serial = [engine.for_labels(ex, False).detach() for ex in probes]
        batched = BatchedObjective(engine).for_batch(probes, False)
        error = max(float((a-b).abs().max().item()) for a,b in zip(serial,batched))
        return {'passed': math.isfinite(error) and error <= tolerance,
            'max_abs_logprob_error': error, 'tolerance': tolerance,
            'probe_lengths': [len(e['input_ids']) for e in probes],
            'scope': 'bounded numerical padding check; full-length feasibility measured separately',
            'used_for_training': False}
    finally:
        engine.model.train(mode)


def _dropout_active(model):
    for module in model.modules():
        if type(module).__name__.lower().startswith('dropout') and getattr(module,'p',0) > 0:
            return True
    cfg = getattr(model, 'config', None)
    cfg = cfg.to_dict() if callable(getattr(cfg, 'to_dict', None)) else {}
    def walk(value):
        if not isinstance(value, dict): return False
        return any((('dropout' in str(k).lower()) and isinstance(v, (float,int)) and v > 0)
                   or walk(v) for k,v in value.items())
    return walk(cfg)


def optimizer_reserve_bytes(model, optimizer):
    """Conservative lazy Adam8bit-state provision; not an optimizer update."""
    if getattr(optimizer, 'state', {}): return 0
    values = [p for p in model.parameters() if p.requires_grad]
    # Two 8-bit moments for large tensors; FP32 moments for small tensors.
    moments = sum(p.numel() * (8 if p.numel() < 4096 else 2) for p in values)
    return math.ceil(moments * 1.10)


def _one_backward(examples, objective, maximum, optimizer, total):
    optimizer.zero_grad(set_to_none=True)
    value, seen, sizes = 0., 0, []
    for group in groups(examples, maximum):
        values = objective.for_batch(group, True)
        count = sum(v.numel() for v in values)
        if count != sum(e['supervised_token_count'] for e in group):
            raise RuntimeError('Microbatch lost supervised tokens.')
        logps = objective.torch.cat(values)
        loss = -logps.sum()/total
        value += float(-logps.detach().sum().item()); seen += count
        loss.backward()
        sizes.append(len(group))
        del values, logps, loss
    if seen != total: raise RuntimeError('Logical optimizer window changed.')
    return value, sizes


def _backward_window_impl(examples, engine, optimizer, model, torch, cfg):
    """Leave precisely one selected full-window gradient in optimizer buffers."""
    import v5_student as legacy
    from v5_reference_autotune import is_cuda_oom, raise_if_fatal_cuda, _cuda_memory, measured_headroom
    total = sum(e['supervised_token_count'] for e in examples)
    if total <= 0: raise RuntimeError('No supervised tokens in complete optimizer window.')
    gpu = bool(torch.cuda.is_available())
    rng = legacy._capture_rng(torch)
    execution = {'revision': REVISION, 'logical_examples': len(examples), 'supervised_tokens': total,
        'optimizer_steps_during_tuning': 0, 'optimizer_window_and_token_weights_unchanged': True,
        'input_truncated': False, 'cross_example_attention': False, 'trials': [],
        'gpu_measurement': gpu, 'batching_bitwise_equivalence_claimed': False}
    controller = getattr(engine, '_parallel_controller', None)
    if controller is None:
        parity = verify_batch(engine, examples, cfg.get('native_parity_tolerance', .06))
        legacy._restore_rng(torch, rng)
        controller = {'parity': parity, 'plans': {}, 'dropout_active': _dropout_active(model)}
        engine._parallel_controller = controller
        print('[training batch parity] ' + str(parity), flush=True)
    execution['parity'] = controller['parity']
    if cfg.get('_memory_force_singleton') or not controller['parity']['passed'] or controller['dropout_active'] or len(examples) == 1:
        nll, sizes = _one_backward(examples, BatchedObjective(engine), 1, optimizer, total)
        execution.update(selected_microbatch=1, actual_microbatches=sizes,
            fallback_reason='memory_recovery_singleton' if cfg.get('_memory_force_singleton') else 'one_row_window' if len(examples)==1 else 'active_dropout' if controller['dropout_active'] else 'padding_parity_not_verified')
        return nll, execution
    objective = BatchedObjective(engine)
    longest = max(len(e['input_ids'])-1 for e in examples)
    bucket = (int(math.ceil(math.log2(max(2,longest)))), len(examples))
    plan = controller['plans'].get(bucket)
    maximum = len(examples)  # Never change the logical 4-example optimizer window.
    candidates = [1]
    while candidates[-1] < maximum:
        candidates.append(min(maximum, candidates[-1]*2))
    reserve = None
    reserve_bytes = optimizer_reserve_bytes(model, optimizer) if gpu else 0
    start = time.perf_counter()
    try:
        if reserve_bytes:
            reserve = torch.empty(reserve_bytes, dtype=torch.uint8, device=engine.device)
        execution['lazy_optimizer_state_reserve_bytes'] = reserve_bytes
        if plan is None:
            eligible = []
            baseline_nll = None
            for size in candidates:
                optimizer.zero_grad(set_to_none=True)
                legacy._restore_rng(torch, rng)
                if gpu:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                before = _cuda_memory(torch)
                t0 = time.perf_counter(); failed = None
                try:
                    # First complete backward exercises compilation/shape caches.
                    # Time a second unchanged-weight backward so cold compilation
                    # does not systematically select B=1 over better warmed batches.
                    nll, actual = _one_backward(examples, objective, size, optimizer, total)
                    if gpu: torch.cuda.synchronize()
                    cold_elapsed = time.perf_counter()-t0
                    legacy._restore_rng(torch, rng)
                    t0 = time.perf_counter()
                    warm_nll, warm_actual = _one_backward(examples, objective, size, optimizer, total)
                    if gpu: torch.cuda.synchronize()
                    elapsed = time.perf_counter()-t0
                    if warm_actual != actual or abs(warm_nll-nll)/total > cfg.get('native_parity_tolerance', .06):
                        raise RuntimeError('Repeated complete backward changed the measured training objective.')
                    nll = warm_nll
                    after = _cuda_memory(torch)
                    headroom = measured_headroom(before, after, {'minimum_free_bytes':3*1024**3, 'memory_headroom_fraction':.10}) if gpu else {'passes':True,'measured':False}
                    if baseline_nll is None: baseline_nll = nll
                    delta = abs(nll-baseline_nll)/total
                    ok = headroom['passes'] and delta <= cfg.get('native_parity_tolerance', .06)
                    trial = {'requested_microbatch':size, 'actual_microbatches':actual,
                        'status':'eligible' if ok else 'headroom_or_loss_parity_failed',
                        'seconds':elapsed, 'cold_complete_backward_seconds':cold_elapsed,
                        'complete_backward_repetitions':2,
                        'target_tokens_per_second':total/max(elapsed,1e-9),
                        'nll_per_target_token_delta':delta, 'headroom':headroom, 'memory':after}
                    if ok: eligible.append(trial)
                except Exception as exc:
                    raise_if_fatal_cuda(exc)
                    if not is_cuda_oom(exc): raise
                    failed = str(exc)[:500]
                    trial = {'requested_microbatch':size, 'status':'cuda_oom', 'error':failed}
                execution['trials'].append(trial)
                print('[training batch probe] ' + str(trial), flush=True)
                optimizer.zero_grad(set_to_none=True)
                if failed:
                    gc.collect()
                    if gpu: torch.cuda.empty_cache()
                    if size == 1: raise torch.cuda.OutOfMemoryError('Complete single training example does not fit; no truncation or skipped data. '+failed)
                    break
                if trial['status'] != 'eligible': break
            if not eligible: raise RuntimeError('No complete training microbatch passed memory/loss parity checks.')
            best = min(eligible, key=lambda x:(-x['target_tokens_per_second'], x['requested_microbatch']))
            plan = {'maximum':best['requested_microbatch'], 'measured_longest':longest,
                'measured_full_backward':True, 'measured_optimizer_step':False}
            controller['plans'][bucket] = plan
        size = min(plan['maximum'], maximum)
        # A bucket can contain lengths up to 2x its initial measurement; do not
        # blindly extrapolate the measured padded-token envelope.
        while size > 1 and size*longest > plan['maximum']*plan['measured_longest']:
            size = max(1, size//2)
        retries = []
        while True:
            legacy._restore_rng(torch, rng)
            optimizer.zero_grad(set_to_none=True)
            failed = None
            try:
                nll, actual = _one_backward(examples, objective, size, optimizer, total)
                if gpu: torch.cuda.synchronize()
            except Exception as exc:
                raise_if_fatal_cuda(exc)
                if not is_cuda_oom(exc): raise
                failed = str(exc)[:500]
            if failed is None: break
            optimizer.zero_grad(set_to_none=True); gc.collect()
            if gpu: torch.cuda.empty_cache()
            if size == 1: raise torch.cuda.OutOfMemoryError('Complete single-example backward failed; no example truncated or skipped: '+failed)
            retries.append({'failed_size':size,'error':failed,'entire_window_replayed':True})
            size = max(1,size//2); plan['maximum'] = min(plan['maximum'],size)
        execution.update(selected_microbatch=size, actual_microbatches=actual,
            backward_wall_seconds=time.perf_counter()-start, oom_retries=retries,
            tuning_reused=not bool(execution['trials']))
        return nll, execution
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        legacy._restore_rng(torch, rng)
        raise
    finally:
        # Native AdamW8bit creates its real state only at the subsequent ONE
        # production optimizer.step(). No probe ever mutates weights or moments.
        reserve = None


def backward_window(examples, engine, optimizer, model, torch, cfg):
    from v6_training_memory import recover_backward
    return recover_backward(examples, engine, optimizer, model, torch, cfg, _backward_window_impl)
