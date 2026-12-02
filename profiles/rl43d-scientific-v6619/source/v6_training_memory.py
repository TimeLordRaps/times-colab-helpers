"""Bounded, lossless saved-activation offload and transactional backward recovery.

Operational execution only: no examples/labels/context are dropped, no optimizer
step is performed here, and a failed backward discards the ENTIRE window.
Parameters stay on their original device. CPU activation copies retain dtype.
"""
from __future__ import annotations
import contextlib
import gc
import math
from pathlib import Path

REVISION = 'rl43d-training-memory-recovery.v1'
GIB = 1024**3

class BackwardCapacityError(RuntimeError):
    pre_optimizer_failure = True

class HostActivationBudgetError(BackwardCapacityError):
    pass


def available_host_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])*1024
        raise HostActivationBudgetError('Cannot establish available host RAM for bounded activation offload.')


def allocator_environment(environment):
    """Apply to a fresh worker BEFORE torch/CUDA import; do not reset Colab."""
    result = dict(environment)
    raw = result.get('PYTORCH_ALLOC_CONF', result.get('PYTORCH_CUDA_ALLOC_CONF', ''))
    # Commas inside bracketed allocator schedules must not be split.
    parts, start, depth = [], 0, 0
    for i, char in enumerate(raw):
        depth += (char == '[') - (char == ']')
        if char == ',' and depth == 0:
            parts.append(raw[start:i].strip()); start = i+1
    parts.append(raw[start:].strip())
    parts = [p for p in parts if p and not p.startswith('expandable_segments:')]
    if not any(p == 'backend:cudaMallocAsync' for p in parts):
        parts.append('expandable_segments:True')
    value = ','.join(parts)
    result['PYTORCH_ALLOC_CONF'] = value
    result['PYTORCH_CUDA_ALLOC_CONF'] = value
    return result


class _HostTensor:
    __slots__ = ('tensor', 'device', 'nbytes', 'owner')
    def __init__(self, tensor, device, nbytes, owner):
        self.tensor, self.device, self.nbytes, self.owner = tensor, device, nbytes, owner
    def __del__(self):
        owner = getattr(self, 'owner', None)
        if owner is not None:
            owner.live_bytes -= self.nbytes


class SavedActivationOffload:
    """Independent per-tensor copies: safe for repeated/out-of-order unpacking.

    CUDA parameters and their views are never copied. Small/non-CUDA tensors
    remain on device. Transfers are synchronous for correctness; this does not
    assume backward unpack order or depend on a reusable shared staging buffer.
    """
    def __init__(self, torch, model, *, budget_bytes=None, minimum_tensor_bytes=1024**2,
                 reserve_bytes=16*GIB, _available=None):
        self.torch = torch
        self.available = _available or available_host_bytes
        available = self.available()
        self.reserve = int(reserve_bytes)
        if budget_bytes is None:
            budget_bytes = min(96*GIB, int(available*.60), max(0, available-self.reserve))
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise HostActivationBudgetError('Insufficient host RAM for bounded activation offload.')
        self.budget = budget_bytes
        self.minimum = int(minimum_tensor_bytes)
        self.live_bytes = self.peak_bytes = self.total_bytes = self.copies = 0
        self.parameter_skips = 0
        self.parameter_storage = set()
        for parameter in model.parameters():
            try:
                self.parameter_storage.add((str(parameter.device), parameter.untyped_storage().data_ptr()))
            except (RuntimeError, AttributeError):
                pass
        self.context = None

    def _eligible_device(self, tensor):
        return tensor.device.type == 'cuda'

    def pack(self, tensor):
        key = (str(tensor.device), tensor.untyped_storage().data_ptr()) if tensor.layout == self.torch.strided else None
        if key in self.parameter_storage:
            self.parameter_skips += 1
            return tensor.detach()
        nbytes = tensor.numel()*tensor.element_size()
        if not self._eligible_device(tensor) or tensor.layout != self.torch.strided or nbytes < self.minimum:
            return tensor.detach()
        if self.live_bytes+nbytes > self.budget or self.available()-nbytes < self.reserve:
            raise HostActivationBudgetError(
                f'Activation RAM budget exhausted: live={self.live_bytes}, next={nbytes}, '
                f'budget={self.budget}. No sequence was truncated or skipped.')
        copied = tensor.detach().to(device='cpu', copy=True, non_blocking=False)
        self.live_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.live_bytes)
        self.total_bytes += nbytes
        self.copies += 1
        return _HostTensor(copied, tensor.device, nbytes, self)

    def unpack(self, packed):
        if isinstance(packed, _HostTensor):
            return packed.tensor.to(device=packed.device, non_blocking=False)
        return packed

    def __enter__(self):
        self.context = self.torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)
        self.context.__enter__()
        return self

    def __exit__(self, *args):
        return self.context.__exit__(*args)

    def report(self):
        return {'mode': 'lossless_saved_activation_cpu_offload', 'budget_bytes': self.budget,
                'peak_live_host_bytes': self.peak_bytes, 'total_copied_bytes': self.total_bytes,
                'tensor_copies': self.copies, 'parameter_storage_skips': self.parameter_skips,
                'dtype_changed': False, 'parameters_offloaded': False,
                'transfers': 'synchronous', 'pinned_memory': False}


def _clear_failed_backward(optimizer, torch, legacy, rng):
    optimizer.zero_grad(set_to_none=True)
    legacy._restore_rng(torch, rng)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def recover_backward(examples, engine, optimizer, model, torch, cfg, implementation):
    """All paths, including failed-padding singleton, get the same recovery.

    Up to three attempts: original -> cleaned singleton -> offloaded singleton.
    No retry happens while an OOM exception/traceback holds its autograd graph.
    An already-established offload route is reused for equally long examples.
    """
    import v5_student as legacy
    from v5_reference_autotune import is_cuda_oom, raise_if_fatal_cuda
    rng = legacy._capture_rng(torch)
    longest = max(len(e['input_ids']) for e in examples)
    threshold = getattr(engine, '_activation_offload_from_tokens', None)
    use_offload = threshold is not None and longest >= threshold
    routes = ['cpu_activations'] if use_offload else ['original', 'clean_singleton', 'cpu_activations']
    attempts = []
    for route in routes:
        if route != 'original':
            _clear_failed_backward(optimizer, torch, legacy, rng)
        options = dict(cfg)
        if route != 'original': options['_memory_force_singleton'] = True
        manager = SavedActivationOffload(torch, model) if route == 'cpu_activations' else None
        failed = None
        try:
            with manager if manager is not None else contextlib.nullcontext():
                nll, execution = implementation(examples, engine, optimizer, model, torch, options)
            if torch.cuda.is_available(): torch.cuda.synchronize()
        except BaseException as error:
            if not isinstance(error, Exception):
                _clear_failed_backward(optimizer, torch, legacy, rng)
                raise
            try:
                raise_if_fatal_cuda(error)
            except BaseException:
                _clear_failed_backward(optimizer, torch, legacy, rng)
                raise
            if not is_cuda_oom(error):
                _clear_failed_backward(optimizer, torch, legacy, rng)
                raise
            failed = str(error)[:1000]
        # The exception's traceback has now gone out of scope. No stale graph is
        # retained across the cleanup or the next complete-window attempt.
        if failed is None:
            execution['memory_recovery'] = {'revision': REVISION, 'route': route,
                'attempts': attempts, 'whole_window_replay': bool(attempts),
                'input_truncated': False, 'optimizer_step_attempts': 0,
                'activation_offload': manager.report() if manager else None}
            if route == 'cpu_activations':
                engine._activation_offload_from_tokens = min(threshold or longest, longest)
            return nll, execution
        attempts.append({'route': route, 'error': failed, 'full_window_discarded': True})
        print('[training memory recovery] ' + str(attempts[-1]), flush=True)
    _clear_failed_backward(optimizer, torch, legacy, rng)
    raise BackwardCapacityError('Complete training window still does not fit after bounded cleanup and CPU activation offload. '
        'No optimizer update was attempted, no example was omitted, and no context was shortened. '
        + str(attempts))
