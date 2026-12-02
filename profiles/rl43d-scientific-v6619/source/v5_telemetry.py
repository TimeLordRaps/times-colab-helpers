"""Bounded workload observations; monitoring never changes sampling or admission.

This module has no mandatory Torch, CUDA, or Transformers import. The parent
process samples NVIDIA's driver independently of a busy model worker. Decode
callbacks inspect tensor shapes only, never token values, RNG, or model scores.
"""
from __future__ import annotations
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

SCHEMA = 'rl43d-runtime-observation-v5.1'


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def parse_gpu_csv(text):
    """Keep unavailable observations as null, including power on unsupported GPUs."""
    names = ('index', 'name', 'utilization_percent', 'memory_controller_percent',
             'memory_used_MiB', 'memory_total_MiB', 'power_W', 'power_limit_W')
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) != len(names):
            continue
        row = [x.strip() for x in row]
        result = {name: value if name == 'name' else _number(value)
                  for name, value in zip(names, row)}
        if result['index'] is None:
            continue
        result['index'] = int(result['index'])
        rows.append(result)
    return rows


def query_gpus():
    executable = shutil.which('nvidia-smi')
    if executable is None:
        return {'status': 'unavailable', 'reason': 'nvidia-smi_not_found', 'devices': []}
    try:
        response = subprocess.run([executable,
            '--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=False)
        if response.returncode:
            return {'status': 'unavailable', 'reason': 'nvidia-smi_exit_' + str(response.returncode), 'devices': []}
        rows = parse_gpu_csv(response.stdout)
        return {'status': 'observed' if rows else 'unavailable', 'devices': rows,
                'scope': 'whole_GPU_activity_including_other_processes'}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'status': 'unavailable', 'reason': type(exc).__name__, 'devices': []}


def query_worker(pid):
    try:
        import psutil
        parent = psutil.Process(int(pid))
        processes = [parent] + parent.children(recursive=True)
        rss = 0; cpu = 0.; count = 0
        for process in processes:
            try:
                with process.oneshot():
                    timing = process.cpu_times()
                    cpu += timing.user + timing.system
                    rss += process.memory_info().rss
                    count += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return {'status': 'observed', 'processes': count, 'rss_bytes': rss,
                'cpu_seconds': cpu, 'logical_cpus': os.cpu_count()}
    except Exception as exc:
        # psutil can deny process inspection; this must not abort model work.
        return {'status': 'unavailable', 'reason': type(exc).__name__}


class PhaseMonitor:
    def __init__(self, root, phase, pid, *, interval=10., clock=time.monotonic,
                 gpu_query=query_gpus, worker_query=query_worker):
        self.path = Path(root)/(str(phase) + '_telemetry.log')
        self.phase, self.pid = str(phase), int(pid)
        self.interval, self.clock = max(1., float(interval)), clock
        self.gpu_query, self.worker_query = gpu_query, worker_query
        self.started = clock(); self.last = None; self.latest = None; self.samples = 0

    def sample(self, force=False):
        now = self.clock()
        if not force and self.last is not None and now-self.last < self.interval:
            return self.latest
        record = {'schema': SCHEMA, 'phase': self.phase, 'elapsed_seconds': now-self.started,
                  'observed_at_unix': time.time(), 'worker_pid': self.pid,
                  'gpu': self.gpu_query(), 'worker': self.worker_query(self.pid)}
        previous = self.latest
        if previous is not None:
            before, after = previous.get('worker', {}), record['worker']
            elapsed = record['elapsed_seconds'] - previous['elapsed_seconds']
            if elapsed > 0 and before.get('status') == after.get('status') == 'observed':
                delta = after['cpu_seconds'] - before['cpu_seconds']
                # Exited child processes make this cumulative counter decrease.
                after['observed_core_equivalents'] = delta/elapsed if delta >= 0 else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self.latest, self.last = record, now; self.samples += 1
        return record

    def describe(self):
        record = self.latest or {}
        rows = record.get('gpu', {}).get('devices', [])
        if not rows:
            return '[GPU] utilization unavailable; this is not a measurement of zero usage'
        gpu = rows[0]
        def value(key, fmt='.0f'):
            x = gpu.get(key)
            return format(x, fmt) if isinstance(x, (float, int)) else 'unknown'
        text = ('[GPU] ' + str(gpu['name']) + '; utilization=' + value('utilization_percent') +
                '%; memory=' + value('memory_used_MiB') + '/' + value('memory_total_MiB') +
                ' MiB; power=' + value('power_W', '.1f') + '/' + value('power_limit_W', '.1f') + ' W')
        cpu = record.get('worker', {})
        if cpu.get('status') == 'observed':
            text += '; worker RSS=%.1f GiB' % (cpu['rss_bytes']/1024**3)
            if cpu.get('observed_core_equivalents') is not None:
                text += '; CPU=%.1f cores' % cpu['observed_core_equivalents']
        return text


class GenerationProgress:
    """A Transformers-compatible stopping callback that always returns False.

The counter reports decode positions per sequence. For a padded batch it does
not claim every row is still active; per-row final counts come from EOS trimming.
No device synchronization or token-value transfer is performed by this callback.
"""
    def __init__(self, label, prompt_tokens, maximum_tokens, *, batch_size=1,
                 interval=15., clock=time.monotonic, emit=print):
        self.label = str(label).replace('\n', ' ')[:140]
        self.prompt_tokens, self.maximum_tokens = int(prompt_tokens), int(maximum_tokens)
        self.batch_size = int(batch_size)
        self.interval, self.clock, self.emit = max(1., float(interval)), clock, emit
        self.started = clock(); self.last = self.started; self.first = None
        self.observed_tokens = 0; self.finished = False; self.emission_errors = 0; self.finish_status = None
        self._emit('[decode] ' + self.label + '; starting; batch=' + str(self.batch_size) +
                  '; input=' + str(self.prompt_tokens) + '; output allowance=' + str(self.maximum_tokens), flush=True)

    def _emit(self, *args, **kwargs):
        try:self.emit(*args, **kwargs)
        except Exception:self.emission_errors += 1

    def __call__(self, input_ids, scores=None, **kwargs):
        now = self.clock()
        count = max(0, int(input_ids.shape[-1])-self.prompt_tokens)
        self.observed_tokens = max(self.observed_tokens, count)
        if self.first is None and count:
            self.first = now
            self._emit('[decode] ' + self.label + '; first token after %.2fs' % (now-self.started), flush=True)
        if now-self.last >= self.interval:
            elapsed = now-self.started
            self._emit('[decode] ' + self.label + '; %d output positions/sequence; %.1fs; %.2f positions/s including prefill' %
                      (self.observed_tokens, elapsed, self.observed_tokens/max(elapsed, 1e-9)), flush=True)
            self.last = now
        return False

    def finish(self, tokens=None, status='returned'):
        if tokens is not None:
            self.observed_tokens = max(self.observed_tokens, int(tokens))
        self.finished = True
        self.finish_status = str(status)
        result = self.summary()
        self._emit('[decode] ' + self.label + '; ' + str(status) + '; %d output positions/sequence in %.2fs' %
                  (result['observed_output_positions'], result['elapsed_seconds']), flush=True)
        return result

    def summary(self):
        elapsed = self.clock()-self.started
        return {'scope': 'shape_only_observation_not_a_stopping_rule', 'batch_size': self.batch_size,
                'observed_output_positions': self.observed_tokens, 'elapsed_seconds': elapsed,
                'time_to_first_token_seconds': None if self.first is None else self.first-self.started,
                'positions_per_second_including_prefill': self.observed_tokens/max(elapsed, 1e-9),
                'does_not_count_batch_padding_as_per_row_tokens': True,
                'device_token_values_copied': False, 'finished': self.finished,
                'finish_status':self.finish_status,'monitoring_emission_errors':self.emission_errors}
