"""V6.6.9 execution scheduling; explicit separate source-reference grading amendment.

A single GPU owner performs real batched generate calls. CPU-only rendering
uses isolated renderer instances; only the coordinator changes durable state.
"""
from __future__ import annotations
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = 'rl43d-parallel-execution.v2'
AMENDMENT = {
    'revision': REVISION,
    'judge': 'measured multi-row, page-aware execution on the same frozen model',
    'precision_changed': False, 'quality_policy_changed': False,
    'prompts_and_page_validators_changed': True, 'grading_amendment':'rl43d-evidence-referenced-grading.v3',
    'old_decisions_regraded': False,
    'bitwise_serial_batch_equivalence_claimed': False,
    'training': 'whole-example microbatches within unchanged token-weighted optimizer windows',
    'logical_training_batch_changed': False, 'examples_truncated_or_packed': False,
    'rendering': 'bounded isolated CPU workers; one durable-state writer',
    'capacity_policy': 'actual forward/decode/backward measurements, headroom and OOM subdivision',
    'historically_blocked_resume': 'one persisted 32-judgment / 64-row canary per new execution revision; active-v3 cumulative and canary guards must pass; all historical protocol counts retained',
}


def execution_policy(policy):
    """Change search time only on the runtime adapter, not campaign config."""
    result = copy.deepcopy(policy)
    tune = result['autotune']
    tune['maximum_tuning_seconds'] = max(tune['maximum_tuning_seconds'], 7200.)
    tune['full_probe_max_seconds'] = max(tune['full_probe_max_seconds'], 600.)
    tune['short_probe_tokens'] = max(tune['short_probe_tokens'],128)
    tune['batch_aware_capacity_search'] = True
    tune['adaptive_full_probe_ceiling_seconds'] = 3600.
    tune['ordinary_probe_schema_retries'] = 1
    # Full-panel evaluation replaces two identical greedy trials of changing subsets.
    tune['ordinary_probe_repetitions'] = 1
    tune['matched_panel_policy'] = 'all profiled examples at every candidate size; repeats disclosed'
    # Per-call production generation limits and all acceptance checks stay fixed.
    return result


def page_response(backend, state, initial=None):
    from v6_grading import json_call, validate_page, write
    from v5_reference_autotune import raise_if_fatal_cuda
    page, source = state['_grading_page'], state.get('grading_source')
    response = json_call(backend.judge, state['messages'], state['images'], state['root'],
        lambda raw: validate_page(raw, page, source),
        purpose_label='evidence_routed_scene', initial=initial)
    for attempt in response['attempts']:
        meta = attempt['generation']
        # Preserve actual multi-row metadata; annotate singleton/retry execution.
        if 'actual_batch_size' not in meta:
            meta.update(actual_batch_size=1, batch_row=0,
                backend='original_single_row_score',
                reference_execution_fingerprint=backend.execution_fingerprint)
        meta['parallel_execution_revision'] = REVISION
        meta['requirement_page_index'] = state['_page_index']
        meta['requirement_ids'] = [x['id'] for x in page['items']]
    state['_page_response'] = response
    state['result']['attempts'].extend(response['attempts'])
    write(state['root'] / 'response.json', response)
    raise_if_fatal_cuda(response.get('error', {}))
    return response


def _text_size(state):
    # Bucketing is only scheduling. Actual token/pixel budgets are enforced by
    # the existing processor and _run_group before each GPU call.
    return sum(len(part.get('text', '')) for message in state['messages']
        for part in (message['content'] if isinstance(message['content'], list) else []))


def run_pages(backend, states, *, controls=False):
    """Batch independent pages; do not serialize every multi-page scene."""
    from v6_grading import pages, score_messages, finish_score, VERSION, IMPLEMENTATION_REVISION
    from v5_judge import _error
    from v5_reference_autotune import raise_if_fatal_cuda
    active = []
    for state in states:
        state['_pages'] = pages(state['grading_ledger'])
        state['_values'] = []
        state['_next_page'] = 0
        state['result'].update(grading_revision=VERSION, implementation_revision=IMPLEMENTATION_REVISION,
            parallel_execution_revision=REVISION)
        active.append(state)
    while active:
        wave = []
        for owner in active:
            index = owner['_next_page']; page = owner['_pages'][index]
            leaf = dict(owner)
            leaf.update(_owner=owner, _grading_page=page, _page_index=index,
                root=owner['root'] / ('page_' + str(index)),
                result={**copy.deepcopy(owner['result']), 'attempts': [], 'batch_events': []})
            leaf['messages'] = score_messages(owner['request']['task'], page, owner['images'], owner.get('grading_source'))
            wave.append(leaf)
        if not controls:
            wave.sort(key=_text_size)  # Stable; final results/admissions retain source order.
        size = max(1, int(backend.effective_batch_size))
        for start in range(0, len(wave), size):
            backend._run_group(wave[start:start + size])
        following = []
        for leaf in wave:
            owner = leaf['_owner']; result = owner['result']
            result['attempts'].extend(leaf['result']['attempts'])
            result['batch_events'].extend(leaf['result']['batch_events'])
            response = leaf.get('_page_response')
            if not response or not response.get('valid'):
                result.update(valid=False, status='unknown', quality_100=None, confidence=None,
                    reason=(response or leaf['result']).get('reason', 'page_execution_failed'),
                    error=(response or leaf['result']).get('error'),
                    gpu_error=(response or leaf['result']).get('gpu_error', False))
                continue
            owner['_values'].append(response['value'])
            owner['_next_page'] += 1
            if owner['_next_page'] < len(owner['_pages']):
                following.append(owner)
            else:
                try:
                    result.update(finish_score(owner['request']['task'], owner['grading_ledger'],
                        owner['_values'], owner.get('grading_source')))
                    if result.get('valid'): result.pop('reason', None)
                except Exception as exc:
                    raise_if_fatal_cuda(exc)
                    result.update(valid=False, status='unknown', reason='grading_failed', error=_error(exc))
        active = following


class RenderAhead:
    """Only local rendering runs in threads. No model/HF/manifest access there."""
    def __init__(self, cfg, root, fingerprint, *, factory=None, render_function=None, workers=None):
        import psutil
        from v5_campaign import renderer, render_checked
        self.cfg = copy.deepcopy(cfg); self.root = Path(root)
        self.fingerprint = fingerprint
        self.factory, self.render_function = factory or renderer, render_function or render_checked
        # Keep CPU and host-memory headroom for tokenization, the driver and saves.
        available = psutil.virtual_memory().available
        chosen = min(8, max(1, (os.cpu_count() or 2) // 2), max(1, available // (8 * 1024**3)))
        self.workers = int(workers if workers is not None else chosen)
        if not 1 <= self.workers <= 8: raise ValueError('Render workers must be 1..8.')
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='scene-render')
        self.futures = {}; self.closed = False
        print(f'[parallel renders] {self.workers} isolated CPU workers; one GPU owner and one state writer', flush=True)

    def _render(self, ident, html):
        engine = self.factory(self.cfg, self.root / ('worker_' + ident))
        if engine.fingerprint != self.fingerprint:
            raise RuntimeError('Render-ahead changed the registered renderer configuration.')
        return self.render_function(engine, html, 'v6_' + ident)

    def submit(self, ident, html):
        if self.closed: raise RuntimeError('Render pool is closed.')
        if ident not in self.futures:
            self.futures[ident] = self.pool.submit(self._render, ident, html)

    def result(self, ident):
        future = self.futures.pop(ident)
        return future.result()

    def close(self):
        if not self.closed:
            self.closed = True
            for future in self.futures.values(): future.cancel()
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.futures.clear()


def execution_snapshot(torch=None):
    from v5_telemetry import query_gpus, query_worker
    result = {'gpu': query_gpus(), 'host': query_worker(os.getpid()),
              'scope': 'point observations; GPU utilization is not VRAM occupancy'}
    if torch is not None and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result['cuda'] = {'allocated_GiB': torch.cuda.memory_allocated()/2**30,
            'reserved_GiB': torch.cuda.memory_reserved()/2**30,
            'peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30,
            'free_GiB': free/2**30, 'total_GiB': total/2**30}
    return result


def log_batch(path, *, rows, seconds, torch=None, **extras):
    result = {'revision': REVISION, 'rows': rows, 'wall_seconds': seconds,
              'rows_per_hour': rows * 3600 / seconds if seconds > 0 else None,
              'observed_at_unix': time.time(), **execution_snapshot(torch), **extras}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + '\n')
    print('[parallel throughput] ' + json.dumps(result, sort_keys=True), flush=True)
    return result


class RecoveryCanary:
    """One bounded experiment for a new execution implementation, never a retry loop.

    Existing failures remain in each historical implementation's numerator and
    denominator. A newly registered v3 protocol is measured independently on
    32 judgments (at most 64 source rows), with its own cumulative 20% guard.
    In legacy mode (no active implementation), all prior guards still apply.
    Failed canaries persist and cannot restart by rerunning the notebook.
    """
    MIN_JUDGED = 32
    MAX_ROWS = 64

    def __init__(self, cumulative, current, saved=None):
        self.cumulative, self.current = cumulative, current
        self.state = copy.deepcopy(saved)
        if self.state is not None:
            if (not isinstance(self.state, dict) or self.state.get('execution_revision') != REVISION
                or self.state.get('minimum_judged_rows') != self.MIN_JUDGED
                or self.state.get('maximum_source_rows') != self.MAX_ROWS
                or self.state.get('status') not in ('running','passed','failed')
                or self.state.get('active_grading_implementation') != cumulative.active_implementation):
                raise RuntimeError('Recovery canary identity or bounds changed; refusing blind continuation.')
        elif (cumulative.snapshot()['blocked'] or cumulative.active_implementation is not None) and not current.rows:
            snapshot = cumulative.snapshot()
            self.state = {'execution_revision': REVISION, 'status':'running',
                'minimum_judged_rows':self.MIN_JUDGED,'maximum_source_rows':self.MAX_ROWS,
                'baseline_by_implementation': snapshot['by_implementation'],
                'old_failure_counts_reset':False, 'old_judgments_regraded':False,
                'reason':'measure the new registered v3 source-reference protocol; historical v2 failure counts retained',
                'active_grading_implementation':cumulative.active_implementation}
            print('[parallel recovery canary] Prior technical failures remain recorded. '
                  'Measure up to 32 new judgments / 64 source rows once; both canary and '
                  'active-v3 cumulative technical-failure guards must pass. Historical v2 counts remain visible; no old outcome is regraded.', flush=True)

    def observed(self):
        value = self.current.snapshot()
        judged = sum(group['judged_rows'] for group in value['by_implementation'].values())
        return len(self.current.rows), judged, value

    def check(self):
        cumulative = self.cumulative.snapshot()
        rows, judged, current = self.observed()
        if self.state is None:
            return bool(cumulative['blocked'])
        self.state.update(observed_source_rows=rows, observed_judged_rows=judged,
            current_by_implementation=current['by_implementation'],
            cumulative_by_implementation=cumulative['by_implementation'])
        if self.state['status'] == 'failed': return True
        if self.state['status'] == 'passed': return bool(cumulative['blocked'] or current['blocked'])
        fatal = current['categories'].get('fatal_backend_error',0)
        if fatal or judged >= self.MIN_JUDGED or rows >= self.MAX_ROWS:
            blocked = bool(fatal or judged < self.MIN_JUDGED or current['blocked'] or cumulative['blocked'])
            self.state['status'] = 'failed' if blocked else 'passed'
            print('[parallel recovery canary] '+json.dumps(self.state,sort_keys=True),flush=True)
            return blocked
        # Temporarily collect only this bounded experiment, not an open-ended
        # bypass. Production eligibility/model controls are still mandatory.
        return False

    def batch_limit(self, measured):
        if self.state is None or self.state['status'] != 'running': return measured
        rows, judged, _ = self.observed()
        return max(1, min(measured, self.MIN_JUDGED-judged, self.MAX_ROWS-rows))

    def finish(self):
        if self.state is not None and self.state['status'] == 'running':
            self.check()
            if self.state['status'] == 'running':
                self.state.update(status='failed', reason='source pool ended before bounded recovery sample completed')
        return self.check()
