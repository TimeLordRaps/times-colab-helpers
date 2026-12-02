"""Bounded look-ahead reads of immutable evidence; no scoring or remote writes.

The original curation implementation and policy registration remain unchanged.
Only the scheduling of its existing verified file reads is changed. Completed
child decisions are excluded, and the existing archive reader verifies every
materialized member before it becomes available to the curation loop.
"""
from __future__ import annotations
import copy
from pathlib import Path
import time


def render_paths(value):
    if value is None:
        return []
    if not isinstance(value, dict):
        raise RuntimeError('Render evidence must be an object.')
    names = [value['html_path']] if value.get('html_path') else []
    frames = value.get('frame_paths', [])
    if not isinstance(frames, list):
        raise RuntimeError('Render frame paths must be a list.')
    names.extend(frames)
    for attempt in value.get('attempts', []):
        names.extend(render_paths(attempt))
    return names


def score_paths(value):
    if not isinstance(value, dict):
        raise RuntimeError('Score evidence must be an object.')
    names = []
    for attempt in value.get('attempts', []):
        if not isinstance(attempt, dict) or not attempt.get('raw_path'):
            raise RuntimeError('Score attempt lacks its raw evidence path.')
        names.append(attempt['raw_path'])
    for image in value.get('images', []):
        if not isinstance(image, dict) or not image.get('path'):
            raise RuntimeError('Score image lacks its evidence path.')
        names.append(image['path'])
    names.extend(render_paths(value.get('execution_evidence')))
    return names


class PrefetchingReader:
    """Delegate all proof checks, batching only reads about to be requested."""
    def __init__(self, reader, child, *, preview_rows=256, reference_rows=64,
                 maximum_files=512, maximum_bytes=128*1024**2, emit=print):
        if not 1 <= preview_rows <= 512 or not 1 <= reference_rows <= 128:
            raise ValueError('Invalid bounded look-ahead row count.')
        if not 1 <= maximum_files <= 1024 or not 1 <= maximum_bytes <= 512*1024**2:
            raise ValueError('Invalid bounded materialization group.')
        self._reader, self._emit = reader, emit
        self._maximum_files, self._maximum_bytes = maximum_files, maximum_bytes
        self._groups, self._by_path, self._completed = [], {}, set()
        self._statistics = {'schema':'rl43d-v6-prefetch.v1','no_remote_writes':True,
            'scoring_unchanged':True,'completed_batches':0,'requested_files':0,
            'requested_bytes':0,'seconds':0.,'batches':[]}
        # Transport-only setting on this reader's private configuration copy.
        # No registered scientific configuration or source definition is edited.
        if hasattr(reader, 'view'):
            reader.view.config = copy.deepcopy(reader.view.config)
            reader.view.config.setdefault('selective_restore', {})['archive_workers'] = 8
        from v6_curation import source_key
        tasks = reader.json('data/tasks.json')
        previews = reader.json('curation/preview_index.json', {}, required=False)
        references = reader.json('curation/reference_index.json', {}, required=False)
        completed_previews = child.json('curation/preview_index.json', {}, required=False)
        completed_references = child.json('curation/reference_index.json', {}, required=False)
        preview_names = []
        for task in tasks:
            key = source_key(task)
            item = previews.get(key)
            if key not in completed_previews and item and item.get('judge_path'):
                preview_names.append(reader.relative(item['judge_path']))
        reference_names = [reader.relative(item['record_path']) for ident,item in references.items()
            if ident not in completed_references]
        for kind,names,width in (('preview',preview_names,preview_rows),('reference',reference_names,reference_rows)):
            names = list(dict.fromkeys(names))
            for offset in range(0,len(names),width):
                group = (kind, names[offset:offset+width])
                index = len(self._groups); self._groups.append(group)
                for name in group[1]:
                    self._by_path[name] = index
        self._statistics.update(pending_preview_records=len(preview_names),
            pending_reference_records=len(reference_names),
            preserved_preview_decisions=len(completed_previews),
            preserved_reference_decisions=len(completed_references))
        emit('[preprocessing] Verified look-ahead enabled: '
            + str(len(preview_names)) + ' preview records; '
            + str(len(reference_names)) + ' reference records; up to 8 archive readers.', flush=True)

    def __getattr__(self, name):
        return getattr(self._reader, name)

    def _materialize(self, names):
        names = list(dict.fromkeys(self._reader.relative(n) for n in names))
        files = self._reader.state['files']
        group, size = [], 0
        for name in names:
            if name not in files:
                raise RuntimeError('Prefetch path is absent from the pinned source: ' + name)
            declared = files[name]['size']
            if type(declared) is not int or declared < 0:
                raise RuntimeError('Invalid pinned source size: ' + name)
            # Large individual evidence stays on the existing demand-read path.
            if declared > self._maximum_bytes:
                continue
            if group and (len(group) >= self._maximum_files or size+declared > self._maximum_bytes):
                self._reader.ensure_files(group)
                self._statistics['requested_files'] += len(group)
                self._statistics['requested_bytes'] += size
                group, size = [], 0
            group.append(name); size += declared
        if group:
            self._reader.ensure_files(group)
            self._statistics['requested_files'] += len(group)
            self._statistics['requested_bytes'] += size

    def _warm_for(self, path):
        name = self._reader.relative(path)
        index = self._by_path.get(name)
        if index is None or index in self._completed:
            return
        kind, roots = self._groups[index]
        started = time.monotonic()
        self._emit('[preprocessing] Prefetch ' + kind + ' evidence for ' + str(len(roots)) + ' rows.', flush=True)
        self._materialize(roots)
        scores, proposals, dependencies = [], [], []
        if kind == 'preview':
            scores = roots
        else:
            for root in roots:
                record = self._reader.json(root)
                dependencies.extend(render_paths(record.get('render')))
                if record.get('judge_path'):
                    scores.append(record['judge_path'])
                repair = record.get('repair')
                if isinstance(repair, dict):
                    dependencies.extend(render_paths(repair.get('render')))
                    if repair.get('judge_path'):
                        scores.append(repair['judge_path'])
                    if repair.get('proposal_path'):
                        proposals.append(repair['proposal_path'])
            self._materialize(scores + proposals)
        for path in scores:
            dependencies.extend(score_paths(self._reader.json(path)))
        for path in proposals:
            record = self._reader.json(path)
            dependencies.extend(record[key] for key in ('raw_path','html_path') if record.get(key))
        self._materialize(dependencies)
        elapsed = time.monotonic()-started
        self._completed.add(index)
        self._statistics['completed_batches'] += 1
        self._statistics['seconds'] += elapsed
        self._statistics['batches'].append({'kind':kind,'rows':len(roots),'seconds':elapsed})
        self._emit('[preprocessing] '+kind+' batch ready: '+str(len(roots))+' rows in '+format(elapsed,'.1f')+' seconds; scoring remains serial and unchanged.',flush=True)

    def file(self, path, **kwargs):
        self._warm_for(path)
        return self._reader.file(path, **kwargs)

    def json(self, path, *args, **kwargs):
        self._warm_for(path)
        return self._reader.json(path, *args, **kwargs)

    def report(self):
        return copy.deepcopy(self._statistics)


def historical_replay_config(config):
    """Batch only cheap deterministic replay checkpoints below the observed remote commit throttle.

    V6 curation uses reference_commit_every only for preview and historical
    replay persistence. Fresh rendering and judging save before and after each
    measured production batch independently of this setting.
    """
    result = copy.deepcopy(dict(config))
    result['reference_commit_every'] = 256
    return result
