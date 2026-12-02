"""Typed, evidence-bound operational judge health; never changes admissions.

A failed render is not an attempted judgment. A fully replay-verified abstention
is not a malformed model response. Unknown decisions retain their original
bytes and remain excluded from the training corpus. The original 20% guard
still applies to technical failures among actually judged rows, independently
for each grading implementation. No network/model work occurs at import.
"""
from __future__ import annotations
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
import copy
import hashlib
import json
import math
import re

REVISION = 'rl43d-typed-judge-health.v2'
ABSTENTIONS = frozenset(('required_visual_evidence_unobservable',
                        'required_source_evidence_unobservable'))
POLICY = {
    'revision': REVISION,
    'scope': 'operational failure accounting only; quality decisions unchanged',
    'render_unverified': 'not a judge attempt; remains excluded',
    'evidence_abstention': 'exempt only after exact raw/source grade replay',
    'technical_failure': 'malformed, incomplete, failed or unclassified judge result',
    'grouping': 'separate grading implementation revisions; no cross-version dilution',
    'minimum_judged_rows': 32,
    'maximum_technical_failure_fraction': 'existing maximum_unknown_fraction configuration',
    'unknown_imputed_as_zero': False,
    'unknown_admitted': False,
    'automatic_regrading': False,
    'active_protocol_gate': 'a separately registered current grader is gated independently; old failed protocol counts remain visible',
    'gpu_error': 'stop immediately after saving evidence',
}

def safe_text(value, limit=600):
    text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', str(value))
    text = re.sub(r'\bhf_[A-Za-z0-9]{8,}\b', '[REDACTED_HF_TOKEN]', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)
    return text[:limit]

def value_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def _attempt_details(score):
    attempts = score.get('attempts', [])
    if not isinstance(attempts, list):
        return ['Attempt inventory is not a list.'], {}, []
    errors, stops, paths = [], Counter(), []
    for item in attempts:
        if not isinstance(item, Mapping):
            errors.append('Malformed attempt metadata.'); continue
        if item.get('validation_error'):
            errors.append(safe_text(item['validation_error']))
        generation = item.get('generation') or {}
        if isinstance(generation, Mapping):
            stops[safe_text(generation.get('stop_reason','unreported'), 80)] += 1
        if item.get('raw_path'): paths.append(str(item['raw_path']))
    error = score.get('error')
    if error:
        errors.append(safe_text(error.get('message',error) if isinstance(error, Mapping) else error))
    return list(dict.fromkeys(errors))[:8], dict(stops), paths

def _replay_abstention(score, reader=None):
    # Hydration through the caller's immutable descriptor reader rejects altered
    # bytes. Integrity errors propagate; they are never treated as benign unknowns.
    if reader is not None:
        render = score.get('execution_evidence') or {}
        if isinstance(render, Mapping):
            if render.get('html_path'): reader.file(render['html_path'])
            for name in render.get('frame_paths', []): reader.file(name)
        for attempt in score.get('attempts', []):
            if isinstance(attempt, Mapping) and attempt.get('raw_path'):
                reader.file(attempt['raw_path'])
        for image in score.get('images', []):
            if not isinstance(image, Mapping) or not image.get('source_sha256'):
                raise RuntimeError('An abstention image lacks its integrity binding.')
            reader.file(image['path'], expected_sha256=image['source_sha256'])
    render = score.get('execution_evidence') or {}
    images = score.get('images', [])
    if not isinstance(render, Mapping) or render.get('success') is not True or not images:
        return False, 'Abstention lacks successful executed-image evidence.'
    frame_paths = {str(Path(p).resolve()) for p in render.get('frame_paths', [])}
    for image in images:
        if not isinstance(image, Mapping) or not image.get('path') or not image.get('source_sha256'):
            return False, 'Abstention image metadata is incomplete.'
        path = Path(image['path'])
        if str(path.resolve()) not in frame_paths:
            raise RuntimeError('Abstention image is not bound to this execution.')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != image['source_sha256']:
            raise RuntimeError('Abstention input image changed after observation.')
    from v6_grading import verify_score
    try:
        verified = verify_score(score)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return False, safe_text(exc)
    return verified is True, None

def classify(decision, score, render, *, reader=None, replay_abstention=None):
    if not all(isinstance(x, Mapping) for x in (decision, score, render)):
        raise RuntimeError('Judge-health accounting requires typed decision, score and render records.')
    status = decision.get('status')
    if status not in ('accepted','rejected','unknown'):
        raise RuntimeError('Judge-health accounting encountered an unrecognized reference decision.')
    if bool(decision.get('accepted')) != (status=='accepted'):
        raise RuntimeError('Judge-health accounting encountered inconsistent acceptance metadata.')
    errors, stops, paths = _attempt_details(score)
    reason = str(score.get('reason') or decision.get('reason') or 'unreported')
    info = {'decision_status':status, 'decision_reason':safe_text(decision.get('reason')),
        'decision_sha256':value_sha256(decision), 'score_sha256':value_sha256(score),
        'render_sha256':value_sha256(render), 'judge_reason':safe_text(reason),
        'implementation_revision':str(score.get('implementation_revision') or
            score.get('grading_revision') or 'legacy-five-axis'),
        'validation_errors':errors, 'generation_stops':stops, 'raw_attempt_paths':paths,
        'unknown_admitted':False, 'quality_decision_changed':False}
    if score.get('gpu_error') is True:
        info['category']='fatal_backend_error'
    elif render.get('success') is not True or render.get('status')!='ok':
        if status=='accepted': raise RuntimeError('An accepted outcome lacks a verified render.')
        info['category']='render_unverified'
    elif score.get('valid') is True and status in ('accepted','rejected'):
        info['category']='usable_judgment'
    elif status=='accepted':
        raise RuntimeError('An accepted outcome lacks a valid judgment.')
    elif status=='unknown' and score.get('valid') is False and reason in ABSTENTIONS:
        check = replay_abstention or _replay_abstention
        verified, error = check(score, reader=reader)
        info['abstention_raw_replay_verified']=bool(verified)
        info['category']='evidence_abstention' if verified else 'technical_judge_failure'
        if error: info['validation_errors'].append('Abstention replay: '+safe_text(error))
    else:
        # Unknown or unexpected reasons fail conservatively, not as a no-score exemption.
        info['category']='technical_judge_failure'
    return info

class JudgeHealthAudit:
    def __init__(self, maximum_fraction=.2, *, active_implementation=None):
        if (isinstance(maximum_fraction, bool) or not isinstance(maximum_fraction,(int,float))
            or not math.isfinite(maximum_fraction) or not 0 <= maximum_fraction <= 1):
            raise ValueError('maximum_unknown_fraction must be finite and between 0 and 1.')
        self.maximum_fraction=float(maximum_fraction)
        self.rows={}
        self.active_implementation=active_implementation
        if active_implementation is not None:
            from v6_grading import IMPLEMENTATION_REVISION
            if active_implementation != IMPLEMENTATION_REVISION:
                raise ValueError('Active grader must be the exact current registered implementation.')

    def observe(self, ident, decision, score, render, *, reader=None, replay_abstention=None):
        if not isinstance(ident,str) or not ident: raise ValueError('A task identity is required.')
        result=classify(decision,score,render,reader=reader,replay_abstention=replay_abstention)
        if ident in self.rows and self.rows[ident] != result:
            raise RuntimeError('Judge-health observation changed without an explicit evidence amendment: '+ident)
        if self.active_implementation is not None:
            known={self.active_implementation,'rl43d-evidence-routed-grading.v2',
                   'rl43d-source-covered-grading.v1','legacy-five-axis'}
            if result['implementation_revision'] not in known:
                raise RuntimeError('Unregistered grading implementation in health history.')
        self.rows[ident]=result
        return result

    def snapshot(self):
        counts=Counter(x['category'] for x in self.rows.values())
        groups={}
        for ident,row in sorted(self.rows.items()):
            group=groups.setdefault(row['implementation_revision'],Counter())
            group[row['category']]+=1
        summaries={}
        for revision,group in sorted(groups.items()):
            # Valid abstentions are successful protocol responses, but never admissions.
            judged=sum(group[k] for k in ('usable_judgment','evidence_abstention',
                                         'technical_judge_failure','fatal_backend_error'))
            failed=group['technical_judge_failure']+group['fatal_backend_error']
            rate=failed/judged if judged else None
            summaries[revision]={**dict(group),'judged_rows':judged,'technical_failures':failed,
                'technical_failure_fraction':rate,
                'blocked':bool(group['fatal_backend_error'] or
                    (judged>=POLICY['minimum_judged_rows'] and rate>self.maximum_fraction))}
        return {'schema':REVISION, 'policy':copy.deepcopy(POLICY),
            'maximum_unknown_fraction_configured':self.maximum_fraction,
            'fresh_reference_rows':len(self.rows),'categories':dict(counts),
            'by_implementation':summaries,
            'active_implementation':self.active_implementation,
            'historical_blocked_implementations':[r for r,x in summaries.items() if x['blocked'] and self.active_implementation is not None and r!=self.active_implementation],
            'blocked':any(x['blocked'] for r,x in summaries.items() if self.active_implementation is None or r==self.active_implementation),
            'historical_counts_preserved':True,
            'unknown_quality_rows':sum(x['decision_status']=='unknown' for x in self.rows.values()),
            'all_unknown_quality_rows_excluded':True,'rows':copy.deepcopy(self.rows)}

    def console(self):
        result=self.snapshot()
        return '[V6 judge health] '+json.dumps({k:result[k] for k in
            ('fresh_reference_rows','categories','by_implementation','active_implementation','historical_blocked_implementations','unknown_quality_rows','blocked')},sort_keys=True)

    def failure_message(self):
        result=self.snapshot()
        details=[{'task_id':i,'reason':x['judge_reason'],'validation_errors':x['validation_errors'],
                  'generation_stops':x['generation_stops'],'raw_attempt_paths':x['raw_attempt_paths']}
                 for i,x in self.rows.items() if x['category'] in ('technical_judge_failure','fatal_backend_error')]
        return ('Judge technical-failure guard blocked after excluding unverified renders and replay-verified '
                'evidence abstentions. '+json.dumps({'by_implementation':result['by_implementation'],
                'examples':details[-5:]},sort_keys=True)+
                '; complete evidence: curation/judge_health.json. No unknown was admitted or regraded.')

def selfcheck():
    """CPU-only accounting fixture; does not claim live judge or renderer health."""
    audit=JudgeHealthAudit(.2)
    good={'success':True,'status':'ok'}
    for i in range(50):
        valid=i<39; rendered=i<48
        decision={'status':'rejected' if valid else 'unknown','accepted':False,'reason':'fixture'}
        score={'valid':valid,'reason':'valid' if valid else 'incomplete_or_invalid_grade',
               'implementation_revision':'fixture','attempts':[]}
        audit.observe(str(i),decision,score,good if rendered else {'success':False,'status':'timeout'})
    s=audit.snapshot()
    assert s['categories']=={'usable_judgment':39,'technical_judge_failure':9,'render_unverified':2}
    assert (11/50)>.2 and s['by_implementation']['fixture']['technical_failure_fraction']==9/48
    assert not s['blocked'] and s['unknown_quality_rows']==11
    return {'fixture_only':True,'old_combined_guard_blocks':True,'typed_guard_allows':True,
            'valid_judgments':39,'technical_failures_upper_bound':9,'render_unverified':2,
            'unchanged_unknown_quality_rows':11,'admissions_changed':0}
