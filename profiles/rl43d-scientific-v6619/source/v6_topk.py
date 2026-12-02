"""User-authorized top-512 admission from an immutable completed grading snapshot.

This module never imports/loads a judge or renderer. It verifies saved evidence,
ranks original weighted observations, and creates a separately identified corpus.
The old >90 decisions, their scores, and the source snapshot remain immutable.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace

import v6_curation as c

VERSION = 'rl43d-top512-saved-observations.v1'
NAME = 'top_512_saved_task_importance_weighted_quality'
PARENT = {
    'repo_id': 'TimeLordRaps/rl43d-v6-full-cache-635ec3e7f63df77b',
    'campaign_hash': '635ec3e7f63df77b17850fd1323d3372b270116fa12dec00784fb808ae5d0bf9',
    'commit_sha': '21aa6621129c067672e860262069c207239756ff',
    'sequence': 920,
}
POLICY = {
    'schema': VERSION, 'name': NAME, 'training_count': 512, 'study_control_count': 64,
    'ranking': 'saved_exact_weighted_quality_descending_then_original_task_id_ascending',
    'score_metric': 'task_importance_weighted_mean', 'quality_threshold': None,
    'selection_scope': 'all_scored_eligible_official_train_duplicate_representatives',
    'heldout_and_quarantine_excluded': True, 'valid_saved_judgment_required': True,
    'exact_successful_executed_target_required': True, 'raw_evidence_replayed_for_selected_rows': True,
    'unknown_imputed_as_zero': False, 'new_judge_calls': 0,
    'old_numeric_admission_gates_are_historical_not_rank_gates': True,
    'scores_reestimated': False, 'comparability_across_grader_versions_verified': False,
    'study_controls': 'next_64_rankable_examples_outside_top512_not_used_for_regular_SFT',
    'authorization': 'User requested the 512 best out of all samples instead of the >90 cutoff.',
}


def enabled(cfg):
    return isinstance(cfg.get('ranked_selection'), dict) and cfg['ranked_selection'].get('schema') == VERSION


def _check_cfg(cfg):
    if cfg.get('ranked_selection') != POLICY:
        raise RuntimeError('Rank selection policy differs from its explicit registration.')
    if cfg.get('ranked_parent') != PARENT or cfg.get('campaign_hash') == PARENT['campaign_hash']:
        raise RuntimeError('Top512 requires a separate child identity and the exact completed parent snapshot.')


def _parent(cfg, output):
    """Pinned read-only remote access. Never restore/replay a parent transaction."""
    from v6_durable_store import Store
    from v6_grading_parent import MappedReader
    _check_cfg(cfg)
    root = Path(cfg['ranked_parent_output']).resolve()
    if root == Path(output).resolve():
        raise RuntimeError('The ranked child cannot overwrite the grading parent directory.')
    pcfg = {**cfg, 'campaign_hash': PARENT['campaign_hash'], 'hf_cache_repo_id': PARENT['repo_id'],
            'native_checkpoint_retention': {'enabled': False}}
    parent = Store(root, pcfg, restore=False)
    info = parent._repo_info(revision=PARENT['commit_sha'], allow_create=False)
    state, state_hash = parent._read_state(info)
    if state.get('sequence') != PARENT['sequence']:
        raise RuntimeError('Completed grading snapshot sequence changed.')
    parent._adopt(state, info, state_hash)
    if parent.head != PARENT['commit_sha']:
        raise RuntimeError('Parent snapshot resolved to a different immutable commit.')
    old = parent.reader.json('workflow/configuration.json')
    reader = MappedReader(parent.reader, old['output'])
    binding = {**PARENT, 'state_sha256': state_hash,
               'parent_remote_mutations': False, 'reuse_scope': 'completed saved judgments and their original evidence'}
    return parent, reader, binding


def freeze_parent(cfg, output, store):
    _, reader, binding = _parent(cfg, output)
    previous = store.reader.json('workflow/ranked_parent.json', None, required=False)
    if previous is not None and previous != binding:
        raise RuntimeError('Immutable ranking-parent binding changed.')
    legacy = reader.json('workflow/legacy_binding.json')
    paths = [c.write_json(Path(output)/'workflow/ranked_parent.json', binding),
             c.write_json(Path(output)/'workflow/legacy_binding.json', legacy)]
    receipt = store.save(paths, {'workflow': {'ranked_parent': binding, 'legacy_binding': legacy}},
                         'Freeze completed grading snapshot read-only; no new grading')
    if receipt.get('verified') is not True:
        raise RuntimeError('Ranking-parent binding was not durably verified.')
    return {'status': 'completed', 'binding': binding, 'new_grading': False}


def _quality(decision):
    """Use exact saved decimal, not rounded display values; reject invented ranks."""
    q = decision.get('quality_100')
    if type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q <= 100:
        return None
    try:
        exact = Decimal(decision.get('quality_100_decimal', str(q)))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not exact.is_finite() or not 0 <= exact <= 100 or not math.isclose(float(exact), q, abs_tol=1e-10):
        return None
    return exact


def rank_saved(tasks, references, records, *, expected_source_rows=4146, count=512, controls=64):
    """Pure selection; quality flags are retained, not hidden thresholds."""
    eligible = c.validate_source_tasks(tasks, expected_source_rows=expected_source_rows)
    if set(references) != set(eligible) or set(records) != set(eligible):
        raise RuntimeError('Top512 requires all eligible representatives to have committed outcomes.')
    ranked, excluded = [], {}
    for ident in sorted(eligible):
        entry, record = references[ident], records[ident]
        decision = entry.get('decision', {})
        if record.get('task_id') != ident or record.get('decision') != decision:
            raise RuntimeError('Saved index and per-row decision disagree: ' + ident)
        status = decision.get('status')
        if status not in {'accepted', 'rejected', 'unknown'} or (status == 'accepted') != (decision.get('accepted') is True):
            raise RuntimeError('Invalid saved admission state: ' + ident)
        q = _quality(decision)
        if status == 'unknown': reason = 'unknown_judgment_not_ranked'
        elif decision.get('fresh_render_verified') is not True: reason = 'unverified_execution_not_ranked'
        elif decision.get('quality_100_is_weighted') is not True or q is None: reason = 'missing_valid_weighted_score'
        else: reason = None
        if reason:
            excluded[ident] = reason
            continue
        ranked.append({'task_id': ident, 'quality_100': float(q), 'quality_100_decimal': str(q),
                       'prior_strict_accepted': decision['accepted'], 'prior_status': status,
                       'prior_decision_sha256': c.digest(decision), 'parent_record_path': entry['record_path'],
                       'prior_reasons': copy.deepcopy(decision.get('reasons', [])),
                       'confidence': decision.get('confidence'), 'severe_defects': decision.get('severe_defects', [])})
    ranked.sort(key=lambda r: (-Decimal(r['quality_100_decimal']), r['task_id']))
    for i, row in enumerate(ranked, 1): row['rank'] = i
    if len(ranked) < count + controls:
        raise RuntimeError(f'Need {count} valid ranked training rows plus {controls} disjoint controls; only {len(ranked)} are rankable. Unknowns cannot be substituted.')
    return {'ranked': ranked, 'excluded': excluded,
            'selected_ids': [r['task_id'] for r in ranked[:count]],
            'control_ids': [r['task_id'] for r in ranked[count:count+controls]],
            'cutoff_quality_100': ranked[count-1]['quality_100'],
            'cutoff_quality_100_decimal': ranked[count-1]['quality_100_decimal'],
            'rankable_count': len(ranked), 'eligible_count': len(eligible)}


class _Import:
    """Preserve exact raw bytes; separately derived metadata rebases file paths."""
    def __init__(self, reader, output, binding):
        self.reader, self.output, self.binding = reader, Path(output).resolve(), binding
        self.pending, self.inventory = [], {}

    def file(self, original, expected=None):
        name = self.reader.relative(original)
        p = Path(self.reader.file(name, expected_sha256=expected))
        target = self.output/'lineage'/'ranked_parent'/name
        digest = c.digest(p)
        if not target.is_file() or c.digest(target) != digest:
            target.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copyfile(p, target)
        if c.digest(target) != digest: raise RuntimeError('Imported evidence checksum mismatch.')
        relative = target.relative_to(self.output).as_posix()
        self.inventory[relative] = {'parent_path': name, 'sha256': digest, 'size': target.stat().st_size,
                                    'parent_commit': self.binding['commit_sha']}
        self.pending.append(target)
        return str(target)

    def rebase(self, value):
        if isinstance(value, dict): return {k: self.rebase(v) for k,v in value.items()}
        if isinstance(value, list): return [self.rebase(v) for v in value]
        if isinstance(value, str) and (value.startswith('/') or value.startswith(('curation/', 'lineage/', 'data/'))):
            try:
                name = self.reader.relative(value)
                source = self.reader.file(name, required=False)
            except (ValueError, RuntimeError):
                source = None
            if source is not None: return self.file(value)
        return copy.deepcopy(value)


def _observation(reader, original, record, prior_train):
    """Choose the already-recorded target; never select a new repair or generation."""
    ident = original['task_id']
    if record['decision'].get('accepted'):
        target = prior_train.get(ident)
        if target is None or target.get('task_id') != record.get('accepted_target_id'):
            raise RuntimeError('Historical accepted target is missing.')
        score_path, render = record.get('admitted_judge_path'), record.get('admitted_render')
    else:
        target, score_path, render = original, record.get('judge_path'), record.get('render')
    if not score_path or not isinstance(render, dict): raise RuntimeError('Ranked row lacks saved executed observation.')
    score = reader.json(score_path)
    if score.get('valid') is not True: raise RuntimeError('Ranked row has an invalid saved score.')
    return copy.deepcopy(target), score_path, score, copy.deepcopy(render)


def _decision(old, rank, role, identity):
    return {'accepted': True, 'status': 'accepted', 'reason': 'top512_rank_selected' if role=='train' else 'disjoint_ranked_study_control',
            'selection_policy': NAME, 'selection_role': role, 'rank': rank,
            'quality_100': old['quality_100'], 'quality_100_decimal': old['quality_100_decimal'],
            'quality_100_is_weighted': True, 'unweighted_quality_100': old.get('unweighted_quality_100'),
            'importance_points': copy.deepcopy(old.get('importance_points')), 'confidence': old.get('confidence'),
            'severe_defects': copy.deepcopy(old.get('severe_defects', [])), 'fresh_render_verified': True,
            'policy_sha256': c.digest(POLICY), 'curation_identity_sha256': identity,
            'prior_strict_gt90_accepted': old.get('accepted') is True,
            'historical_decision_sha256': c.digest(old), 'unknown_imputed_as_zero': False,
            'no_absolute_score_cutoff': True, 'new_judgment_generated': False}


def select_saved(cfg, output, store):
    """Replay saved evidence on CPU, publish the exact 512-row corpus and 64 controls."""
    _check_cfg(cfg); output = Path(output).resolve()
    done = store.reader.json('curation/curation_report.json', None, required=False)
    if done is not None and done.get('status') == 'completed':
        validate(SimpleNamespace(cfg=cfg, reader=store.reader), done)
        print('[top512] Verified completed ranked selection reused; zero new judging.', flush=True)
        return done
    parent, reader, binding = _parent(cfg, output)
    if store.reader.json('workflow/ranked_parent.json') != binding:
        raise RuntimeError('Ranked parent differs from its frozen binding.')
    tasks = reader.json('data/tasks.json'); refs = reader.json('curation/reference_index.json')
    old_report = reader.json('curation/curation_report.json')
    if old_report.get('all_eligible_references_accounted_for') is not True or old_report.get('pending_reference_count') != 0:
        raise RuntimeError('The ranking source is not a completed assessment of the full eligible pool.')
    print('[top512] Reading completed saved judgments; no judge model or renderer will be loaded.', flush=True)
    parent.ensure_files([e['record_path'] for e in refs.values()])
    records = {ident: reader.json(entry['record_path']) for ident,entry in refs.items()}
    result = rank_saved(tasks, refs, records, expected_source_rows=int(cfg.get('expected_source_rows',4146)))
    identity = {'schema': VERSION, 'selection_policy': POLICY, 'parent_snapshot': binding,
                'tasks_sha256': c.digest(tasks), 'parent_reference_index_sha256': c.digest(refs),
                'parent_records_sha256': c.digest(records), 'ranking_sha256': c.digest(result),
                'parent_quality_policy_sha256': c.digest(reader.json('curation/quality_policy.json'))}
    identity['curation_identity_sha256'] = c.digest(identity)
    old_identity = store.reader.json('curation/quality_policy.json', None, required=False)
    if old_identity is not None and old_identity != identity: raise RuntimeError('Saved ranked selection identity changed.')
    paths = [c.write_json(output/'curation/quality_policy.json',identity), c.write_json(output/'curation/ranking.json',result),
             c.write_json(output/'curation/parent_reference_index.json',refs), c.write_json(output/'curation/parent_reference_records.json',records),
             c.write_json(output/'curation/parent_report.json',old_report),
             c.write_json(output/'curation/parent_quality_policy.json',reader.json('curation/quality_policy.json')),
             c.write_json(output/'data/tasks.json',tasks)]
    for name in ('source_manifest','dev_loss_rows','benchmark_tasks','fixed_panels','duplicate_components','quarantine','prepare_report'):
        data = reader.json('data/'+name+'.json',None,required=False)
        if data is not None: paths.append(c.write_json(output/'data'/ (name+'.json'), data))
    for name in ('importance_weights','preview_index'):
        paths.append(c.write_json(output/'curation'/(name+'.json'),reader.json('curation/'+name+'.json')))
    receipt = store.save(paths, {'curation': {'status':'ranking_registered','identity_sha256':identity['curation_identity_sha256']}},
                         'Register user-authorized top512 selection from existing scores; preserve original decisions')
    registration = store.reader.json('curation/policy_registration.json',None,required=False)
    if registration is None:
        registration = {'curation_identity_sha256':identity['curation_identity_sha256'],'commit_sha':receipt['commit_sha'],
                        'before_judgments':False,'posthoc_user_requested_rank_selection':True}
        store.save([c.write_json(output/'curation/policy_registration.json',registration)],{},'Bind top512 rank policy registration')
    prior_train = {t['quality_admission']['original_id']:t for t in reader.json('curation/accepted_train.json')}
    eligible = c.validate_source_tasks(tasks,expected_source_rows=len(tasks))
    weights = store.reader.json('curation/importance_weights.json')
    importer = _Import(reader,output,binding)
    selected, controls, new_index = [], [], copy.deepcopy(refs)
    total = POLICY['training_count'] + POLICY['study_control_count']
    for pos, ranked in enumerate(result['ranked'][:total], 1):
        ident = ranked['task_id']; role = 'train' if pos<=POLICY['training_count'] else 'study_control'
        original = eligible[ident]; parent_record = records[ident]
        target, score_path, score, render = _observation(reader, original, parent_record, prior_train)
        # Copy immutable raw artifacts before rebasing metadata. Old model outputs
        # are preserved byte-for-byte and interpreted with their original verifier.
        original_score_path = importer.file(score_path)
        mapped_score, mapped_render = importer.rebase(score), importer.rebase(render)
        c._verify_render_html(mapped_render,target); c._verify_score_render(mapped_score,mapped_render)
        repeated = c.assess_quality(mapped_score,weights[c.source_key(original)],render=mapped_render)
        if repeated != parent_record['decision']:
            raise RuntimeError('Saved quality cannot be reproduced from its original evidence: '+ident)
        mapped_target = copy.deepcopy(target)
        # Source text and target bytes are retained. Auxiliary publisher-preview
        # paths are not training inputs; keep immutable originals in parent records.
        for key in ('preview_path','source_preview_path','source_row_path','preview_provenance','source_preview_provenance'):
            mapped_target.pop(key,None)
        mapped_target['historical_quality_admission'] = copy.deepcopy(target.get('quality_admission'))
        decision = _decision(repeated,pos,role,identity['curation_identity_sha256'])
        folder=output/'curation'/'ranked_evidence'/ident
        judge_path=(folder/'judge.json').relative_to(output).as_posix()
        record_path=(folder/'reference.json').relative_to(output).as_posix()
        record={'task_id':ident,'decision':decision,'historical_decision':copy.deepcopy(parent_record['decision']),
                'parent_record_sha256':c.digest(parent_record),'original_judge_copy':original_score_path,
                'original_judge_sha256':c.digest(Path(original_score_path)),
                'curation_identity_sha256':identity['curation_identity_sha256'],
                'accepted_target_id':target['task_id'],'admitted_judge_path':judge_path,'admitted_render':mapped_render,
                'metadata_rebasing_only':True,'selection_role':role}
        mapped_target['quality_admission']={'decision':decision,'record_path':record_path,'original_id':ident,
              'judge_fingerprint':score['judge_fingerprint'],'quality_policy_sha256':c.digest(POLICY),
              'policy_registration_commit':registration['commit_sha'],'selection_role':role,'rank':pos}
        from v5_student import canonical_messages
        canonical_messages(mapped_target)
        c.write_json(output/judge_path,mapped_score); c.write_json(output/record_path,record)
        if role=='train':
            selected.append(mapped_target)
            new_index[ident]={'record_path':record_path,'decision':decision,'accepted_target_id':target['task_id'],'origin':VERSION}
        else: controls.append(mapped_target)
        importer.pending.extend([output/judge_path,output/record_path])
        if pos % 32 == 0 or pos==total:
            print(f'[top512] Original evidence verified {pos}/{total}; training={len(selected)}, separate controls={len(controls)}; new judgments=0',flush=True)
    from v5_data import assert_disjoint
    assert_disjoint({'train':selected,'study_controls':controls,'dev':[r for r in tasks if r.get('partition')=='dev'],
                     'test':[r for r in tasks if r.get('partition')=='test']})
    # Nonselected parent decisions are historical, not active ranked admissions.
    for ident, entry in new_index.items():
        if ident not in result['selected_ids']:
            old=refs[ident]['decision']; entry['historical_decision']=copy.deepcopy(old)
            entry['decision']={'accepted':False,'status':'unknown' if ident in result['excluded'] else 'rejected',
                'reason':result['excluded'].get(ident,'outside_top512'), 'quality_100':old.get('quality_100'),
                'unweighted_quality_100':old.get('unweighted_quality_100'),'quality_100_is_weighted':True,
                'prior_strict_gt90_accepted':old.get('accepted') is True,'selection_policy':NAME}
    counts=dict(Counter(e['decision']['status'] for e in new_index.values()))
    report={'schema':VERSION,'status':'completed','quality_policy':POLICY,
            'source':store.reader.json('workflow/legacy_binding.json'),'parent_snapshot':binding,
            'curation_identity_sha256':identity['curation_identity_sha256'],'policy_registration_commit':registration['commit_sha'],
            'source_rows':len(tasks),'eligible_training_representatives':len(refs),'reference_outcomes':len(refs),
            'all_eligible_references_accounted_for':True,'pending_reference_count':0,'accepted':len(selected),
            'minimum_required':512,'accepted_count_cap':512,'observed_outcomes':counts,
            'cutoff_quality_100':result['cutoff_quality_100'],'cutoff_quality_100_decimal':result['cutoff_quality_100_decimal'],
            'rankable_count':result['rankable_count'],'study_controls':len(controls),
            'historical_strict_gt90_count':old_report.get('accepted'),'new_judge_calls':0,
            'coverage':{'selection':'top512_saved_weighted_scores','heldout_unchanged':True},
            'cross_grader_score_calibration_established':False,'ranked_is_not_strict_gt90':True}
    paths=[c.write_json(output/'curation/accepted_train.json',selected),c.write_json(output/'curation/study_controls.json',controls),
           c.write_json(output/'curation/reference_index.json',new_index),c.write_json(output/'curation/curation_report.json',report),
           c.write_json(output/'curation/ranked_import_inventory.json',importer.inventory),*importer.pending]
    store.save(paths,{'curation':{'status':'completed','reference':report}},
               'Commit exact top512 corpus plus disjoint study controls; original grades unchanged')
    validate(SimpleNamespace(cfg=cfg,reader=store.reader),report)
    print(f"[top512] COMPLETE: exactly 512 training examples; rank-512 score={report['cutoff_quality_100']:.6f}; 64 separate study controls. No inference or rerendering used.",flush=True)
    return report


def validate(context, supplied_report=None):
    """Publication gate: rerank every saved decision and replay selected evidence."""
    from v5_student import corpus_fingerprint, canonical_messages
    from v6_benchmark_suite import validate_partitions
    from v6_publish import _hydrate_observation, describe, DATASET_SCHEMA
    cfg,reader=context.cfg,context.reader; _check_cfg(cfg)
    report=reader.json('curation/curation_report.json')
    if supplied_report is not None and supplied_report!=report: raise RuntimeError('Ranked report changed.')
    if report.get('schema')!=VERSION or report.get('status')!='completed' or report.get('quality_policy')!=POLICY:
        raise RuntimeError('Not a completed registered ranked corpus.')
    tasks=reader.json('data/tasks.json'); train=reader.json('curation/accepted_train.json'); controls=reader.json('curation/study_controls.json')
    old_refs=reader.json('curation/parent_reference_index.json'); old_records=reader.json('curation/parent_reference_records.json')
    ranking=rank_saved(tasks,old_refs,old_records,expected_source_rows=int(cfg.get('expected_source_rows',4146)))
    if reader.json('curation/ranking.json')!=ranking: raise RuntimeError('Ranked ordering or cutoff changed.')
    identity=reader.json('curation/quality_policy.json'); binding=reader.json('workflow/ranked_parent.json')
    expected={'schema':VERSION,'selection_policy':POLICY,'parent_snapshot':binding,'tasks_sha256':c.digest(tasks),
              'parent_reference_index_sha256':c.digest(old_refs),'parent_records_sha256':c.digest(old_records),
              'ranking_sha256':c.digest(ranking),'parent_quality_policy_sha256':c.digest(reader.json('curation/parent_quality_policy.json'))}
    expected['curation_identity_sha256']=c.digest(expected)
    if identity!=expected or any(binding.get(k)!=v for k,v in PARENT.items()): raise RuntimeError('Ranked identity/ancestry mismatch.')
    if report['curation_identity_sha256']!=identity['curation_identity_sha256'] or report.get('new_judge_calls')!=0:
        raise RuntimeError('Selection no longer binds saved-only grading.')
    registration=reader.json('curation/policy_registration.json'); weights=reader.json('curation/importance_weights.json')
    if (registration.get('curation_identity_sha256') != identity['curation_identity_sha256']
            or report.get('policy_registration_commit') != registration.get('commit_sha')
            or registration.get('posthoc_user_requested_rank_selection') is not True):
        raise RuntimeError('Rank selection registration binding changed.')
    if weights!={c.source_key(t):c.estimate_importance(t) for t in tasks}: raise RuntimeError('Original task weights changed.')
    refs=reader.json('curation/reference_index.json'); records=copy.deepcopy(old_records); observations={};visuals=[]
    eligible=c.validate_source_tasks(tasks,expected_source_rows=len(tasks))
    for rows,ids,role,offset in ((train,ranking['selected_ids'],'train',0),(controls,ranking['control_ids'],'study_control',512)):
        if [r.get('quality_admission',{}).get('original_id') for r in rows]!=ids: raise RuntimeError('Ranked cohort membership/order mismatch.')
        for i,row in enumerate(rows,offset+1):
            admission=row['quality_admission']; ident=admission['original_id']; original=eligible[ident]
            decision=admission['decision']; reference=reader.json(admission['record_path'])
            if (admission.get('rank') != i or admission.get('selection_role') != role
                    or admission.get('policy_registration_commit') != registration['commit_sha']
                    or admission.get('quality_policy_sha256') != c.digest(POLICY)):
                raise RuntimeError('Ranked admission registration or cohort role changed.')
            expected_decision=_decision(old_refs[ident]['decision'],i,role,identity['curation_identity_sha256'])
            if decision!=expected_decision or reference.get('decision')!=decision or reference.get('accepted_target_id')!=row['task_id']:
                raise RuntimeError('Ranked target admission changed.')
            if reference.get('historical_decision')!=old_refs[ident]['decision'] or reference.get('parent_record_sha256')!=c.digest(old_records[ident]):
                raise RuntimeError('Ranked target lost original decision provenance.')
            if any(row.get(k)!=original.get(k) for k in ('source_id','source_split','partition','component_id','prompt_sha256','prompt_text','expected_objects','is_training_eligible')):
                raise RuntimeError('Ranked target changed its source ownership.')
            for field,hash_field in (('reference_html','reference_sha256'),('target_response','target_response_sha256')):
                if c.digest(row[field])!=row[hash_field]:
                    raise RuntimeError('Ranked target bytes changed.')
            if row.get('repair_lineage'):
                if row.get('reasoning_content') or row['repair_lineage'].get('old_reasoning_reused_for_supervision') is not False:
                    raise RuntimeError('Repair must not inherit incompatible reasoning.')
            elif any(row.get(k)!=original.get(k) for k in ('reference_html','target_response','reasoning_content')):
                raise RuntimeError('Original target was changed.')
            canonical_messages(row)
            score=reader.json(reference['admitted_judge_path']);render=reference['admitted_render']
            _hydrate_observation(reader,score,render);c._verify_render_html(render,row);c._verify_score_render(score,render)
            if c.assess_quality(score,weights[c.source_key(original)],render=render)!=old_refs[ident]['decision']:
                raise RuntimeError('Original weighted observation replay failed.')
            if describe(reader.file(reference['original_judge_copy']))['sha256']!=reference['original_judge_sha256']:
                raise RuntimeError('Original judge bytes changed.')
            records[ident]=reference;observations[ident]=score
            if role=='train':
                if refs[ident].get('decision')!=decision: raise RuntimeError('Ranked index admission differs.')
                for frame,path in enumerate(render['frame_paths']):
                    visuals.append({'source_task_id':ident,'target_id':row['task_id'],'source_id':str(row['source_id']),
                        'source_split':row['source_split'],'evidence_kind':'rank_selected_saved_execution','frame_index':frame,
                        'original_relative_path':reader.relative(path),'image_sha256':describe(reader.file(path))['sha256'],
                        'render_status':render['status'],'weighted_quality_100':decision['quality_100'],
                        'unweighted_quality_100':decision.get('unweighted_quality_100'),'view_actions_json':json.dumps(render.get('view_actions',[]))})
    if set(refs)!=set(eligible) or {i for i,e in refs.items() if e.get('decision',{}).get('accepted')}!=set(ranking['selected_ids']):
        raise RuntimeError('Published audit misstates ranked admissions.')
    if (report.get('parent_snapshot') != binding or report.get('rankable_count') != ranking['rankable_count']
            or report.get('cutoff_quality_100_decimal') != ranking['cutoff_quality_100_decimal']
            or report.get('cutoff_quality_100') != ranking['cutoff_quality_100']
            or report.get('study_controls') != len(controls) or report.get('source_rows') != len(tasks)
            or report.get('pending_reference_count') != 0
            or report.get('all_eligible_references_accounted_for') is not True):
        raise RuntimeError('Ranked report misstates its cutoff, ancestry, or coverage.')
    counts=dict(Counter(e['decision']['status'] for e in refs.values()))
    if report.get('observed_outcomes')!=counts or report.get('accepted')!=512 or report.get('reference_outcomes')!=len(eligible):
        raise RuntimeError('Ranked counts do not reconcile.')
    dev=[r for r in tasks if r.get('partition')=='dev'];test=[r for r in tasks if r.get('partition')=='test']
    from v5_data import assert_disjoint
    assert_disjoint({'train':train,'controls':controls,'dev':dev,'test':test})
    split=validate_partitions(train,dev,test);panel_ids={}
    for name,permitted in (('dev_loss_rows',dev),('benchmark_tasks',dev+test)):
        panel=reader.json('data/'+name+'.json');lookup={r['task_id']:r for r in permitted}
        if any(r.get('task_id') not in lookup or any(r.get(k)!=lookup[r['task_id']].get(k) for k in ('source_split','prompt_sha256','reference_sha256')) for r in panel):
            raise RuntimeError('Inherited held-out panel changed.')
        panel_ids[name]={r['task_id'] for r in panel}
    source=reader.json('data/source_manifest.json')
    from v6_release_cards import SOURCE_ID,SOURCE_REVISION
    if (source.get('dataset_id'),source.get('dataset_revision'))!=(SOURCE_ID,SOURCE_REVISION): raise RuntimeError('Pinned dataset changed.')
    filter_receipt={'schema':DATASET_SCHEMA,'verified':True,'quality_policy':NAME,'quality_metric':'task_importance_weighted_mean',
       'quality_comparator':'rank_top_k','quality_threshold':None,'top_k':512,'cutoff_quality_100':ranking['cutoff_quality_100'],
       'importance_method':c.IMPORTANCE_RULES['method'],'curation_identity_sha256':identity['curation_identity_sha256'],
       'policy_registration_commit':registration['commit_sha'],'quality_policy_sha256':c.digest(POLICY),
       'input_rows':len(eligible),'accepted_rows':512,'rejected_rows':counts.get('rejected',0),'unknown_rows':counts.get('unknown',0),
       'all_eligible_references_accounted_for':True,'artifact_sha256':describe(reader.file('curation/curation_report.json'))['sha256'],
       'ranked_is_not_strict_gt90':True,'new_judge_calls':0,'parent_snapshot':binding}
    return {'report':report,'identity':identity,'source':source,'tasks':tasks,'train':train,'controls':controls,'dev':dev,'test':test,
            'previews':reader.json('curation/preview_index.json'),'references':refs,'records':records,'observations':observations,
            'visuals':visuals,'weights':weights,'panel_ids':panel_ids,'filter_receipt':filter_receipt,'split_integrity':split,
            'corpus_fingerprint':corpus_fingerprint(train)}


def study_rows(cfg, output, store, *, controls=False):
    """The top512 SFT cohort and additional64 never share source components."""
    data=validate(SimpleNamespace(cfg=cfg,reader=store.reader))
    rows=copy.deepcopy(data['controls'] if controls else data['train'])
    for row in rows:
        admission=row['quality_admission'];rec=store.reader.json(admission['record_path'])
        row['fresh_quality_score100']=admission['decision']['quality_100']
        row['quality_evidence']={'selected_target_id':row['task_id'],'curation_identity_sha256':data['identity']['curation_identity_sha256'],
             'reference_path':admission['record_path'],'reference_sha256':c.digest(store.reader.file(admission['record_path'])),
             'judge_path':rec['admitted_judge_path'],'judge_sha256':c.digest(store.reader.file(rec['admitted_judge_path'])),
             'judge_fingerprint':admission['judge_fingerprint'],'quality_100':row['fresh_quality_score100'],
             'quality_100_is_weighted':True,'evidence_kind':'saved_execution_user_authorized_rank_admission',
             'frame_paths':rec['admitted_render']['frame_paths'],'selection_role':admission['selection_role']}
    return rows
