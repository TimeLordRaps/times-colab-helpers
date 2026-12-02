"""Complete quality-first campaign. Each GPU phase runs in its own process.

Only verified Hub state determines which work can be skipped after a restart.
Published previews support screening; fresh execution is required for admission.
"""
from __future__ import annotations
import argparse
import asyncio
import copy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import traceback

from v5_storage import CampaignStore, atomic_json, sha256, _owned_path
from v5_hub import safe_error
from v5_data import (load_source_dataset, select_balanced_panel, stratified_order,
                     assess_quality, accept_quality, accept_repair, stratification,
                     quality_payload, assert_disjoint)

VERSION = 'rl43d-quality-first-v5.1'
TERMINAL_TRAIN = {'completed', 'completed_with_quarantines', 'early_stopped'}


def read_json(path, default=None):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else copy.deepcopy(default)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def source_key(task):
    return str(task['source_split'])+':'+str(task['source_id'])


def within(output, relative):
    root=Path(output).resolve();path=(root/relative).resolve();path.relative_to(root);return path


def relative(output, path):
    return Path(path).resolve().relative_to(Path(output).resolve()).as_posix()


class VerifiedArtifacts:
    """Ignore uncommitted caches; reject changed/missing committed artifacts."""
    def __init__(self, store, output):
        self.store, self.output, self.checked = store, Path(output).resolve(), {}

    def relative(self, path):
        path = Path(path)
        if not path.is_absolute(): path = self.output / path
        try: return path.relative_to(self.output).as_posix()
        except ValueError as exc: raise RuntimeError('Artifact reference leaves the campaign output directory.') from exc

    def file(self, path, *, required=True, expected_sha256=None):
        name = self.relative(path)
        entry = self.store.state.get('files', {}).get(name)
        if entry is None:
            if required: raise RuntimeError('Required artifact is absent from verified campaign state: ' + name)
            return None
        if not isinstance(entry, dict) or not isinstance(entry.get('size'), int) or not isinstance(entry.get('sha256'), str):
            raise RuntimeError('Invalid verified artifact descriptor: ' + name)
        target = _owned_path(self.output, name)
        if not target.is_file(): raise RuntimeError('Tracked artifact is missing after restore: ' + name)
        stat = target.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, entry['sha256'])
        if stat.st_size != entry['size'] or (self.checked.get(name) != signature and sha256(target) != entry['sha256']):
            raise RuntimeError('Tracked artifact changed after restore: ' + name)
        if expected_sha256 is not None and expected_sha256 != entry['sha256']:
            raise RuntimeError('Artifact reference digest differs from verified state: ' + name)
        self.checked[name] = signature
        return target

    def json(self, path, default=None, *, required=True, expected_sha256=None):
        target = self.file(path, required=required, expected_sha256=expected_sha256)
        if target is None: return copy.deepcopy(default)
        try: return json.loads(target.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError) as exc: raise RuntimeError('Tracked artifact is not valid JSON: ' + self.relative(path)) from exc


def eligible_training_map(tasks):
    train = [t for t in tasks if t.get('partition') == 'train' and t.get('is_training_eligible')]
    if any(t.get('source_split') != 'train' for t in train):
        raise RuntimeError('An eligible training representative is outside the official training split.')
    mapping = {t['task_id']: t for t in train}
    if len(mapping) != len(train): raise RuntimeError('Eligible training representatives must have unique task IDs.')
    return mapping


def verify_render_evidence(reader, rendered):
    if not isinstance(rendered, dict): raise RuntimeError('Cached render evidence must be an object.')
    if rendered.get('success') is True and (not rendered.get('html_path') or not rendered.get('frame_paths')):
        raise RuntimeError('A cached successful render lacks its HTML or frame evidence.')
    if rendered.get('html_path'): reader.file(rendered['html_path'])
    frames = rendered.get('frame_paths', [])
    if not isinstance(frames, list): raise RuntimeError('Cached render frame paths must be a list.')
    for path in frames: reader.file(path)
    attempts = rendered.get('attempts', [])
    if not isinstance(attempts, list): raise RuntimeError('Cached render attempts must be a list.')
    for attempt in attempts: verify_render_evidence(reader, attempt)


def verify_judge_evidence(reader, path, fingerprint=None):
    score = reader.json(path)
    if not isinstance(score, dict): raise RuntimeError('Cached judgment must be an object.')
    if fingerprint is not None and score.get('judge_fingerprint') != fingerprint:
        raise RuntimeError('Cached judgment belongs to a different judge configuration.')
    attempts, images = score.get('attempts', []), score.get('images', [])
    if not isinstance(attempts, list) or not isinstance(images, list):
        raise RuntimeError('Cached judgment has invalid evidence lists.')
    if score.get('valid') is True and (not attempts or not images):
        raise RuntimeError('A valid cached judgment lacks raw generation or image evidence.')
    for attempt in attempts:
        if not isinstance(attempt, dict) or not attempt.get('raw_path'):
            raise RuntimeError('Cached judgment attempt lacks its raw response path.')
        reader.file(attempt['raw_path'])
    for image in images:
        if not isinstance(image, dict) or not image.get('path') or not image.get('source_sha256'):
            raise RuntimeError('Cached judgment image lacks its source path/hash.')
        reader.file(image['path'], expected_sha256=image['source_sha256'])
    if score.get('execution_evidence') is not None: verify_render_evidence(reader, score['execution_evidence'])
    return score


def verify_reference_cache(reader, manifest, accepted, task_map, cfg, fingerprint=None):
    """Bind cached admissions to committed raw judgments, HTML and captures."""
    if not isinstance(manifest, dict) or not isinstance(accepted, list):
        raise RuntimeError('Reference resume index and accepted corpus have invalid types.')
    accepted_by_original = {}
    for task in accepted:
        original = task.get('repair_lineage', {}).get('original_task_id', task.get('task_id'))
        if not original or original in accepted_by_original:
            raise RuntimeError('Accepted corpus contains an invalid/duplicate original task identity.')
        accepted_by_original[original] = task
    expected_accepted = set()
    for ident, entry in manifest.items():
        if ident not in task_map: raise RuntimeError('Cached reference is not an eligible fixed training task: ' + str(ident))
        if not isinstance(entry, dict) or not entry.get('record_path'):
            raise RuntimeError('Cached reference lacks its record path.')
        record = reader.json(entry['record_path'])
        if record.get('task_id') != ident or record.get('decision') != entry.get('decision') or record.get('accepted_target_id') != entry.get('accepted_target_id'):
            raise RuntimeError('Cached reference index differs from its verified detailed record.')
        verify_render_evidence(reader, record.get('render'))
        score = verify_judge_evidence(reader, record.get('judge_path'), fingerprint)
        repair = record.get('repair')
        proposal = repaired_score = None
        if repair is not None:
            if not isinstance(repair, dict) or not repair.get('proposal_path'):
                raise RuntimeError('Cached teacher revision lacks its proposal evidence.')
            proposal = reader.json(repair['proposal_path'])
            for key in ('raw_path', 'html_path'):
                if proposal.get(key): reader.file(proposal[key])
            if proposal.get('complete_html') and (not proposal.get('raw_path') or not proposal.get('html_path')):
                raise RuntimeError('Cached complete teacher proposal lacks its raw/HTML artifacts.')
            if repair.get('render') is not None:
                verify_render_evidence(reader, repair['render'])
                repaired_score = verify_judge_evidence(reader, repair.get('judge_path'), fingerprint)
        target_id = record.get('accepted_target_id')
        if target_id is None:
            if entry.get('decision', {}).get('accepted'): raise RuntimeError('Accepted reference lacks an accepted target identity.')
            continue
        expected_accepted.add(ident)
        target = accepted_by_original.get(ident)
        if target is None or target.get('task_id') != target_id or not entry.get('decision', {}).get('accepted'):
            raise RuntimeError('Accepted corpus and verified reference index disagree.')
        if target.get('source_split') != 'train' or target.get('partition') != 'train':
            raise RuntimeError('Held-out source entered a cached accepted training corpus.')
        html = target.get('reference_html')
        if not isinstance(html, str) or hashlib.sha256(html.encode()).hexdigest() != target.get('reference_sha256'):
            raise RuntimeError('Cached accepted HTML differs from its recorded digest.')
        admission = target.get('quality_admission') or {}
        if admission.get('record_path') != entry['record_path'] or admission.get('original_id') != ident:
            raise RuntimeError('Accepted target lacks its verified quality-admission binding.')
        if target_id == ident:
            if html != task_map[ident].get('reference_html') or not accept_quality(score, record['render'], cfg)['accepted']:
                raise RuntimeError('Cached original target no longer satisfies its exact admission evidence.')
        else:
            if proposal is None or repaired_score is None or html != proposal.get('html_code'):
                raise RuntimeError('Accepted teacher target differs from its verified proposal.')
            repeated = accept_repair(task_map[ident], proposal, repaired_score, repair['render'], cfg, old_score=score)
            if not repeated['accepted'] or repeated['task']['task_id'] != target_id:
                raise RuntimeError('Cached teacher revision does not satisfy the fixed repair-admission gate.')
    if set(accepted_by_original) != expected_accepted:
        raise RuntimeError('Accepted corpus contains targets without verified reference admission records.')


def read_curated_training(cfg, output, store):
    reader = VerifiedArtifacts(store, output)
    tasks = reader.json('data/tasks.json')
    accepted = reader.json('curation/accepted_train.json')
    manifest = reader.json('curation/reference_index.json')
    verify_reference_cache(reader, manifest, accepted, eligible_training_map(tasks), cfg,
                           store.state.get('judge', {}).get('fingerprint'))
    return accepted


def enough_time(cfg, needed=0):
    deadline=cfg.get('session_deadline_unix')
    return deadline is None or time.time()+float(needed)+float(cfg.get('checkpoint_reserve_seconds',600))<float(deadline)


def phase_complete(store, name):
    return store.state.get('phase_statuses',{}).get(name)=='completed'


def renderer(cfg, output):
    from v5_renderer import ThreeJSRenderer
    dependency_bytes = None
    if cfg.get('output_dir'):
        from v5_runtime_assets import THREE_SHA256
        dependency = Path(cfg['output_dir'])/'assets/three_0.160.0.module.js'
        if not dependency.is_file() or hashlib.sha256(dependency.read_bytes()).hexdigest() != THREE_SHA256:
            raise RuntimeError('Pinned Three.js dependency is absent or has an invalid checksum.')
        dependency_bytes = dependency.read_bytes()
    return ThreeJSRenderer(output,width=640,height=480,frame_count=3,
        total_timeout_seconds=90,navigation_timeout_ms=30000,canvas_timeout_ms=20000,
        capture_timeout_ms=15000,settle_ms=1500,preflight_attempts=2,
        allowed_hosts=('cdn.jsdelivr.net','cdnjs.cloudflare.com','unpkg.com'),dependency_bytes=dependency_bytes)


def render_checked(engine, html, ident):
    result=asyncio.run(engine.render(html,ident)).to_dict()
    attempts=[copy.deepcopy(result)]
    if result.get('retryable'):
        health=asyncio.run(engine.preflight())
        if not health.get('valid'):
            raise RuntimeError('Independent renderer canaries failed; data was not classified as visually bad.')
        result=asyncio.run(engine.render(html,ident+'_retry')).to_dict();attempts.append(copy.deepcopy(result))
    result['attempts']=attempts
    return result


def _record_paths(record):
    paths=[]
    for item in record.get('attempts',[record]):
        if item.get('html_path'):paths.append(Path(item['html_path']).parent)
    return list(dict.fromkeys(paths))


def _small_task(task):
    # Neither policy labels nor reference code/reasoning are presented to the judge.
    return {key:task.get(key) for key in ('task_id','prompt_text','expected_objects','level')}


def prepare(cfg, output, store):
    if phase_complete(store,'prepare'):return {'status':'completed','restored':True}
    from v5_runtime_assets import prepare_three
    prepare_three(output)
    bundle=load_source_dataset(cfg,output)
    tasks=bundle['all_tasks']
    # Preserve a denominator for source rows with invalid code/metadata too.
    # These audit-only tasks can be preview-scored, but can never enter SFT.
    by_key={(t['source_split'],t['source_id']) for t in tasks}
    previews=bundle['preview_index']
    for entry in read_json(output/'data/source_rows_index.json',[]):
        key=(entry['source_split'],entry['source_id'])
        if key in by_key:continue
        raw=read_json(entry['path'],{})
        prompt='\n\n'.join(str(m.get('content','')) for m in raw.get('messages',[]) if m.get('role') in {'system','user'})
        preview=previews.get(':'.join(key),{})
        tasks.append({'task_id':'audit_'+digest(list(key))[:20], 'source_id':key[1],
            'source_split':key[0],'source_index':entry['source_index'],'prompt_text':prompt,
            'expected_objects':[],'level':raw.get('level'),'domain':raw.get('domain','unknown'),
            'voxel':raw.get('voxel'),'title':raw.get('title',key[1]),'partition':'quarantine','complexity_band':'unknown',
            'is_training_eligible':False,'quarantine_reason':'source_normalization_failed',
            'preview_path':preview.get('path'),'preview_sha256':preview.get('sha256'),
            'source_row_path':entry['path'],'reasoning_content':'','reference_html':''})
    source_count=bundle['manifest']['source_row_count']
    if source_count!=int(cfg.get('expected_source_rows',4146)) or len(tasks)!=source_count:
        raise RuntimeError('Pinned dataset coverage differs from the expected 4146 rows; inspect the source manifest.')
    atomic_json(output/'data/tasks.json',tasks)
    dev_loss=select_balanced_panel(bundle['pools']['dev'],int(cfg.get('dev_loss_samples',32)),int(cfg['seed'])+871)
    if len(dev_loss)<int(cfg.get('dev_loss_samples',32)):raise RuntimeError('Too few legal development tasks for the preregistered loss cohort.')
    atomic_json(output/'data/dev_loss_rows.json',dev_loss)
    atomic_json(output/'data/benchmark_tasks.json',[dict(t,benchmark_split=name) for name in ('dev','test') for t in bundle['panels'][name]])
    counts={name:len(rows) for name,rows in bundle['pools'].items()}
    metadata={'status':'completed','source_rows':source_count,'screening_denominator':len(tasks),
        'pools':counts,'panels':bundle['manifest']['panels'],'fixed_dev_loss_ids':[t['task_id'] for t in dev_loss],
        'panel_sha256':bundle['panel_manifest']['panel_sha256'],'source_revision':cfg['dataset_revision'],
        'selection_before_quality_scores':True}
    atomic_json(output/'data/prepare_report.json',metadata)
    print('[data] source processing complete; hashing, archiving and verifying the complete source-data upload (CPU/network)',flush=True)
    setup_evidence=[p for p in (output/'native_kernel_preflight.json',output/'hardware.json') if p.exists()]
    store.save([output/'data',output/'assets',*setup_evidence],{'phase_statuses':{'prepare':'completed'},'source':metadata},'pinned data, runtime dependency and fixed splits')
    print('[data] all '+str(source_count)+' source rows retained; official validation remains outside training',flush=True)
    return metadata


CALIBRATION_HTML='''<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{margin:0}</style></head><body>
<script type="module">import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
const s=new THREE.Scene();s.background=new THREE.Color(0xdbeafe);const c=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,.1,100);
c.position.set(3,2.6,4);c.lookAt(0,.5,0);const r=new THREE.WebGLRenderer({antialias:true});r.setSize(innerWidth,innerHeight);document.body.appendChild(r.domElement);
s.add(new THREE.HemisphereLight(0xffffff,0x64748b,2));const d=new THREE.DirectionalLight(0xffffff,3);d.position.set(4,6,3);s.add(d);
const cube=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0xef2020,roughness:.55}));cube.position.y=.5;s.add(cube);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(8,8),new THREE.MeshStandardMaterial({color:0xcbd5e1,roughness:1}));floor.rotation.x=-Math.PI/2;s.add(floor);
function draw(){r.render(s,c);requestAnimationFrame(draw)}draw();</script></body></html>'''


def calibrate(cfg,output,store,judge,engine,label):
    from PIL import Image
    health=asyncio.run(engine.preflight())
    if not health.get('valid'):raise RuntimeError('Chromium/Three.js preflight failed before visual assessment.')
    folder=output/'calibration'/label;folder.mkdir(parents=True,exist_ok=True)
    good=render_checked(engine,CALIBRATION_HTML,'known_red_cube')
    if not good.get('success'):raise RuntimeError('Known-good calibration scene did not render.')
    blank=folder/'blank.png';Image.new('RGB',(640,480),(219,234,254)).save(blank)
    task={'task_id':'known_red_cube','prompt_text':'Show one clearly visible solid red cube resting on a flat light gray floor. Use a three-quarter camera view and clear lighting.','expected_objects':['red cube','floor'],'level':1}
    warmup=judge.warmup(task,good['frame_paths'],[str(blank)],folder/'warmup',
        include_preview_batches=label.startswith('curation_'))
    result=judge.calibrate(task,good['frame_paths'],[str(blank)],folder,good_render=good)
    result['warmup']={'path':relative(output,folder/'warmup/warmup.json'),
        'diagnostic_only':True,'status':warmup.get('status'),'used_as_quality_evidence':False}
    if result.get('passed') and label.startswith('curation_') and int(cfg.get('judge_preview_batch_size',1))>1:
        print('[judge] checking known-scene/blank separation in an actual multimodal batch before preview screening',flush=True)
        batched=judge.calibrate_preview_batch(task,good['frame_paths'],[str(blank)],folder/'batch')
        result['preview_batch_calibration']={'passed':batched.get('passed') is True,
            'actual_batch_calibration_performed':batched.get('actual_batch_calibration_performed') is True,
            'path':relative(output,folder/'batch/batch_calibration.json')}
        result['passed']=bool(result['passed'] and batched.get('passed') is True)
    atomic_json(folder/'calibration.json',result)
    store.save([folder,*_record_paths(good),engine.output_dir/'renderer_preflight.json',judge.output/'judge_initialization.json'],
        {'judge':{'fingerprint':judge.fingerprint,'precision':cfg['judge_precision'],'calibration':{
            'passed':result['passed'],'path':relative(output,folder/'calibration.json'),
            'preview_batch':result.get('preview_batch_calibration')}}},'judge and renderer calibration')
    if not result['passed']:raise RuntimeError('Visual judge did not pass the fixed red-cube/blank-image sanity gate. No quality filtering or training was authorized by this result.')
    return result


def preview_screen(cfg,output,store,judge,tasks):
    reader=VerifiedArtifacts(store,output)
    path=output/'curation/preview_index.json';index=reader.json(path,{},required=False)
    expected={source_key(t) for t in tasks}
    if len(expected)!=len(tasks) or not isinstance(index,dict) or set(index)-expected:
        raise RuntimeError('Preview resume index does not match the fixed source identities.')
    root=output/'curation/previews';root.mkdir(parents=True,exist_ok=True)
    pending=[];batch=0;started=time.monotonic();initial=len(index)
    maximum=int(cfg.get('judge_preview_batch_size',1))
    if not 1<=maximum<=8:raise ValueError('Preview batch size must be between one and eight.')
    if maximum>1 and not callable(getattr(judge,'score_many',None)):
        raise RuntimeError('The configured preview batch requires the batched judge implementation.')
    def save(status):
        atomic_json(path,index)
        counts=Counter(x['decision']['status'] for x in index.values())
        evidence={'status':status,'total':len(tasks),'processed':len(index),'counts':dict(counts),
            'all_published_previews_attempted':len(index)==len(tasks),'judge_fingerprint':judge.fingerprint,
            'preview_batch_size_configured':maximum,
            'preview_batch_contract':getattr(judge,'config',{}).get('preview_batch_contract'),
            'interpretation':'Historical publisher images are quality triage, not current code-execution proof.'}
        store.save([path,*pending],{'curation':{'preview':evidence}},'preview screening '+str(len(index))+'/'+str(len(tasks)))
        pending.clear();return evidence
    remaining=[]
    for task in tasks:
        ident=source_key(task)
        if ident in index:
            cached=index[ident]
            score=verify_judge_evidence(reader,cached['judge_path'],judge.fingerprint)
            if cached.get('decision')!=assess_quality(score,cfg):
                raise RuntimeError('Cached preview decision differs from its verified raw assessment.')
        else:remaining.append(task)
    for offset in range(0,len(remaining),maximum):
        group=remaining[offset:offset+maximum]
        # At most 2*n-1 calls while bisecting an OOM batch, plus one schema
        # retry for each row. Reserve that bounded worst case before starting.
        if not enough_time(cfg,(3*len(group)-1)*float(cfg.get('judge_max_seconds',120))):return save('partial_time_budget')
        requests=[];records=[]
        for task in group:
            ident=source_key(task);folder=root/digest(ident)[:24];preview=task.get('preview_path');folder.mkdir(exist_ok=True)
            record={'task':task,'ident':ident,'folder':folder,'score':None};records.append(record)
            if preview and Path(preview).is_file() and task.get('prompt_text'):
                requests.append({'task':_small_task(task),'frame_paths':[preview],'output_dir':folder})
            else:
                score={'valid':False,'status':'not_scored','quality_100':None,'reason':'missing_or_invalid_preview_or_task','judge_fingerprint':judge.fingerprint}
                atomic_json(folder/'judge.json',score);record['score']=score
        if requests:
            if maximum>1:
                print(f"[preview] generating scores for {len(requests)} ordered previews; batch maximum={maximum}",flush=True)
                scores=judge.score_many(requests)
            else:scores=[judge.score(item['task'],item['frame_paths'],item['output_dir'],evidence_kind='preview') for item in requests]
            if len(scores)!=len(requests):raise RuntimeError('Batched preview result count differs from its ordered requests.')
            response=iter(zip(requests,scores))
            for record in records:
                if record['score'] is None:
                    request,score=next(response)
                    if Path(request['output_dir'])!=record['folder'] or (maximum>1 and score.get('task_id')!=request['task'].get('task_id')):
                        raise RuntimeError('Batched preview response ownership differs from the source order.')
                    record['score']=score
        for record in records:
            task,ident,folder,score=(record[key] for key in ('task','ident','folder','score'))
            decision=assess_quality(score,cfg)
            index[ident]={'judge_path':relative(output,folder/'judge.json'),'decision':decision,
                'source_id':task['source_id'],'source_split':task['source_split'],'strata':stratification(task)}
            pending.append(folder);batch+=1
            done=len(index)-initial;seconds=time.monotonic()-started
            eta=(len(tasks)-len(index))*seconds/max(1,done)/3600
            print(f"[preview] {len(index)}/{len(tasks)} {decision['status']} quality={decision.get('quality_100')} estimated remaining={eta:.1f}h",flush=True)
            if batch>=int(cfg.get('curation_commit_every',16)):
                save('running');batch=0
                invalid=sum(1 for x in index.values() if x['decision']['status']=='unknown')
                if len(index)>=32 and invalid/len(index)>float(cfg.get('maximum_unknown_fraction',.2)):
                    raise RuntimeError('Too many unknown preview assessments; fix the judge/inputs before spending more compute. Unknowns were not treated as low quality.')
    return save('completed')


def coverage(rows):
    return {key:dict(Counter(stratification(t)[key] for t in rows)) for key in ('domain','complexity_band','voxel','length_band')}


def curate_references(cfg,output,store,judge,tasks,engine):
    reader=VerifiedArtifacts(store,output)
    index=reader.json('curation/preview_index.json')
    candidate_file=output/'curation/candidates.json'
    task_map=eligible_training_map(tasks);train=list(task_map.values())
    candidates=reader.json(candidate_file,None,required=False)
    if candidates is None:
        passing=[t for t in train if index[source_key(t)]['decision']['accepted']]
        # Unknown previews can be resolved by fresh execution. A bounded sample
        # of near-threshold rejects is independently checked for repair/audit.
        unknown=[t for t in train if index[source_key(t)]['decision']['status']=='unknown']
        near=[t for t in train if index[source_key(t)]['decision']['status']=='rejected'
              and (index[source_key(t)]['decision'].get('quality_100') or 0)>=50]
        pool=stratified_order(passing+unknown,int(cfg['seed']))
        audit_count=min(int(cfg.get('rejected_preview_audit',32)),len(near))
        audit=select_balanced_panel(near,audit_count,int(cfg['seed'])+197) if audit_count else []
        # Audit references are inspected first. They only pass on fresh evidence.
        candidates={'ids':[t['task_id'] for t in audit+pool],'preview_pass_count':len(passing),
            'preview_unknown_count':len(unknown),'rejected_preview_audit_ids':[t['task_id'] for t in audit],
            'train_target':int(cfg.get('train_target',2048)),'selection':'balanced coverage after fixed quality triage; no easy-to-hard assumption'}
        atomic_json(candidate_file,candidates);store.save([candidate_file],{},'reference candidate order')
    candidates=reader.json(candidate_file)
    ids=candidates.get('ids')
    if not isinstance(ids,list) or len(set(ids))!=len(ids) or any(ident not in task_map for ident in ids):
        raise RuntimeError('Reference candidate order contains duplicate or ineligible task identities.')
    manifest_path=output/'curation/reference_index.json';manifest=reader.json(manifest_path,{},required=False)
    accepted_path=output/'curation/accepted_train.json';accepted=reader.json(accepted_path,[],required=False)
    if set(manifest)-set(ids):raise RuntimeError('Reference resume index contains tasks outside its committed candidate order.')
    verify_reference_cache(reader,manifest,accepted,task_map,cfg,judge.fingerprint)
    seen_accepted={t.get('repair_lineage',{}).get('original_task_id',t['task_id']) for t in accepted}
    repair_used=int(store.state.get('curation',{}).get('repair_attempts',0))
    pending=[];batch=0
    def save(status):
        atomic_json(manifest_path,manifest);atomic_json(accepted_path,accepted)
        summary={'status':status,'accepted':len(accepted),'target':int(cfg.get('train_target',2048)),
            'minimum_required':int(cfg.get('minimum_train_examples',512)),'references_attempted':len(manifest),
            'candidate_count':len(candidates['ids']),'repair_attempts':repair_used,
            'repair_accepted':sum(bool(t.get('repair_lineage')) for t in accepted),
            'observed_outcomes':dict(Counter(x['decision']['status'] for x in manifest.values())),
            'coverage':coverage(accepted),'preview_screened_all':len(index)==len(tasks),
            'preview_pass_count':candidates['preview_pass_count'],'minimum_thresholds_never_relaxed':True}
        atomic_json(output/'curation/curation_report.json',summary)
        updates={'curation':{'reference':summary,'repair_attempts':repair_used}}
        if status=='completed':updates['phase_statuses']={'curate':'completed'}
        store.save([candidate_file,manifest_path,accepted_path,output/'curation/curation_report.json',*pending],updates,'fresh reference admission '+str(len(accepted)))
        pending.clear();return summary
    for ident in candidates['ids']:
        if ident in manifest:continue
        if len(accepted)>=int(cfg.get('train_target',2048)):break
        if not enough_time(cfg,300):return save('partial_time_budget')
        task=task_map[ident];folder=output/'curation/references'/ident;folder.mkdir(parents=True,exist_ok=True)
        rendered=render_checked(engine,task['reference_html'],ident)
        score=judge.score(_small_task(task),rendered.get('frame_paths',[]),folder/'judge',evidence_kind='executed',render=rendered)
        decision=accept_quality(score,rendered,cfg);chosen=task if decision['accepted'] else None
        record={'task_id':ident,'render':rendered,'judge_path':relative(output,folder/'judge/judge.json'),
            'decision':decision,'preview_decision':index[source_key(task)]['decision'],'repair':None}
        pending.extend(_record_paths(rendered))
        # Spend repair budget only on actual observed defects or modest quality.
        repair_reason=rendered.get('status')=='program_error' or (score.get('valid') and score['quality_100']<float(cfg.get('repair_below_quality',80)))
        if repair_reason and repair_used<int(cfg.get('teacher_repair_budget',16)) and enough_time(cfg,float(cfg.get('teacher_max_seconds',1800))+400):
            repair_used+=1
            feedback={'render':{k:rendered.get(k) for k in ('status','reason','page_errors','blocked_requests')},
                'visual_assessment':score.get('rubric'),'absolute_admission':decision}
            proposal=judge.repair(task,task['reference_html'],rendered.get('frame_paths',[]),feedback,folder/'teacher')
            if proposal.get('complete_html'):
                new_render=render_checked(engine,proposal['html_code'],ident+'_teacher')
                new_score=judge.score(_small_task(task),new_render.get('frame_paths',[]),folder/'teacher_judge',evidence_kind='executed',render=new_render)
                improved=accept_repair(task,proposal,new_score,new_render,cfg,old_score=score,
                    teacher_identity={'model_id':cfg['judge_model_id'],'revision':cfg['judge_revision'],'judge_fingerprint':judge.fingerprint})
                if improved['accepted']:chosen=improved.pop('task');decision=improved
                else:improved.pop('task',None)
                record['repair']={'proposal_path':relative(output,folder/'teacher/teacher_repair.json'),'render':new_render,
                    'judge_path':relative(output,folder/'teacher_judge/judge.json'),'acceptance':improved}
                pending.extend(_record_paths(new_render))
            else:record['repair']={'status':'no_complete_proposal','proposal_path':relative(output,folder/'teacher/teacher_repair.json')}
        if chosen is not None and ident not in seen_accepted:
            chosen=copy.deepcopy(chosen);chosen['quality_admission']={'decision':decision,'record_path':relative(output,folder/'reference.json'),
                'judge_fingerprint':judge.fingerprint,'original_id':ident}
            accepted.append(chosen);seen_accepted.add(ident)
        record['decision']=decision;record['accepted_target_id']=chosen['task_id'] if chosen else None
        atomic_json(folder/'reference.json',record)
        manifest[ident]={'record_path':relative(output,folder/'reference.json'),'decision':decision,'accepted_target_id':record['accepted_target_id']}
        pending.append(folder);batch+=1
        print(f"[reference] {len(manifest)}/{len(candidates['ids'])}; accepted={len(accepted)}; repairs={repair_used}; {decision['reason']}",flush=True)
        if batch>=int(cfg.get('reference_commit_every',8)):save('running');batch=0
    if len(accepted)<int(cfg.get('minimum_train_examples',512)):
        result=save('blocked_insufficient_quality_data')
        raise RuntimeError('Fewer than the fixed minimum of quality-verified training examples passed. The notebook will not silently weaken its admission rules.')
    assert_disjoint({'train':accepted,'dev':reader.json('data/dev_loss_rows.json'),
        'test':[t for t in reader.json('data/benchmark_tasks.json') if t['benchmark_split']=='test']})
    return save('completed')


def curate(cfg,output,store):
    if phase_complete(store,'curate'):
        read_curated_training(cfg,output,store)
        return {'status':'completed','restored':True}
    if not phase_complete(store,'prepare'):raise RuntimeError('Source preparation must complete first.')
    if not enough_time(cfg,1800):return {'status':'partial_time_budget','reason':'not_enough_session_time_for_judge_load'}
    from v5_judge import ExternalVisualJudge
    tasks=VerifiedArtifacts(store,output).json('data/tasks.json')
    judge=ExternalVisualJudge(cfg,output/'curation/judge_runtime');engine=renderer(cfg,output/'curation/renders')
    try:
        judge.initialize();calibrate(cfg,output,store,judge,engine,'curation_'+str(cfg['session_id']))
        screened=preview_screen(cfg,output,store,judge,tasks)
        if screened['status']!='completed':return screened
        return curate_references(cfg,output,store,judge,tasks,engine)
    finally:judge.close()


def train(cfg,output,store):
    if phase_complete(store,'train'):return {'status':'completed','restored':True}
    if not phase_complete(store,'curate'):raise RuntimeError('Complete data-quality screening and fresh admission are required before SFT.')
    if cfg.get('hf_cache_repo_id') and not phase_complete(store,'publish_dataset'):
        raise RuntimeError('The exact selected dataset must be durably published before SFT starts.')
    if not enough_time(cfg,1800):return {'status':'partial_time_budget','reason':'not_enough_session_time_for_student_load'}
    from v5_student import run_training
    result=run_training(cfg,output,read_curated_training(cfg,output,store),VerifiedArtifacts(store,output).json('data/dev_loss_rows.json'),store)
    status=result['status']
    if status in TERMINAL_TRAIN:
        if not store.state.get('training',{}).get('selected_adapter_path'):
            status='completed_with_no_improved_selection'
        else:
            store.save([] ,{'phase_statuses':{'train':'completed'}},'SFT phase complete')
            status='completed'
    return {**result,'status':status}


def publish_dataset(cfg,output,store):
    if not phase_complete(store,'curate'):
        raise RuntimeError('Only fully curated training data can be released as the selected dataset.')
    # Recheck committed admission evidence before exposing selected targets.
    read_curated_training(cfg,output,store)
    from v5_dataset_release import publish_dataset as publish
    receipt=publish(cfg,output,store,final=False)
    if not isinstance(receipt,dict) or receipt.get('verified') is not True:
        raise RuntimeError('Filtered dataset publication has not been verified.')
    store.save([] ,{'phase_statuses':{'publish_dataset':'completed'}},'selected dataset release complete')
    return {'status':'completed','receipt':receipt}


def export(cfg,output,store):
    if not phase_complete(store,'train'):
        raise RuntimeError('A selected, verified trained checkpoint is required before full export.')
    if not enough_time(cfg,1800):return {'status':'partial_time_budget','reason':'not_enough_session_time_for_full_export'}
    from v5_export import export_model
    # This function checks local files or the immutable full-model receipt.
    # An earlier export phase flag alone never proves local weights survived.
    result=export_model(cfg,output,store)
    if result.get('status')=='completed':
        store.save([] ,{'phase_statuses':{'export':'completed'}},'complete model merge/export finished')
    return result


def verify_export(cfg,output,store):
    if not phase_complete(store,'train'):raise RuntimeError('Training must finish before verifying the full model.')
    if not enough_time(cfg,1800):return {'status':'partial_time_budget','reason':'not_enough_session_time_for_full_model_reload'}
    from v5_export import verify_export_and_publish
    result=verify_export_and_publish(cfg,output,store)
    if result.get('status')=='completed':
        store.save([] ,{'phase_statuses':{'verify_export':'completed'}},'full model reload and publication verified')
        full_receipt=store.state.get('full_model_export',{}).get('receipt') or result.get('receipt') or {}
        previous_card=store.state.get('release_card_publication',{})
        if previous_card.get('model_commit')!=full_receipt.get('commit_sha') or previous_card.get('verified') is not True:
            build_report(cfg,output)
            card_receipt=store.model_publisher.publish_reports({'status':'full_model_ready_evaluation_pending',
                'full_model_export':store.state.get('full_model_export'),'dataset_publication':store.state.get('dataset_publication')})
            if not isinstance(card_receipt,dict) or card_receipt.get('verified') is not True:
                raise RuntimeError('The verified full model requires a verified loading card and report update.')
            store.save([output/'RUN_REPORT.json',output/'RUN_REPORT.txt',output/'hub/reports_receipt.json'],
                {'release_card_publication':{**card_receipt,'model_commit':full_receipt.get('commit_sha')}},
                'full model loading card verified before benchmark')
    return result


def _generate_released(cfg,output,store,policy):
    name='generate_'+policy
    if not phase_complete(store,'verify_export'):
        raise RuntimeError('The released full model must be verified before the matched comparison.')
    from v5_release_generation import collect_release_generations
    result=collect_release_generations(cfg,output,VerifiedArtifacts(store,output).json('data/benchmark_tasks.json'),store,policy)
    if result.get('status') in {'completed','completed_with_generation_errors'}:
        phases={name:'completed'}
        other='generate_trained' if policy=='base' else 'generate_base'
        if phase_complete(store,other):phases['generate']='completed'
        store.save([] ,{'phase_statuses':phases},'released-model '+policy+' generation collection complete')
        result={**result,'collection_status':result['status'],'status':'completed'}
    return result


def generate_base(cfg,output,store):return _generate_released(cfg,output,store,'base')
def generate_trained(cfg,output,store):return _generate_released(cfg,output,store,'trained')


def publish_dataset_final(cfg,output,store):
    if not phase_complete(store,'evaluate'):
        raise RuntimeError('The final reproducibility snapshot requires the completed held-out comparison.')
    build_report(cfg,output)
    from v5_dataset_release import publish_dataset as publish
    receipt=publish(cfg,output,store,final=True)
    if not isinstance(receipt,dict) or receipt.get('verified') is not True:
        raise RuntimeError('Final dataset and reproduction manifest publication has not been verified.')
    store.save([] ,{'phase_statuses':{'publish_dataset_final':'completed'}},'final reproducibility dataset verified')
    return {'status':'completed','receipt':receipt}


def generate(cfg,output,store):
    if phase_complete(store,'generate'):return {'status':'completed','restored':True}
    if not phase_complete(store,'train'):raise RuntimeError('A verified selected trained checkpoint is required before the held-out comparison.')
    from v5_student import collect_generations
    result=collect_generations(cfg,output,VerifiedArtifacts(store,output).json('data/benchmark_tasks.json'),store)
    if result.get('status') in {'completed','completed_with_generation_errors'}:
        store.save([] ,{'phase_statuses':{'generate':'completed'}},'matched generation collection complete')
        result={**result,'collection_status':result['status'],'status':'completed'}
    return result


def paired_summary(records, expected):
    """Paired conditional quality and unconditional execution, without zero imputation."""
    groups={}
    for record in records:groups.setdefault(record['task_id'],{})[record['policy']]=record
    deltas=[];pairs=[];runtime_mismatches=[]
    for ident,policies in sorted(groups.items()):
        base,trained=policies.get('base'),policies.get('trained')
        base_runtime=base.get('generation_runtime') if base else None
        trained_runtime=trained.get('generation_runtime') if trained else None
        runtime_known=isinstance(base_runtime,dict) and isinstance(trained_runtime,dict)
        runtime_matches=not runtime_known or base_runtime==trained_runtime
        if not runtime_matches:runtime_mismatches.append(ident)
        valid=bool(base and trained and base.get('comparable_generation') and trained.get('comparable_generation')
            and runtime_matches
            and base['render'].get('success') and trained['render'].get('success')
            and base['judge'].get('valid') and trained['judge'].get('valid'))
        delta=trained['judge']['quality_100']-base['judge']['quality_100'] if valid else None
        if valid:deltas.append(delta)
        pairs.append({'task_id':ident,'valid_quality_pair':valid,'quality_delta':delta,
            'generation_runtime_comparison':'matched' if runtime_known and runtime_matches else 'mismatched' if runtime_known else 'not_recorded',
            'base_generation_runtime':base_runtime,'trained_generation_runtime':trained_runtime})
    stats={}
    for policy in ('base','trained'):
        items=[r for r in records if r['policy']==policy]
        stats[policy]={'expected_tasks':expected,'processed':len(items),
            'complete_html':sum(bool(r.get('complete_html')) for r in items),
            'render_successes':sum(r['render'].get('success') is True for r in items),
            'program_errors':sum(r['render'].get('status')=='program_error' for r in items),
            'render_unknowns':sum(r['render'].get('status') not in {'ok','program_error'} for r in items),
            'valid_judgments':sum(bool(r['judge'].get('valid')) for r in items)}
    interval=None
    if len(deltas)>=2:
        rng=random.Random(3407);means=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(4000))
        interval=[means[100],means[3899]]
    return {'expected_pairs':expected,'observed_tasks':len(groups),'valid_quality_pairs':len(deltas),'policies':stats,
        'quality_delta_mean_on_valid_pairs':statistics.mean(deltas) if deltas else None,
        'quality_delta_median_on_valid_pairs':statistics.median(deltas) if deltas else None,
        'paired_bootstrap_95_percent_interval':interval,'trained_wins':sum(d>0 for d in deltas),
        'ties':sum(d==0 for d in deltas),'base_wins':sum(d<0 for d in deltas),'pairs':pairs,
        'hardware_or_backend_mismatched_pairs':len(runtime_mismatches),'runtime_mismatched_task_ids':runtime_mismatches,
        'unknown_imputed_as_zero':False,'quality_is_conditional_on_both_rendering_and_valid_grades':True,
        'limitations':'Small fixed panels, one generation per policy/task, proxy VLM scores, same judge used for data selection and evaluation; bootstrap interval omits judge/systematic uncertainty.'}


def evaluate(cfg,output,store):
    if phase_complete(store,'evaluate'):return {'status':'completed','restored':True}
    if not phase_complete(store,'generate'):raise RuntimeError('All preregistered matched generations must be collected first.')
    if not enough_time(cfg,1800):return {'status':'partial_time_budget','reason':'not_enough_session_time_for_judge_load'}
    from v5_judge import ExternalVisualJudge
    reader=VerifiedArtifacts(store,output)
    tasks=reader.json('data/benchmark_tasks.json')
    # The student collector owns this index; all paths refer to immutable recorded outputs.
    generation_index=reader.json('generations/generation_index.json')
    if not generation_index:raise RuntimeError('The completed generation index is missing.')
    release_receipt=None
    if cfg.get('hf_cache_repo_id'):
        from v5_export import verified_full_receipt
        release_receipt=verified_full_receipt(cfg,output,store)
    def verify_generation_identity(generation,policy):
        if release_receipt:
            expected_revision=cfg['model_revision'] if policy=='base' else release_receipt['commit_sha']
            expected_model=cfg['model_id'] if policy=='base' else release_receipt['repo_id']
            if generation.get('model_revision')!=expected_revision or generation.get('model_id')!=expected_model or generation.get('full_model_commit_sha')!=release_receipt['commit_sha']:
                raise RuntimeError('Benchmark generation identity differs from the pinned base/full-model release.')
    judge=ExternalVisualJudge(cfg,output/'evaluation/judge_runtime');engine=renderer(cfg,output/'evaluation/renders')
    expected_keys={task['task_id']+'::'+policy for task in tasks for policy in ('base','trained')}
    if len(expected_keys)!=2*len(tasks) or set(generation_index)!=expected_keys:
        raise RuntimeError('Generation index differs from the preregistered task/policy denominator.')
    index_path=output/'evaluation/evaluation_index.json';index=reader.json(index_path,{},required=False)
    if not isinstance(index,dict) or set(index)-expected_keys:
        raise RuntimeError('Evaluation resume index contains unregistered task/policy identities.')
    pending=[]
    def save(status):
        atomic_json(index_path,index)
        summaries={name:paired_summary([r for r in index.values() if r['split']==name],sum(t['benchmark_split']==name for t in tasks)) for name in ('dev','test')}
        report={'status':status,'judge_fingerprint':judge.fingerprint,'judge_model':cfg['judge_model_id'],
            'judge_revision':cfg['judge_revision'],'judge_precision':cfg['judge_precision'],'splits':summaries,
            'base_model_id':cfg.get('model_id'),'base_model_revision':cfg.get('model_revision'),
            'trained_model_repo':release_receipt.get('repo_id') if release_receipt else None,
            'trained_model_commit':release_receipt.get('commit_sha') if release_receipt else None,
            'blind_policy_identity':True,'no_generated_scene_repairs':True,'one_attempt_per_policy_and_task':True}
        atomic_json(output/'evaluation/evaluation_report.json',report)
        updates={'evaluation':report}
        if status=='completed':updates['phase_statuses']={'evaluate':'completed'}
        store.save([index_path,output/'evaluation/evaluation_report.json',*pending],updates,'independent evaluation '+str(len(index))+'/'+str(2*len(tasks)))
        pending.clear();return report
    try:
        judge.initialize();calibrate(cfg,output,store,judge,engine,'evaluation_'+str(cfg['session_id']))
        for task in tasks:
            policies=['base','trained']
            if int(digest(task['task_id'])[:8],16)%2:policies.reverse()
            for policy in policies:
                key=task['task_id']+'::'+policy
                if key in index:
                    cached=index[key];entry=generation_index[key]
                    opaque=digest([cfg['campaign_hash'],key])[:24]
                    if cached.get('task_id')!=task['task_id'] or cached.get('policy')!=policy or cached.get('split')!=task['benchmark_split'] or cached.get('opaque_id')!=opaque:
                        raise RuntimeError('Cached evaluation identity differs from its registered task/policy.')
                    folder=output/'evaluation/candidates'/opaque
                    if reader.json(folder/'candidate.json')!=cached:
                        raise RuntimeError('Evaluation index differs from its verified candidate record.')
                    if cached.get('generation_path')!=entry['result_path']:
                        raise RuntimeError('Cached evaluation refers to a different generation artifact.')
                    generated=reader.json(entry['result_path'],expected_sha256=entry['sha256'])
                    verify_generation_identity(generated.get('generation',generated),policy)
                    verify_render_evidence(reader,cached.get('render'))
                    if verify_judge_evidence(reader,folder/'judge/judge.json',judge.fingerprint)!=cached.get('judge'):
                        raise RuntimeError('Cached evaluation differs from its verified raw judgment.')
                    continue
                if not enough_time(cfg,400):return save('partial_time_budget')
                entry=generation_index.get(key)
                if not entry:raise RuntimeError('A preregistered generation is missing: '+key)
                result=reader.json(entry['result_path'],expected_sha256=entry['sha256'])
                generation=result.get('generation',result)
                verify_generation_identity(generation,policy)
                opaque=digest([cfg['campaign_hash'],key])[:24]
                folder=output/'evaluation/candidates'/opaque;folder.mkdir(parents=True,exist_ok=True)
                html=generation.get('html_code','')
                if generation.get('status')=='generation_error':
                    render={'status':'infrastructure_error','success':False,'reason':'generation_failed_before_usable_artifact',
                        'frame_paths':[],'generation_error':generation.get('error'),'failure_scope':'generation','failure_category':'unknown'}
                else:render=render_checked(engine,html,opaque)
                task_for_judge={**_small_task(task),'task_id':opaque}
                score=judge.score(task_for_judge,render.get('frame_paths',[]),folder/'judge',evidence_kind='executed',render=render)
                record={'task_id':task['task_id'],'split':task['benchmark_split'],'policy':policy,'opaque_id':opaque,
                    'generation_path':entry['result_path'],'complete_html':bool(generation.get('complete_html')),
                    'comparable_generation':entry.get('comparable_generation',False),'render':render,'judge':score,
                    'generation_runtime':generation.get('generation_runtime'),'generation_session_id':generation.get('session_id'),
                    'model_id':generation.get('model_id'),'model_revision':generation.get('model_revision'),
                    'full_model_commit_sha':generation.get('full_model_commit_sha'),
                    'no_output_repair':True,'level':task.get('level'),'domain':task.get('domain')}
                atomic_json(folder/'candidate.json',record);index[key]=record
                pending.extend([folder,*_record_paths(render)])
                print(f"[evaluation] {len(index)}/{2*len(tasks)}; render={render['status']}; quality={score.get('quality_100')}",flush=True)
            save('running')
        return save('completed')
    finally:judge.close()


def build_report(cfg,output,session=None):
    output=Path(output);state=read_json(output/'campaign_state.json',{})
    phases=state.get('phase_statuses',{})
    training_report=read_json(output/'training_resume/training_report.json')
    curation_report=read_json(output/'curation/curation_report.json')
    persisted_statuses=[state.get('training',{}).get('status'),state.get('last_phase_result',{}).get('status'),
        state.get('curation',{}).get('reference',{}).get('status'),(training_report or {}).get('status'),
        (training_report or {}).get('training',{}).get('status'),(curation_report or {}).get('status'),*phases.values()]
    blocked=[value for value in persisted_statuses if isinstance(value,str) and (value.startswith(('blocked','failed')) or value=='partial_gpu_error')]
    if session and session.get('errors'):status='failed_with_diagnostics'
    elif phases.get('evaluate')=='completed' and (not cfg.get('hf_dataset_repo_id') or
        (phases.get('publish_dataset_final')=='completed' and phases.get('verify_export')=='completed')):status='completed'
    elif blocked:status='failed_with_diagnostics'
    else:status='partial_time_budget' if state.get('sequence',0)>0 else 'setup_blocked'
    report={'schema':VERSION,'campaign_id':cfg.get('run_id'),'campaign_hash':cfg.get('campaign_hash'),
        'status':status,'phase_statuses':phases,'session':session or {},'config':cfg,
        'source':read_json(output/'data/prepare_report.json'),
        'source_manifest':read_json(output/'data/source_manifest.json'),
        'preview_screening':state.get('curation',{}).get('preview'),
        'curation':curation_report,'persisted_blocking_statuses':sorted(set(blocked)),
        'training':training_report,
        'evaluation':read_json(output/'evaluation/evaluation_report.json'),
        'last_verified_checkpoint':state.get('last_verified_checkpoint'),
        'full_model_export':state.get('full_model_export'),
        'dataset_publication':state.get('dataset_publication'),
        'full_model_receipt':read_json(output/'hub/full_model_receipt.json'),
        'last_verified_state':read_json(output/'hub/campaign_receipt.json'),
        'checkpoint_receipts':read_json(output/'hub/checkpoint_receipts.json',[]),
        'facts':{'trained_model':'Qwen/Qwen3.5-9B','frozen_external_judge':'Qwen/Qwen3.8-27B',
            'release_artifact':'complete merged multimodal model','peft_required_to_load_release':False,
            'context_ceiling':262144,'training_sequence_admission':cfg.get('max_training_sequence_tokens'),
            'full_context_execution_claimed':False,'vision_encoder_frozen':True,'image_conditioned_student_sft':False,
            'training_objective':'Complete original reasoning and code SFT; accepted teacher revisions use answer-only supervision.',
            'additional_rl_in_this_revision':False,'quality_improvement_guaranteed':False,
            'author_filter_algorithm_reproduced':False,'infrastructure_unknowns_are_visual_zeroes':False},
        'interpretation':[
            'Source complexity labels guide coverage, not a claim about empirical model difficulty.',
            'Published preview scores are triage. Every admitted training target needs fresh execution and a valid visual-quality decision.',
            'The 27B judge is independent of learner weights, but is also the bounded repair teacher and data selector; its evaluations have systematic bias.',
            'Context is configured at 262144; admitted and actually exercised sequence lengths are reported separately.',
            'Completed means the configured procedure completed, not that a performance claim was proven.',
            'Fresh Colab runtime: run this same notebook again to resume the same verified campaign. No Drive mount or manual file copying is needed.']}
    atomic_json(output/'RUN_REPORT.json',report)
    lines=['RL43D V5 QUALITY-FIRST RUN REPORT','Status: '+status,'Campaign: '+str(cfg.get('run_id')),
        'Hugging Face: https://huggingface.co/'+str(cfg.get('hf_repo_id')),'','PHASES',json.dumps(phases,indent=2),
        '','PREVIEW SCREENING',json.dumps(report['preview_screening'],indent=2),'','DATA ADMISSION',json.dumps(report['curation'],indent=2),
        '','FULL MODEL RELEASE',json.dumps(report['full_model_export'],indent=2),
        '','FILTERED DATASET RELEASE',json.dumps(report['dataset_publication'],indent=2),
        '','LATEST VERIFIED PRIVATE TRAINING CHECKPOINT',json.dumps(report['last_verified_checkpoint'],indent=2),'','INTERPRETATION',*report['interpretation']]
    train_report=report['training'] or {};train_state=train_report.get('training',{})
    lines+=['','TRAINING',json.dumps({k:train_state.get(k) for k in ('status','global_step','planned_steps','best_step','best_dev_nll','initial_dev_nll','admitted_examples','supervised_token_presentations','maximum_admitted_sequence_tokens','maximum_attempted_training_sequence_tokens','maximum_successfully_trained_sequence_tokens')},indent=2),
        '','EVALUATION',json.dumps(report['evaluation'],indent=2),'','SESSION ERRORS',json.dumps((session or {}).get('errors',[]),indent=2)]
    (output/'RUN_REPORT.txt').write_text('\n'.join(lines),encoding='utf-8');return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--phase',
        choices=['prepare','curate','publish_dataset','train','export','verify_export','generate_base','generate_trained','generate','evaluate','publish_dataset_final'],required=True)
    args=parser.parse_args();cfg=read_json(args.config);output=Path(cfg['output_dir']);output.mkdir(parents=True,exist_ok=True)
    report_dir=output/'phase_results';report_dir.mkdir(exist_ok=True)
    store=None;result=None;code=0
    try:
        store=CampaignStore(cfg,output)
        result=globals()[args.phase](cfg,output,store)
    except Exception as exc:
        result={'status':'failed_with_diagnostics','phase':args.phase,'error':{'type':type(exc).__name__,'message':safe_error(exc),'traceback':safe_error(traceback.format_exc())}}
        code=2
    finally:
        result={'phase':args.phase,'session_id':cfg['session_id'],**(result or {'status':'failed_with_diagnostics','error':'No phase result'})}
        path=report_dir/(args.phase+'.json');atomic_json(path,result)
        if store:
            try:store.save([path],{'last_phase_result':{'phase':args.phase,'status':result['status']}},args.phase+' phase report')
            except Exception as exc:
                result['required_persistence_error']=safe_error(exc);atomic_json(path,result);code=2
        print('[phase result] '+args.phase+': '+str(result['status']),flush=True)
    raise SystemExit(code)


if __name__=='__main__':main()
