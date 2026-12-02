"""Verified, auditable dataset releases; heavy dependencies are imported lazily.

Initial publication follows curation. final=True refreshes observed evidence,
including partial/failed training; it never asserts that training completed.
No weights, optimizer tensors, credentials or private-cache access are needed
to consume the published rows and replay the recorded SFT inputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import uuid

import v5_hub as hub

SCHEMA='rl43d-auditable-dataset-v5.0'
DEFAULT_REPO='TimeLordRaps/ThreeJS-3D-Scenes-Filtered'
BINDING_NAME='dataset_hub_binding.json'
MARKER='rl43d_dataset_binding.json'
MAX_IMAGE_BYTES=32*1024**2
MAX_SHARD_BYTES=64*1024**2
SOURCE_LICENSE=b'''MIT License

Copyright (c) 2026 CCORE

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''


def _sha(value):return hashlib.sha256(value).hexdigest()


def _json(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def _safe_name(value):
    return isinstance(value,str) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}',value)) and value not in {'.','..'}


def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _clean(value):
    value=hub._redact(value)
    if isinstance(value,dict):return {key:_clean(item) for key,item in value.items()}
    if isinstance(value,list):return [_clean(item) for item in value]
    if isinstance(value,str):
        for key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            secret=os.environ.get(key)
            if secret:value=value.replace(secret,'[REDACTED_TOKEN]')
    return value


def _assert_no_credentials(raw):
    data=raw if isinstance(raw,bytes) else str(raw).encode()
    for key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
        secret=os.environ.get(key)
        if secret and secret.encode() in data:
            raise hub.HubPersistenceError('A dataset training/evidence file contains an active credential; publication stopped.')
    if re.search(rb'\bhf_[A-Za-z0-9]{24,}\b',data):
        raise hub.HubPersistenceError('A possible Hugging Face credential appears in dataset content; publication stopped.')


def _client(cfg):
    from huggingface_hub import HfApi, hf_hub_download, get_token
    token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN') or get_token()
    if not token:raise hub.HubPersistenceError('Dataset publication requires the notebook Hugging Face write credential.')
    api=HfApi(token=token);identity=hub._retry(lambda:api.whoami(token=token));owner=identity.get('name')
    repo=cfg.get('hf_dataset_repo_id',DEFAULT_REPO)
    if not isinstance(owner,str) or not _safe_name(owner):raise hub.HubPersistenceError('Could not verify the authenticated dataset owner.')
    if cfg.get('hf_owner') and str(cfg['hf_owner']).lower()!=owner.lower():raise hub.HubPersistenceError('Authenticated dataset owner differs from the configured owner.')
    if not isinstance(repo,str) or repo.count('/')!=1 or repo.split('/')[0].lower()!=owner.lower() or not _safe_name(repo.split('/')[1]):
        raise hub.HubPersistenceError('The explicitly configured dataset destination must be in the authenticated owner namespace.')
    def download(**kwargs):return hf_hub_download(token=token,**kwargs)
    return api,download,owner,repo


def _marker(owner,repo):return {'schema':SCHEMA,'owner':owner,'repo_id':repo,'purpose':'auditable-threejs-quality-selected-sft'}


def _remote(api,download,repo,owner,*,create=False):
    created=False
    try:info=hub._retry(lambda:api.repo_info(repo_id=repo,repo_type='dataset',files_metadata=True))
    except Exception as exc:
        if not create or not hub._is_not_found(exc):raise
        hub._retry(lambda:api.create_repo(repo_id=repo,repo_type='dataset',private=True,exist_ok=True))
        created=True;info=hub._retry(lambda:api.repo_info(repo_id=repo,repo_type='dataset',files_metadata=True))
    private=hub._field(info,'private')
    if type(private) is not bool or (created and not private):raise hub.HubPersistenceError('Dataset visibility could not be verified.')
    files={hub._field(item,'rfilename'):item for item in (hub._field(info,'siblings') or [])}
    if MARKER in files:
        value,_=hub._read_remote_json(download,repo,MARKER,hub._field(info,'sha'),files[MARKER],limit=1024**2,repo_type='dataset')
        if value!=_marker(owner,repo):raise hub.HubPersistenceError('Dataset destination has an incompatible ownership/purpose marker.')
    elif not create:raise hub.HubPersistenceError('Dataset destination is missing its verified publication marker.')
    return info,private,created


def preflight_dataset(cfg,out):
    """Create privately if absent; preserve existing visibility; verify real write/readback."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    api,download,owner,repo=_client(cfg)
    info,private,created=_remote(api,download,repo,owner,create=True)
    run_id=str(cfg.get('run_id','preflight'))
    if not _safe_name(run_id):raise hub.HubPersistenceError('Invalid dataset experiment identifier.')
    probe_name='experiments/'+run_id+'/preflight_probe.json'
    probe={'schema':SCHEMA,'run_id':run_id,'nonce':uuid.uuid4().hex,'purpose':'required_dataset_write_readback'}
    with tempfile.TemporaryDirectory(prefix='dataset_preflight_',dir=out) as temporary:
        folder=Path(temporary);_write(folder/MARKER,_marker(owner,repo));_write(folder/probe_name,probe)
        expected=hub._inventory(folder)
        revision=hub._upload_verified(api,download,repo,folder,expected,message='Verify dataset publication access',
            previous_info=info,repo_type='dataset',require_private=private,delete_names=())
    checked=hub._retry(lambda:api.repo_info(repo_id=repo,repo_type='dataset',revision=revision,files_metadata=True))
    files={hub._field(item,'rfilename'):item for item in (hub._field(checked,'siblings') or [])}
    observed,evidence=hub._read_remote_json(download,repo,probe_name,revision,files[probe_name],limit=1024**2,repo_type='dataset')
    if observed!=probe or hub._field(checked,'private')!=private:raise hub.HubPersistenceError('Dataset write/readback or visibility verification failed.')
    binding={'schema':SCHEMA,'status':'DATASET_PREFLIGHT_VERIFIED','verified':True,'owner':owner,'repo_id':repo,
        'repo_url':'https://huggingface.co/datasets/'+repo,'commit_sha':revision,'observed_private':private,
        'created_private':created,'existing_public_preserved':not private,'visibility_mutated':False,'readback':evidence}
    _write(out/BINDING_NAME,binding)
    print('[dataset] DATASET_PREFLIGHT_VERIFIED '+repo+' @ '+revision,flush=True)
    return binding


class _Reader:
    def __init__(self,out,store):
        self.out=Path(out).resolve();self.index=store.state.get('files',{});self.used={};self.omitted=[]
    def path(self,value,required=True):
        from v5_storage import _owned_path,sha256
        path=Path(value)
        if path.is_absolute():
            try:name=path.relative_to(self.out).as_posix()
            except ValueError as exc:raise RuntimeError('Dataset evidence path escapes the campaign output.') from exc
        else:name=path.as_posix()
        item=self.index.get(name)
        if item is None:
            if required:raise RuntimeError('Required dataset evidence is absent from verified campaign state: '+name)
            if (self.out/name).exists():self.omitted.append({'path':name,'reason':'not_in_verified_campaign_state'})
            return None
        target=_owned_path(self.out,name)
        if not target.is_file() or isinstance(item.get('size'),bool) or target.stat().st_size!=item.get('size') or sha256(target)!=item.get('sha256'):
            raise RuntimeError('Dataset evidence checksum mismatch: '+name)
        self.used[name]={'size':item['size'],'sha256':item['sha256']};return target
    def raw(self,value,required=True):
        path=self.path(value,required)
        if path is None:return None
        raw=path.read_bytes();_assert_no_credentials(raw);return raw
    def json(self,value,default=None,required=True):
        raw=self.raw(value,required);return json.loads(raw) if raw is not None else copy.deepcopy(default)
    def text(self,value,required=True):
        raw=self.raw(value,required);return raw.decode('utf-8') if raw is not None else None


def _judge(reader,path):
    if not path:return None
    value=reader.json(path);value=copy.deepcopy(value);raw=[]
    for attempt in value.get('attempts',[]):
        if attempt.get('raw_path'):
            text=reader.text(attempt['raw_path']);raw.append({'text':text,'sha256':_sha(text.encode()),'attempt':_clean(attempt)})
    value['exported_raw_generations']=raw
    return value


def _quality(score):
    from v5_data import quality_payload
    try:return quality_payload(score)['quality_100']
    except (ValueError,TypeError,KeyError):return None


def _training(reader,store):
    admission=reader.json('training_resume/data_admission.json',None,required=False)
    report=reader.json('training_resume/training_report.json',None,required=False)
    state=copy.deepcopy(store.state.get('training',{}))
    if not state and isinstance(report,dict):state=copy.deepcopy(report.get('training',{}))
    log=reader.text('training_resume/steps.jsonl',required=False);steps=defaultdict(list);attempted=set();events=[]
    if log is not None:
        for line in log.splitlines():
            if not line.strip():continue
            event=json.loads(line);events.append(event)
            attempted.update(event.get('task_ids',[]))
            for oom in event.get('oom_events',[]):attempted.update(oom.get('window_task_ids',oom.get('attempt_task_ids',[])))
            if event.get('updated') is True:
                step=event.get('global_step')
                if isinstance(step,bool) or not isinstance(step,int) or step<1:raise RuntimeError('Invalid successful optimizer-step metadata.')
                for ident in event.get('task_ids',[]):steps[ident].append(step)
    admitted={row['task_id'] for row in (admission or {}).get('sequence_tokens',[]) if isinstance(row,dict) and 'task_id' in row}
    admission_known=isinstance(admission,dict) and isinstance(admission.get('sequence_tokens'),list)
    selected=state.get('selected_step',state.get('best_step'))
    selected=selected if isinstance(selected,int) and not isinstance(selected,bool) and selected>0 else None
    seen=set(state.get('unique_example_ids_seen',[]))|set(steps)
    quarantined=set(state.get('quarantined_ids',[]))
    def flags(ident):
        successful=sorted(set(steps.get(ident,[])))
        return {'training_token_admitted':ident in admitted if admission_known else None,
            'training_attempted':ident in attempted if log is not None else None,
            'training_used_in_any_update':ident in seen if state else None,
            'training_oom_quarantined':ident in quarantined if state else None,
            'successful_update_steps':successful if log is not None else None,
            'selected_checkpoint_seen':any(step<=selected for step in successful) if selected is not None and log is not None else None}
    metadata={'status':state.get('status','not_started'),'initial_curated_count':None,
        'token_admitted_count':len(admitted) if admission_known else None,'used_in_any_update_count':len(seen) if state else None,
        'oom_quarantined_count':len(quarantined) if state else None,'selected_step':selected,
        'selected_checkpoint_seen_count':sum(any(step<=selected for step in values) for values in steps.values()) if selected is not None and log is not None else None,
        'step_log_available':log is not None,'observed_step_events':len(events),'state':_clean(state),
        'interpretation':'All successful-update exposure and selected-checkpoint-prefix exposure are separate; null means not observed.'}
    return flags,metadata


def _features():
    from datasets import Features,Value,Image,List
    strings=('id','source_id','source_split','partition','title','domain','component_id','target_kind','reasoning_kind',
        'prompt_text','target_response','reasoning_content','reference_html','source_reasoning_content','source_response',
        'source_dataset_id','source_revision','reference_sha256','provenance_json')
    train={name:Value('string') for name in strings}
    train.update(level=Value('int32'),voxel=Value('bool'),sequence_tokens=Value('int64'),
        messages=List({'role':Value('string'),'content':Value('string'),'reasoning_content':Value('string')}),
        is_fixed_dev_loss=Value('bool'),is_fixed_visual_panel=Value('bool'),preview_quality_100=Value('float64'),
        fresh_quality_100=Value('float64'),quality_accepted=Value('bool'),training_token_admitted=Value('bool'),
        training_attempted=Value('bool'),training_used_in_any_update=Value('bool'),training_oom_quarantined=Value('bool'),
        selected_checkpoint_seen=Value('bool'),successful_update_steps=List(Value('int64')))
    audit={name:Value('string') for name in ('id','source_id','source_split','task_id','partition','component_id',
        'quarantine_reason','selection_status','accepted_target_id','preview_status','fresh_status',
        'source_row_json','normalized_task_json','preview_judge_json','fresh_judge_json','teacher_repair_json',
        'reference_record_json','training_exposure_json','judge_model_id','judge_revision')}
    audit.update(preview_quality_100=Value('float64'),fresh_quality_100=Value('float64'),
        preview_recorded=Value('bool'),fresh_reference_attempted=Value('bool'),unknown_imputed_as_zero=Value('bool'))
    visual={name:Value('string') for name in ('id','source_id','source_split','source_task_id','target_id','evidence_kind',
        'original_path','source_encoded_sha256','png_sha256','render_status','metadata_json')}
    visual.update(frame_index=Value('int32'),attempt_index=Value('int32'),image=Image(),transcoded_to_png=Value('bool'))
    return Features(train),Features(audit),Features(visual)


def _parquet(rows,features,folder,stem):
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);schema=features.arrow_schema
    paths=[];writer=None;batch=[];batch_bytes=0;shard_bytes=0;shard_rows=0;total=0
    def flush():
        nonlocal writer,batch,batch_bytes,shard_bytes,shard_rows,total
        if not batch:return
        if writer is None:
            path=folder/(stem+'-'+str(len(paths)).zfill(5)+'.parquet');paths.append(path)
            writer=pq.ParquetWriter(path,schema,compression='zstd');shard_bytes=0;shard_rows=0
        writer.write_table(pa.Table.from_pylist(batch,schema=schema),row_group_size=len(batch))
        total+=len(batch);shard_rows+=len(batch);shard_bytes+=batch_bytes;batch=[];batch_bytes=0
        if shard_bytes>=MAX_SHARD_BYTES or shard_rows>=512:writer.close();writer=None
    try:
        for row in rows:
            estimate=sum(len(value) if isinstance(value,(str,bytes)) else len(_json(value)) for value in row.values() if value is not None and not isinstance(value,dict))
            image=row.get('image')
            if isinstance(image,dict):estimate+=len(image.get('bytes') or b'')
            batch.append(row);batch_bytes+=estimate
            if len(batch)>=32 or batch_bytes>=8*1024**2:flush()
        flush()
        if not paths:
            path=folder/(stem+'-00000.parquet');pq.write_table(pa.Table.from_pylist([],schema=schema),path,compression='zstd');paths.append(path)
    finally:
        if writer is not None:writer.close()
    return paths,total


def _requirements(cfg):
    from v5_config import PACKAGES
    result=[];unresolved=[]
    for package in cfg.get('dataset_release_requirements',PACKAGES):
        if '==' in package:result.append(package);continue
        try:result.append(package+'=='+importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:result.append(package);unresolved.append(package)
    return result,unresolved


def _runtime_versions(cfg):
    """Observe installed versions without importing another GPU model stack."""
    import platform
    packages={}
    for distribution in importlib.metadata.distributions():
        name=distribution.metadata.get('Name')
        if name:packages[name]=distribution.version
    torch=sys.modules.get('torch');cuda=getattr(getattr(torch,'version',None),'cuda',None)
    return {'python':sys.version,'python_implementation':platform.python_implementation(),
        'platform':platform.platform(),'torch':getattr(torch,'__version__',packages.get('torch')),
        'torch_cuda_build':cuda,'cuda_runtime_observed':torch is not None,
        'resolved_packages':dict(sorted(packages.items(),key=lambda item:item[0].lower())),
        'configured_resolved_packages':_clean(cfg.get('resolved_packages')),
        'hardware':_clean(cfg.get('hardware')),
        'interpretation':'Installed distribution versions, Python and observed Torch CUDA build; no claim that another GPU produces identical weights.'}


def _public_evidence(reader,folder):
    """Copy bounded, verified non-model experiment evidence with an exact path map."""
    allowed={'.json','.jsonl','.txt','.log','.html','.png','.jpg','.jpeg','.webp','.csv'}
    mapping={};omitted=[];total=0;root=Path(folder)/'experiment_evidence'
    for name in sorted(reader.index):
        if not name.startswith(('evaluation/','generations/','calibration/')):continue
        suffix=Path(name).suffix.lower()
        if suffix not in allowed:
            omitted.append({'path':name,'reason':'not_an_allowed_public_evidence_type'});continue
        source=reader.path(name);size=source.stat().st_size
        limit=MAX_IMAGE_BYTES if suffix in {'.png','.jpg','.jpeg','.webp'} else 64*1024**2
        if size>limit or total+size>2*1024**3:
            raise RuntimeError('Verified experiment evidence exceeds the bounded public export budget: '+name)
        raw=source.read_bytes();_assert_no_credentials(raw)
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw);total+=size
        mapping[name]={'published_path':target.relative_to(folder).as_posix(),'size':size,'sha256':_sha(raw),
            'evidence_type':'image' if suffix in {'.png','.jpg','.jpeg','.webp'} else 'scene' if suffix=='.html' else 'structured_metadata' if suffix in {'.json','.jsonl'} else 'raw_text'}
    value={'original_output_root':str(reader.out),'files':mapping,'file_count':len(mapping),'total_bytes':total,
        'omitted':omitted,'path_resolution':'Remove original_output_root from an absolute evidence path, then look up that relative path in files; published_path is relative to this snapshot.',
        'verified_state_only':True,'model_weights_included':False,'optimizer_tensors_included':False}
    _write(folder/'experiment_evidence_index.json',value)
    return value


def _snapshot(cfg,out,store,folder,final):
    from v5_data import build_training_messages,assert_disjoint,accept_quality,accept_repair
    out=Path(out).resolve();folder=Path(folder);reader=_Reader(out,store)
    tasks=reader.json('data/tasks.json');accepted=reader.json('curation/accepted_train.json')
    dev_loss=reader.json('data/dev_loss_rows.json');benchmark=reader.json('data/benchmark_tasks.json')
    preview=reader.json('curation/preview_index.json');references=reader.json('curation/reference_index.json')
    source_rows=reader.json('data/source_rows_index.json')
    if not all(isinstance(value,list) for value in (tasks,accepted,dev_loss,benchmark,source_rows)) or not accepted:
        raise RuntimeError('Dataset release requires complete prepared rows and a nonempty curated training corpus.')
    if len(accepted)<int(cfg.get('minimum_train_examples',1)):
        raise RuntimeError('Dataset release has fewer accepted rows than the configured training minimum.')
    expected=int(cfg.get('expected_source_rows',4146))
    if len(tasks)!=expected or len(source_rows)!=expected:raise RuntimeError('Dataset release must account for every expected source row.')
    key=lambda task:str(task['source_split'])+':'+str(task['source_id'])
    by_source={key(task):task for task in tasks};raw_index={key(task):task for task in source_rows}
    if len(by_source)!=len(tasks) or set(by_source)!=set(raw_index) or set(preview)!=set(by_source):
        raise RuntimeError('Source rows, screening records and audit identities do not have complete one-to-one coverage.')
    pools={'train':accepted,'dev':[task for task in tasks if task.get('partition')=='dev'],
           'test':[task for task in tasks if task.get('partition')=='test']}
    if not pools['dev'] or not pools['test']:raise RuntimeError('Both independent official-validation partitions are required.')
    assert_disjoint(pools)
    loss_ids={task['task_id'] for task in dev_loss};visual_ids={task['task_id'] for task in benchmark}
    if not loss_ids<={task['task_id'] for task in pools['dev']} or not visual_ids<={task['task_id'] for task in pools['dev']+pools['test']}:
        raise RuntimeError('Preregistered evaluation IDs do not match the preserved held-out partitions.')
    flags,training=_training(reader,store);training['initial_curated_count']=len(accepted)
    accepted_by_source={key(task):task for task in accepted}
    if len(accepted_by_source)!=len(accepted) or any(key(task) not in by_source for task in accepted):raise RuntimeError('Accepted training provenance is duplicated or missing.')
    judgments={};records={};visual=[];stats=Counter()
    def visual_image(path,task,target,kind,index=0,attempt=0,status=None,metadata=None):
        if not path:return
        verified=reader.path(path);visual.append({'path':str(verified),'source_id':task['source_id'],
            'source_split':task['source_split'],'source_task_id':task['task_id'],'target_id':target,
            'evidence_kind':kind,'frame_index':index,'attempt_index':attempt,'render_status':status,'metadata':metadata or {}})
    def render_images(render,task,target,kind):
        for attempt,item in enumerate(render.get('attempts') or [render]):
            if item.get('html_path'):reader.path(item['html_path'])
            for index,path in enumerate(item.get('frame_paths',[])):
                visual_image(path,task,target,kind,index,attempt,item.get('status'),
                    {'view_actions':item.get('view_actions',[]),'renderer_fingerprint':item.get('renderer_fingerprint'),
                     'camera_views_guaranteed_distinct':False})
    for task in tasks:
        ident=key(task);entry=preview[ident];score=_judge(reader,entry.get('judge_path'));judgments[ident]={'preview':score}
        if task.get('preview_path'):visual_image(task['preview_path'],task,task['task_id'],'published_preview',metadata=task.get('preview_provenance'))
        # Exact duplicates can share a task_id. Only the eligible representative
        # was freshly executed; quarantined aliases must not inherit its attempt.
        item=references.get(task['task_id']) if task.get('partition')=='train' and task.get('is_training_eligible') else None
        if item:
            record=reader.json(item['record_path']);records[ident]=record
            original=_judge(reader,record.get('judge_path'));judgments[ident]['fresh']=original
            render_images(record['render'],task,task['task_id'],'fresh_original_reference')
            if record.get('repair'):
                repair=record['repair'];proposal=reader.json(repair['proposal_path']);repair['exported_proposal']=proposal
                if proposal.get('raw_path'):repair['exported_raw_teacher_response']=reader.text(proposal['raw_path'])
                if repair.get('judge_path'):judgments[ident]['repair']=_judge(reader,repair['judge_path'])
                if repair.get('render'):
                    target=record.get('accepted_target_id') or task['task_id']+'_proposal_'+str(proposal.get('proposed_html_sha256','unknown'))[:12]
                    render_images(repair['render'],task,target,'fresh_teacher_proposal')
    for task in accepted:
        original=by_source[key(task)];record=records.get(key(task));repair=bool(task.get('repair_lineage'))
        if task.get('partition')!='train' or task.get('source_split')!='train' or not task.get('is_training_eligible'):
            raise RuntimeError('Held-out or quarantined source entered the published training split.')
        if not record or record.get('accepted_target_id')!=task['task_id']:raise RuntimeError('Accepted training target has no matching fresh-reference receipt.')
        selected=record.get('repair') if repair else record
        score=judgments[key(task)].get('repair' if repair else 'fresh');render=selected.get('render',{})
        decision=accept_quality(score,render,cfg)
        if not decision['accepted']:raise RuntimeError('Published training target fails the unchanged fresh execution/quality gates.')
        if not render.get('frame_paths') or reader.text(render['html_path'])!=task['reference_html']:
            raise RuntimeError('Accepted target differs from the freshly executed HTML evidence.')
        if task.get('messages')!=build_training_messages(task):raise RuntimeError('Published canonical messages differ from the accepted training task.')
        if repair:
            lineage=task['repair_lineage'];teacher=lineage.get('teacher_identity') or {}
            if task.get('reasoning_content') or lineage.get('old_reasoning_reused_for_supervision') is not False:
                raise RuntimeError('Changed teacher HTML must not inherit the old reasoning trace.')
            if lineage.get('original_task_id')!=original['task_id'] or teacher.get('model_id')!=cfg['judge_model_id'] or teacher.get('revision')!=cfg['judge_revision']:
                raise RuntimeError('Teacher repair provenance does not match its original source and frozen teacher.')
            checked=accept_repair(original,task['target_response'],score,render,cfg,old_score=judgments[key(task)].get('fresh'),teacher_identity=teacher)
            if not checked['accepted'] or checked['task']['task_id']!=task['task_id']:raise RuntimeError('Published teacher repair fails its absolute/improvement gate.')
        elif task['reference_html']!=original['reference_html'] or task['reasoning_content']!=original['reasoning_content']:
            raise RuntimeError('An unrepaired training target changed from the normalized original source.')
    sft_features,audit_features,image_features=_features()
    def sft_rows(rows):
        for task in rows:
            ident=key(task);is_train=task.get('partition')=='train';repair=bool(task.get('repair_lineage'))
            messages=build_training_messages(task)
            row={name:task.get(name) for name in ('source_id','source_split','partition','title','domain','component_id','target_kind','reasoning_kind',
                'prompt_text','target_response','reasoning_content','reference_html','source_reasoning_content','source_response','level','voxel','sequence_tokens')}
            row.update(id=task['task_id'],messages=[{'role':m['role'],'content':m['content'],'reasoning_content':m.get('reasoning_content')} for m in messages],
                source_dataset_id=cfg['dataset_id'],source_revision=cfg['dataset_revision'],reference_sha256=_sha(task['reference_html'].encode()),
                is_fixed_dev_loss=task['task_id'] in loss_ids,is_fixed_visual_panel=task['task_id'] in visual_ids,
                preview_quality_100=_quality(judgments[ident].get('preview')),
                fresh_quality_100=_quality(judgments[ident].get('repair' if repair else 'fresh')) if is_train else None,
                quality_accepted=True if is_train else None,
                provenance_json=_json(_clean({k:task.get(k) for k in ('provenance','repair_lineage','quality_admission','length_admission','source_preview_provenance','preview_provenance')})),
                **flags(task['task_id']))
            yield row
    configs={};split_counts={}
    for name,rows in (('train',accepted),('validation',pools['dev']),('test',pools['test'])):
        paths,count=_parquet(sft_rows(rows),sft_features,folder/'sft'/name,name);configs.setdefault('sft',{})[name]=paths;split_counts[name]=count
        print('[dataset] Exported sft/'+name+': '+str(count)+' complete rows in '+str(len(paths))+' shard(s).',flush=True)
    def audit_rows():
        for task in tasks:
            ident=key(task);selected=accepted_by_source.get(ident);scores=judgments[ident];record=records.get(ident)
            preview_status=preview[ident].get('decision',{}).get('status','unknown')
            fresh_status=record.get('decision',{}).get('status') if record else None
            if task.get('partition')=='quarantine':selection='quarantined'
            elif task.get('partition') in {'dev','test'}:selection='held_out'
            elif selected:selection='accepted_repair' if selected.get('repair_lineage') else 'accepted_original'
            elif record:selection='fresh_'+str(fresh_status or 'unknown')
            elif preview_status=='rejected':selection='rejected_preview_only'
            elif preview_status=='unknown':selection='unknown_preview_only'
            else:selection='not_freshly_evaluated'
            stats[selection]+=1;stats['preview_records']+=1
            if _quality(scores.get('preview')) is not None:stats['valid_preview_judgments']+=1
            if record:stats['fresh_original_references_attempted']+=1
            if record and record.get('repair'):stats['teacher_proposals_recorded']+=1
            yield {'id':ident,'source_id':task['source_id'],'source_split':task['source_split'],'task_id':task['task_id'],
                'partition':task.get('partition'),'component_id':task.get('component_id'),'quarantine_reason':task.get('quarantine_reason'),
                'selection_status':selection,'accepted_target_id':selected['task_id'] if selected else None,
                'preview_status':preview_status,'fresh_status':fresh_status,'preview_recorded':True,'fresh_reference_attempted':bool(record),
                'preview_quality_100':_quality(scores.get('preview')),'fresh_quality_100':_quality(scores.get('fresh')),
                'unknown_imputed_as_zero':False,'source_row_json':reader.text(raw_index[ident]['path']),
                'normalized_task_json':_json(task),'preview_judge_json':_json(_clean(scores.get('preview'))),
                'fresh_judge_json':_json(_clean(scores.get('fresh'))),
                'teacher_repair_json':_json(_clean({'record':record.get('repair'),'judge':scores.get('repair')})) if record and record.get('repair') else None,
                'reference_record_json':_json(_clean(record)) if record else None,
                'training_exposure_json':_json(flags(selected['task_id'])) if selected else None,
                'judge_model_id':cfg['judge_model_id'],'judge_revision':cfg['judge_revision']}
    paths,count=_parquet(audit_rows(),audit_features,folder/'audit','audit');configs['audit']={'train':paths}
    if count!=expected:raise RuntimeError('Audit publication lost source rows.')
    print('[dataset] Exported audit: '+str(count)+' source rows in '+str(len(paths))+' shard(s).',flush=True)
    def image_rows():
        from PIL import Image
        for number,item in enumerate(visual):
            path=reader.path(item['path']);raw=path.read_bytes()
            if not raw or len(raw)>MAX_IMAGE_BYTES:raise RuntimeError('Visual evidence exceeds its image-byte bound.')
            with Image.open(io.BytesIO(raw)) as image:
                if image.width*image.height>50_000_000:raise RuntimeError('Visual evidence exceeds its pixel bound.')
                transcode=image.format!='PNG'
                if transcode:
                    buffer=io.BytesIO();image.convert('RGB').save(buffer,format='PNG');png=buffer.getvalue()
                else:image.verify();png=raw
            yield {'id':'image_'+str(number).zfill(6),**{key:item.get(key) for key in ('source_id','source_split','source_task_id','target_id','evidence_kind','frame_index','attempt_index','render_status')},
                'original_path':str(path.relative_to(out)),'source_encoded_sha256':_sha(raw),'png_sha256':_sha(png),
                'transcoded_to_png':transcode,'image':{'bytes':png,'path':None},'metadata_json':_json(_clean(item['metadata']))}
    paths,image_count=_parquet(image_rows(),image_features,folder/'visual_evidence','images');configs['visual_evidence']={'train':paths}
    print('[dataset] Exported visual_evidence: '+str(image_count)+' images in '+str(len(paths))+' shard(s).',flush=True)
    # Exact original arrays, not a reconstructed projection, are used for replay.
    replay_files={}
    for source,name in (('curation/accepted_train.json','accepted_train'),('data/dev_loss_rows.json','dev_loss_rows'),
                        ('data/benchmark_tasks.json','benchmark_tasks'),('data/tasks.json','source_tasks')):
        raw=reader.raw(source);target=folder/'replay'/(name+'.json.gz');target.parent.mkdir(exist_ok=True)
        target.write_bytes(gzip.compress(raw,mtime=0));replay_files[name]={'path':target.relative_to(folder).as_posix(),'uncompressed_sha256':_sha(raw)}
    metadata_names=('data/source_manifest.json','data/prepare_report.json','data/fixed_panels.json','data/duplicate_components.json',
        'data/quarantine.json','curation/curation_report.json','curation/candidates.json','training_resume/data_admission.json',
        'training_resume/metadata.json','training_resume/training_report.json','training_resume/training_failure.json',
        'training_resume/steps.jsonl','evaluation/evaluation_report.json','evaluation/evaluation_index.json')
    for name in metadata_names:
        raw=reader.raw(name,required=False)
        if raw is not None:
            target=folder/'metadata'/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(_clean(json.loads(raw)),ensure_ascii=False,indent=2)+'\n' if name.endswith('.json') else str(_clean(raw.decode())),encoding='utf-8')
    public_evidence=_public_evidence(reader,folder)
    runtime=_runtime_versions(cfg);_write(folder/'runtime_versions.json',runtime)
    (folder/'resolved_packages.txt').write_text('\n'.join(name+'=='+version for name,version in runtime['resolved_packages'].items())+'\n')
    _write(folder/'configuration.json',_clean(cfg));_write(folder/'training_exposure.json',training)
    sources=cfg.get('source_hashes') or {}
    if not sources or any(not _safe_name(name) or not name.endswith('.py') for name in sources):raise RuntimeError('Complete pinned harness source hashes are required for dataset replay.')
    for name,expected_hash in sources.items():
        source=out/'embedded_sources'/name
        if source.is_symlink() or not source.is_file() or _sha(source.read_bytes())!=expected_hash:raise RuntimeError('Dataset replay source checksum mismatch: '+name)
        target=folder/'sources'/name;target.parent.mkdir(exist_ok=True);shutil.copyfile(source,target)
    required_sources={'v5_student.py','v5_storage.py','v5_hub.py','v5_generation.py','v4_training.py'}
    if not required_sources<=set(sources):raise RuntimeError('Dataset replay is missing required SFT/harness modules.')
    requirements,unresolved=_requirements(cfg);(folder/'requirements.txt').write_text('\n'.join(requirements)+'\n')
    last_session_id=store.state.get('last_session_id')
    session_status=store.state.get('last_session_status') if last_session_id is None or last_session_id==cfg.get('session_id') else None
    experiment_status=session_status or ('training_and_evaluation_completed' if store.state.get('phase_statuses',{}).get('evaluate')=='completed' else training['status'])
    metadata={'schema':SCHEMA,'run_id':cfg['run_id'],'campaign_hash':cfg['campaign_hash'],'final_requested':bool(final),
        'snapshot_semantics':'Updated observed evidence; final_requested does not imply experiment completion.',
        'experiment_status':experiment_status,
        'phase_statuses':copy.deepcopy(store.state.get('phase_statuses',{})),
        'source':{'dataset_id':cfg['dataset_id'],'revision':cfg['dataset_revision'],'license':'mit','source_rows':expected},
        'judge':{'model_id':cfg['judge_model_id'],'revision':cfg['judge_revision'],'precision':cfg.get('judge_precision'),
                 'fingerprint':store.state.get('curation',{}).get('preview',{}).get('judge_fingerprint') or store.state.get('judge',{}).get('fingerprint'),'also_used_as_bounded_repair_teacher':True},
        'splits':split_counts,'audit_counts':dict(stats),'visual_evidence_rows':image_count,'training_exposure':training,
        'replay_files':replay_files,'source_hashes':sources,'requirements':requirements,'unresolved_requirement_versions':unresolved,
        'hardware':_clean(cfg.get('hardware')),'seed':cfg.get('seed'),'context_ceiling':cfg.get('max_seq_length'),
        'runtime_versions':runtime,'public_experiment_evidence':{'index_path':'experiment_evidence_index.json',
            'file_count':public_evidence['file_count'],'total_bytes':public_evidence['total_bytes'],'omitted':public_evidence['omitted']},
        'original_teacher_attribution':'See the pinned ccore/ThreeJS-3D-Scenes source dataset; original reasoning is retained unchanged in archival fields.',
        'quality_gates':{key:cfg.get(key) for key in ('minimum_data_quality','minimum_data_adherence','minimum_judge_confidence','repair_minimum_improvement')},
        'verified_input_files':reader.used,'omitted_unverified_local_files':reader.omitted,
        'model_weights_included':False,'optimizer_tensors_included':False,'unknowns_imputed_as_zero':False,
        'selected_checkpoint_exposure_is_step_prefix':True,'private_cache_required_for_replay':False}
    return metadata,configs


REPRODUCE_SCRIPT=r'''#!/usr/bin/env python3
"""Replay published SFT inputs in your own private Hub repository; no rejudging."""
import argparse,gzip,hashlib,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
DATASET=__DATASET__
MANIFEST=__MANIFEST__
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--revision',required=True);p.add_argument('--output',default='./reproduced_sft')
 p.add_argument('--hours',type=float,default=21);p.add_argument('--skip-install',action='store_true');p.add_argument('--worker',action='store_true');args=p.parse_args()
 if not re.fullmatch(r'[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?',args.revision):raise RuntimeError('An immutable dataset commit SHA is required.')
 try:from huggingface_hub import HfApi,hf_hub_download,get_token
 except ImportError:
  subprocess.check_call([sys.executable,'-m','pip','install','huggingface_hub==1.33.0'])
  from huggingface_hub import HfApi,hf_hub_download,get_token
 token=os.environ.get('HF_TOKEN') or get_token()
 if not token:
  import getpass
  token=getpass.getpass('Hugging Face write token for your OWN private reproduction repository: ').strip()
 if not token:raise RuntimeError('A write token is required for durable private reproduction checkpoints.')
 os.environ['HF_TOKEN']=token;api=HfApi(token=token);owner=api.whoami()['name']
 info=api.repo_info(repo_id=DATASET,repo_type='dataset',revision=args.revision,files_metadata=True)
 if info.sha.lower()!=args.revision.lower():raise RuntimeError('Dataset commit identity mismatch.')
 entries={item.rfilename:item for item in info.siblings};entry=entries[MANIFEST]
 manifest_file=Path(hf_hub_download(DATASET,MANIFEST,repo_type='dataset',revision=args.revision,token=token,force_download=True));raw=manifest_file.read_bytes()
 if len(raw)!=entry.size or len(raw)>32*1024**2:raise RuntimeError('Invalid dataset manifest size.')
 lfs=getattr(entry,'lfs',None)
 if lfs:
  wanted=lfs.get('sha256') if isinstance(lfs,dict) else lfs.sha256;actual=hashlib.sha256(raw).hexdigest()
 else:
  wanted=entry.blob_id;body=('blob '+str(len(raw))+'\0').encode()+raw;actual=(hashlib.sha1(body) if len(wanted)==40 else hashlib.sha256(body)).hexdigest()
 if actual!=wanted:raise RuntimeError('Dataset manifest content verification failed.')
 manifest=json.loads(raw);prefix=MANIFEST.rsplit('/',1)[0]
 identity=hashlib.sha256(json.dumps({'dataset':DATASET,'revision':args.revision,'manifest_sha256':hashlib.sha256(raw).hexdigest(),'owner':owner},sort_keys=True).encode()).hexdigest()
 run_id='replay_'+identity[:16];out=(Path(args.output)/run_id).resolve();bundle=out/'published_inputs';bundle.mkdir(parents=True,exist_ok=True)
 required=['configuration.json','requirements.txt']+[item['path'] for item in manifest['replay_files'].values()]+['sources/'+name for name in manifest['source_hashes']]
 for name in required:
  if name.startswith('/') or '\\' in name or any(part in ('','.','..') for part in name.split('/')):raise RuntimeError('Unsafe published file path.')
  expected=manifest['files'][name];source=Path(hf_hub_download(DATASET,prefix+'/'+name,repo_type='dataset',revision=args.revision,token=token))
  if source.stat().st_size!=expected['size'] or digest(source)!=expected['sha256']:raise RuntimeError('Published input checksum mismatch: '+name)
  target=bundle/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
 if not args.worker:
  if not args.skip_install:
   subprocess.check_call([sys.executable,'-m','pip','install','--upgrade-strategy','only-if-needed','-r',str(bundle/'requirements.txt')])
   subprocess.check_call([sys.executable,'-m','unsloth_cli','install-kernels','causal_conv1d'])
  command=[sys.executable,str(Path(__file__).resolve()),'--revision',args.revision,'--output',args.output,'--hours',str(args.hours),'--worker','--skip-install']
  raise SystemExit(subprocess.call(command))
 sys.path.insert(0,str(bundle/'sources'))
 from v5_hub import preflight_hub
 from v5_storage import CampaignStore
 from v5_student import run_training
 cfg=json.loads((bundle/'configuration.json').read_text());now=time.time()
 for name in ('hf_cache_repo_id','hf_dataset_repo_id','hf_binding_filename'):cfg.pop(name,None)
 cfg.update(hf_owner=owner,hf_repo_id=owner+'/rl43d-private-sft-replay-'+identity[:16],hf_private=True,
  hf_allow_existing_repo_adoption=False,hf_allow_existing_public=False,campaign_hash=identity,run_id=run_id,
  output_dir=str(out),session_id=run_id+'_'+str(int(now)),session_started_at_unix=now,session_deadline_unix=now+args.hours*3600)
 provenance={'dataset':DATASET,'commit_sha':args.revision,'manifest_path':MANIFEST,'manifest_sha256':hashlib.sha256(raw).hexdigest(),'no_quality_rejudging':True}
 (out/'replay_provenance.json').write_text(json.dumps(provenance,indent=2));(out/'experiment_config.json').write_text(json.dumps(cfg,indent=2))
 arrays={}
 for name,item in manifest['replay_files'].items():
  content=gzip.decompress((bundle/item['path']).read_bytes())
  if hashlib.sha256(content).hexdigest()!=item['uncompressed_sha256']:raise RuntimeError('Exact replay array checksum mismatch: '+name)
  arrays[name]=json.loads(content)
 preflight_hub(cfg,out);store=CampaignStore(cfg,out)
 store.save([out/'replay_provenance.json',out/'experiment_config.json'],{'reproduction':provenance},'verified public dataset replay inputs')
 result=run_training(cfg,out,arrays['accepted_train'],arrays['dev_loss_rows'],store)
 (out/'REPRODUCTION_REPORT.json').write_text(json.dumps(result,indent=2))
 store.save([out/'REPRODUCTION_REPORT.json'],{'reproduction_training_status':result['status']},'reproduction training report')
 print('Reproduction status:',result['status']);print('Your private checkpoints:',cfg['hf_repo_id'])
 if result['status'] not in {'completed','completed_with_quarantines','early_stopped','partial_time_budget'}:raise SystemExit(1)
if __name__=='__main__':main()
'''


def _card(cfg,manifest,configs,prefix,revision=None):
    lines=['---','license: mit','language: [en]','task_categories: [text-generation]','tags: [threejs, code, synthetic, quality-filtering, reproducibility]','configs:']
    for name,splits in configs.items():
        lines+=['  - config_name: '+name]
        if name=='sft':lines+=['    default: true']
        lines+=['    data_files:']
        for split,paths in splits.items():
            lines+=['      - split: '+split,'        path:']
            lines+=['          - '+json.dumps(prefix+'/'+path,ensure_ascii=False) for path in paths]
    lines+=['---','','# ThreeJS 3D Scenes — filtered and auditable','','A versioned quality-selected training corpus with complete source-row decisions, visual evidence, and executable SFT replay inputs.','',
        '## Source and license','',
        'Derived from [ccore/ThreeJS-3D-Scenes](https://huggingface.co/datasets/ccore/ThreeJS-3D-Scenes), pinned at `'+cfg['dataset_revision']+'`. The source dataset is MIT-licensed. Original examples retain their upstream attribution; this derived dataset is distributed under MIT. Teacher revisions are explicitly labelled and linked to their original examples. Model weights retain their own separate licenses.','',
        '## Snapshot','',
        '- Experiment: `'+cfg['run_id']+'`.','- Observed experiment status: `'+str(manifest['experiment_status'])+'`.',
        '- Source rows with audit records: '+str(manifest['source']['source_rows'])+'.',
        '- Fresh original references attempted: '+str(manifest['audit_counts'].get('fresh_original_references_attempted',0))+'.',
        '- Curated training / held-out validation / held-out test: '+str(manifest['splits'])+'.',
        '- Judge and bounded repair teacher: `'+cfg['judge_model_id']+'` at `'+cfg['judge_revision']+'`.','',
        'A screening record for every source row does not mean every source document was freshly rendered. The audit preserves accepted, rejected, unknown, held-out, duplicate/quarantine, and not-freshly-evaluated outcomes separately. Invalid judgments and infrastructure failures have null quality scores, never invented zeroes.','',
        '## Configurations','',
        '- **sft**: complete canonical conversations, original reasoning and code, explicit teacher-repair lineage, source identity, and fixed evaluation-cohort flags. Validation and test are independent partitions of the official validation split and never enter training.',
        '- **audit**: all source rows, normalized targets, original raw row JSON, separate publisher-preview and fresh-render assessments, full raw judge generations, teacher proposals, and actual training exposure.',
        '- **visual_evidence**: one PNG image feature per available publisher preview or captured reference/proposal frame. Original encoded hashes and PNG hashes identify any preview transcoding. Pointer interactions do not guarantee distinct camera viewpoints.','',
        '## Quality and exposure','',
        'The same absolute quality, adherence, confidence and severe-defect gates apply across complexity levels. Complexity labels guide coverage; they are not empirical difficulty measurements. Accepted repairs require a new successful render, a valid score, the fixed absolute thresholds, the configured improvement margin when the old score is valid, and no adherence regression. Changed HTML uses answer-only supervision and never inherits the old reasoning trace.','',
        'Initial curation, complete-sequence token admission, attempted training, successful optimizer updates, and OOM quarantine are separate fields. `training_used_in_any_update` concerns the whole observed run; `selected_checkpoint_seen` uses only successful update steps at or before the selected/best step. A later example can therefore be used during training without contributing to the selected full model. Null exposure fields mean that the corresponding evidence was not yet observed.','',
        '## Reproduce and audit','',
        'The snapshot includes exact gzip-compressed accepted-training, development-loss, benchmark and source-task arrays; all pinned harness sources; configuration; requirements; fixed splits; and available admission, step-order, OOM, training and evaluation metadata. It excludes model weights and optimizer tensors. `runtime_versions.json` and `resolved_packages.txt` record the observed Python, Torch/CUDA build and installed package versions.','',
        'Verified benchmark generations, raw judge responses, render HTML/frames and calibration evidence are copied under `experiment_evidence/` when observed. `experiment_evidence_index.json` maps their original local paths to snapshot-relative paths and content hashes. Initial snapshots may have no benchmark results because training and evaluation have not run yet; later partial/failed snapshots preserve only evidence actually committed to campaign state.','',
        'A fresh A100 80 GB GPU runtime is preferred. The replay script installs the recorded Python requirements and causal-convolution kernels, then starts a fresh worker. It resolves your Hugging Face identity and creates your own private reproduction repository. It does not access the original private cache or repeat quality judging. Original task arrays remain verbatim for corpus fingerprints and canonical-message equality. Exact numerical weights are not guaranteed across GPU hardware, kernels, time budgets, or nondeterministic operations.','',
        'Snapshot manifest: [`'+prefix+'/manifest.json`]('+prefix+'/manifest.json).',
        'Executable replay: [`'+prefix+'/reproduce_sft.py`]('+prefix+'/reproduce_sft.py).','',
        '## Limitations','',
        'The external judge also selects and repairs data, so its evaluation is not independent of the data-selection process. Published previews are historical single images; fresh captures have limited camera/temporal coverage. The full configured context ceiling is 262144 tokens, while admission, attempted and successfully trained lengths are reported separately. An updated final evidence snapshot may describe a partial or failed experiment; it does not imply completed training or a measured quality improvement.']
    if revision:
        lines+=['','## Immutable loading example','','```python','from datasets import load_dataset',
            'data = load_dataset('+repr(cfg['hf_dataset_repo_id'])+', "sft", revision='+repr(revision)+')',
            'audit = load_dataset('+repr(cfg['hf_dataset_repo_id'])+', "audit", revision='+repr(revision)+')','```','',
            'Run the downloaded replay script with `--revision '+revision+'`. This revision pins the manifest, data, evidence and source code together.']
    return '\n'.join(lines)+'\n'


def publish_dataset(cfg,out,store,final=False):
    """Publish an immutable audit/data snapshot, then persist its receipt privately."""
    out=Path(out).resolve();release=out/'dataset_release';release.mkdir(exist_ok=True)
    binding_path=out/BINDING_NAME
    if not binding_path.is_file():raise hub.HubPersistenceError('Dataset preflight must verify write/readback access before publication.')
    binding=json.loads(binding_path.read_text());api,download,owner,repo=_client(cfg)
    if binding.get('verified') is not True or binding.get('repo_id')!=repo or binding.get('owner')!=owner:
        raise hub.HubPersistenceError('Dataset preflight binding does not match the authenticated destination.')
    info,private,_=_remote(api,download,repo,owner)
    run_id=cfg['run_id']
    if not _safe_name(run_id):raise hub.HubPersistenceError('Invalid dataset experiment identifier.')
    with tempfile.TemporaryDirectory(prefix='dataset_export_',dir=release) as temporary:
        staging=Path(temporary);content=staging/'content';content.mkdir()
        (content/'LICENSE').write_bytes(SOURCE_LICENSE);(staging/'LICENSE').write_bytes(SOURCE_LICENSE)
        print('[dataset] Building '+('updated evidence' if final else 'initial curated')+' snapshot from verified campaign files.',flush=True)
        manifest,configs=_snapshot(cfg,out,store,content,final)
        snapshot=('evidence' if final else 'curated')+'-'+_sha(_json(manifest).encode())[:20]
        prefix='experiments/'+run_id+'/'+snapshot
        target=staging/prefix;target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(content),str(target))
        configs={name:{split:[str(Path(prefix)/path.relative_to(content)) for path in paths] for split,paths in splits.items()} for name,splits in configs.items()}
        relative_configs={name:{split:[str(Path(path).relative_to(prefix)) for path in paths] for split,paths in splits.items()} for name,splits in configs.items()}
        script=REPRODUCE_SCRIPT.replace('__DATASET__',repr(repo)).replace('__MANIFEST__',repr(prefix+'/manifest.json'))
        compile(script,'reproduce_sft.py','exec');(target/'reproduce_sft.py').write_text(script,encoding='utf-8');(target/'reproduce_sft.py').chmod(0o755)
        (target/'REPRODUCTION_README.md').write_text('Use reproduce_sft.py --revision IMMUTABLE_DATASET_COMMIT in a fresh GPU environment. The script verifies the manifest and exact published inputs before loading source code. It writes only to your own private repository. See the dataset card for hardware, limitations and field definitions.\n',encoding='utf-8')
        _write(target/'dataset_metadata.json',manifest)
        manifest.update(snapshot_prefix=prefix,configs=relative_configs,files={name:{'size':item['size'],'sha256':item['sha256']} for name,item in hub._inventory(target).items()})
        _write(target/'manifest.json',manifest)
        (staging/'README.md').write_text(_card(cfg,manifest,relative_configs,prefix),encoding='utf-8')
        expected=hub._inventory(staging)
        data_commit=hub._upload_verified(api,download,repo,staging,expected,message='Publish '+snapshot+' auditable dataset snapshot',
            previous_info=info,repo_type='dataset',require_private=private,delete_names=())
        manifest_raw=(target/'manifest.json').read_bytes();manifest_sha=_sha(manifest_raw)
        # A second tiny verified card commit can name the immutable data commit
        # without a self-referential commit-hash requirement in uploaded files.
        card_info,card_private,_=_remote(api,download,repo,owner)
        with tempfile.TemporaryDirectory(prefix='dataset_card_',dir=release) as card_temporary:
            card=Path(card_temporary)
            (card/'README.md').write_text(_card(cfg,manifest,relative_configs,prefix,data_commit),encoding='utf-8')
            _write(card/'latest_release.json',{'schema':SCHEMA,'run_id':run_id,'commit_sha':data_commit,
                'manifest_path':prefix+'/manifest.json','manifest_sha256':manifest_sha,'snapshot_prefix':prefix})
            card_commit=hub._upload_verified(api,download,repo,card,hub._inventory(card),message='Pin latest dataset loading instructions',
                previous_info=card_info,repo_type='dataset',require_private=card_private,delete_names=())
        receipt={'schema':SCHEMA,'status':'DATASET_PUBLICATION_VERIFIED','verified':True,'repo_id':repo,
            'repo_url':'https://huggingface.co/datasets/'+repo,'commit_sha':data_commit,'card_commit_sha':card_commit,
            'manifest_path':prefix+'/manifest.json','manifest_sha256':manifest_sha,'snapshot_prefix':prefix,
            'final_requested':bool(final),'experiment_status':manifest['experiment_status'],'observed_private':card_private,
            'source_rows':manifest['source']['source_rows'],'split_counts':manifest['splits'],'audit_counts':manifest['audit_counts'],
            'training_exposure':{key:value for key,value in manifest['training_exposure'].items() if key!='state'},
            'visual_evidence_rows':manifest['visual_evidence_rows'],'model_weights_included':False,'optimizer_tensors_included':False,
            'private_cache_required_for_replay':False,'verified_at_unix':time.time()}
        _write(release/'export_manifest.json',manifest);_write(release/'dataset_receipt.json',receipt)
    store.save([release/'export_manifest.json',release/'dataset_receipt.json'],{'dataset_publication':receipt},'verified dataset publication receipt')
    print('[dataset] DATASET_PUBLICATION_VERIFIED '+repo+' @ '+data_commit,flush=True)
    return receipt
