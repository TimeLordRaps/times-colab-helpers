"""Matched base/full-release generation in separate GPU worker processes.

The trained policy is the byte-verified standalone published model. No adapter
is attached, disabled, or swapped. Every attempt is committed to the private
campaign cache with the combined base/trained generation index.
"""
from __future__ import annotations
import copy
import gc
from pathlib import Path
import time
import traceback

import v5_student as student
from v5_export import (verified_full_receipt, ensure_full_model_files, _load_full_local, _load_base_native,
                       _assert_full_model, tracked_file)

SCHEMA = 'rl43d-released-model-generation-v5.0'
INDEX = 'generations/generation_index.json'


def _contract(cfg, tasks, receipt):
    profile = student._generation_profile()
    value = {'schema':SCHEMA,'base_model':student.BASE_MODEL,'base_revision':student.BASE_REVISION,
             'release_repo_id':receipt['repo_id'],'release_commit_sha':receipt['commit_sha'],
             'release_files_sha256':student.json_sha256(receipt['files']),
             'precision':'bfloat16','backend':'transformers_native_sdpa','enable_thinking':True,'max_seq_length':262144,
             'linear_attention_backend':'fla-core==0.6.0','native_kernel_dispatch_required':True,
             'max_new_tokens':cfg['generation_max_new_tokens'],'max_seconds':cfg['max_generation_seconds'],
             'sampling':profile.to_dict(),'seed':cfg['seed'],'attempts_per_policy':1,
             'tasks':[{'task_id':student.row_id(t,i),'prompt_sha256':student.json_sha256(student.canonical_messages(t,False)),
                       'source_split':t.get('source_split'),'partition':t.get('partition'),
                       'benchmark_split':t.get('benchmark_split',t.get('partition'))} for i,t in enumerate(tasks)]}
    return value,student.json_sha256(value)


def _jobs(tasks, cfg, request):
    jobs = {}
    for i,task in enumerate(tasks):
        for policy in ('base','trained'):
            ident = student.row_id(task,i)
            key = student.json_sha256({'request':request,'task_id':ident,'checkpoint':policy})
            jobs[key] = {'key':key,'task':task,'task_id':ident,'policy':policy,'seed':cfg['seed']+i}
    return jobs


def _index(items, request):
    return {item['task_id']+'::'+item['checkpoint']:{'result_path':item['path'],'sha256':item['sha256'],
            'request_id':request,'comparable_generation':item['comparable_generation'],'status':item['status'],
            'benchmark_split':item['benchmark_split']} for item in items.values()}


def _restore_jobs(output, store, jobs, request):
    import json
    prior = store.state.get('release_generation',{})
    if prior and (prior.get('schema') != SCHEMA or prior.get('request_id') != request):
        raise RuntimeError('Released-model generation resume contract changed.')
    items = copy.deepcopy(prior.get('jobs',{}))
    if not isinstance(items,dict): raise RuntimeError('Invalid released-model job index.')
    for key,item in items.items():
        expected = jobs.get(key)
        if not isinstance(item,dict) or expected is None or item.get('request_id')!=request or item.get('job_key')!=key:
            raise RuntimeError('Unexpected or altered released-model cached job.')
        if item.get('task_id')!=expected['task_id'] or item.get('checkpoint')!=expected['policy']:
            raise RuntimeError('Cached release job changed task or policy.')
        path = tracked_file(store,output,item.get('path'),expected_sha256=item.get('sha256'))
        record = json.loads(path.read_text(encoding='utf-8'))
        for field in ('request_id','job_key','task_id','checkpoint','status'):
            if record.get(field)!=item.get(field): raise RuntimeError('Cached release generation differs from its persisted job.')
        if record.get('schema')!=SCHEMA or record.get('uses_peft') is not False:
            raise RuntimeError('Cached policy was not produced by this standalone-model collector.')
        if record.get('complete_html') is not item.get('complete_html'):
            raise RuntimeError('Cached release HTML status differs from its job.')
    index_path = tracked_file(store,output,INDEX,required=False)
    if index_path is not None:
        saved = json.loads(index_path.read_text(encoding='utf-8'))
        if saved != _index(items,request):
            raise RuntimeError('Verified release generation index differs from committed jobs.')
    elif items:
        raise RuntimeError('Committed release jobs are missing their verified generation index.')
    return items


def _runtime(cfg,torch,model=None):
    hardware = cfg.get('hardware',{})
    gpu,memory = hardware.get('gpu'),hardware.get('memory_GiB')
    cuda = getattr(torch,'cuda',None)
    if callable(getattr(cuda,'get_device_name',None)): gpu=cuda.get_device_name(0)
    if callable(getattr(cuda,'get_device_properties',None)): memory=round(cuda.get_device_properties(0).total_memory/1024**3,4)
    return {'gpu':gpu,'memory_GiB':memory,'precision':'bfloat16','backend':'transformers_native_sdpa',
            'torch_version':str(getattr(torch,'__version__','unknown')),
            'cuda_version':str(getattr(getattr(torch,'version',None),'cuda','unknown')),
            'native_kernel_evidence':getattr(model,'_rl43d_native_kernel_evidence',None)}


def collect_release_generations(cfg, output, tasks, store, policy):
    if policy not in ('base','trained'): raise ValueError('Release generation policy must be base or trained.')
    cfg=student.resolve_config(cfg); output=Path(output).resolve(); tasks=list(tasks)
    if not tasks or len({student.row_id(t,i) for i,t in enumerate(tasks)})!=len(tasks):
        raise RuntimeError('The preregistered benchmark needs nonempty, unique task IDs.')
    if any(t.get('source_split')!='validation' or t.get('partition') not in ('dev','test') or
           t.get('benchmark_split',t.get('partition'))!=t.get('partition') for t in tasks):
        raise RuntimeError('Release generation requires fixed development/test tasks from the official validation split.')
    receipt=verified_full_receipt(cfg,output,store)
    contract,request=_contract(cfg,tasks,receipt)
    jobs=_jobs(tasks,cfg,request); items=_restore_jobs(output,store,jobs,request)
    own=[job for job in jobs.values() if job['policy']==policy]
    pending=[job for job in own if job['key'] not in items]
    directory=output/'generations'/request[:16]; directory.mkdir(parents=True,exist_ok=True)
    model=processor=tokenizer=torch=generator=None
    gpu_error=False;stopped_for_budget=False
    try:
        if pending and student._time_available(cfg,cfg['max_generation_seconds']):
            if policy=='base':
                model,processor,tokenizer,torch,fast=_load_base_native(cfg)
                model_id,revision=student.BASE_MODEL,student.BASE_REVISION
            else:
                folder,confirmed=ensure_full_model_files(cfg,output,store)
                if confirmed!=receipt: raise RuntimeError('Published release identity changed during collection.')
                model,processor,tokenizer,torch,fast=_load_full_local(cfg,folder)
                model_id,revision=receipt['repo_id'],receipt['commit_sha']
            _assert_full_model(model)
            for parameter in model.parameters(): parameter.requires_grad_(False)
            model.eval()
            from v5_generation import SceneGenerator
            generation_cfg={'model_id':model_id,'checkpoint_id':policy,'max_seq_length':262144,'enable_thinking':True,
                            'max_new_tokens':cfg['generation_max_new_tokens'],'max_generation_seconds':cfg['max_generation_seconds'],
                            'chunk_size':0,'generation_progress':True}
            provenance={'base_revision':student.BASE_REVISION,'model_id':model_id,'model_revision':revision,
                        'policy_label':policy,'uses_peft':False,'release_commit_sha':receipt['commit_sha'],
                        'release_files_sha256':contract['release_files_sha256']}
            generator=SceneGenerator(model,tokenizer,generation_cfg,provenance_provider=lambda:dict(provenance))
            runtime=_runtime(cfg,torch,model)
            for job_number,job in enumerate(pending):
                if not student._time_available(cfg,cfg['max_generation_seconds']): stopped_for_budget=True;break
                task=job['task'];started=time.monotonic()
                print(f"[release generation] starting {policy} {job_number+1}/{len(pending)} pending; task={job['task_id']}; max_new_tokens={cfg['generation_max_new_tokens']}; max_seconds={cfg['max_generation_seconds']}",flush=True)
                try:
                    record=generator.generate(student.canonical_messages(task,False),job['seed'],mode='direct',
                        profile=student._generation_profile(),candidate_id=job['key'][:24],
                        max_new_tokens=cfg['generation_max_new_tokens'],max_seconds=cfg['max_generation_seconds'])
                    status='generated' if record.get('complete_html') else 'incomplete_generation'
                except Exception as exc:
                    oom=student._is_oom(exc);gpu_error=oom or 'cuda' in str(exc).lower()
                    record={'complete_html':False,'html':'','html_code':'','raw_response':'','prompt_ids':[],'completion_ids':[],
                            'error':{'type':type(exc).__name__,'message':student.safe_error(exc),
                                     'traceback':student.safe_error(traceback.format_exc())},
                            'stop_reason':'cuda_oom' if oom else 'cuda_runtime_error' if gpu_error else 'generation_error',
                            'elapsed_seconds':time.monotonic()-started,'requested_max_new_tokens':cfg['generation_max_new_tokens'],
                            'max_generation_seconds':cfg['max_generation_seconds'],'token_ids_available':False,
                            'performance_score':None,'enable_thinking':True}
                    status='generation_error'
                    if gpu_error: student._clear_memory(torch,model)
                record.update(schema=SCHEMA,request_id=request,job_key=job['key'],task_id=job['task_id'],checkpoint=policy,
                    status=status,attempt=1,uses_peft=False,model_id=model_id,model_revision=revision,
                    base_revision=student.BASE_REVISION,full_model_commit_sha=receipt['commit_sha'],
                    full_model_files_sha256=contract['release_files_sha256'],source_split=task.get('source_split'),
                    partition=task.get('partition'),source_id=task.get('source_id'),component_id=task.get('component_id'),
                    benchmark_split=task.get('benchmark_split',task.get('partition')),
                    prompt_sha256=student.json_sha256(student.canonical_messages(task,False)),
                    generation_runtime=runtime,session_id=cfg.get('session_id'))
                path=directory/(job['key']+'.json');student.write_json(path,record)
                item={'request_id':request,'job_key':job['key'],'task_id':job['task_id'],'checkpoint':policy,'status':status,
                      'path':path.relative_to(output).as_posix(),'sha256':student.file_sha256(path),
                      'complete_html':bool(record.get('complete_html')),'completion_tokens':len(record.get('completion_ids',[])),
                      'elapsed_seconds':record['elapsed_seconds'],'benchmark_split':record['benchmark_split'],
                      'model_revision':revision,'uses_peft':False,
                      'comparable_generation':status!='generation_error' and not record.get('context_reduced_budget',False)}
                next_items={**items,job['key']:item}
                student.write_json(output/INDEX,_index(next_items,request))
                student.verified_receipt(store.save([path,output/INDEX],{'release_generation':{'schema':SCHEMA,
                    'request_id':request,'contract':contract,'jobs':{job['key']:item}}},'full-release generation '+policy+' '+job['task_id']))
                items=next_items
                print(f"[release generation] {policy} {job['task_id']} {status}; {item['completion_tokens']} tokens in {item['elapsed_seconds']:.1f}s; verified",flush=True)
                del record
                if gpu_error:break
        elif pending: stopped_for_budget=True
        own_items=[items[job['key']] for job in own if job['key'] in items]
        remaining=[{'job_key':job['key'],'task_id':job['task_id'],'checkpoint':policy} for job in own if job['key'] not in items]
        errors=sum(item['status']=='generation_error' for item in own_items)
        status=('partial_gpu_error' if gpu_error else 'partial_time_budget') if remaining else 'completed_with_generation_errors' if errors else 'completed'
        report={'schema':SCHEMA,'status':status,'policy':policy,'request_id':request,'contract':contract,
                'candidates':own_items,'pending_jobs':remaining,'expected_candidates':len(own),
                'attempted_candidates':len(own_items),'generation_errors':errors,
                'complete_html_candidates':sum(item['complete_html'] for item in own_items),
                'paired_collection_complete':len(items)==len(jobs),'all_policy_attempts':len(items),'expected_paired_attempts':len(jobs),
                'stopped_for_budget':stopped_for_budget,'attempts_per_policy':1,
                'comparison_budget_policy':'Equal full per-candidate token/time allowances; separately loaded base and published full model.',
                'judge':'External fixed 27B worker after this 9B process exits.'}
        report_path=directory/('generation_report_'+policy+'.json');student.write_json(report_path,report)
        student.write_json(output/INDEX,_index(items,request))
        student.verified_receipt(store.save([report_path,output/INDEX],{'release_generation':{'schema':SCHEMA,
            'request_id':request,'contract':contract,'policies':{policy:{'status':status,'pending':len(remaining),
                'attempted':len(own_items),'report_path':report_path.relative_to(output).as_posix()}}}},'full-release '+policy+' collection report'))
        return report
    finally:
        if torch is not None and model is not None:student._clear_memory(torch,model)
        del generator,model,processor,tokenizer
        gc.collect()
