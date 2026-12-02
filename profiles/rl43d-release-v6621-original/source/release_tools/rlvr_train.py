"""Bounded Run-all RL/RSI pilot, continuing the existing native step256 model.

This is a mixed deterministic-verifier / frozen-MiMo-visual-feedback experiment.
It trains real full native parameters and evaluates base/start/final on the same
new held-out prompts. It never overwrites the source release or uploads weights.
"""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

from .rlvr_policy import NativePolicy,capacity_ladder,OperatorBudgetExceeded
from .rlvr_rewards import score_result,group_advantages,summarize_attempts
from .rlvr_storage import DriveStore,atomic_json,canonical,sha256,inventory

BASE_REPO='XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION='1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
SOURCE_CHECKPOINT='fbffac30c6d3b8ad53ea3cdbeae2ae89bd04337c900756e393f89cc0d8773ef1'
SOURCE_REVISION='545a8d84b8d17a48c73504442754134e7d13cc16'


def experiment_identity(config,package_root):
    package_root=Path(package_root)
    normalized=copy.deepcopy(config)
    for key in ('vnu_jar','acorn_module'):
        normalized.setdefault('verification',{}).pop(key,None)
    manifest=json.loads((package_root/'release_tools'/'extension_manifest.json').read_bytes())
    dependencies={'release_tools/requirements-rlvr.txt','release_tools/native_kernel_recovery.py'}
    files={name:spec for name,spec in manifest['files'].items()
           if (name.startswith('release_tools/rlvr') and name!='release_tools/rlvr_config.json') or name in dependencies}
    required={'release_tools/'+name for name in ('rlvr_train.py','rlvr_policy.py','rlvr_rewards.py',
              'rlvr_storage.py','rlvr_verifier.py','rlvr_judge.py','rlvr_calibration.py')}
    if not (required|dependencies)<=files.keys(): raise RuntimeError('RL source manifest or direct runtime dependencies are incomplete.')
    for name,spec in files.items():
        path=package_root/name
        if path.stat().st_size!=spec['size'] or sha256(path)!=spec['sha256']:
            raise RuntimeError('RL source changed after registration: '+name)
    body={'schema':'rl43d-rsi-experiment-identity.v1',
          'config_sha256':hashlib.sha256(canonical(normalized)).hexdigest(),
          'source_bundle_sha256':hashlib.sha256(canonical(files)).hexdigest(),
          'harness_manifest_sha256':sha256(package_root/'harness_manifest.json'),
          'native_checkpoint':SOURCE_CHECKPOINT,'native_revision':SOURCE_REVISION,
          'judge_repo':BASE_REPO,'judge_revision':BASE_REVISION,
          'algorithm':'single_update_on_policy_group_relative_reinforce',
          'original_benchmark_unchanged':True}
    return hashlib.sha256(canonical(body)).hexdigest(),body


def validate_config(config):
    tc=config.get('training',{})
    for name,minimum in [('max_updates',1),('groups_per_update',1),('samples_per_prompt',2),
                         ('checkpoint_every_updates',1),('max_zero_useful_groups',1)]:
        value=tc.get(name,{'max_updates':8,'groups_per_update':1,'samples_per_prompt':4,
            'checkpoint_every_updates':4,'max_zero_useful_groups':4}[name])
        if type(value) is not int or value<minimum: raise ValueError('Invalid training.'+name)
    if tc.get('groups_per_update',1)!=1:
        raise ValueError('This registered pilot uses exactly one prompt group per update; change implementation before changing that objective.')
    if tc.get('keep_checkpoints',2)<2: raise ValueError('Keep at least two complete checkpoints.')
    if not 0<float(tc.get('scorable_floor',.8))<=1: raise ValueError('Scorable floor must lie in (0,1].')
    if (tc.get('temperature',1.),tc.get('top_p',1.),tc.get('top_k',0),tc.get('beta',0.))!=(1.,1.,0,0.):
        raise ValueError('This on-policy implementation requires temperature=1, top_p=1, top_k=0, beta=0.')
    budgets=config.get('operator_budgets',{})
    for key,default in [('maximum_completion_tokens',65536),('maximum_thinking_tokens',49152),('maximum_wall_seconds',21600)]:
        if type(budgets.get(key,default)) is not int or budgets.get(key,default)<1:
            raise ValueError('Invalid registered '+key)
    if budgets.get('maximum_thinking_tokens',49152)>49152:
        raise ValueError('This reward registration admits thinking through 49152 tokens; a larger budget requires new validity-dominance review.')
    expected={'accepted_base':2,'known_rejected_base':-1,'consistency_weight':.05,'visual_judge_weight':.25}
    for key,value in expected.items():
        if config.get('reward',{}).get(key,value)!=value:
            raise ValueError('Reward implementation and configured '+key+' differ.')
    expected={'threshold_tokens':16384,'positive_bonus_cap':.05,'overrun_quadratic_coefficient':.25}
    for key,value in expected.items():
        if config.get('reward',{}).get('thinking_length',{}).get(key,value)!=value:
            raise ValueError('Reward implementation and configured '+key+' differ.')
    for split in ('train_tasks','dev_tasks'):
        tasks=config.get(split)
        if not isinstance(tasks,list) or not tasks: raise ValueError('Missing registered '+split)
        for task in tasks:
            if not isinstance(task,dict) or not isinstance(task.get('task_id'),str) or not task['task_id']:
                raise ValueError('Every task needs a stable task_id.')
            prompt=task.get('prompt_text',task.get('prompt'))
            if not isinstance(prompt,str) or not prompt.strip(): raise ValueError('Every task needs a prompt.')
            if task.get('prompt_sha256') is not None and task['prompt_sha256']!=hashlib.sha256(prompt.encode()).hexdigest():
                raise ValueError('Registered prompt hash differs.')
    all_tasks=config['train_tasks']+config['dev_tasks']
    if len({x['task_id'] for x in all_tasks})!=len(all_tasks): raise ValueError('Train/dev task IDs overlap or duplicate.')
    texts=[x.get('prompt_text',x.get('prompt')).strip() for x in all_tasks]
    if len(set(texts))!=len(texts): raise ValueError('Train/dev prompt texts overlap or duplicate.')
    return tc


def bounded_rollouts(policy,tasks,*,seed,batch_size,discarded_sink=None):
    """Actual parallel inference, each distinct halved row capacity tried once."""
    torch=policy.torch
    width=min(len(tasks),int(batch_size))
    if width<1: raise ValueError('Rollout batch size must be positive.')
    def execute(size,rows):
        for offset in range(0,len(tasks),size):
            rows.extend(policy.generate(tasks[offset:offset+size],seed=seed+offset))
        return rows
    attempts=[]
    candidates=capacity_ladder(width)
    for number,size in enumerate(candidates):
        rows=[]
        started=time.monotonic()
        try:
            values=execute(size,rows)
        except torch.cuda.OutOfMemoryError:
            failed=True
        else:
            attempts.append({'batch_size':size,'status':'completed','seconds':time.monotonic()-started})
            return values,{'requested_batch':width,'effective_batch':size,'oom_recoveries':number,
                           'attempts':attempts,'finite_capacity_ladder':candidates}
        # Leave the exception handler before retrying, releasing traceback-held
        # generation caches. Preserve any completed outputs from the discarded
        # window separately so cost/provenance accounting does not hide them.
        record={'batch_size':size,'status':'cuda_oom','seconds':time.monotonic()-started,
                'discarded_complete_samples':len(rows),
                'discarded_complete_tokens':sum(len(x['completion_ids']) for x in rows),
                'partial_failed_generation_tokens_recoverable':False}
        if discarded_sink is not None:
            record['evidence']=discarded_sink(size,{'capacity':record.copy(),'samples':rows,'scored':False})
        attempts.append(record)
        rows.clear()
        gc.collect()
        torch.cuda.empty_cache()
        if number==len(candidates)-1:
            raise RuntimeError('Native rollout exhausted the finite whole-row capacity ladder %s. All failed windows are unscored.' % candidates)
        print('[rlvr] Rollout batch %d exhausted VRAM; discarding this window and trying %d. Failed windows are retained as unscored evidence.' % (size,candidates[number+1]),flush=True)


def _compact(attempt):
    result=attempt['verification']
    return {'task_id':attempt['task_id'],'outcome':result['outcome'],'reward':attempt['reward'],
            'thinking_tokens':result.get('thinking_tokens'),'C':result.get('C'),'J':result.get('J'),
            'reason':result.get('reason'),'finish_reason':attempt['generation']['finish_reason']}


def operator_interrupted(sample,verification=None):
    return (sample.get('operator_interrupted') is True or
            sample.get('finish_reason') in ('time_limit','operator_wall_budget') or
            (verification or {}).get('reason')=='operator_wall_budget')


def validate_frozen_tasks(frozen,config,experiment_id):
    from .rlvr_judge import digest
    if frozen.get('experiment_id')!=experiment_id: raise RuntimeError('Frozen checklist experiment mismatch.')
    for split in ('train_tasks','dev_tasks'):
        original=config[split]
        actual=frozen.get(split)
        if not isinstance(actual,list) or len(actual)!=len(original): raise RuntimeError('Frozen task partition size differs.')
        for want,got in zip(original,actual):
            if {k:v for k,v in got.items() if k not in ('frozen_checklist','checklist_path')}!=want:
                raise RuntimeError('Frozen task content or order differs from the registered configuration.')
            checklist=got.get('frozen_checklist',{})
            body={k:v for k,v in checklist.items() if k!='sha256'}
            prompt=want.get('prompt',want.get('prompt_text'))
            if (checklist.get('sha256')!=digest(body) or
                    checklist.get('prompt_sha256')!=hashlib.sha256(prompt.encode()).hexdigest()):
                raise RuntimeError('Frozen checklist hash or source prompt differs.')
            if checklist.get('coverage_audit',{}).get('complete') is not True:
                raise RuntimeError('Frozen checklist lacks its successful coverage audit.')


def reusable_terminal(store,identity,experiment_id):
    path=store.root/'reports'/'final.json'
    if not path.is_file(): return None
    value=json.loads(path.read_bytes())
    if value.get('status') not in ('completed','no_learning'): return None
    if (value.get('experiment_identity')!=identity or value.get('experiment_id')!=experiment_id
            or value.get('config_sha256')!=identity['config_sha256']
            or value.get('source_bundle_sha256')!=identity['source_bundle_sha256']):
        raise RuntimeError('Terminal report does not match this exact registered experiment.')
    if value['status']=='completed':
        latest=store.latest(verify_bytes=False)
        checkpoint=value.get('checkpoint',{})
        if (not latest or latest[1]['step']!=value.get('optimizer_steps')
                or checkpoint.get('step')!=latest[1]['step']
                or checkpoint.get('manifest_sha256')!=sha256(latest[0]/'checkpoint_manifest.json')):
            raise RuntimeError('Completed report and current committed checkpoint differ.')
        value['terminal_reuse_checkpoint_check']='same manifest SHA256 and current paths/sizes; full bytes previously verified at commit'
    elif value.get('optimizer_steps')!=0:
        raise RuntimeError('A no-learning terminal report unexpectedly claims optimizer steps.')
    if set(value.get('heldout',{}))!={'base','start','final'}:
        raise RuntimeError('Terminal report lacks its three model comparisons.')
    value['terminal_run_reused']=True
    value['new_model_loads_or_rollouts']=0
    return value


def run(config,*,package_root,native_dir,base_dir,drive_root,report_dir):
    package_root,report_dir=Path(package_root),Path(report_dir)
    report_dir.mkdir(parents=True,exist_ok=True)
    if str(package_root) not in sys.path: sys.path.insert(0,str(package_root))
    from .rlvr_judge import MiMoJudge
    from .rlvr_verifier import Verifier
    from .rlvr_calibration import run_calibration
    from harness.inference import check_model
    import torch
    tc=validate_config(config)
    experiment_id,identity=experiment_identity(config,package_root)
    store=DriveStore(drive_root,experiment_id,keep=int(tc.get('keep_checkpoints',2)))
    old_identity=store.root/'identity.json'
    if old_identity.exists() and json.loads(old_identity.read_bytes())!=identity:
        raise RuntimeError('An immutable experiment identity was modified.')
    store.save_json('identity.json',identity)
    terminal=reusable_terminal(store,identity,experiment_id)
    if terminal is not None:
        frozen=json.loads((store.root/'frozen_tasks.json').read_bytes())
        validate_frozen_tasks(frozen,config,experiment_id)
        if sha256(store.root/'frozen_tasks.json')!=terminal.get('frozen_checklists_sha256'):
            raise RuntimeError('Terminal report and frozen checklist manifest differ.')
        atomic_json(report_dir/'rlvr_report.json',terminal)
        print('[rlvr] Existing terminal %s report verified. No model was loaded and no generation, calibration or optimizer step was repeated.' % terminal['status'],flush=True)
        return terminal
    report={'schema':'rl43d-rsi-experiment-report.v1','status':'running','experiment_id':experiment_id,
            'experiment_identity':identity,'config_sha256':identity['config_sha256'],
            'source_bundle_sha256':identity['source_bundle_sha256'],
            'source_repo':'TimeLordRaps/Qwen3.5-9B-3D-AGENT','source_revision':SOURCE_REVISION,
            'source_checkpoint':SOURCE_CHECKPOINT,'judge_repo':BASE_REPO,'judge_revision':BASE_REVISION,
            'optimizer_steps':0,'full_parameter_training':True,'adapter_training':False,
            'all_native_parameters_optimizer_enabled':True,
            'policy_objective_is_text_only':True,'image_conditioned_policy_training':False,
            'frozen_base_judge':True,'recursive_improvement_demonstrated':False,
            'original_benchmark_changed':False,'model_publication_performed':False,
            'checkpoint_destination':str(store.root),'heldout':{},'phases':{},'errors':[]}
    report['wall_budget_semantics']='cooperative generation/judge and between backward microbatches; a running GPU kernel, optimizer mutation and atomic checkpoint may finish beyond the deadline'
    started=time.monotonic()
    session_id=time.strftime('%Y%m%d_%H%M%S',time.gmtime())+'_'+uuid.uuid4().hex[:8]
    report['session_id']=session_id
    deadline=started+config.get('operator_budgets',{}).get('maximum_wall_seconds',21600)
    def write():
        report['elapsed_seconds']=time.monotonic()-started
        atomic_json(report_dir/'rlvr_report.json',report)
        store.save_json('reports/current.json',report)
    def phase(name,status='running',**extra):
        report['phases'][name]={'status':status,**extra}
        print('[rlvr] %s %s' % (status.upper(),name),flush=True)
        write()
    judge=policy=None
    try:
        phase('native_source')
        source=check_model(native_dir,verify_weights=True)
        report['source_verification']=source
        # A downloaded revision directory is accompanied by the root operator's
        # complete file manifest; no endpoint model-name attestation is used.
        base_receipt=Path(base_dir)/'rlvr_base_source.json'
        if not base_receipt.is_file():
            raise RuntimeError('Base directory lacks root-verified rlvr_base_source.json.')
        base_record=json.loads(base_receipt.read_bytes())
        if base_record.get('repo_id')!=BASE_REPO or base_record.get('revision')!=BASE_REVISION:
            raise RuntimeError('MiMo base source differs from the frozen revision.')
        for name,entry in base_record.get('files',{}).items():
            path=Path(base_dir)/name
            if Path(name).is_absolute() or '..' in Path(name).parts or not path.resolve().is_relative_to(Path(base_dir).resolve()):
                raise ValueError('Unsafe frozen-base path.')
            if not path.is_file() or path.stat().st_size!=entry['size'] or sha256(path)!=entry['sha256']:
                raise RuntimeError('Frozen MiMo base bytes differ: '+name)
        if not base_record.get('files'): raise RuntimeError('Frozen base has no byte inventory.')
        report['base_source_manifest_sha256']=sha256(base_receipt)
        phase('native_source','complete')
        report['runtime']={'python':sys.version.split()[0],'torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_bytes':torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16-capable CUDA GPU is required; no paid CPU fallback is attempted.')
        # Fail before judge/model rollouts on a clearly unsuitable accelerator.
        native_parameter_count=9409813744
        minimum=native_parameter_count*6+8*1024**3
        if torch.cuda.get_device_properties(0).total_memory<minimum:
            raise RuntimeError('This full-parameter 9.4B experiment needs at least %.1f GiB for persistent state and a minimal activation reserve; select a larger GPU before running.' % (minimum/1024**3))
        phase('judge_and_verifiers')
        session_root=store.root/'sessions'/session_id
        judge=MiMoJudge(base_dir,config,device='cuda',output_dir=session_root/'judge')
        judge.deadline=deadline-600
        verifier=Verifier(config,session_root/'verifications',judge)
        report['verifier_preflight']=verifier.preflight()
        calibration_cache=store.root/'calibration_complete.json'
        if calibration_cache.is_file():
            saved=json.loads(calibration_cache.read_bytes())
            calibration_root=store.root/saved['relative_directory']
            if (saved.get('experiment_id')!=experiment_id or
                    not calibration_root.resolve().is_relative_to(store.root.resolve()) or
                    inventory(calibration_root)!=saved.get('files') or saved.get('receipt',{}).get('ok') is not True):
                raise RuntimeError('Saved visual calibration evidence differs; no automatic rejudging is performed.')
            report['calibration']={**saved['receipt'],'reused_verified_frozen_judge_calibration':True}
        else:
            calibration_root=session_root/'calibration'
            report['calibration']=run_calibration(verifier,output_dir=calibration_root)
            store.save_json('calibration_complete.json',{'experiment_id':experiment_id,
                'relative_directory':str(calibration_root.relative_to(store.root)),
                'receipt':report['calibration'],'files':inventory(calibration_root)})
        phase('judge_and_verifiers','complete')
        phase('frozen_checklists')
        tasks_file=store.root/'frozen_tasks.json'
        if tasks_file.is_file():
            frozen=json.loads(tasks_file.read_bytes())
            validate_frozen_tasks(frozen,config,experiment_id)
            train_tasks,dev_tasks=frozen['train_tasks'],frozen['dev_tasks']
        else:
            all_frozen=verifier.prepare_tasks(config['train_tasks']+config['dev_tasks'])
            train_tasks,dev_tasks=all_frozen[:len(config['train_tasks'])],all_frozen[len(config['train_tasks']):]
            store.save_json('frozen_tasks.json',{'experiment_id':experiment_id,'train_tasks':train_tasks,'dev_tasks':dev_tasks})
        report['frozen_checklists_sha256']=sha256(tasks_file)
        phase('frozen_checklists','complete')
        seed=int(tc.get('seed',3407))
        count=int(tc.get('samples_per_prompt',4))
        batch_size=int(tc.get('rollout_batch_size',count))

        def evaluate_stage(label,active_policy,*,policy_identity):
            prefix='evaluation/'+label
            existing=store.root/prefix/'complete.json'
            if existing.is_file():
                cached=json.loads(existing.read_bytes())
                if (cached['policy_identity']!=policy_identity or
                        cached.get('experiment_id')!=experiment_id or
                        cached.get('frozen_checklists_sha256')!=report['frozen_checklists_sha256'] or
                        [x['task_id'] for x in cached.get('attempts',[])]!=[x['task_id'] for x in dev_tasks]):
                    raise RuntimeError('Heldout cache has a different policy, experiment or task/checklist identity.')
                report['heldout'][label]=cached
                return cached
            phase('heldout_'+label)
            judge.park()
            active_policy.activate()
            attempts=[]
            progress_file=store.root/prefix/'progress.json'
            if progress_file.is_file():
                progress=json.loads(progress_file.read_bytes())
                if (progress.get('policy_identity')!=policy_identity or
                        progress.get('experiment_id')!=experiment_id or
                        progress.get('frozen_checklists_sha256')!=report['frozen_checklists_sha256'] or
                        progress.get('task_ids')!=[x['task_id'] for x in dev_tasks]):
                    raise RuntimeError('Partial heldout progress has a different policy, experiment or task/checklist identity.')
            else:
                progress={'policy_identity':policy_identity,'experiment_id':experiment_id,
                          'frozen_checklists_sha256':report['frozen_checklists_sha256'],
                          'task_ids':[x['task_id'] for x in dev_tasks],
                          'samples':[None]*len(dev_tasks),'result_paths':{},'generation_batches':[],'capacities':[]}
            needed=[i for i,sample in enumerate(progress['samples']) if sample is None or operator_interrupted(sample)]
            if needed:
                batch_id=uuid.uuid4().hex[:12]
                produced,capacity=bounded_rollouts(active_policy,[dev_tasks[i] for i in needed],
                    seed=seed+100000,batch_size=batch_size,
                    discarded_sink=lambda size,record:store.save_json(prefix+'/discarded_'+batch_id+'_%d.json'%size,record))
                batch_record=store.save_json(prefix+'/generation_batches/'+batch_id+'.json',
                    {'policy_identity':policy_identity,'task_indices':needed,'samples':produced,'capacity':capacity,
                     'prior_interrupted_rows_replaced_on_new_invocation':bool(progress['generation_batches'])})
                progress['generation_batches'].append(batch_record)
                progress['capacities'].append(capacity)
                for index,sample in zip(needed,produced):
                    progress['samples'][index]=sample
                    progress['result_paths'].pop(str(index),None)
                store.save_json(prefix+'/progress.json',progress)
            generations=progress['samples']
            active_policy.park()
            if any(operator_interrupted(sample) for sample in generations):
                report['heldout'][label]={'status':'pending_operator_budget','completed':False,
                    'generation_batches':progress['generation_batches']}
                phase('heldout_'+label,'pending_operator_budget')
                raise TimeoutError('Heldout '+label+' generation reached the registered wall budget. Saved complete rows will be reused; only interrupted rows need generation on the next invocation.')
            judge.activate()
            for index,(task,sample) in enumerate(zip(dev_tasks,generations)):
                cached_name=progress['result_paths'].get(str(index))
                cached_result=store.root/cached_name if cached_name else None
                attempt=None
                if cached_result is not None and cached_result.is_file():
                    attempt=json.loads(cached_result.read_bytes())
                    if attempt['generation']!=sample or attempt['task_id']!=task['task_id']:
                        raise RuntimeError('Partial heldout evidence does not match the saved rollout.')
                    if operator_interrupted(sample,attempt['verification']): attempt=None
                if attempt is None:
                    # Unique observation directory preserves a prior interrupted
                    # judge/render record instead of overwriting its evidence.
                    relative=prefix+'/attempt_%03d_%s'%(index,uuid.uuid4().hex[:12])
                    destination=store.root/relative
                    store.save_json(relative+'/generation.json',sample)
                    result=verifier.evaluate(sample,task,destination)
                    attempt={'task_id':task['task_id'],'generation':sample,'verification':result,
                             'reward':score_result(result,config)}
                    store.save_json(relative+'/result.json',attempt)
                    progress['result_paths'][str(index)]=relative+'/result.json'
                    store.save_json(prefix+'/progress.json',progress)
                if operator_interrupted(sample,attempt['verification']):
                    report['heldout'][label]={'status':'pending_operator_budget','completed':False,
                        'completed_observations':len(attempts),'pending_task_id':task['task_id']}
                    phase('heldout_'+label,'pending_operator_budget')
                    raise TimeoutError('Heldout '+label+' judging reached the registered wall budget. Generation and earlier observations are saved; evaluation remains pending.')
                attempts.append(attempt)
            value={'policy_identity':policy_identity,'experiment_id':experiment_id,'summary':summarize_attempts(attempts),
                   'attempts':[_compact(x) for x in attempts],'capacity':progress['capacities'],
                   'evidence_result_paths':progress['result_paths'],
                   'frozen_checklists_sha256':report['frozen_checklists_sha256'],
                   'comparison_type':'new_RSI_pilot_heldout_not_original_frozen_benchmark'}
            store.save_json('evaluation/'+label+'/complete.json',value)
            report['heldout'][label]=value
            phase('heldout_'+label,'complete')
            return value

        judge.activate()
        base_policy=NativePolicy.frozen_view(judge.model,judge.processor,config)
        base_policy.deadline=deadline-600
        evaluate_stage('base',base_policy,policy_identity=BASE_REVISION)
        del base_policy
        judge.park()
        latest=store.latest()
        policy=NativePolicy(latest[0] if latest else native_dir,config,trainable=True)
        policy.deadline=deadline-600
        if latest:
            policy.activate()
            policy.create_optimizer()
            state=store.restore_optimizer(latest[0],policy.optimizer,torch=torch)
            report['resume_checkpoint']=str(latest[0])
            report['checkpoint']={'path':str(latest[0]),'checkpoint_name':latest[0].name,
                'manifest_sha256':sha256(latest[0]/'checkpoint_manifest.json'),
                'step':latest[1]['step'],'bytes':sum(x['size'] for x in latest[1]['files'].values()),
                'seconds':0.,'reused_complete_checkpoint':True}
            report['optimizer_steps']=state['updates']
            policy.park()
            initial_file=store.root/'evaluation'/'start'/'complete.json'
            if not initial_file.is_file(): raise RuntimeError('Resume lacks the original start-model heldout evidence.')
            report['heldout']['start']=json.loads(initial_file.read_bytes())
        else:
            evaluate_stage('start',policy,policy_identity=SOURCE_CHECKPOINT)
            judge.park()
            policy.activate()
            policy.create_optimizer()
            policy.park()
            state={'schema':'rl43d-rsi-trainer-state.v1','experiment_id':experiment_id,
                   'updates':0,'next_group':0,'consecutive_zero_useful':0,
                   'policy_identity':SOURCE_CHECKPOINT,'training_attempts':[], 'group_receipts':[]}
        phase('training')
        max_updates=int(tc.get('max_updates',8))
        max_groups=int(tc.get('max_groups',len(train_tasks)))
        max_zero=int(tc.get('max_zero_useful_groups',4))
        floor=float(tc.get('scorable_floor',.8))
        last_saved=state['updates'] if latest else 0
        def pause_training_wall(message):
            nonlocal last_saved
            # Cursor and zero-signal counters remain at the interrupted group.
            # Complete earlier updates are checkpointed before returning control.
            judge.park()
            policy.park()
            if state['updates']>last_saved:
                report['checkpoint']=store.save_checkpoint(policy.model,policy.processor,policy.optimizer,state,torch=torch)
                last_saved=state['updates']
            report['training_stop_reason']='registered_wall_budget'
            phase('training','pending_operator_budget',optimizer_steps=state['updates'],next_group=state['next_group'])
            raise TimeoutError(message)
        for group_index in range(state['next_group'],max_groups):
            if state['updates']>=max_updates: break
            if time.monotonic()>=deadline-900:
                pause_training_wall('Registered wall budget leaves only checkpoint reserve. The next prompt group was not consumed.')
            task=train_tasks[group_index%len(train_tasks)]
            group_path='training/group_%04d_%s' % (group_index,state['policy_identity'][:16])
            generations_file=store.root/group_path/'generations.json'
            judge.park()
            policy.activate()
            if generations_file.is_file():
                record=json.loads(generations_file.read_bytes())
                if (record['policy_identity']!=state['policy_identity'] or record.get('task_id')!=task['task_id']
                        or len(record.get('samples',[]))!=count):
                    raise RuntimeError('On-policy rollout cache mismatch.')
            else:
                record={'policy_identity':state['policy_identity'],'task_id':task['task_id'],
                        'samples':[None]*count,'capacities':[],'generation_batches':[],'result_paths':{}}
            needed=[i for i,sample in enumerate(record['samples']) if sample is None or operator_interrupted(sample)]
            if needed:
                batch_id=uuid.uuid4().hex[:12]
                produced,capacity=bounded_rollouts(policy,[task]*len(needed),seed=seed+group_index*100,batch_size=batch_size,
                    discarded_sink=lambda size,value:store.save_json(group_path+'/discarded_'+batch_id+'_%d.json'%size,value))
                batch_record=store.save_json(group_path+'/generation_batches/'+batch_id+'.json',
                    {'policy_identity':state['policy_identity'],'sample_indices':needed,'samples':produced,'capacity':capacity,
                     'prior_interrupted_rows_replaced_on_new_invocation':bool(record['generation_batches'])})
                record['generation_batches'].append(batch_record)
                record['capacities'].append(capacity)
                for index,sample in zip(needed,produced):
                    record['samples'][index]=sample
                    record['result_paths'].pop(str(index),None)
                store.save_json(group_path+'/generations.json',record)
            generations=record['samples']
            capacity=record['capacities']
            policy.park()
            if any(operator_interrupted(sample) for sample in generations):
                pause_training_wall('Training rollout reached the registered wall budget. Complete rows are saved; only interrupted rows will be generated on the next invocation, with no group consumed.')
            judge.activate()
            attempts=[]
            for index,sample in enumerate(generations):
                cached_name=record['result_paths'].get(str(index))
                cached=store.root/cached_name if cached_name else None
                attempt=None
                if cached is not None and cached.is_file():
                    attempt=json.loads(cached.read_bytes())
                    if attempt['generation']!=sample or attempt['task_id']!=task['task_id']:
                        raise RuntimeError('Saved training observation differs from its on-policy rollout.')
                    if operator_interrupted(sample,attempt['verification']): attempt=None
                if attempt is None:
                    relative=group_path+'/attempt_%03d_%s'%(index,uuid.uuid4().hex[:12])
                    destination=store.root/relative
                    store.save_json(relative+'/generation.json',sample)
                    result=verifier.evaluate(sample,task,destination)
                    attempt={'task_id':task['task_id'],'generation':sample,'verification':result,
                             'reward':score_result(result,config)}
                    store.save_json(relative+'/result.json',attempt)
                    record['result_paths'][str(index)]=relative+'/result.json'
                    store.save_json(group_path+'/generations.json',record)
                if operator_interrupted(sample,attempt['verification']):
                    pause_training_wall('Training verification reached the registered wall budget. Earlier complete observations are saved; the interrupted group remains pending with no optimizer or zero-signal counter update.')
                attempts.append(attempt)
            rewards=[x['reward'] for x in attempts]
            normalized=group_advantages(rewards)
            scorable=normalized['scorable_count']/len(attempts)
            useful=normalized['useful'] and scorable>=floor
            group={'index':group_index,'task_id':task['task_id'],'policy_identity':state['policy_identity'],
                   'rewards':rewards,'normalization':normalized,'scorable_fraction':scorable,
                   'scorable_floor':floor,'useful':useful,'capacity':capacity,'update':None}
            if useful:
                selected=[(x['generation'],adv) for x,adv,mask in zip(attempts,normalized['advantages'],normalized['mask']) if mask]
                judge.park()
                policy.activate()
                try:
                    update=policy.update([x[0] for x in selected],[x[1] for x in selected])
                except OperatorBudgetExceeded:
                    pause_training_wall('Backward reached the cooperative wall budget before optimizer mutation. Prior updates are saved and this scored group remains pending.')
                group['update']=update
                state['updates']+=1
                state['consecutive_zero_useful']=0
                state['policy_identity']=hashlib.sha256(canonical({'parent':state['policy_identity'],
                    'group':group_index,'update':state['updates'],'source':identity['source_bundle_sha256'],
                    'reward':rewards,'seed':seed+group_index*100,
                    # A replayed unsaved optimizer step may differ numerically.
                    # Its rollouts must never reuse the prior process's cache.
                    'live_parameter_version_nonce':uuid.uuid4().hex})).hexdigest()
                policy.park()
            else:
                state['consecutive_zero_useful']+=1
                group['skip_reason']='scorable_coverage_below_floor' if scorable<floor else normalized['skip_reason']
            state['next_group']=group_index+1
            state['training_attempts'].extend([_compact(x) for x in attempts])
            state['group_receipts'].append(group)
            store.save_json(group_path+'/group.json',group)
            store.save_json('training/progress.json',state)
            report['optimizer_steps']=state['updates']
            report['groups_processed']=state['next_group']
            report['parameter_forward_parity']=policy.parity
            report['latest_group']={k:v for k,v in group.items() if k!='update'}
            write()
            print('[rlvr] Group %d/%d: %d accepted, %d rejected, %d unknown; optimizer steps %d.' %
                (group_index+1,max_groups,sum(r is not None and r>-1 for r in rewards),sum(r==-1 for r in rewards),
                 sum(r is None for r in rewards),state['updates']),flush=True)
            if useful and state['updates']%int(tc.get('checkpoint_every_updates',4))==0:
                judge.park()
                report['checkpoint']=store.save_checkpoint(policy.model,policy.processor,policy.optimizer,state,torch=torch)
                last_saved=state['updates']
            if state['consecutive_zero_useful']>=max_zero:
                report['training_stop_reason']='registered_zero_useful_group_limit'
                print('[rlvr] Stopping the registered pilot: %d consecutive groups supplied no usable learning signal. No hidden resampling.' % max_zero,flush=True)
                break
        if state['updates']>last_saved:
            judge.park()
            policy.park()
            report['checkpoint']=store.save_checkpoint(policy.model,policy.processor,policy.optimizer,state,torch=torch)
        phase('training','complete',optimizer_steps=state['updates'])
        budget_exhausted=time.monotonic()>=deadline-600
        if state['updates'] and not budget_exhausted:
            evaluate_stage('final',policy,policy_identity=state['policy_identity'])
        elif not state['updates']:
            report['heldout']['final']={**report['heldout']['start'],'reused_unchanged_start_weights':True}
        budget_exhausted=time.monotonic()>=deadline-600 and 'summary' not in report['heldout'].get('final',{})
        compact=state['training_attempts']
        outcomes={key:sum(x['outcome']==key for x in compact) for key in ('accepted','rejected','unknown')}
        report['training_summary']={'attempts':len(compact),**outcomes,
            'acceptance_rate_all_attempts':outcomes['accepted']/len(compact) if compact else None,
            'useful_groups':sum(x['useful'] for x in state['group_receipts']),
            'groups':len(state['group_receipts']),'attempt_records_on_drive':True}
        report['status']='failed' if budget_exhausted else 'completed' if state['updates'] else 'no_learning'
        if budget_exhausted:
            report['errors'].append({'type':'OperatorWallBudget','message':'Registered wall budget exhausted. The latest complete Drive checkpoint is resumable; final evaluation is pending.'})
        report['not_claimed']=['universal_HTML_validity','judge_ground_truth','recursive_self_improvement',
                              'completion_of_original_frozen_benchmark','automatic_candidate_promotion']
        report['heldout_comparison']={
            'base_acceptance':report['heldout']['base']['summary']['acceptance_rate_all_attempts'],
            'start_acceptance':report['heldout']['start']['summary']['acceptance_rate_all_attempts'],
            'final_acceptance':report['heldout'].get('final',{}).get('summary',{}).get('acceptance_rate_all_attempts'),
            'sample_size_per_model':len(dev_tasks),'inference':'pilot_only_no_significance_claim',
            'judge_self_family_bias_possible':True}
        write()
        store.save_json('reports/final.json',report)
        print('[rlvr] %s: %d real optimizer updates; report %s' % (report['status'].upper(),state['updates'],report_dir/'rlvr_report.json'),flush=True)
        return report
    except BaseException as exc:
        report['status']='failed'
        report['errors'].append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        write()
        raise
    finally:
        if policy is not None:
            try: policy.park()
            except Exception: pass
        if judge is not None:
            try: judge.park()
            except Exception: pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','package-root','native-dir','base-dir','drive-root','report-dir'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    result=run(config,package_root=args.package_root,native_dir=args.native_dir,base_dir=args.base_dir,
               drive_root=args.drive_root,report_dir=args.report_dir)
    return 0 if result['status'] in ('completed','no_learning') else 2


if __name__=='__main__':
    raise SystemExit(main())
