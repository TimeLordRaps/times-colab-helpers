"""Notebook setup, live phase supervision, and portable evidence for RL43D V5."""
from __future__ import annotations
import gzip
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile


def safe_text(value):
    if isinstance(value,BaseException):
        from v5_hub import safe_error_chain
        text=safe_error_chain(value)
    else:text=str(value)
    for name in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
        secret=os.environ.get(name)
        if secret:text=text.replace(secret,'[REDACTED_TOKEN]')
    text=re.sub(r'\bhf_[A-Za-z0-9]{8,}\b','[REDACTED_TOKEN]',text)
    # Transport tracebacks can contain expiring signed URLs. The host/path and
    # exception type are useful evidence; their query credentials are not.
    return re.sub(r"(https?://[^\s\"'<>?\\]+)\?[^\s\"'<>\\]+",r'\1?[REDACTED_QUERY]',text)


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(path)


def read_json(path,default=None):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def disk_budget(config,output):
    """Reserve model downloads, a complete export, evidence and upload staging."""
    hf_home=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))
    cache=Path(os.environ.get('HF_HUB_CACHE',str(hf_home/'hub')))
    roots=[cache/('models--'+str(config[key]).replace('/','--'))/'snapshots'/str(config[revision])
           for key,revision in (('model_id','model_revision'),('judge_model_id','judge_revision'))]
    roots.append(Path(output)/'merged_model')
    seen=set();cached=0
    for root in roots:
        if not root.is_dir():continue
        for file in root.glob('*.safetensors'):
            try:
                item=file.stat();identity=(item.st_dev,item.st_ino)
                if file.is_file() and identity not in seen:
                    seen.add(identity);cached+=item.st_size
            except OSError:pass
    free=shutil.disk_usage(output).free/1024**3
    required=max(25.,110.-cached/1024**3)
    return {'free_GiB':free,'required_remaining_GiB':required,'already_present_pinned_weight_GiB':cached/1024**3,
            'fresh_runtime_budget_GiB':110.,'sufficient':free>=required}


def stop_owned_process(process, grace_seconds=20):
    """Stop this command's owned session, including browser/compiler children."""
    def send(sig):
        try:
            if os.name=='posix':os.killpg(process.pid,sig)
            elif process.poll() is None:
                process.terminate() if sig==signal.SIGTERM else process.kill()
        except ProcessLookupError:pass
    send(signal.SIGTERM)
    try:process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:pass
    finally:
        # A parent can exit while a descendant retains stdout or GPU resources.
        send(signal.SIGKILL)
        process.wait(timeout=30)


def logged_command(command,root,label,timeout_seconds=1800,required=True):
    """Drain all output, print live progress, and retain a sanitized full log."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True);path=root/(label+'.log')
    print('Starting '+label+' ...',flush=True)
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
    tail=[];last_output=[time.monotonic()]
    def drain():
        with path.open('w',encoding='utf-8') as file, process.stdout as stream:
            for line in stream:
                line=safe_text(line);file.write(line);file.flush();tail.append(line);last_output[0]=time.monotonic()
                if len(tail)>40:del tail[:-40]
                if line.startswith(('[preview]','[reference]','[SFT]','[generation]','[release generation]','[export]',
                    '[dataset]','[dataset release]','[evaluation]','[Hub]','[resume]','[data]','[phase result]',
                    '[decode]','[GPU]','[kernels]','[judge','[dev loss]','[phase]','[preview batch','[diagnostics]')):
                    print(line.rstrip(),flush=True)
    thread=threading.Thread(target=drain,daemon=True);thread.start();started=last=time.monotonic()
    monitor=None
    if label in {'prepare','curate','train','export','verify_export','generate_base','generate_trained','evaluate',
                 'publish_dataset','publish_dataset_final','native_kernel_check','gpu_kernel_check'}:
        from v5_telemetry import PhaseMonitor
        monitor=PhaseMonitor(root,label,process.pid)
    timed_out=False
    try:
        while process.poll() is None:
            if monitor is not None:
                try:monitor.sample()
                except Exception as exc:
                    print('[GPU] monitoring unavailable: '+type(exc).__name__+'; worker continues',flush=True)
                    monitor=None
            if time.monotonic()-started>timeout_seconds:
                timed_out=True;stop_owned_process(process)
                break
            if time.monotonic()-last>=30:
                print(f'  {label}: {(time.monotonic()-started)/60:.1f} minutes; process alive; last worker output {time.monotonic()-last_output[0]:.0f}s ago',flush=True)
                if monitor is not None:print(monitor.describe(),flush=True)
                if tail:print('  Last worker message: '+tail[-1].rstrip()[:280],flush=True)
                last=time.monotonic()
            time.sleep(.3)
    except BaseException:
        stop_owned_process(process)
        raise
    finally:
        process.wait(timeout=30);thread.join(timeout=15)
    result={'label':label,'returncode':process.returncode,'seconds':time.monotonic()-started,'log_path':str(path),'timed_out':timed_out}
    write_json(root/(label+'_process.json'),result)
    if timed_out or process.returncode:
        print(''.join(tail),flush=True)
        if required:raise RuntimeError(label+' failed'+(' at its time limit' if timed_out else ' with exit '+str(process.returncode))+'; full evidence: '+str(path))
    return result


def run_phases(config,output,source_dir):
    output=Path(output);source_dir=Path(source_dir)
    session={'session_id':config['session_id'],'started_at_unix':time.time(),'phases':[],'errors':[],'status':'running'}
    config_path=output/'experiment_config.json'
    for phase in ('prepare','curate','publish_dataset','train','export','verify_export','generate_base','generate_trained','evaluate','publish_dataset_final'):
        remaining=float(config['session_deadline_unix'])-time.time()
        if remaining<float(config.get('checkpoint_reserve_seconds',600))+60:
            session['status']='partial_time_budget';break
        try:
            descriptions={
                'prepare':'CPU/network: preserve source data, count complete token sequences, fix splits, verify upload. No model generation occurs here.',
                'curate':'GPU: load the 27B judge, calibrate, batch preview judgments, then freshly render/score selected references.',
                'train':'GPU: 9B supervised training with complete-example development loss.',
                'generate_base':'GPU: base-model scene generation; live decode positions and GPU readings follow.',
                'generate_trained':'GPU: exported-model scene generation with the same workload contract.'}
            print('[phase] '+phase+': '+descriptions.get(phase,'Verified campaign work; progress and resource readings follow.'),flush=True)
            process=logged_command([sys.executable,'-u',str(source_dir/'v5_campaign.py'),'--config',str(config_path),'--phase',phase],
                output/'session_logs'/config['session_id'],phase,timeout_seconds=max(600,remaining+600))
            result=read_json(output/'phase_results'/(phase+'.json'),{})
            session['phases'].append({'phase':phase,'process':process,'status':result.get('status')})
            if phase=='prepare' and result.get('status')=='completed':
                try:retain_previous_failure(config,output)
                except Exception as observation_error:
                    print('[diagnostics] Prior-error display unavailable: '+safe_text(observation_error),flush=True)
            if result.get('status')=='partial_time_budget':session['status']='partial_time_budget';break
            if result.get('status')!='completed':
                raise RuntimeError(phase+' did not complete its required gates: '+str(result.get('status')))
        except Exception as exc:
            detail=read_json(output/'phase_results'/(phase+'.json'),{}).get('error')
            error={'phase':phase,'type':type(exc).__name__,'message':safe_text(exc),'traceback':safe_text(traceback.format_exc())}
            if detail:
                error['underlying_error']=detail
                print('[phase] '+phase+' failed: '+safe_text(detail.get('type','Error'))+': '+safe_text(detail.get('message','')),flush=True)
                trace=safe_text(detail.get('traceback',''))
                if trace:
                    print('[diagnostics] Worker traceback, including the original exception chain:',flush=True)
                    print(('[earlier traceback omitted]\n' if len(trace)>18000 else '')+trace[-18000:],flush=True)
            session['errors'].append(error)
            session['status']='failed_with_diagnostics';break
        write_json(output/'session_status.json',session)
    else:session['status']='completed'
    session['finished_at_unix']=time.time();write_json(output/'session_status.json',session);return session


def retain_previous_failure(config,output):
    """Retain the restored prior worker error before a resumed phase replaces it.

    The prepare worker has already restored and verified campaign state. Only
    records bound by that state's exact file digest may become prior evidence.
    This read never authorizes a cached score or changes campaign state.
    """
    output=Path(output);state=read_json(output/'campaign_state.json',{}) or {}
    current=str(config.get('session_id',''));retained=[]
    for path in sorted((output/'phase_results').glob('*.json')):
        indexed=state.get('files',{}).get(path.relative_to(output).as_posix())
        raw=path.read_bytes()
        if not isinstance(indexed,dict) or indexed.get('size')!=len(raw) or indexed.get('sha256')!=hashlib.sha256(raw).hexdigest():continue
        record=json.loads(raw);error=record.get('error')
        if not isinstance(error,dict) or record.get('session_id')==current:continue
        target=output/'session_logs'/current/('previous_'+path.name)
        safe_record,projection=bounded_projection(record)
        write_json(target,{'evidence_kind':'verified_prior_phase_failure','source_sha256':indexed['sha256'],
            'source_session_id':record.get('session_id'),'record':safe_record,'diagnostic_projection':projection})
        print('[resume] Retained verified prior '+path.stem+' failure: '+safe_text(error.get('message','')),flush=True)
        trace=safe_text(error.get('traceback',''))
        if trace:print('[diagnostics] Prior worker traceback:\n'+trace[-18000:],flush=True)
        retained.append(str(target))
    return retained


def emit_failure_snapshot(config,output,session):
    """Show bounded evidence in the run cell even if the results cell never runs."""
    if session.get('status') not in {'failed_with_diagnostics','setup_blocked'}:return None
    from IPython.display import display,HTML
    from v5_campaign import build_report
    output=Path(output)
    try:
        report=build_report(config,output,session)
        archive,_=make_diagnostic_archive(output,report,session)
        _,raw=portable_payload(output,report,session)
        digest=hashlib.sha256(raw).hexdigest()
        print('[diagnostics] Failure report and archive saved before the results cell; '+str(len(raw))+' portable bytes; SHA-256 '+digest,flush=True)
        display(HTML('<details><summary>Failure diagnostics — saved in the run-cell output</summary><pre style="white-space:pre-wrap;word-break:break-all">'+html.escape(raw.decode('utf-8'))+'</pre></details>'))
        return {'saved_before_results_cell':True,'archive_path':str(archive),'payload_sha256':digest,
            'remote_publication_claimed':False}
    except Exception as exc:
        print('[diagnostics] Early snapshot could not be assembled: '+safe_text(type(exc).__name__+': '+str(exc)),flush=True)
        return {'saved_before_results_cell':False,'remote_publication_claimed':False,
            'error_type':type(exc).__name__,'error':safe_text(exc)}


def _diagnostic_text(path,max_bytes):
    path=Path(path)
    with path.open('rb') as stream:
        size=path.stat().st_size
        if size>max_bytes:stream.seek(size-max_bytes)
        raw=stream.read(max_bytes)
    return {'text':safe_text(raw.decode('utf-8',errors='replace')),'original_bytes':size,
        'retained_bytes':len(raw),'tail_only':size>max_bytes}


def make_diagnostic_archive(output,report,session):
    """Bounded sharing archive; all detailed campaign evidence is in verified Hub chunks."""
    output=Path(output);archive=output/'results_report.zip'
    allowed=[]
    for name in ('RUN_REPORT.json','RUN_REPORT.txt','session_status.json','setup_status.json','experiment_config.json',
                 'native_kernel_preflight.json','hardware.json','recovery_patch.json',
                 'source_hashes.json','hub_binding.json','cache_hub_binding.json','dataset_hub_binding.json','campaign_state.json','data/source_manifest.json',
                 'data/prepare_report.json','data/fixed_panels.json','curation/curation_report.json',
                 'curation/preview_index.json','curation/reference_index.json','training_resume/training_report.json',
                 'training_resume/training_failure.json','training_resume/data_admission.json',
                 'evaluation/evaluation_report.json','evaluation/evaluation_index.json',
                 'hub/latest_checkpoint_receipt.json','hub/checkpoint_receipts.json','hub/campaign_receipt.json',
                 'hub/reports_receipt.json','hub/reports_failure.json','hub/full_model_receipt.json',
                 'hub/full_model_failure.json','export/full_model_manifest.json','export/reload_verification.json',
                 'dataset_release/dataset_receipt.json','dataset_release/export_manifest.json'):
        file=output/name
        if file.is_file():allowed.append(file)
    allowed+=list((output/'phase_results').glob('*.json')) if (output/'phase_results').is_dir() else []
    allowed+=list((output/'calibration').rglob('*.json')) if (output/'calibration').is_dir() else []
    allowed+=list((output/'embedded_sources').glob('*.py')) if (output/'embedded_sources').is_dir() else []
    # Complete fixed benchmark records and their images are the priority evidence.
    allowed+=[p for p in (output/'evaluation').rglob('*') if p.is_file() and p.suffix in {'.json','.txt','.html','.png'}] if (output/'evaluation').is_dir() else []
    allowed+=[p for p in (output/'generations').rglob('*') if p.is_file() and p.suffix in {'.json','.txt','.html'}] if (output/'generations').is_dir() else []
    budget=100*1024*1024;used=0;manifest={'max_uncompressed_bytes':budget,'included':[],'omitted':[],
        'weights_included':False,'optimizer_state_included':False,'full_campaign_evidence_location':'Verified campaign/chunks archives and campaign/state.json in the separate private cache repository. Selected reproducibility artifacts are also published to the filtered dataset repository.'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in dict.fromkeys(allowed):
            relative=file.relative_to(output).as_posix();size=file.stat().st_size
            if file.is_symlink() or size>20*1024*1024 or used+size>budget:
                manifest['omitted'].append({'path':relative,'bytes':size,'reason':'diagnostic_archive_bound'});continue
            if file.suffix in {'.json','.txt','.py','.html'}:
                data=safe_text(file.read_text(encoding='utf-8',errors='replace')).encode()
                z.writestr(relative,data);used+=len(data)
            else:z.write(file,relative);used+=size
            manifest['included'].append({'path':relative,'bytes':size})
        for file in sorted(output.rglob('*.log')):
            if '/hub/' in str(file):continue
            evidence=_diagnostic_text(file,128*1024);name='log_tails/'+file.relative_to(output).as_posix()+'.json'
            data=json.dumps(evidence,ensure_ascii=False).encode()
            if used+len(data)<=budget:z.writestr(name,data);used+=len(data)
            else:manifest['omitted'].append({'path':name,'reason':'diagnostic_archive_bound'})
        manifest['retained_uncompressed_bytes']=used
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps(manifest,indent=2))
    return archive,manifest


def bounded_projection(value):
    """Bound every diagnostic field; retain explicit, capped omission records."""
    limits={'maximum_depth':12,'maximum_collection_items':128,'maximum_nodes':10000,
            'maximum_string_bytes':24000,'total_text_budget_bytes':420*1024,'maximum_truncation_records':128}
    remaining={'nodes':limits['maximum_nodes'],'text':limits['total_text_budget_bytes']}
    changes=[]; omitted_changes=0
    def note(path,reason,**metadata):
        nonlocal omitted_changes
        if len(changes)<limits['maximum_truncation_records']:
            changes.append({'path':path[:240],'reason':reason,**metadata})
        else:omitted_changes+=1
    def text(value,path,cap=None):
        sanitized=safe_text(value);raw=sanitized.encode('utf-8',errors='replace')
        allowance=max(0,min(limits['maximum_string_bytes'] if cap is None else cap,remaining['text']))
        kept=raw[:allowance].decode('utf-8',errors='ignore');remaining['text']-=len(kept.encode())
        if len(raw)>allowance:
            note(path,'text_truncated',sanitized_original_bytes=len(raw),retained_bytes=len(kept.encode()),
                 sanitized_original_sha256=hashlib.sha256(raw).hexdigest())
            return kept+' [truncated]' if kept else None
        return kept
    def visit(item,path='$',depth=0):
        if remaining['nodes']<=0:note(path,'node_budget');return None
        remaining['nodes']-=1
        if depth>limits['maximum_depth']:note(path,'depth_limit');return None
        if item is None or isinstance(item,bool):return item
        if isinstance(item,int):
            if item.bit_length()>4096:note(path,'integer_size_limit',bit_length=item.bit_length());return None
            return item
        if isinstance(item,float):
            if not math.isfinite(item):note(path,'nonfinite_number');return None
            return item
        if isinstance(item,str):return text(item,path)
        if isinstance(item,dict):
            result={}
            for index,(key,child) in enumerate(item.items()):
                if index>=limits['maximum_collection_items'] or remaining['nodes']<=0:
                    note(path,'dictionary_items_omitted',original_items=len(item),retained_items=len(result));break
                original_key=str(key)
                name=text(original_key,path+'.<key>',256)
                if name is None:
                    note(path,'dictionary_keys_exceed_text_budget',original_items=len(item),retained_items=len(result));break
                if name in result:name=name[:200]+'#'+hashlib.sha256(original_key.encode()).hexdigest()[:16]
                result[name]=visit(child,path+'.'+name[:80],depth+1)
            return result
        if isinstance(item,(list,tuple)):
            result=[]
            for index,child in enumerate(item):
                if index>=limits['maximum_collection_items'] or remaining['nodes']<=0:
                    note(path,'list_items_omitted',original_items=len(item),retained_items=len(result));break
                result.append(visit(child,path+'['+str(index)+']',depth+1))
            return result
        note(path,'non_json_value_projected',value_type=type(item).__name__)
        return text(str(item),path)
    projected=visit(value)
    return projected,{'limits':limits,'truncations':changes,'additional_truncation_records_omitted':omitted_changes}


def portable_payload(output,report,session):
    output=Path(output)
    def receipt_summary(value):
        value=value if isinstance(value,dict) else {}
        return {key:value.get(key) for key in ('status','verified','repo_id','commit_sha','run_id','artifact_kind','requires_peft_to_load')}
    payload={'schema':'rl43d-v5-portable-diagnostics.v1','status':report['status'],'campaign_id':report.get('campaign_id'),
        'phase_statuses':report.get('phase_statuses'), 'preview_screening':report.get('preview_screening'),
        'curation':report.get('curation'),'session':session,'checkpoint':report.get('last_verified_checkpoint'),
        'full_model':receipt_summary(report.get('full_model_receipt')),'filtered_dataset':receipt_summary(report.get('dataset_publication')),
        'evaluation':report.get('evaluation'),'diagnostics':{},'bounded':True,'weights_included':False,'omitted':[]}
    candidates=[output/'setup_status.json',output/'recovery_patch.json',output/'hub/reports_failure.json',output/'training_resume/training_failure.json']
    candidates+=list((output/'phase_results').glob('*.json')) if (output/'phase_results').is_dir() else []
    candidates+=sorted(output.rglob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:8]
    for path in candidates:
        if path.is_file():payload['diagnostics'][path.relative_to(output).as_posix()]=_diagnostic_text(path,24000)
    payload,projection=bounded_projection(payload)
    maximum=600*1024
    payload.update(schema='rl43d-v5-portable-diagnostics.v1',status=safe_text(report['status'])[:128],
                   bounded=True,maximum_uncompressed_bytes=maximum,weights_included=False,projection=projection)
    if not isinstance(payload.get('diagnostics'),dict):payload['diagnostics']={}
    if not isinstance(payload.get('omitted'),list):payload['omitted']=[]
    def encode():return json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    raw=encode()
    while len(raw)>maximum and payload['diagnostics']:
        key=next(reversed(payload['diagnostics']));payload['diagnostics'].pop(key)
        if len(payload['omitted'])<128:payload['omitted'].append(key)
        raw=encode()
    # JSON escaping and structural overhead can exceed the text projection's
    # budget. Enforce the bound on the final bytes, including non-log fields.
    for field in ('evaluation','curation','preview_screening','session','checkpoint','phase_statuses'):
        if len(raw)<=maximum:break
        if field not in payload:continue
        part=json.dumps(payload[field],ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        payload[field]={'omitted_due_to_payload_byte_limit':True,'projected_bytes':len(part),
                        'projected_sha256':hashlib.sha256(part).hexdigest()}
        if len(payload['omitted'])<128:payload['omitted'].append(field)
        raw=encode()
    if len(raw)>maximum:
        digest=hashlib.sha256(raw).hexdigest();prior_size=len(raw)
        payload={'schema':'rl43d-v5-portable-diagnostics.v1','status':safe_text(report['status'])[:128],
            'campaign_id':safe_text(report.get('campaign_id'))[:256],'bounded':True,'weights_included':False,
            'maximum_uncompressed_bytes':maximum,'compact_fallback':True,
            'omitted':['projected_payload_exceeded_final_byte_limit'],
            'omitted_projected_payload_bytes':prior_size,'omitted_projected_payload_sha256':digest,
            'projection':{'limits':projection['limits'],'truncation_count':len(projection['truncations'])+projection['additional_truncation_records_omitted']}}
        raw=encode()
    if len(raw)>maximum:raise RuntimeError('Portable diagnostic byte-bound invariant failed.')
    payload['retained_uncompressed_bytes']=len(raw)
    # The decimal size field changes its own encoded length; reach its stable value.
    for _ in range(4):
        raw=encode()
        if payload['retained_uncompressed_bytes']==len(raw):break
        payload['retained_uncompressed_bytes']=len(raw)
    raw=encode()
    if len(raw)>maximum:
        payload.pop('retained_uncompressed_bytes');raw=encode()
    return payload,raw


def show_report(output,report,session,publication=None):
    from IPython.display import display,HTML,Markdown,FileLink
    output=Path(output);checkpoint=report.get('last_verified_checkpoint') or {}
    full_model=report.get('full_model_receipt') or {}
    dataset=report.get('dataset_publication') or {}
    phases=report.get('phase_statuses',{});preview=report.get('preview_screening') or {};curation=report.get('curation') or {}
    training=report.get('training') or {};state=training.get('training',{})
    rows=[('Campaign',report.get('campaign_id')),('Status',report['status']),('Preview assessments attempted',f"{preview.get('processed',0)} / {preview.get('total',4146)}"),
        ('Freshly verified training examples',curation.get('accepted',0)),('Optimizer updates',state.get('global_step',0)),
        ('Best development-loss step',state.get('best_step')),('Configured context ceiling',262144),
        ('Maximum admitted sequence',state.get('maximum_admitted_sequence_tokens')),
        ('Maximum attempted training sequence',state.get('maximum_attempted_training_sequence_tokens')),
        ('Maximum successfully trained sequence',state.get('maximum_successfully_trained_sequence_tokens')),
        ('Private training checkpoint verified',checkpoint.get('verified') is True),
        ('Complete model upload verified',full_model.get('verified') is True),
        ('Filtered dataset upload verified',dataset.get('verified') is True),
        ('Reports upload verified',bool(publication and publication.get('verified')))]
    body=''.join('<tr><th style="text-align:left;padding:7px">'+html.escape(str(k))+'</th><td style="padding:7px">'+html.escape(str(v))+'</td></tr>' for k,v in rows)
    display(HTML('<h2>RL43D V5 — experiment report</h2><table>'+body+'</table>'))
    repo=report.get('config',{}).get('hf_repo_id')
    if repo:display(Markdown('[Open Qwen3.5-9B-3D-AGENT](https://huggingface.co/'+repo+')'))
    if full_model.get('verified'):
        display(Markdown('**Verified full model commit:** `'+full_model['commit_sha']+'`. This artifact contains merged weights and loads without PEFT or a separate LoRA adapter.'))
    else:display(Markdown('**No complete V5 model release has been verified yet.** An earlier model may still be present at the release destination.'))
    if dataset.get('verified'):
        display(Markdown('**Verified filtered dataset:** ['+dataset.get('repo_id','ThreeJS-3D-Scenes-Filtered')+'](https://huggingface.co/datasets/'+str(dataset.get('repo_id'))+') @ `'+str(dataset.get('commit_sha'))+'`.'))
    if checkpoint.get('verified'):
        display(Markdown('**Verified adapter commit:** `'+checkpoint['commit_sha']+'` — stage `'+checkpoint.get('stage','unknown')+'`, checkpoint `'+checkpoint.get('tag','unknown')+'`.'))
    else:display(Markdown('**No trained checkpoint has been verified yet.** Screening progress and a model checkpoint are separate artifacts.'))
    if report['status']=='partial_time_budget':
        display(Markdown('**This session reached its planned pause.** Open this same notebook in a fresh GPU runtime and choose **Run all** again. It restores the same verified campaign automatically. No edits, Drive mount, or file copying are required.'))
    elif report['status']=='completed':
        display(Markdown('**The configured experiment finished.** Read the paired evaluation below before deciding whether the trained model is better.'))
    else:display(Markdown('**The experiment is blocked.** The errors and portable evidence below identify the failed stage.'))
    evaluation=report.get('evaluation') or {}
    for split,summary in evaluation.get('splits',{}).items():
        display(Markdown('### '+split.capitalize()+' comparison'))
        display(HTML('<pre style="white-space:pre-wrap">'+html.escape(json.dumps({k:v for k,v in summary.items() if k!='pairs'},indent=2))+'</pre>'))
    # Show a bounded, identifiable selection of benchmark images.
    candidates=read_json(output/'evaluation/evaluation_index.json',{})
    for record in list(candidates.values())[:8]:
        frames=record.get('render',{}).get('frame_paths',[])
        if not frames:continue
        path=Path(frames[0])
        if path.is_file():
            from IPython.display import Image
            caption=record['task_id']+' / '+record['policy']+' / quality '+str(record['judge'].get('quality_100'))
            display(Image(filename=str(path), width=640))
            display(Markdown(caption))
    if session.get('errors'):
        display(HTML('<pre style="white-space:pre-wrap">'+html.escape(json.dumps(session['errors'],indent=2))+'</pre>'))
    archive,manifest=make_diagnostic_archive(output,report,session)
    payload,raw=portable_payload(output,report,session)
    digest=hashlib.sha256(raw).hexdigest()
    print('RL43D V5 PORTABLE RUN DIAGNOSTICS')
    print('Status:',report['status'],'Campaign:',report.get('campaign_id'))
    print('Portable JSON bytes:',len(raw),'SHA-256:',digest)
    display(HTML('<details><summary>Portable diagnostics — retained in saved notebook output</summary><pre style="white-space:pre-wrap;word-break:break-all">'+html.escape(raw.decode('utf-8'))+'</pre></details>'))
    for name in ('RUN_REPORT.json','RUN_REPORT.txt','results_report.zip'):
        display(FileLink(str(output/name)))
    print('The archive is bounded; complete accepted/rejected records and images are preserved in the verified Hugging Face campaign archives.')
    return archive


def publish_final(config,output,session):
    from v5_campaign import build_report
    from v5_storage import CampaignStore
    output=Path(output);report=build_report(config,output,session);publication=None
    if (output/'hub_binding.json').is_file():
        try:
            # Do not restore old state over newly written local failure evidence here.
            store=CampaignStore(config,output,restore=False)
            local=read_json(output/'campaign_state.json',store.state)
            store._validate_state(local);store.state=local
            receipts=read_json(output/'hub/checkpoint_receipts.json',[])
            store.publisher.receipts=receipts
            report_files=[output/'RUN_REPORT.json',output/'RUN_REPORT.txt',output/'session_status.json',output/'setup_status.json',
                          output/'source_hashes.json',output/'native_kernel_preflight.json',output/'hardware.json',output/'recovery_patch.json']
            logs=output/'session_logs'/config['session_id']
            if logs.is_dir():report_files.append(logs)
            store.save([p for p in report_files if p.exists()],{'last_session_status':session.get('status'),
                'last_session_id':config['session_id']},'session report and logs')
            prior_data=store.state.get('dataset_publication') or {}
            needs_observed_snapshot=(prior_data.get('verified') is True and
                store.state.get('phase_statuses',{}).get('publish_dataset_final')!='completed' and
                bool(store.state.get('training') or store.state.get('training_failure') or store.state.get('release_generation')))
            if needs_observed_snapshot:
                try:
                    # New failure logs/reports are already durable. Restore any
                    # dirty, uncommitted step logs to their indexed versions so
                    # the public snapshot describes recoverable checkpoint state.
                    store.restore()
                    refreshed=refresh_dataset_evidence(config,output,store)
                    if not isinstance(refreshed,dict) or refreshed.get('verified') is not True:
                        raise RuntimeError('Observed dataset snapshot did not return a verified=True receipt.')
                except Exception as exc:
                    session.setdefault('errors',[]).append({'phase':'observed_dataset_upload','type':type(exc).__name__,'message':safe_text(exc)})
                    session['status']='failed_with_diagnostics';write_json(output/'session_status.json',session)
                    print('Observed dataset evidence upload was not verified:',safe_text(exc),flush=True)
                report=build_report(config,output,session)
                store.save([output/'RUN_REPORT.json',output/'RUN_REPORT.txt',output/'session_status.json'],
                    {'last_session_status':session.get('status'),'last_session_id':config['session_id']},'final observed data/publication report')
            full_receipt=read_json(output/'hub/full_model_receipt.json',{})
            publisher=store.model_publisher if full_receipt.get('verified') is True and full_receipt.get('repo_id')==config.get('hf_repo_id') else store.publisher
            publication=publisher.publish_reports({'status':report['status'],'campaign_hash':config['campaign_hash'],
                'full_model_export':report.get('full_model_export'),'dataset_publication':report.get('dataset_publication')})
            if not isinstance(publication,dict) or publication.get('verified') is not True:
                raise RuntimeError('Required report publication did not return a verified=True receipt.')
        except Exception as exc:
            failure={'phase':'required_report_upload','type':type(exc).__name__,'message':safe_text(exc)}
            session.setdefault('errors',[]).append(failure);session['status']='failed_with_diagnostics'
            write_json(output/'session_status.json',session);report=build_report(config,output,session)
            print('Required report upload was not verified:',safe_text(exc),flush=True)
    return report,publication


def refresh_dataset_evidence(config,output,store):
    """Expose verified partial/failed training evidence as well as finished runs."""
    from v5_dataset_release import publish_dataset
    print('[dataset] Updating the release evidence snapshot for this session.',flush=True)
    return publish_dataset(config,output,store,final=True)
