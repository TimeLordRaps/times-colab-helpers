"""Isolated executable phases for the V6 whole-experiment workflow."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import time
import traceback
import uuid

from v6_workflow import SCHEMA, digest, write_json, verify_sources


def result_path(phase): return 'workflow/results/' + phase + '.json'


def previous(store, phase):
    value = store.reader.json(result_path(phase))
    if value.get('status') != 'completed': raise RuntimeError('Required phase is not complete: ' + phase)
    return value['value']


def _save_result(store, output, phase, value):
    if value is None: raise RuntimeError('Phase has no explicit evidence/result: ' + phase)
    status = value.get('status') if isinstance(value, dict) else None
    if status and status not in ('completed', 'early_stopped', 'valid', 'verified', 'ok'):
        raise RuntimeError('Phase ' + phase + ' remains incomplete: ' + status)
    result = {'schema': SCHEMA, 'status': 'completed', 'phase': phase, 'value': value}
    path = write_json(Path(output) / result_path(phase), result)
    receipt = store.save([path], {'workflow': {'phases': {phase: {'status': 'completed',
        'path': result_path(phase), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}}},
        'V6 phase verified: ' + phase)
    if receipt.get('verified') is not True: raise RuntimeError('Phase result is not durable.')
    return result


def _hydrate(store, prefix):
    names = [name for name in store.state['files'] if name.startswith(prefix.rstrip('/') + '/')]
    if names: store.ensure_files(names)


def _legacy(bundle, store):
    from v6_durable_store import LegacyReader
    binding = store.reader.json('workflow/legacy_binding.json')
    cfg = bundle['legacy_config']
    return LegacyReader(cfg['output_dir'], cfg, commit_sha=binding['commit_sha'],
                        state_sha256=binding['state_sha256']), binding


def _curation_provenance(cfg, store):
    prior = store.reader.json('workflow/curation_provenance.json', None, required=False)
    binding = store.reader.json('workflow/legacy_binding.json')
    report = store.reader.json('curation/curation_report.json')
    if report.get('status') != 'completed': raise RuntimeError('Strict weighted curation is incomplete.')
    accepted = store.state['files']['curation/accepted_train.json']['sha256']
    identity = {'campaign_hash': binding['campaign_hash'], 'commit_sha': binding['commit_sha'],
        'legacy_repo_id': binding['repo_id'], 'legacy_state_sha256': binding['state_sha256'],
        'curation_identity_sha256': report['curation_identity_sha256'],
        'policy_registration_commit': report['policy_registration_commit'], 'accepted_train_sha256': accepted}
    if prior is not None:
        if any(prior.get(key) != value for key,value in identity.items()):
            raise RuntimeError('Immutable source/policy/accepted corpus changed after training provenance was frozen.')
        return prior
    identity['accepted_train_commit_sha'] = store.head
    path = write_json(Path(cfg['output_dir']) / 'workflow/curation_provenance.json', identity)
    store.save([path], {'workflow': {'curation_provenance': identity}}, 'Freeze exact V6 accepted corpus and policy ancestry')
    return identity


def _native_export(cfg, output, store):
    import v6_full_training as full
    training = previous(store, 'train')
    restored = full.restore_verified_export(cfg, output, training, store)
    if restored is not None:
        return restored
    prepared = full.prepare_export(cfg, output, training, store)
    old = store.reader.json('v6_training/export_receipt.json', None, required=False)
    if old is not None:
        full.validate_files(prepared['folder'], old['files'])
        if (old.get('verified') is not True or old.get('standalone_reload_verified') is not True or
            old.get('checkpoint_sha256') != training['checkpoint_sha256'] or
            old.get('training_identity_sha256') != training['training_identity_sha256']):
            raise RuntimeError('The existing native export does not bind the verified trained checkpoint.')
        return {'folder': prepared['folder'], 'receipt': old}
    return {'folder': prepared['folder'], 'receipt': full.run_export_verification(cfg, prepared, output, store)}


def _ensure_export(cfg, output, store):
    import v6_full_training as full
    value = previous(store, 'export')
    restored = full.restore_verified_export(cfg, output, previous(store, 'train'), store)
    if restored is None or restored['receipt'] != value['receipt']:
        raise RuntimeError('Required independently verified native export could not be restored exactly.')
    return restored


def _candidate(store, exported):
    initial = previous(store, 'publish_initial_model')
    if initial.get('storage_backend') == 'google_drive':
        from v6_drive_release import hydrate_candidate
        return hydrate_candidate(store.config, store.output, store, initial, exported['folder'])
    if store.config.get('release_backend') == 'google_drive':
        raise RuntimeError('Benchmark candidate has no verified Drive release; an old HF receipt cannot substitute.')
    return {'repo_id': initial['repo_id'], 'revision': initial['commit_sha'],
            'folder': exported['folder'], 'files': initial['files'],
            'inference_artifact_sha256': initial['inference_artifact_sha256']}


def _fixed_panels(store):
    rows = store.reader.json('data/benchmark_tasks.json')
    dev = [row for row in rows if row.get('benchmark_split', row.get('partition')) == 'dev']
    test = [row for row in rows if row.get('benchmark_split', row.get('partition')) == 'test']
    if len(dev) != 8 or len(test) != 16:
        raise RuntimeError('Core benchmark requires the unchanged original DEV8 and TEST16 panels.')
    return dev,test


def _hardware_smoke(cfg, output, store):
    import torch
    import v6_full_training as full
    from v6_native_smoke import run as smoke
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_properties(0).total_memory < 70*2**30:
        raise RuntimeError('A native BF16 GPU with at least70GiB is required before curation or full training.')
    runtime = full._runtime(torch)
    names = ('v6_native_smoke.py','v6_full_training.py','v6_checkpoint_io.py','v4_training.py',
             'v5_student.py','v5_export.py','v5_native_kernels.py')
    sources = {name: cfg['source_hashes'][name] for name in names}
    key = digest({'runtime':runtime, 'sources':sources, 'tokens':512})
    path = 'workflow/hardware/' + key + '/smoke_report.json'
    prior = store.reader.json(path, None, required=False)
    if prior is not None:
        if (prior.get('status') != 'completed' or prior.get('verified_smoke') is not True or
            prior.get('runtime') != runtime or prior.get('source_hashes') != sources or
            prior.get('sequence_tokens') != 512 or prior.get('published') is not False):
            raise RuntimeError('The previous native hardware smoke proof does not match this runtime/source.')
        return prior
    folder = Path(output) / 'workflow' / 'smoke_attempts' / uuid.uuid4().hex
    report = smoke(folder, sequence_tokens=512, maximum_seconds=1200, keep_checkpoint=False)
    if report.get('verified_smoke') is not True: raise RuntimeError('Native GPU smoke did not verify.')
    target = write_json(Path(output)/path, report)
    store.save([target], {'workflow':{'hardware_smoke_sha256':key}}, 'Actual native A100-class512-token smoke and rollback verified')
    return report


def _storage_preflight(cfg, output, store):
    """Observe pinned base size; distinguish a declared budget from live quota."""
    from v6_workflow import BASE_ID, BASE_REVISION
    from v5_hub import _field
    info=store.publisher.api.model_info(BASE_ID,revision=BASE_REVISION,files_metadata=True)
    if _field(info,'sha') != BASE_REVISION:
        raise RuntimeError('Capacity sizing did not receive the exact pinned base revision.')
    parameters=_field(_field(info,'safetensors',{}),'total')
    weights=sum(int(_field(item,'size',0) or 0) for item in (_field(info,'siblings',[]) or [])
                if str(_field(item,'rfilename','')).endswith('.safetensors'))
    if type(parameters) is not int or parameters<=0 or weights<=0:
        raise RuntimeError('Authoritative pinned model metadata did not expose parameter/weight sizes for capacity sizing.')
    # BF16 weights + conservative3P optimizer/bookkeeping +8GiB allowance.
    # This is a planning margin, not measured checkpoint bytes or a proof of a
    # mathematical upper bound for every possible runtime implementation.
    checkpoint=weights+3*parameters+8*2**30
    evidence=int(cfg.get('estimated_new_evidence_reserve_bytes',8*2**30))
    if evidence<0: raise ValueError('New-evidence storage reserve must be nonnegative.')
    peak=max(3*checkpoint,2*checkpoint+weights)
    current={item['sha256']:item['size'] for name,item in store.state['files'].items()
             if name.startswith('v6_training/checkpoints/')}
    present=sum(current.values())
    required=max(0,peak-present)+evidence
    plan={'schema':SCHEMA,'phase':'storage_preflight','base_revision':BASE_REVISION,
        'observed_base_parameter_count':parameters,'observed_base_weight_bytes':weights,
        'estimated_checkpoint_bytes':checkpoint,'peak_simultaneous_native_checkpoints':3,
        'estimated_standalone_publication_bytes':weights,'estimated_new_evidence_reserve_bytes':evidence,
        'native_workflow_peak_planning_bytes':peak,
        'observed_current_cache_checkpoint_unique_bytes':present,
        'required_additional_bytes':required,'xet_cross_repo_dedup_assumed':False,
        'capacity_is_declared_budget_not_live_billing_quota':True,
        'reason':'Peak is max(three native checkpoints, two checkpoints plus standalone export). Current verified cache checkpoint bytes are deducted only from additional planned demand.'}
    path=write_json(Path(output)/'workflow/storage_capacity_plan.json',plan)
    store.save([path],{'workflow':{'storage_capacity_plan':plan}},'Record native storage peak before GPU/curation work')
    check=getattr(store,'storage_preflight',None)
    if not callable(check):
        raise RuntimeError('Native physical storage capacity/retirement preflight is not available; expensive phases remain blocked.')
    from v6_storage_guard import require_capacity
    receipt=require_capacity(store, checkpoint, phase='next_complete_native_checkpoint_preflight')
    if receipt.get('status')!='completed' or receipt.get('verified') is not True:
        raise RuntimeError('The advisory storage planning calculation did not verify its observations.')
    if receipt.get('sufficient_declared_budget') is False:
        print('[V6 storage] The conservative whole-run forecast exceeds the documented/declared planning bound. '
              'This is not a live quota observation. Exact new payload bytes will be checked before every native upload; '
              'additional capacity may be needed and completion is not guaranteed.',flush=True)
    return {'status':'completed','plan':plan,'capacity_receipt':receipt,
            'predicted_fit':receipt.get('sufficient_declared_budget'),
            'next_checkpoint_planning_fit_verified':True,
            'capacity_adequacy_verified':False,'live_account_quota_verified':False}


def _progress(store):
    files = store.state.get('files', {})
    curation = store.state.get('curation',{}).get('reference',{})
    return {'reference_outcomes': curation.get('reference_outcomes',0),
        'accepted_references': curation.get('accepted',0),
        'preview_observations': curation.get('preview_audited_rows',0),
        'curation_evidence_files':sum(name.startswith(('curation/','lineage/v5_evidence/')) for name in files),
        'optimizer_steps': store.state.get('full_parameter_training',{}).get('global_step',0),
        'benchmark_records': sum(name.startswith('v6_benchmarks/') for name in files),
        'gradient_records': sum(name.startswith('gradient_studies/') for name in files),
        'completed_phases': sorted(name for name,value in store.state.get('workflow',{}).get('phases',{}).items()
                                   if value.get('status') == 'completed')}


def reconcile(bundle, pause):
    from v6_drive_store import open_store as Store
    cfg,output = bundle['config'],bundle['output']
    # restore=False avoids replaying a pending mutation in this read-only proof.
    store = Store(output,cfg,restore=False)
    proof = store.reconcile()
    publication_progress = None
    if (pause or {}).get('repo_id') in (cfg['hf_repo_id'],cfg['hf_dataset_repo_id']):
        from v6_publish import reconcile_publications
        publication = reconcile_publications(cfg,output,store,pause=pause,reader=store.reader)
        publication_progress = publication.get('progress_token')
        proof.update(publication)
    progress = _progress(store)
    native_retirements = proof.get('progress_token',{}).get('native_retirements')
    if native_retirements is not None: progress['native_retirements'] = native_retirements
    if publication_progress is not None: progress['publication'] = publication_progress
    proof.update(progress_token=progress, mutation_resolution='resume_from_authoritative_state',
                 replay_original_request=False)
    return proof


def execute(bundle, phase):
    from v6_durable_store import freeze_legacy_source
    from v6_drive_store import open_store as Store
    cfg,output = copy.deepcopy(bundle['config']),Path(bundle['output'])
    store = Store(output,cfg)
    execution = cfg.get('execution_provenance')
    if execution is None:
        raise RuntimeError('Execution provenance is required for the storage visibility repair.')
    execution_path = 'workflow/executions/' + digest(execution) + '.json'
    if execution_path not in store.state['files']:
        record_path = write_json(output/execution_path, execution)
        store.save([record_path], {'workflow': {'active_execution_record': execution_path}},
                   'Register versioned grading and execution provenance; prior campaign preserved')
    if 'workflow/configuration.json' not in store.state['files']:
        path=write_json(output/'workflow/configuration.json',bundle)
        store.save([path], {'workflow':{'schema':SCHEMA,'completion_requires_original_gradient_study':True}},
                   'Verify independent V6 store before GPU/corpus work')
    else:
        registered=store.reader.json('workflow/configuration.json')
        if registered['definition'] != bundle['definition']:
            raise RuntimeError('The durable V6 campaign definition changed.')
    if phase == 'storage_preflight': value=_storage_preflight(cfg,output,store)
    elif phase == 'hardware_smoke': value=_hardware_smoke(cfg,output,store)
    elif phase == 'freeze_source' and cfg.get('ranked_selection'):
        from v6_topk import freeze_parent
        value=freeze_parent(cfg,output,store)
    elif phase == 'freeze_source':
        prior=store.reader.json('workflow/legacy_binding.json',None,required=False)
        if prior is None:
            legacy=freeze_legacy_source(bundle['legacy_config']['output_dir'],bundle['legacy_config'])
            value={'status':'completed','binding':legacy.binding,'inventory':legacy.inventory}
            path=write_json(output/'workflow/legacy_binding.json',legacy.binding)
            store.save([path],{'workflow':{'legacy_binding':legacy.binding}},'Freeze immutable original curation source once')
        else:
            legacy,binding=_legacy(bundle,store)
            value={'status':'completed','binding':binding,'immutable_source_reverified':True}
    elif phase == 'curate' and cfg.get('ranked_selection'):
        from v6_topk import select_saved
        value=select_saved(cfg,output,store)
        _curation_provenance(cfg,store)
    elif phase == 'curate':
        from v6_curation import run_curation
        legacy,binding=_legacy(bundle,store)
        from v6_preprocessing import PrefetchingReader, historical_replay_config
        fast_reader=PrefetchingReader(legacy,store.reader)
        replay_cfg=historical_replay_config(cfg)
        print('[preprocessing] Deterministic preview/historical replay checkpoints every ' + str(replay_cfg['reference_commit_every']) + ' rows; fresh render/judge checkpoints unchanged.',flush=True)
        value=run_curation(replay_cfg,output,store,legacy_reader=fast_reader,legacy_binding=binding,reader=store.reader)
        prefetch_path=write_json(output/'workflow/preprocessing_report.json',fast_reader.report())
        store.save([prefetch_path],{},'Record verified preprocessing transport measurements')
        if value.get('status') == 'completed': _curation_provenance(cfg,store)
    else:
        cfg['curation_provenance']=_curation_provenance(cfg,store)
        if phase == 'publish_dataset':
            from v6_publish import publish_dataset
            value=publish_dataset(cfg,output,store,store.reader.json('curation/curation_report.json'),reader=store.reader)
        elif phase == 'train':
            import v6_full_training as full
            value=full.run_training(cfg,output,store.reader.json('curation/accepted_train.json'),
                store.reader.json('data/dev_loss_rows.json'),store)
        elif phase == 'export': value=_native_export(cfg,output,store)
        elif phase == 'release_local_training_cache':
            core=previous(store,'verify_core')
            if core.get('verified') is not True: raise RuntimeError('Core release must be remotely verified before local snapshot eviction.')
            _ensure_export(cfg,output,store)
            removed=[]
            for slot in ('slot_a','slot_b','slot_c'):
                folder=output/'v6_training'/'checkpoints'/slot
                if folder.exists(): shutil.rmtree(folder); removed.append(slot)
            value={'status':'completed','local_slots_evicted':removed,'remote_checkpoints_preserved':True,
                   'standalone_export_preserved':True,'purpose':'Reserve bounded disk space for the required native gradient study.'}
        elif phase in ('publish_initial_model','publish_core_card','publish_study_card'):
            from v6_publish import publish_model
            exported=_ensure_export(cfg,output,store)
            benchmark=(previous(store,'publish_core_benchmarks') if phase=='publish_core_card' else
                       previous(store,'publish_study_benchmarks') if phase=='publish_study_card' else None)
            gradient=previous(store,'gradient_report') if phase=='publish_study_card' else None
            value=publish_model(cfg,output,store,previous(store,'train'),exported['receipt'],exported['folder'],
                previous(store,'publish_dataset'),benchmark_receipt=benchmark,gradient_report=gradient,reader=store.reader)
        elif phase.startswith('benchmark_'):
            import v6_benchmark_suite as bench
            _hydrate(store,'v6_benchmarks')
            if phase == 'benchmark_prepare':
                exported=_ensure_export(cfg,output,store); dev,test=_fixed_panels(store)
                value=bench.prepare_protocol(cfg,output,store.reader.json('curation/accepted_train.json'),
                    dev,test,_candidate(store,exported),store=store)
            else:
                protocol=store.reader.json('v6_benchmarks/protocol.json')
                if phase=='benchmark_rubrics': value=bench.freeze_rubrics(cfg,output,protocol,store=store)
                elif phase=='benchmark_base': value=bench.generate_policy(cfg,output,protocol,'base',store=store)
                elif phase=='benchmark_candidate':
                    exported=_ensure_export(cfg,output,store)
                    value=bench.generate_policy(cfg,output,protocol,'candidate',candidate_folder=exported['folder'],store=store)
                elif phase=='benchmark_execution': value=bench.evaluate_execution(cfg,output,protocol,store=store)
                elif phase=='benchmark_visual': value=bench.evaluate_visual(cfg,output,protocol,store=store)
                elif phase=='benchmark_aggregate': value=bench.aggregate_results(output,protocol,store=store)
                else: raise ValueError('Unknown benchmark phase.')
                if value is None:
                    value={'status':'completed','phase':phase,'frozen_protocol_sha256':protocol['protocol_sha256'],
                           'tracked_benchmark_files':sum(name.startswith('v6_benchmarks/') for name in store.state['files']),
                           'aggregate_release_verification_is_separate':True}
        elif phase in ('publish_core_benchmarks','publish_study_benchmarks'):
            from v6_publish import publish_benchmarks, gradient_evidence_paths
            extra=None
            if phase=='publish_study_benchmarks':
                report=previous(store,'gradient_report')
                if report.get('status') != 'completed' or report.get('computed_from_verified_records') is not True:
                    raise RuntimeError('The required original gradient study has not completed.')
                extra=gradient_evidence_paths(store,report['protocol_hash'])
            value=publish_benchmarks(cfg,output,store,previous(store,'benchmark_aggregate'),
                previous(store,'publish_initial_model'),reader=store.reader,extra_evidence=extra)
        elif phase.startswith('gradient_'):
            import v6_gradient_study as study
            import v6_gradient_evaluation as evaluation
            if phase=='gradient_prepare':
                initial=previous(store,'publish_initial_model')
                baseline={'repo_id':initial['repo_id'],'revision':initial['commit_sha'],'files':initial['files'],
                    'training_receipt':previous(store,'train'),'verified':True,
                    'standalone_reload_verified':initial['standalone_reload_verified']}
                if initial.get('storage_backend') == 'google_drive':
                    baseline.update(storage_backend='google_drive', revision_kind=initial['revision_kind'],
                        drive_manifest_sha256=initial['drive_manifest_sha256'],
                        drive_manifest_file_id=initial['drive_manifest_file_id'],
                        drive_folder_id=initial['drive_folder_id'],
                        inference_artifact_sha256=initial['inference_artifact_sha256'],
                        release_receipt=copy.deepcopy(initial))
                value=study.prepare(cfg,output,store,regular_sft=baseline)
            else:
                manifest=study.load_manifest(cfg,output,store)
                if phase=='gradient_rubrics': value=evaluation.run_rubrics(cfg,output,store,manifest)
                elif phase=='gradient_probes': value=study.run_probes(cfg,output,store,manifest)
                elif phase=='gradient_search': value=study.run_search(cfg,output,store,manifest)
                elif phase=='gradient_arms': value=study.run_arms(cfg,output,store,manifest)
                elif phase=='gradient_audit_generate': value=evaluation.run_generation(cfg,output,store,manifest,mode='audit')
                elif phase=='gradient_audit_judge': value=evaluation.run_judging(cfg,output,store,manifest,mode='audit')
                elif phase=='gradient_confirm_generate': value=evaluation.run_generation(cfg,output,store,manifest,mode='confirmation')
                elif phase=='gradient_confirm_judge': value=evaluation.run_judging(cfg,output,store,manifest,mode='confirmation')
                elif phase=='gradient_report': value=evaluation.build_reports(cfg,output,store,manifest)
                else: raise ValueError('Unknown gradient phase.')
        elif phase in ('verify_core','verify_everything'):
            from v6_publish import verify_release, gradient_evidence_paths
            exported=_ensure_export(cfg,output,store)
            value=verify_release(cfg,output,store,previous(store,'train'),exported['receipt'],
                previous(store,'publish_study_card' if phase=='verify_everything' else 'publish_core_card'),
                previous(store,'publish_dataset'),reader=store.reader)
            if phase=='verify_everything':
                import v6_gradient_study as study
                import v6_gradient_evaluation as evaluation
                manifest=study.load_manifest(cfg,output,store)
                actual=store.reader.json(manifest['study_dir']+'/evaluation/comparison_report.json')
                saved=previous(store,'gradient_report')
                if actual != saved or actual.get('status')!='completed' or actual.get('computed_from_verified_records') is not True:
                    raise RuntimeError('Final gradient report is missing, incomplete or changed.')
                required=('gradient_rubrics','gradient_probes','gradient_audit_generate','gradient_audit_judge',
                    'gradient_search','gradient_arms','gradient_confirm_generate','gradient_confirm_judge')
                for name in required:
                    record=previous(store,name)
                    if record.get('status')!='completed': raise RuntimeError('Required gradient phase incomplete: '+name)
                published=previous(store,'publish_study_benchmarks')
                publication=published.get('publication',{})
                index_path=publication.get('evidence_index_path')
                if not index_path or publication.get('verified') is not True:
                    raise RuntimeError('The gradient evidence has no verified immutable publication index.')
                from v6_publish import release_transport
                size=publication['files'][index_path]['size']
                if size>128*1024**2: raise RuntimeError('Gradient evidence index exceeds its bounded verification size.')
                raw=release_transport(cfg,output,store,create=False).read_small(
                    cfg['hf_repo_id'],'model',published['results_commit_sha'],index_path,maximum=max(1,size))
                index=json.loads(raw)
                expected=gradient_evidence_paths(store,manifest['protocol_hash'])
                if sorted(index.get('additional_gradient_study_evidence',[])) != sorted(expected):
                    raise RuntimeError('Published gradient evidence does not cover the exact required tracked observations.')
                for name in expected:
                    wanted=store.state['files'][name]; got=index['members'][name]
                    if any(got.get(key)!=wanted.get(key) for key in ('size','sha256')):
                        raise RuntimeError('Published gradient evidence bytes differ: '+name)
                value['gradient_study']={'status':'completed','verified':True,'protocol_hash':manifest['protocol_hash'],
                    'report_sha256':store.state['files'][manifest['study_dir']+'/evaluation/comparison_report.json']['sha256'],
                    'evidence_published_verified':True,'results_commit_sha':published['results_commit_sha'],
                    'observed_evidence_files':len(expected),'selected_published_model_from_confirmation':False}
        else: raise ValueError('Unknown workflow phase: '+phase)
    result=_save_result(store,output,phase,value)
    return value if phase=='verify_everything' else result


def pause_record(error):
    from v6_runall_controller import RetryableStepError
    from v6_durable_store import StoreTransportError
    from v5_hub_transport import HubTransportPause
    from v5_selective_restore import RecoveryBudgetExceeded
    if isinstance(error,(RetryableStepError,HubTransportPause)):
        return copy.deepcopy(error.record)
    if isinstance(error,RecoveryBudgetExceeded):
        return {'reason':'recovery batch time limit','mutation_outcome_unknown':False,
                'message':'Bounded source-read chunk completed; resume verified state.'}
    if isinstance(error,StoreTransportError):
        if isinstance(getattr(error,'record',None),dict): return copy.deepcopy(error.record)
        return {'reason':'http_transport_failure','request_method':'POST','mutation_outcome_unknown':True,
                'message':'Native store transport exhausted its bounded recovery; reconcile before resuming.'}
    # Only concrete transport exceptions qualify; deterministic/data/CUDA failures do not.
    status=getattr(getattr(error,'response',None),'status_code',None)
    module=type(error).__module__
    known=module.startswith(('requests.','httpx.','httpcore.','huggingface_hub.','urllib.'))
    if known and (status in {408,425,429,500,502,503,504} or
                  type(error).__name__ in {'Timeout','ReadTimeout','ConnectTimeout','ConnectionError','ConnectError','ReadError','URLError'}):
        return {'reason':'server_rate_limit' if status==429 else 'http_transport_failure',
                'request_method':'POST','mutation_outcome_unknown':True,'message':type(error).__name__}
    return None


def main():
    bundle_path,request_path=map(Path,sys.argv[1:3])
    bundle=json.loads(bundle_path.read_text()); request=json.loads(request_path.read_text())
    response=Path(request['response'])
    try:
        verify_sources(bundle['config']['source_hashes'],bundle['source_directory'])
        result=reconcile(bundle,request.get('pause')) if request['phase']=='reconcile' else execute(bundle,request['phase'])
        write_json(response,{'kind':'result','result':result})
        return 0
    except (KeyboardInterrupt,SystemExit): raise
    except Exception as error:
        record=pause_record(error)
        if record is not None:
            write_json(response,{'kind':'retryable','record':record}); return 75
        from v5_hub import safe_error
        message=type(error).__name__+': '+safe_error(error)
        detail=safe_error(traceback.format_exc())
        write_json(response,{'kind':'failed','error':message,'traceback':detail})
        diagnostic=Path(bundle['output'])/'workflow'/'diagnostics'/(request['phase']+'_'+uuid.uuid4().hex+'.json')
        write_json(diagnostic,{'phase':request['phase'],'error':message,'traceback':detail,
                              'status':'failed','not_a_completion_receipt':True})
        print('[V6 worker] '+message,flush=True)
        print('[V6 worker diagnostic BEGIN]', flush=True)
        print(detail, flush=True)
        print('[V6 worker diagnostic END]', flush=True)
        return 1


if __name__=='__main__': raise SystemExit(main())
