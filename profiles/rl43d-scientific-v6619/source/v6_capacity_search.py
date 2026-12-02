"""Matched-panel capacity search with measured, batch-aware stress deadlines.

Every selected size still needs a complete full-output memory test, at least
80% protocol-valid results on the same unique examples, and downstream visual
controls. Synthetic repetitions are disclosed, never independent evidence.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict
import v5_reference_autotune as base

REVISION='rl43d-matched-capacity-search.v1'


def stress_deadline(short, output_tokens, *, floor=300., ceiling=3600.):
    """An estimate bounds the test; only the actual full test certifies capacity."""
    if not short: return min(ceiling,max(floor,600.))
    elapsed=float(short.get('initial_generation_seconds',short.get('generation_seconds',0.)))
    first=short.get('first_token_seconds')
    rows=short.get('rows',[])
    positions=min((r.get('returned_output_positions',0) for r in rows),default=0)
    if positions<=1 or elapsed<=0: return min(ceiling,max(floor,600.))
    if not isinstance(first,(int,float)) or not 0<=first<elapsed:
        predicted=elapsed*output_tokens/positions
    else:
        predicted=first+(output_tokens-1)*(elapsed-first)/(positions-1)
    return min(float(ceiling),max(float(floor),math.ceil(predicted*1.35+30.)))


class MatchedPanelAutotuner(base._Autotuner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.short_records={}
        self.report.update(search_schedule_revision=REVISION,
            ordinary_panel_policy='same unique profiles at every size; repeats for occupancy are disclosed',
            deadline_policy='stress deadlines use observed prefill/decode and are capped; ordinary production deadlines unchanged',
            production_schema_retry_cost_included=True)

    def _requests_for(self,indices):
        group=[]
        for index in indices:
            profile=self.profiles[index]
            request=copy.deepcopy(self.requests[profile['source_index']])
            request['autotune_source_request_fingerprint']=profile['source_request_fingerprint']
            request['capacity_page_index']=profile.get('capacity_page_index',0)
            group.append(request)
        return group

    def _allowance(self,phase,size):
        ceiling=float(self.policy.get('adaptive_full_probe_ceiling_seconds',3600.))
        if phase=='ordinary': return float(self.backend.policy['max_generation_seconds'])
        if phase=='full_stress':
            return stress_deadline(self.short_records.get(size),self.backend.policy['max_new_tokens'],
                floor=float(self.policy['full_probe_max_seconds']),ceiling=ceiling)
        # A larger prefill must not be killed by the old singleton 90-second cap.
        smaller=[p for n,p in self.short_records.items() if n<size and self._safe(p)]
        predicted=float(self.policy['short_probe_max_seconds'])
        if smaller:
            recent=smaller[-1]
            predicted=max(predicted,1.5*float(recent.get('generation_seconds',0))*size/max(1,recent['actual_batch_size'])+30.)
        return min(600.,predicted)

    def _probe(self,phase,size,*,indices=None,seconds_override=None):
        seconds=float(seconds_override if seconds_override is not None else self._allowance(phase,size))
        if self._remaining()<seconds+5:
            self.time_limited=True
            return None
        if base._sha(base.runtime_binding(self.backend))!=self.report['runtime_binding_fingerprint']:
            raise RuntimeError('Runtime identity changed during matched-panel capacity search.')
        tokens=self.policy['short_probe_tokens'] if phase=='short_stress' else self.backend.policy['max_new_tokens']
        group=self._requests_for(indices if indices is not None else [i%len(self.profiles) for i in range(size)])
        ids=[x['autotune_source_request_fingerprint'] for x in group]
        root=self.root/'probes'/f'{len(self.probes):03d}_{phase}_b{len(group)}'
        print(f'[matched autotune] {phase} batch={len(group)} deadline={seconds:.0f}s; '
              f'{len(set(ids))} unique inputs; {len(ids)-len(set(ids))} repeats',flush=True)
        try:
            record=base.probe_reference_batch(self.backend,group,root,phase=phase,
                output_tokens=tokens,max_seconds=seconds,deadline_unix=self.deadline)
        except base.FatalCudaExecutionError:
            self.report.update(status='fatal_cuda_error');self._save();raise
        path=root/'probe.json'
        record.update(probe_path=str(path),probe_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            unique_representative_count=len(set(ids)),repeated_representative_rows=len(ids)-len(set(ids)),
            panel_request_fingerprints=ids,probe_deadline_seconds=seconds)
        self.probes.append(record)
        if phase=='short_stress':
            self.short_count+=1; self.short_records[size]=record
        if phase=='full_stress': self.full_count+=1
        print('[matched autotune result] '+json.dumps({k:record.get(k) for k in
            ('phase','actual_batch_size','status','full_output_budget_exercised','valid_json_rows',
             'valid_json_fraction','generation_seconds','output_tokens_per_generation_second')},sort_keys=True),flush=True)
        if any(r.get('validation_error') for r in record.get('rows',[])) or record.get('error'):
            print('[matched validation] '+base.capacity_failure_summary({'probes':[record]})+'; evidence='+str(path),flush=True)
        self._save()
        return record

    def _full_and_normal(self,size):
        if size in self.candidates: return self.full_safe.get(size)
        if size not in self.full_safe:
            if self.full_count>=self.policy['maximum_full_probes']: return None
            full=self._probe('full_stress',size)
            if (full and full.get('status')=='inconclusive_incomplete_generation'
                and full.get('headroom',{}).get('passes') is True
                and self.full_count<self.policy['maximum_full_probes']):
                # One bounded extension of a progressing timed-out stress test.
                # No token budget reduction and no false memory certification.
                new_limit=stress_deadline(full,self.backend.policy['max_new_tokens'],
                    floor=full.get('probe_deadline_seconds',600.)*1.25,
                    ceiling=float(self.policy.get('adaptive_full_probe_ceiling_seconds',3600.)))
                if new_limit>full.get('probe_deadline_seconds',0)+1:
                    retry=self._probe('full_stress',size,seconds_override=new_limit)
                    if retry is not None: full=retry
            if not self._safe(full) or not full.get('full_output_budget_exercised'): return full
            self.full_safe[size]=full
        full=self.full_safe[size]
        ordinary=[]; n=len(self.profiles)
        for _ in range(self.policy['ordinary_probe_repetitions']):
            if size<n:
                groups=[list(range(i,min(n,i+size))) for i in range(0,n,size)]
            else:
                groups=[[i%n for i in range(size)]]
            for group in groups:
                record=self._probe('ordinary',len(group),indices=group)
                if record is None: break
                ordinary.append(record)
            else: continue
            break
        observations=defaultdict(list)
        elapsed=sum(float(p.get('generation_seconds',0)) for p in ordinary)
        valid=sum(int(p.get('valid_json_rows') or 0) for p in ordinary)
        total=sum(int(p.get('actual_batch_size') or 0) for p in ordinary)
        for record in ordinary:
            ids=record['panel_request_fingerprints']
            for ident,row in zip(ids,record.get('rows',[])):
                observations[ident].append(row.get('valid_json_assessment') is True)
        expected={p['source_request_fingerprint'] for p in self.profiles}
        fraction=sum(sum(observations[i])/len(observations[i]) for i in expected)/len(expected) if expected and set(observations)==expected else 0.
        count_expected=(math.ceil(n/size) if size<n else 1)*self.policy['ordinary_probe_repetitions']
        complete=(len(ordinary)==count_expected and all(self._safe(p) for p in ordinary)
                  and set(observations)==expected)
        eligible=bool(complete and fraction>=self.policy['minimum_throughput_valid_fraction'] and valid and elapsed>0)
        candidate={'batch_size':size,'memory_safe_at_full_output_budget':True,
            'eligible_for_selection':eligible,'valid_json_rows':valid,'total_rows':total,
            'valid_json_fraction':fraction,'ordinary_repetitions_observed':self.policy['ordinary_probe_repetitions'] if complete else 0,
            'unique_panel_rows':len(expected),'matched_panel_ids':sorted(expected),
            'unique_panel_per_id_validity':{i:sum(v)/len(v) for i,v in sorted(observations.items())},
            'repeated_rows_are_independent_evidence':False,
            'valid_rows_per_gpu_generation_second':valid/elapsed if elapsed>0 else None,
            'generation_seconds':elapsed,'full_probe_path':full['probe_path'],
            'ordinary_probe_paths':[p['probe_path'] for p in ordinary],
            'full_peak_allocated_bytes':full['memory_after']['peak_allocated_bytes'],
            'full_peak_reserved_bytes':full['memory_after']['peak_reserved_bytes'],
            'observed_free_bytes_bound':full['headroom']['conservative_observed_free_bytes'],
            'required_headroom_bytes':full['headroom']['required_free_bytes'],
            'reason':'eligible' if eligible else 'incomplete_or_failed_normal_probes' if not complete else 'normal_json_validity_below_policy',
            'production_schema_retry_cost_included':True,
            'throughput_scope':'generation plus the normal bounded schema retry; no rendering or remote checkpoint'}
        self.candidates[size]=candidate
        print('[matched candidate] '+json.dumps({k:candidate[k] for k in ('batch_size','unique_panel_rows','valid_json_fraction',
            'eligible_for_selection','valid_rows_per_gpu_generation_second','reason')},sort_keys=True),flush=True)
        self._save();return full

    def run(self):
        if self.binding['device']['cuda_available'] is not True:
            self.report.update(status='inconclusive_no_safe_configuration',reason='live_cuda_required');self._save();return self.report
        self.profiles,exclusions=base.profile_requests(self.backend,self.requests,self.root/'representatives')
        self.report.update(representative_profiles=self.profiles,representative_exclusions=exclusions,
            unique_representative_count=len({p['source_request_fingerprint'] for p in self.profiles}),
            representative_selection_uses_quality_scores=False)
        if not self.profiles:
            self.report.update(status='inconclusive_no_safe_configuration',reason='no_eligible_executed_representatives');self._save();return self.report
        self._save(); size=1; short_safe=[]; boundary=None; stop=None; non_improving=0;best=0.
        cap=min(self.policy['search_maximum_batch_size'],self.backend.policy['maximum_batch_size'])
        while size<=cap and self.full_count<self.policy['maximum_full_probes']:
            if self.short_count>=self.policy['maximum_short_probes']: stop='short_probe_limit';break
            short=self._probe('short_stress',size)
            if not self._safe(short):
                boundary=size if self._unsafe(short) else None
                stop='measured_memory_boundary' if boundary else 'declared_search_time_budget' if self.time_limited else 'inconclusive_short_probe';break
            short_safe.append(size)
            full=self._full_and_normal(size)
            if self._unsafe(full): boundary=size;stop='full_output_memory_boundary';break
            if not self._safe(full) or not full.get('full_output_budget_exercised'):
                stop='declared_search_time_budget' if self.time_limited else 'full_output_deadline_unresolved_not_memory_boundary';break
            candidate=self.candidates.get(size,{})
            if candidate.get('eligible_for_selection'):
                rate=candidate['valid_rows_per_gpu_generation_second']
                non_improving=0 if rate>best*1.03 else non_improving+1
                best=max(best,rate)
                if non_improving>=2:stop='measured_valid_throughput_plateau';break
            elif candidate.get('reason')=='incomplete_or_failed_normal_probes' and self.time_limited:
                stop='declared_search_time_budget';break
            if size==cap:stop='declared_search_ceiling';break
            size=min(cap,size*2)
        self.report['short_scan']={'safe_tested_batch_sizes':short_safe,'largest_safe_tested_batch_size':max(short_safe,default=None),
            'smallest_observed_unsafe_upper_bound':boundary,'stop_reason':stop or 'full_probe_limit','maximum_capacity_established':False}
        eligible=[p for p in self.candidates.values() if p['eligible_for_selection']]
        self.report.update(largest_full_output_verified_batch_size=max(self.full_safe,default=None),
            largest_throughput_eligible_batch_size=max((p['batch_size'] for p in eligible),default=None))
        if not eligible:
            self.report.update(status='inconclusive_schema_validation' if self.candidates and not self.time_limited else 'time_budget' if self.time_limited else 'inconclusive_no_safe_configuration',
                reason='No batch passed full-cache safety and the matched-panel validation gate. No forced serial fallback.')
            self.report['failure_summary']=base.capacity_failure_summary(self.report)
        else:
            chosen=min(eligible,key=lambda p:(-p['valid_rows_per_gpu_generation_second'],p['full_peak_reserved_bytes'],p['batch_size']))
            full=self.full_safe[chosen['batch_size']];width=full['input_width'];n=chosen['batch_size']
            self.report.update(status='selected',selected_batch_size=n,selected_candidate=copy.deepcopy(chosen),
                selected_runtime_limits={'maximum_batch_size':n,'maximum_padded_input_tokens':n*width,
                    'maximum_padded_input_and_completion_tokens':n*(width+self.backend.policy['max_new_tokens']),
                    'maximum_profile_prompt_tokens':width,'maximum_profile_pixel_patches':max(p['pixel_patches'] for p in self.profiles),
                    'maximum_total_input_pixel_patches':full['total_input_pixel_patches'],
                    'required_headroom_bytes':chosen['required_headroom_bytes']},
                selected_full_probe_sha256=full['probe_sha256'],
                selection_interpretation='Fastest measured protocol-valid rows/sec including bounded retries, on the same unique panel. Full-output safety and selected-size visual controls required. Not a global optimum.')
        self._save();return self.report
