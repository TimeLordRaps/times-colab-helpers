"""Native full-parameter policy, real batched rollouts, bounded-memory updates.

One on-policy group-relative REINFORCE update is made per rollout window. There
is no stale-policy reuse, PPO clipping, KL reference, LoRA, or hidden retry loop.
The fixed completion-budget loss divisor avoids per-sample length division.
"""
from __future__ import annotations
import gc
import hashlib
import json
import math
from pathlib import Path
import time


def model_context_capacity(model, tokenizer):
    candidates = []
    for cfg in (model.config, getattr(model.config, 'text_config', None)):
        value = getattr(cfg, 'max_position_embeddings', None)
        if type(value) is int and 0 < value < 1_000_000_000:
            candidates.append(value)
    value = getattr(tokenizer, 'model_max_length', None)
    if type(value) is int and 0 < value < 1_000_000_000:
        candidates.append(value)
    if not candidates:
        raise RuntimeError('Native context capacity is not declared; no guessed limit is substituted.')
    return min(candidates)


def parameter_digest(model, torch):
    """Small fixed parameter slices prove an actual update without copying 19GB."""
    result = {}
    for name, value in model.named_parameters():
        if not value.is_floating_point():
            continue
        flat = value.detach().reshape(-1)
        if flat.numel():
            count=min(256,flat.numel())
            points=torch.arange(count,dtype=torch.long,device=flat.device)
            if count>1: points=points*(flat.numel()-1)//(count-1)
            raw = bytes(flat.index_select(0,points).cpu().contiguous().view(torch.uint8).tolist())
            result[name] = hashlib.sha256(raw).hexdigest()
    return result


class ChunkedLogProb:
    def __init__(self, model, *, chunk=32):
        import torch
        self.torch, self.model = torch, model
        self.backbone = getattr(model, 'model', None)
        self.head = model.get_output_embeddings()
        if not callable(self.backbone) or not callable(self.head):
            raise RuntimeError('Native architecture has no supported backbone/head split.')
        if type(chunk) is not int or chunk < 1:
            raise ValueError('Projection chunk must be a positive integer.')
        self.chunk = chunk

    def _head(self, hidden, targets):
        logits = self.head(hidden).float()
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - self.torch.logsumexp(logits, dim=-1)

    def for_batch(self, samples, *, differentiable):
        torch = self.torch
        device = self.model.get_input_embeddings().weight.device
        widths = [len(x['prompt_ids'])+len(x['completion_ids'])-1 for x in samples]
        if not widths or min(widths)<1 or any(not x['prompt_ids'] or not x['completion_ids'] for x in samples):
            raise ValueError('Each complete training row needs prompt and completion tokens.')
        pad = getattr(self.model.config, 'pad_token_id', None)
        if pad is None: pad = 0
        ids = torch.full((len(samples),max(widths)),pad,dtype=torch.long,device=device)
        mask = torch.zeros_like(ids)
        targets, positions, counts = [], [], []
        for row, sample in enumerate(samples):
            combined = sample['prompt_ids']+sample['completion_ids']
            ids[row,:widths[row]] = torch.tensor(combined[:-1], device=device)
            mask[row,:widths[row]] = 1
            positions.append(list(range(len(sample['prompt_ids'])-1,widths[row])))
            targets.extend(sample['completion_ids'])
            counts.append(len(sample['completion_ids']))
        target = torch.tensor(targets,dtype=torch.long,device=device)
        with torch.set_grad_enabled(differentiable):
            result = self.backbone(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True,
                                   output_hidden_states=False)
            hidden = getattr(result,'last_hidden_state',None)
            if hidden is None and isinstance(result,(tuple,list)): hidden=result[0]
            if not torch.is_tensor(hidden) or hidden.shape[:2] != ids.shape:
                raise RuntimeError('Backbone hidden-state shape differs.')
            selected = torch.cat([hidden[row].index_select(0,torch.tensor(where,device=device))
                                  for row,where in enumerate(positions)])
            parts=[]
            for offset in range(0,len(targets),self.chunk):
                h,y=selected[offset:offset+self.chunk],target[offset:offset+self.chunk]
                if differentiable:
                    from torch.utils.checkpoint import checkpoint
                    part=checkpoint(self._head,h,y,use_reentrant=False)
                else: part=self._head(h,y)
                parts.append(part)
            values=torch.cat(parts)
            if not torch.isfinite(values).all():
                raise RuntimeError('Nonfinite native token log probabilities.')
            if differentiable and not values.requires_grad:
                raise RuntimeError('Policy objective has detached gradients.')
            return list(values.split(counts))

    def verify_native(self, samples, tolerance=.06):
        torch=self.torch
        probes=[]
        for index,item in enumerate(samples[:2]):
            prompt=list(item['prompt_ids'][:12 if index==0 else 7])
            continuation=list(item['completion_ids'][:8 if index==0 else 5])
            if prompt and continuation: probes.append({'prompt_ids':prompt,'completion_ids':continuation})
        if not probes: raise RuntimeError('No real complete tokens for native parity check.')
        previous=self.model.training
        self.model.eval()
        errors=[]
        try:
            with torch.no_grad():
                got=self.for_batch(probes,differentiable=False)
                singles=[self.for_batch([probe],differentiable=False)[0] for probe in probes]
                print('[rlvr] parity batch-vs-single:', [
                    float((a-b).abs().max()) for a,b in zip(got,singles)],flush=True)
                for sample, observed in zip(probes,got):
                    values=sample['prompt_ids']+sample['completion_ids']
                    device=self.model.get_input_embeddings().weight.device
                    ids=torch.tensor([values[:-1]],dtype=torch.long,device=device)
                    out=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                                   logits_to_keep=0,return_dict=True)
                    logits=out.logits[0,len(sample['prompt_ids'])-1:].float()
                    target=torch.tensor(sample['completion_ids'],device=device)
                    expected=logits.gather(-1,target[:,None]).squeeze(-1)-torch.logsumexp(logits,dim=-1)
                    errors.append(float((expected-observed).abs().max()))
                    print('[rlvr] parity native-vs-single:',float((expected-singles[len(errors)-1]).abs().max()),flush=True)
            if max(errors)>tolerance or not all(math.isfinite(x) for x in errors):
                raise RuntimeError('Chunked/batched native-forward parity failed: '+str(errors))
            return {'passed':True,'max_abs_error':max(errors),'tolerance':tolerance,
                    'scope':'bounded true native-forward and batched-padding parity, not full-length capacity'}
        finally:
            self.model.train(previous)


def capacity_ladder(maximum):
    """Try each distinct whole-row size once, ending at one."""
    if type(maximum) is not int or maximum<1: raise ValueError('Capacity must be a positive integer.')
    values=[maximum]
    while values[-1]>1: values.append(max(1,values[-1]//2))
    return values


class OperatorBudgetExceeded(TimeoutError):
    """Cooperative deadline reached before any optimizer mutation."""


def optimizer_update(model, optimizer, engine, samples, advantages, *, max_completion_tokens,
                     max_grad_norm=1., microbatch_size='auto', allow_oom_recovery=True,deadline=None):
    """Exactly one optimizer mutation after a complete logical window.

    Unknown/zero-weight rows must be removed by the caller. On CUDA OOM before
    optimizer.step, discard the *entire* window and try the next distinct halved
    microbatch size, ending at one. No retry follows optimizer.step.
    """
    torch=engine.torch
    if not samples or len(samples)!=len(advantages) or not any(x != 0 for x in advantages):
        return {'updated':False,'reason':'empty_or_zero_advantage_window'}
    if any(not math.isfinite(x) for x in advantages):
        raise ValueError('Advantages must be finite.')
    maximum=len(samples) if microbatch_size=='auto' else int(microbatch_size)
    maximum=max(1,min(maximum,len(samples)))
    attempts=[]
    def budget_check():
        if deadline is not None and time.monotonic()>=deadline:
            optimizer.zero_grad(set_to_none=True)
            raise OperatorBudgetExceeded('Registered wall budget reached before optimizer mutation; complete gradient window discarded.')
    candidates=capacity_ladder(maximum) if allow_oom_recovery else [maximum]
    for trial,maximum in enumerate(candidates):
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        total=0.
        used=[]
        values=terms=loss=None
        try:
            for start in range(0,len(samples),maximum):
                budget_check()
                rows=samples[start:start+maximum]
                values=engine.for_batch(rows,differentiable=True)
                # Fixed divisor, identical for every sample, rather than 1/L_i.
                terms=[-logps.sum()*float(advantages[start+i])/(len(samples)*max_completion_tokens)
                       for i,logps in enumerate(values)]
                loss=torch.stack(terms).sum()
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite policy loss.')
                total+=float(loss.detach())
                loss.backward()
                used.append(len(rows))
                del values,terms,loss
            grad_norm=torch.nn.utils.clip_grad_norm_(list(model.parameters()),max_grad_norm,error_if_nonfinite=True)
        except torch.cuda.OutOfMemoryError as exc:
            attempts.append({'microbatch':maximum,'status':'cuda_oom_before_optimizer','seconds':time.monotonic()-started})
            optimizer.zero_grad(set_to_none=True)
            values=terms=loss=None
            gc.collect()
            torch.cuda.empty_cache()
            if trial==len(candidates)-1:
                raise RuntimeError('Full-parameter backward did not fit the finite capacity ladder %s; no optimizer update was made.' % candidates) from exc
            print('[rlvr] Backward microbatch %d exhausted VRAM; discarding the complete gradient window and trying %d.' % (maximum,candidates[trial+1]),flush=True)
            continue
        before=parameter_digest(model,torch)
        budget_check()
        # An optimizer exception can be a partial mutation. It propagates and
        # resume starts from the last complete saved checkpoint, never retries.
        optimizer.step()
        after=parameter_digest(model,torch)
        changed=[name for name in before if before[name]!=after[name]]
        optimizer.zero_grad(set_to_none=True)
        if not changed:
            raise RuntimeError('Optimizer returned without an observed change in registered parameter probes.')
        attempts.append({'microbatch':maximum,'status':'completed','seconds':time.monotonic()-started})
        return {'updated':True,'loss':total,'gradient_norm':float(grad_norm),'row_count':len(samples),
                'completion_tokens':sum(len(x['completion_ids']) for x in samples),
                'microbatches':used,'attempts':attempts,
                'peak_vram_bytes':int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                'changed_parameter_probe_count':len(changed),'changed_parameter_probes':changed,
                'probe_scope':'256 evenly spaced values per floating tensor; not a full tensor digest',
                'full_parameters_optimizer_enabled':True,'adapter_training':False,
                'algorithm':'single_update_on_policy_group_relative_reinforce',
                'loss_normalization':'scorable_rows_times_registered_maximum_completion_tokens',
                'ppo_clipping':False,'kl_penalty':0.}


class NativePolicy:
    @classmethod
    def frozen_view(cls, model, processor, config):
        """Use the frozen judge's exact base weights for baseline generation."""
        import torch
        value=object.__new__(cls)
        value.torch,value.config,value.trainable=torch,config,False
        value.model,value.processor=model,processor
        value.tokenizer=getattr(processor,'tokenizer',processor)
        if value.tokenizer.pad_token_id is None: value.tokenizer.pad_token=value.tokenizer.eos_token
        value.context_capacity=model_context_capacity(model,value.tokenizer)
        value.parameter_count=sum(p.numel() for p in model.parameters())
        value.optimizer,value.parity=None,None
        value.deadline=None
        value.engine=ChunkedLogProb(model,chunk=int(config.get('training',{}).get('head_chunk_tokens',32)))
        return value

    def __init__(self, model_dir, config, *, trainable):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch,self.config,self.trainable=torch,config,trainable
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The real native experiment requires a BF16 CUDA GPU.')
        self.processor=AutoProcessor.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        self.tokenizer=getattr(self.processor,'tokenizer',self.processor)
        self.model=AutoModelForImageTextToText.from_pretrained(model_dir,dtype=torch.bfloat16,
            local_files_only=True,trust_remote_code=False,device_map={'':'cpu'},low_cpu_mem_usage=True,
            attn_implementation='sdpa')
        if getattr(self.model,'peft_config',None): raise RuntimeError('Adapters are not permitted.')
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token=self.tokenizer.eos_token
        for value in self.model.parameters(): value.requires_grad_(trainable)
        for module in self.model.modules():
            if isinstance(module,torch.nn.Dropout): module.p=0.
            if isinstance(getattr(module,'attention_dropout',None),(float,int)):
                module.attention_dropout=0.
        for cfg in (self.model.config,getattr(self.model.config,'text_config',None)):
            if cfg is not None and isinstance(getattr(cfg,'attention_dropout',None),(float,int)):
                cfg.attention_dropout=0.
        self.context_capacity=model_context_capacity(self.model,self.tokenizer)
        self.parameter_count=sum(p.numel() for p in self.model.parameters())
        if trainable:
            persistent=sum(p.numel()*(6 if p.numel()>=4096 else 12) for p in self.model.parameters())
            total=torch.cuda.get_device_properties(0).total_memory
            if persistent+8*1024**3>total:
                raise RuntimeError('Full-parameter weights, gradients, Adam8bit state and minimum activation reserve need %.1f GiB; GPU has %.1f GiB.' % ((persistent+8*1024**3)/1024**3,total/1024**3))
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            if not self.model.is_gradient_checkpointing: raise RuntimeError('Gradient checkpointing was not enabled.')
        self.engine=ChunkedLogProb(self.model,chunk=int(config.get('training',{}).get('head_chunk_tokens',32)))
        self.optimizer=None
        self.parity=None
        self.deadline=None

    def activate(self):
        self.model.to('cuda')

    def park(self):
        if self.optimizer is not None: self.optimizer.zero_grad(set_to_none=True)
        self.model.to('cpu')
        gc.collect()
        self.torch.cuda.empty_cache()

    def create_optimizer(self):
        if not self.trainable: raise ValueError('A baseline policy has no optimizer.')
        import bitsandbytes as bnb
        tc=self.config.get('training',{})
        params=list(self.model.parameters())
        if not all(p.requires_grad for p in params): raise RuntimeError('A native parameter was silently frozen.')
        self.optimizer=bnb.optim.AdamW8bit(params,lr=float(tc.get('learning_rate',1e-6)),
                                         weight_decay=float(tc.get('weight_decay',0.)))
        registered={id(p) for group in self.optimizer.param_groups for p in group['params']}
        if registered!={id(p) for p in params}: raise RuntimeError('Optimizer parameter coverage differs.')
        return self.optimizer

    def generate(self,tasks,*,seed):
        from harness.contracts import build_scene_messages,encode_scene_prompt,SCENE_SYSTEM_PROMPT
        from transformers import GenerationConfig,StoppingCriteria,StoppingCriteriaList
        torch=self.torch
        experiment_system=SCENE_SYSTEM_PROMPT+(
            ' Use exactly one thinking block, <think>...</think>, followed by exactly one fenced html block. '
            'If the chat template already opens <think>, continue that block and close it once. '
            'Put no extra prose before or after the final fenced HTML document. '
            'Do not insert additional thinking delimiters inside the thinking block.')
        encoded=[encode_scene_prompt(self.tokenizer,build_scene_messages(task,system_prompt=experiment_system),enable_thinking=True) for task in tasks]
        width=max(len(x['prompt_ids']) for x in encoded)
        maximum=self.config.get('operator_budgets',{}).get('maximum_completion_tokens',65536)
        think_max=self.config.get('operator_budgets',{}).get('maximum_thinking_tokens',49152)
        budget=min(maximum,self.context_capacity-width)
        if budget<=0: raise ValueError('Prompt leaves no output context.')
        eos=self.model.generation_config.eos_token_id
        eos=list(eos) if isinstance(eos,(list,tuple)) else [eos]
        if any(type(x) is not int for x in eos): raise RuntimeError('EOS tokens are not declared.')
        pad=self.tokenizer.pad_token_id
        ids=torch.full((len(tasks),width),pad,dtype=torch.long,device='cuda')
        mask=torch.zeros_like(ids)
        for row,item in enumerate(encoded):
            ids[row,-len(item['prompt_ids']):]=torch.tensor(item['prompt_ids'],device='cuda')
            mask[row,-len(item['prompt_ids']):]=1
        inherited=[x['inherited_thinking_open'] for x in encoded]
        open_id=self.config.get('response_contract',{}).get('think_open_token_id',248068)
        close_id=self.config.get('response_contract',{}).get('think_close_token_id',248069)
        class ThinkBudget(StoppingCriteria):
            def __init__(self):
                self.open=torch.tensor(inherited,dtype=torch.bool,device='cuda')
                self.closed=torch.zeros(len(tasks),dtype=torch.bool,device='cuda')
                self.count=torch.zeros(len(tasks),dtype=torch.long,device='cuda')
            def __call__(self,input_ids,scores,**kwargs):
                # Incremental GPU tensors avoid copying the growing continuation
                # to CPU on every token (which would make long thinking quadratic).
                last=input_ids[:,-1]
                self.closed|=self.open & (last==close_id)
                self.count+=self.open & ~self.closed & (last!=open_id)
                self.open|=last==open_id
                return self.open & ~self.closed & (self.count>=think_max)
        # Unfiltered temperature1 sampling matches the differentiable policy
        # log probabilities used by the single on-policy update.
        remaining=None if self.deadline is None else self.deadline-time.monotonic()
        if remaining is not None and remaining<=0: raise TimeoutError('Registered experiment wall budget is exhausted.')
        generation=GenerationConfig(max_new_tokens=budget,do_sample=True,temperature=1.,top_p=1.,top_k=0,
            repetition_penalty=1.,num_beams=1,num_return_sequences=1,eos_token_id=eos,pad_token_id=pad,
            use_cache=True,output_scores=False,return_dict_in_generate=False,max_time=remaining)
        self.model.eval()
        for cfg in (self.model.config,getattr(self.model.config,'text_config',None)):
            if cfg is not None: cfg.use_cache=True
        started=time.monotonic()
        print('[rlvr] Real parallel rollout: %d rows, %d prompt width, %d completion budget.' % (len(tasks),width,budget),flush=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.inference_mode():
            torch.manual_seed(seed)
            output=self.model.generate(input_ids=ids,attention_mask=mask,generation_config=generation,
                stopping_criteria=StoppingCriteriaList([ThinkBudget()]),logits_to_keep=1)
        output=output.sequences if hasattr(output,'sequences') else output
        if output.shape[0]!=len(tasks) or not torch.equal(output[:,:width],ids):
            raise RuntimeError('Batched generation lost its padded prompts or row count.')
        seconds=time.monotonic()-started
        results=[]
        for row,raw_tokens in enumerate(output[:,width:].tolist()):
            stop=next((i for i,v in enumerate(raw_tokens) if v in eos),None)
            # A custom stopping criterion is followed by padding in later batch
            # steps. Trim that padding only after the measured think budget.
            think_start=0 if inherited[row] else (raw_tokens.index(open_id)+1 if open_id in raw_tokens else None)
            think_stop=think_start+think_max if think_start is not None else None
            limited_think=(think_stop is not None and close_id not in raw_tokens[think_start:think_stop] and len(raw_tokens)>=think_stop)
            tokens=raw_tokens[:stop+1] if stop is not None else raw_tokens[:think_stop] if limited_think else raw_tokens
            eos_seen=stop is not None and not (limited_think and stop>=think_stop)
            if limited_think and not eos_seen: tokens=raw_tokens[:think_stop]
            decoded=tokens[:-1] if eos_seen else tokens
            raw=self.tokenizer.decode(decoded,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            timed_out=remaining is not None and seconds>=remaining and not eos_seen
            reason='eos' if eos_seen else 'time_limit' if timed_out else 'thinking_budget' if limited_think else 'context_limit' if budget<maximum else 'token_budget'
            results.append({'raw':raw,'prompt_ids':encoded[row]['prompt_ids'],'completion_ids':tokens,
                'inherited_thinking_open':inherited[row],'assistant_prefix':encoded[row]['assistant_prefix'],
                'chat_template_sha256':encoded[row]['chat_template_sha256'],
                'prompt_ids_sha256':encoded[row]['prompt_ids_sha256'],'finish_reason':reason,'eos_seen':eos_seen,
                'seed':seed,'batch_row':row,'batch_size':len(tasks),'generation_seconds':seconds/len(tasks),
                'operator_interrupted':timed_out,
                'batch_generation_seconds':seconds,'sampling':{'temperature':1.,'top_p':1.,'top_k':0},
                'context_capacity':self.context_capacity,'effective_max_completion_tokens':budget})
        return results

    def update(self,samples,advantages):
        if not self.trainable or self.optimizer is None: raise RuntimeError('Trainable optimizer is not initialized.')
        self.activate()
        self.model.train()
        for cfg in (self.model.config,getattr(self.model.config,'text_config',None)):
            if cfg is not None: cfg.use_cache=False
        if self.parity is None: self.parity=self.engine.verify_native(samples)
        tc=self.config.get('training',{})
        return optimizer_update(self.model,self.optimizer,self.engine,samples,advantages,
            max_completion_tokens=self.config.get('operator_budgets',{}).get('maximum_completion_tokens',65536),
            max_grad_norm=float(tc.get('max_grad_norm',1.)),microbatch_size=tc.get('microbatch_size','auto'),
            deadline=self.deadline)
