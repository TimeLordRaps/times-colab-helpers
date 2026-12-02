"""Resumable reasoning-plus-code SFT and matched collection for RL43D V5.

Heavy imports happen only inside the GPU worker, with Unsloth before Torch.
The parent restores CampaignStore before calling run_training/collect_generations.
Language LoRA is trained; the vision encoder remains frozen. Pixel-conditioned
learner supervision is not claimed by this text-reasoning/code experiment.
"""
from __future__ import annotations
import copy, gc, hashlib, json, math, os, random, re, time, traceback
from pathlib import Path
from contextlib import nullcontext

BASE_MODEL="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
BASE_REVISION="1f09ddcc1a0ea45751ae0dfe2af20d533168c46f"
SCHEMA="rl43d-student-v5.0"
DEFAULTS={"seed":3407,"max_seq_length":262144,"max_training_sequence_tokens":262144,
    "lora_r":64,"lora_alpha":128,"sft_epochs":2,"gradient_accumulation_steps":4,
    "sft_learning_rate":2e-5,"sft_min_learning_rate":2e-6,"warmup_ratio":.05,
    "weight_decay":.01,"max_grad_norm":1.,"sft_eval_every_steps":50,
    "checkpoint_every_steps":25,"checkpoint_every_seconds":900,"early_stopping_patience":2,"early_stopping_min_delta":0.,
    "dev_loss_samples":32,"head_chunk_tokens":128,"native_parity_tolerance":.06,
    "optimizer":"adamw8bit","max_oom_quarantines":16,"generation_max_new_tokens":65536,
    "max_generation_seconds":7200,"checkpoint_reserve_seconds":180}

def safe_error(value):
    text=str(value)
    for name in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN"):
        secret=os.environ.get(name)
        if secret:text=text.replace(secret,"[REDACTED_TOKEN]")
    return re.sub(r"\bhf_[A-Za-z0-9]{8,}\b","[REDACTED_TOKEN]",text)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()

def json_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def resolve_config(cfg):
    out={**DEFAULTS,**dict(cfg)}
    if out.get("model_id",BASE_MODEL)!=BASE_MODEL or out.get("model_revision",BASE_REVISION)!=BASE_REVISION:
        raise ValueError("Learner base revision differs from this experiment.")
    if out["max_seq_length"]!=262144 or out.get("enable_thinking",True) is not True:
        raise ValueError("Require context ceiling 262144 and enable_thinking=True.")
    for key in ("max_training_sequence_tokens","lora_r","lora_alpha","sft_epochs","gradient_accumulation_steps",
                "sft_eval_every_steps","checkpoint_every_steps","early_stopping_patience","head_chunk_tokens","generation_max_new_tokens","max_oom_quarantines"):
        value=out[key]
        if isinstance(value,bool) or not isinstance(value,int) or value<1:raise ValueError(key+" must be a positive integer.")
    if max(out["max_training_sequence_tokens"],out["generation_max_new_tokens"])>262144:
        raise ValueError("Token admission exceeds context.")
    for key in ("sft_learning_rate","sft_min_learning_rate","max_grad_norm","max_generation_seconds","checkpoint_every_seconds"):
        value=out[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError(key+" must be positive and finite.")
    if out["sft_min_learning_rate"]>out["sft_learning_rate"]:raise ValueError("Learning-rate floor exceeds peak.")
    if not 0<=out["warmup_ratio"]<1:raise ValueError("Invalid warmup ratio.")
    if out["dev_loss_samples"] is not None and (not isinstance(out["dev_loss_samples"],int) or out["dev_loss_samples"]<1):
        raise ValueError("dev_loss_samples must be positive or None for all.")
    return out

def row_id(row,index=0):return str(row.get("task_id",row.get("source_id",row.get("id",index))))

def _answer_only_repair(row):
    lineage=row.get("repair_lineage") or {}
    return (row.get("target_kind")=="teacher_improved_complete_target" and
        row.get("reasoning_kind")=="answer_only_repair_no_inherited_trace" and row.get("synthetic_reasoning") is False and
        row.get("partition")=="train" and row.get("source_split")=="train" and
        lineage.get("old_reasoning_reused_for_supervision") is False and
        (lineage.get("acceptance") or {}).get("accepted") is True)

def canonical_messages(row,include_target=True):
    """Preserve actual supplied reasoning; never synthesize a missing trace."""
    from v5_generation import build_messages,extract_complete_html
    supplied=row.get("messages")
    if supplied is not None:
        if not isinstance(supplied,list) or len(supplied)<2:raise ValueError("messages must be a conversation.")
        messages=copy.deepcopy(supplied)
        if messages[-1].get("role")=="assistant":target,prompt=messages[-1],messages[:-1]
        else:target,prompt=None,messages
    else:target,prompt=None,copy.deepcopy(row.get("prompt_messages") or build_messages(row))
    if not prompt or prompt[-1].get("role")!="user":raise ValueError("Prompt must end in a user task.")
    if not include_target:return prompt
    if target is None:
        response=row.get("target_response",row.get("response",row.get("assistant_content")))
        if response is None:
            document=row.get("reference_html","")
            if not extract_complete_html(document):raise ValueError("No complete source HTML target.")
            response="```html\n"+document+"\n```"
        target={"role":"assistant","content":response,"reasoning_content":row.get("reasoning_content",row.get("reasoning",""))}
    if not isinstance(target.get("content"),str) or not extract_complete_html(target["content"]):
        raise ValueError("Target lacks a complete supplied HTML document.")
    repair=_answer_only_repair(row)
    if repair and target.get("reasoning_content")!="":raise ValueError("Answer-only teacher repair cannot inherit source reasoning.")
    if not isinstance(target.get("reasoning_content"),str) or (not target["reasoning_content"].strip() and not repair):
        raise ValueError("Missing genuine reasoning_content; no trace was invented.")
    return prompt+[target]

def corpus_fingerprint(rows):
    records=[]
    for i,row in enumerate(rows):
        try:content=canonical_messages(row)
        except (ValueError,TypeError,KeyError):
            content={key:row.get(key) for key in ("messages","prompt_messages","prompt","reference_html","target_response","reasoning_content")}
        records.append({"id":row_id(row,i),"messages":content,"source_split":row.get("source_split"),
                        "level":row.get("level"),"domain":row.get("domain"),"voxel":row.get("voxel")})
    return json_sha256(records)

def training_config_fingerprint(cfg):
    keys=("seed","max_seq_length","max_training_sequence_tokens","lora_r","lora_alpha","sft_epochs",
          "gradient_accumulation_steps","sft_learning_rate","sft_min_learning_rate","warmup_ratio","weight_decay",
          "max_grad_norm","sft_eval_every_steps","early_stopping_patience","early_stopping_min_delta",
          "dev_loss_samples","head_chunk_tokens","optimizer")
    return json_sha256({"base_revision":BASE_REVISION,"thinking":True,**{k:cfg[k] for k in keys}})

def balanced_order(examples,epoch,seed):
    """Visit each example exactly once, interleaving complexity/domain/style bins."""
    bins={}
    for i,example in enumerate(examples):
        try:level=int(example.get("level",0))
        except (ValueError,TypeError):level=0
        band="unknown" if level<=0 else "1-3" if level<=3 else "4-7" if level<=7 else "8-10"
        key=(band,str(example.get("domain","unknown")),bool(example.get("voxel",False)))
        bins.setdefault(key,[]).append(i)
    rng=random.Random(int(seed)+int(epoch))
    for key in sorted(bins):rng.shuffle(bins[key])
    keys=sorted(bins);rng.shuffle(keys);order=[]
    while keys:
        remaining=[]
        for key in keys:
            order.append(bins[key].pop())
            if bins[key]:remaining.append(key)
        keys=remaining
    if sorted(order)!=list(range(len(examples))):raise AssertionError("Curriculum dropped or repeated examples.")
    return order

def learning_rate(step,total,cfg):
    warmup=max(1,math.ceil(total*cfg["warmup_ratio"])) if cfg["warmup_ratio"] else 0
    peak,floor=float(cfg["sft_learning_rate"]),float(cfg["sft_min_learning_rate"])
    if warmup and step<=warmup:return max(floor,peak*step/warmup)
    progress=min(1.,max(0.,(step-warmup-1)/max(1,total-warmup-1)))
    return floor+(peak-floor)*.5*(1+math.cos(math.pi*progress))

def encode_rows(rows,tokenizer,cfg):
    from v4_training import encode_sft_final_turn
    admitted,rejected=[],[]
    for index,row in enumerate(rows):
        ident=row_id(row,index)
        try:
            messages=canonical_messages(row)
            rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=True)
            if messages[-1]["reasoning_content"].strip() and messages[-1]["reasoning_content"].strip() not in rendered:
                raise ValueError("Chat template omitted the source reasoning trace.")
            example=encode_sft_final_turn(tokenizer,messages,262144,{"enable_thinking":True})
            length=len(example["input_ids"])
            if length>cfg["max_training_sequence_tokens"]:
                rejected.append({"task_id":ident,"reason":"whole_example_exceeds_training_admission",
                    "sequence_tokens":length,"max_training_sequence_tokens":cfg["max_training_sequence_tokens"],"truncated":False})
                continue
            example.update(task_id=ident,level=row.get("level"),domain=row.get("domain","unknown"),
                voxel=row.get("voxel",False),source_split=row.get("source_split"),source_id=row.get("source_id"),
                component_id=row.get("component_id"),reasoning_sha256=json_sha256(messages[-1]["reasoning_content"]),
                messages_sha256=json_sha256(messages),source_kind=row.get("target_kind",row.get("source_kind","reference")))
            admitted.append(example)
        except Exception as exc:
            item={"task_id":ident,"reason":"invalid_complete_example","error":safe_error(exc),"truncated":False}
            length_error=re.search(r"Complete example has (\d+) tokens > (\d+)",str(exc))
            if length_error:item.update(reason="whole_example_exceeds_context",sequence_tokens=int(length_error.group(1)),context_limit=int(length_error.group(2)))
            rejected.append(item)
    return admitted,rejected

def verify_resume(state,corpus,config,dev):
    for key,expected in (("schema",SCHEMA),("corpus_fingerprint",corpus),("config_fingerprint",config),("dev_fingerprint",dev)):
        if state.get(key)!=expected:raise RuntimeError("Resume mismatch for "+key+"; refusing to mix different experiments.")

def verified_receipt(receipt):
    if not isinstance(receipt,dict) or receipt.get("verified") is not True:
        raise RuntimeError("Required publication did not return verified=True; no further updates are allowed.")
    return receipt

def _within(output,relative):
    output=Path(output).resolve();path=(output/relative).resolve()
    path.relative_to(output)
    return path

def _relative(output,path):return Path(path).resolve().relative_to(Path(output).resolve()).as_posix()

def _time_available(cfg,needed=0):
    deadline=cfg.get("session_deadline_unix",cfg.get("deadline_unix"))
    return deadline is None or time.time()+float(needed)+float(cfg["checkpoint_reserve_seconds"])<float(deadline)

def _is_oom(exc):
    return type(exc).__name__=="OutOfMemoryError" or "out of memory" in str(exc).lower()

def _clear_memory(torch,model,optimizer=None):
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    else:
        for parameter in model.parameters():parameter.grad=None
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def _load_student(cfg,adapter_path=None,trainable=True):
    os.environ["UNSLOTH_RETURN_LOGITS"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    from unsloth import FastVisionModel
    import torch
    if not torch.cuda.is_available():raise RuntimeError("A CUDA GPU runtime is required.")
    if not torch.cuda.is_bf16_supported():raise RuntimeError("This experiment requires native BF16 GPU support.")
    model,processor=FastVisionModel.from_pretrained(model_name=BASE_MODEL,revision=BASE_REVISION,
        use_exact_model_name=True,max_seq_length=cfg["max_seq_length"],load_in_4bit=False,load_in_8bit=False,
        load_in_16bit=True,dtype=torch.bfloat16,text_only=False,offload_embedding=False,device_map={"":0},
        trust_remote_code=False,use_gradient_checkpointing="unsloth",token=os.environ.get("HF_TOKEN"))
    loaded_revision=getattr(getattr(model,"config",None),"_commit_hash",None)
    if loaded_revision is not None and loaded_revision!=BASE_REVISION:raise RuntimeError("Loaded learner base commit differs from the pinned revision.")
    if getattr(model,"is_loaded_in_4bit",False) or getattr(model,"is_loaded_in_8bit",False):
        raise RuntimeError("This experiment specifies BF16 learner weights, not a quantized learner.")
    if getattr(getattr(model,"config",None),"vision_config",None) is None:
        raise RuntimeError("The learner must retain the native multimodal configuration and vision encoder.")
    if adapter_path:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(adapter_path),is_trainable=trainable,local_files_only=True)
        for adapter in model.peft_config.values():
            if int(adapter.r)!=cfg["lora_r"] or int(adapter.lora_alpha)!=cfg["lora_alpha"]:
                raise RuntimeError("Restored LoRA configuration differs from the experiment.")
    elif trainable:
        model=FastVisionModel.get_peft_model(model,finetune_vision_layers=False,finetune_language_layers=True,
            finetune_attention_modules=True,finetune_mlp_modules=True,r=cfg["lora_r"],lora_alpha=cfg["lora_alpha"],
            lora_dropout=0,bias="none",random_state=cfg["seed"],use_rslora=False,loftq_config=None,
            use_gradient_checkpointing="unsloth",max_seq_length=cfg["max_seq_length"])
    tokenizer=getattr(processor,"tokenizer",processor)
    tokenizer.model_max_length=cfg["max_seq_length"]
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    if trainable:
        FastVisionModel.for_training(model,use_gradient_checkpointing="unsloth");model.train()
        from v4_training import _tr_attention_dropout_guard
        _tr_attention_dropout_guard(model)
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
        active=[name for name,p in model.named_parameters() if p.requires_grad]
        if not active or any("lora_" not in name or ".visual." in name or ".vision_" in name for name in active):
            raise RuntimeError("Only language-model LoRA parameters may be trainable; vision must remain frozen.")
    else:
        for parameter in model.parameters():parameter.requires_grad_(False)
        FastVisionModel.for_inference(model);model.eval()
    return model,processor,tokenizer,torch,FastVisionModel

def _run_gradient_window(examples,engine,optimizer,model,parameters,torch,cfg,clear_memory=None):
    """Retry survivors only after discarding every gradient in an OOM window."""
    clear=clear_memory or (lambda:_clear_memory(torch,model,optimizer))
    remaining=list(examples);original=[x["task_id"] for x in examples];events=[]
    while remaining:
        optimizer.zero_grad(set_to_none=True)
        total=sum(x["supervised_token_count"] for x in remaining)
        if total<=0:raise RuntimeError("Accumulation window has no supervised tokens.")
        nll=0.;offender=None;logps=loss=None
        for example in remaining:
            try:
                logps=engine.for_labels(example,True)
                if int(logps.numel())!=example["supervised_token_count"]:raise RuntimeError("Supervised token count changed during accumulation.")
                value=-logps.sum();nll+=float(value.detach().item())
                loss=value/total;loss.backward()
                del logps,loss,value
                logps=loss=None
            except Exception as exc:
                if not _is_oom(exc):raise
                offender=example["task_id"]
                events.append({"window_task_ids":list(original),"attempt_task_ids":[x["task_id"] for x in remaining],
                    "offending_task_id":offender,"sequence_tokens":len(example["input_ids"]),"error":safe_error(exc),
                    "discarded_partial_gradients":True,"optimizer_step_performed":False,"truncated":False})
                logps=loss=None
                try:del value
                except UnboundLocalError:pass
                break
        if offender is not None:
            clear();remaining=[x for x in remaining if x["task_id"]!=offender]
            continue
        norm=float(torch.nn.utils.clip_grad_norm_(parameters,cfg["max_grad_norm"]).item())
        if not math.isfinite(norm) or norm<=0:
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Invalid gradient norm; optimizer update was not performed: "+str(norm))
        # An optimizer failure may partially mutate state; never treat it as a safely skippable example OOM.
        try:optimizer.step()
        except Exception as exc:raise RuntimeError("Optimizer step failed; resume the last verified checkpoint. "+safe_error(exc)) from exc
        optimizer.zero_grad(set_to_none=True)
        return {"updated":True,"tokens":total,"nll_sum":nll,"grad_norm":norm,
                "task_ids":[x["task_id"] for x in remaining],"oom_events":events}
    optimizer.zero_grad(set_to_none=True)
    return {"updated":False,"tokens":0,"nll_sum":0.,"task_ids":[],"oom_events":events,"reason":"all_examples_quarantined"}

def _evaluate_loss(model,engine,examples,torch):
    was_training=model.training;model.eval();nll=0.;tokens=0;started=time.monotonic()
    print('[dev loss] starting fixed cohort: '+str(len(examples))+' complete examples; teacher-forced loss, no scene generation',flush=True)
    try:
        for index,example in enumerate(examples):
            print('[dev loss] example '+str(index+1)+'/'+str(len(examples))+' '+str(example['task_id'])+' starting',flush=True)
            try:
                logps=engine.for_labels(example,False)
                nll-=float(logps.sum().item());tokens+=int(logps.numel());del logps
                print('[dev loss] completed '+str(index+1)+'/'+str(len(examples))+'; '+str(tokens)+' supervised tokens; %.1fs elapsed'%(time.monotonic()-started),flush=True)
            except Exception as exc:
                if not _is_oom(exc):raise
                gc.collect();torch.cuda.empty_cache()
                return {"status":"invalid_memory","task_id":example["task_id"],"error":safe_error(exc),
                        "nll":None,"reason":"Fixed dev cohort was not completed; no partial loss is comparable."}
        if not tokens:return {"status":"invalid_empty","nll":None}
        result=nll/tokens
        if not math.isfinite(result):raise RuntimeError("Non-finite development NLL.")
        return {"status":"valid","nll":result,"tokens":tokens,"examples":len(examples),
                "cohort_sha256":json_sha256([x["task_id"] for x in examples])}
    finally:model.train(was_training)

def _record_dev(state,result,minimum_delta):
    if result.get("status")!="valid":return False
    if result["cohort_sha256"]!=state["dev_cohort_sha256"]:raise RuntimeError("Dev cohort changed during checkpoint selection.")
    best=state.get("best_dev_nll")
    # Step zero is a baseline, not a trained candidate. The first valid trained
    # evaluation seeds trained-checkpoint selection even if its NLL is worse.
    improved=best is None or (state.get("best_step",0)==0 and state["global_step"]>0) or result["nll"]<best-float(minimum_delta)
    if improved:
        state.update(best_dev_nll=result["nll"],best_step=state["global_step"],bad_evaluations=0)
    else:state["bad_evaluations"]=int(state.get("bad_evaluations",0))+1
    return improved

def _capture_rng(torch):
    result={"python":random.getstate(),"torch_cpu":torch.random.get_rng_state(),"torch_cuda":torch.cuda.get_rng_state_all()}
    try:
        import numpy as np
        algorithm,keys,position,has_gauss,cached=np.random.get_state()
        result["numpy"]={"algorithm":algorithm,"keys":keys.tolist(),"position":position,"has_gauss":has_gauss,"cached":cached}
    except ImportError:pass
    return result

def _restore_rng(torch,state):
    random.setstate(state["python"]);torch.random.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "numpy" in state:
        import numpy as np
        value=state["numpy"]
        np.random.set_state((value["algorithm"],np.asarray(value["keys"],dtype="uint32"),value["position"],value["has_gauss"],value["cached"]))

def _adapter_digest(path):
    path=Path(path)
    files=sorted(path.glob("adapter*.safetensors"))
    if not files:raise RuntimeError("Adapter safetensors are missing at "+str(path))
    return json_sha256({file.name:file_sha256(file) for file in files})

def _save_adapter(path,model,processor,cfg,state,tag):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    for adapter_config in getattr(model,"peft_config",{}).values():
        adapter_config.base_model_name_or_path=BASE_MODEL
        adapter_config.revision=BASE_REVISION
    model.save_pretrained(str(path),safe_serialization=True)
    processor.save_pretrained(str(path))
    contract={"schema":SCHEMA,"base_model":BASE_MODEL,"base_revision":BASE_REVISION,"enable_thinking":True,
        "max_seq_length":262144,"prompt_contract":"v5_generation.build_scene_messages","complete_target":True,
        "training_target":"Original source reasoning followed by complete HTML and native end-of-turn; accepted teacher revisions use complete answer-only supervision.",
        "vision_encoder_frozen":True,"pixel_conditioned_sft":False,
        "generation_max_new_tokens":cfg["generation_max_new_tokens"],"max_generation_seconds":cfg["max_generation_seconds"],
        "sampling_profile":_generation_profile().to_dict()}
    write_json(path/"generation_contract.json",contract)
    write_json(path/"experiment_config.json",{key:cfg[key] for key in DEFAULTS})
    write_json(path/"training_metadata.json",{"schema":SCHEMA,"tag":tag,"stage":"sft","global_step":state["global_step"],
        "epoch":state["epoch"],"cursor":state["cursor"],"best_step":state.get("best_step"),"best_dev_nll":state.get("best_dev_nll"),
        "corpus_fingerprint":state["corpus_fingerprint"],"dev_cohort_sha256":state["dev_cohort_sha256"],
        "supervised_token_presentations":state["supervised_token_presentations"],
        "maximum_admitted_sequence_tokens":state.get("maximum_admitted_sequence_tokens",state.get("actual_max_sequence_tokens")),
        "maximum_attempted_training_sequence_tokens":state.get("maximum_attempted_training_sequence_tokens",0),
        "maximum_successfully_trained_sequence_tokens":state.get("maximum_successfully_trained_sequence_tokens",0),
        "native_parity":state["native_parity"],"full_examples_without_truncation":True})
    return _adapter_digest(path)

def _state_payload(state,optimizer,torch):
    return {"schema":SCHEMA,"metadata":copy.deepcopy(state),"optimizer":optimizer.state_dict(),"rng":_capture_rng(torch)}

def _restore_training_payload(path,state,optimizer,torch):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    if payload.get("schema")!=SCHEMA:raise RuntimeError("Unsupported training resume payload.")
    metadata=payload["metadata"]
    keys=("corpus_fingerprint","config_fingerprint","dev_fingerprint","admitted_fingerprint","dev_cohort_sha256",
          "epoch","cursor","order","global_step","attempted_windows","latest_adapter_sha256","best_adapter_sha256")
    if any(metadata.get(key)!=state.get(key) for key in keys):
        raise RuntimeError("Optimizer/cursor/adapter resume payload is not from the same verified checkpoint.")
    optimizer.load_state_dict(payload["optimizer"])
    _restore_rng(torch,payload["rng"])

def _append_event(path,event):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8") as handle:handle.write(json.dumps({"time_unix":time.time(),**event},ensure_ascii=False,allow_nan=False)+"\n")

def _checkpoint_training(cfg,output,state,report,model,processor,optimizer,torch,store,*,best_changed=False,label="progress",publish=True):
    """Stable local paths plus two commits: weights first, verified resumable state second."""
    latest=_within(output,state["latest_adapter_path"]);best=_within(output,state["best_adapter_path"])
    state["latest_adapter_sha256"]=_save_adapter(latest,model,processor,cfg,state,"latest")
    if best_changed:
        state["best_adapter_sha256"]=_save_adapter(best,model,processor,cfg,state,"best")
    if not best.is_dir():raise RuntimeError("No best-adapter state exists for persistence.")
    payload_path=_within(output,state["resume_state_path"]);temporary=payload_path.with_suffix(".tmp")
    torch.save(_state_payload(state,optimizer,torch),temporary);temporary.replace(payload_path)
    report.update(status=state["status"],training=copy.deepcopy(state))
    metadata_path=_within(output,"training_resume/metadata.json");report_path=_within(output,state["report_path"])
    write_json(metadata_path,state);write_json(report_path,report)
    paths=[latest,best,payload_path,metadata_path,report_path,_within(output,"training_resume/steps.jsonl"),
           _within(output,"training_resume/data_admission.json")]
    if publish and state["global_step"]>0:
        receipt=store.publish_checkpoint(latest,stage="sft",tag=f"step_{state['global_step']:06d}",
            metadata={"status":state["status"],"global_step":state["global_step"],"best_step":state.get("best_step"),
                      "best_dev_nll":state.get("best_dev_nll"),"corpus_fingerprint":state["corpus_fingerprint"]},
            state_paths=paths,state_updates={"training":copy.deepcopy(state)})
    else:receipt=store.save(paths,state_updates={"training":copy.deepcopy(state)},label="SFT "+label)
    verified_receipt(receipt)
    report["latest_checkpoint_receipt"]=receipt
    return receipt

def _final_selected(cfg,output,state,report,store):
    if state["global_step"]<=0 or state.get("best_step",0)<=0:
        report["selected_checkpoint"]={"status":"no_trained_checkpoint_selected","reason":"No positive-step checkpoint has a valid fixed-cohort development evaluation."}
        write_json(_within(output,state["report_path"]),report)
        verified_receipt(store.save([_within(output,state["report_path"])],{"training_report_status":report["status"]},"SFT report; no trained selection"))
        return
    best=_within(output,state["best_adapter_path"])
    if _adapter_digest(best)!=state["best_adapter_sha256"]:raise RuntimeError("Best adapter changed since its verified checkpoint.")
    receipt=verified_receipt(store.publish_checkpoint(best,stage="sft_selected",tag=f"best_step_{state['best_step']:06d}",
        metadata={"best_step":state["best_step"],"best_dev_nll":state["best_dev_nll"],"initial_dev_nll":state.get("initial_dev_nll"),
            "selected_beats_initial_dev_loss":state["best_dev_nll"]<state["initial_dev_nll"],
            "selection":"best positive-step checkpoint by fixed held-out development NLL; test untouched"},
        state_paths=[best],state_updates={"training":{"selected_adapter_path":state["best_adapter_path"],
            "selected_adapter_sha256":state["best_adapter_sha256"],"selected_step":state["best_step"]}}))
    report["selected_checkpoint"]=receipt
    write_json(_within(output,state["report_path"]),report)
    verified_receipt(store.save([_within(output,state["report_path"])],{"training_report_status":report["status"]},"SFT selected checkpoint report"))

def run_training(cfg,output,train_rows,dev_rows,store):
    """Run or resume quality-selected SFT; caller restores CampaignStore first."""
    cfg=resolve_config(cfg);output=Path(output).resolve();directory=output/"training_resume";directory.mkdir(parents=True,exist_ok=True)
    train_rows=list(train_rows);dev_rows=list(dev_rows)
    fingerprints=(corpus_fingerprint(train_rows),training_config_fingerprint(cfg),corpus_fingerprint(dev_rows))
    stored=copy.deepcopy(store.state.get("training",{}));resuming=bool(stored)
    if resuming:verify_resume(stored,*fingerprints)
    if stored.get("status") in {"completed","completed_with_quarantines","early_stopped"}:
        previous=json.loads(_within(output,stored["report_path"]).read_text(encoding="utf-8"))
        _final_selected(cfg,output,stored,previous,store);return previous
    if not train_rows or not dev_rows:raise RuntimeError("Training and held-out development rows are both required.")
    train_ids={row_id(row,i) for i,row in enumerate(train_rows)};dev_ids={row_id(row,i) for i,row in enumerate(dev_rows)}
    if len(train_ids)!=len(train_rows) or len(dev_ids)!=len(dev_rows):raise RuntimeError("Duplicate row IDs in SFT or development corpus.")
    if train_ids&dev_ids:raise RuntimeError("Training and held-out development task IDs overlap.")
    train_components={x["component_id"] for x in train_rows if x.get("component_id")}
    dev_components={x["component_id"] for x in dev_rows if x.get("component_id")}
    if train_components&dev_components:raise RuntimeError("Training and development duplicate components overlap.")
    if any(x.get("source_split") not in (None,"train") for x in train_rows):raise RuntimeError("Only official training-source rows may receive SFT updates.")
    if any(x.get("source_split") not in (None,"validation") for x in dev_rows):raise RuntimeError("Development loss must use official validation-source rows.")
    adapter=_within(output,stored["latest_adapter_path"]) if resuming else None
    if resuming and _adapter_digest(adapter)!=stored["latest_adapter_sha256"]:raise RuntimeError("Restored latest adapter digest does not match verified resume metadata.")
    model=processor=tokenizer=torch=optimizer=engine=None
    report={"schema":SCHEMA,"stage":"quality_selected_sft","status":"starting","model_id":BASE_MODEL,
        "model_revision":BASE_REVISION,"vision_encoder_frozen":True,"pixel_conditioned_sft":False,
        "enable_thinking":True,"context_configured":262144,"training_sequence_admission":cfg["max_training_sequence_tokens"],
        "truncation_applied":False,"resumed":resuming,"dev_history":[],"oom_events":[],"warnings":[]}
    if resuming:
        previous_path=_within(output,stored["report_path"])
        if previous_path.is_file():report.update(json.loads(previous_path.read_text(encoding="utf-8")))
        report["resumed"]=True
    state=None;last_checkpoint_step=-1;best_changed=False
    try:
        model,processor,tokenizer,torch,fast=_load_student(cfg,adapter,True)
        random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"]);torch.cuda.manual_seed_all(cfg["seed"])
        examples,rejected=encode_rows(train_rows,tokenizer,cfg);dev_all,dev_rejected=encode_rows(dev_rows,tokenizer,cfg)
        if not examples:raise RuntimeError("No complete quality-selected training examples passed sequence admission.")
        if len(examples)<int(cfg.get("minimum_train_examples",1)):
            write_json(directory/"data_admission.json",{"train_count":len(examples),"train_rejected":rejected,"dev_rejected":dev_rejected,"no_truncation":True})
            raise RuntimeError("Complete-example token admission left fewer than the fixed minimum training examples.")
        if not dev_all:raise RuntimeError("No complete development examples passed sequence admission.")
        if cfg.get("require_complete_preregistered_dev") and len(dev_all)!=len(dev_rows):
            write_json(directory/"data_admission.json",{"train_count":len(examples),"train_rejected":rejected,"dev_rejected":dev_rejected,"no_truncation":True})
            raise RuntimeError("A preregistered development-loss example failed admission; the cohort was not silently replaced.")
        dev_order=balanced_order(dev_all,0,cfg["seed"]+871)
        cohort=[dev_all[i] for i in dev_order[:cfg["dev_loss_samples"]]] if cfg["dev_loss_samples"] is not None else [dev_all[i] for i in dev_order]
        admitted_fingerprint=json_sha256([{key:x.get(key) for key in ("task_id","messages_sha256","reasoning_sha256")} for x in examples])
        cohort_hash=json_sha256([x["task_id"] for x in cohort])
        admission={"train_count":len(examples),"train_rejected":rejected,"dev_available":len(dev_all),"dev_rejected":dev_rejected,
            "dev_cohort_ids":[x["task_id"] for x in cohort],"dev_cohort_sha256":cohort_hash,"admitted_fingerprint":admitted_fingerprint,
            "sequence_tokens":[{"task_id":x["task_id"],"total":len(x["input_ids"]),"supervised":x["supervised_token_count"]} for x in examples],
            "no_truncation":True,"max_training_sequence_tokens":cfg["max_training_sequence_tokens"]}
        write_json(directory/"data_admission.json",admission)
        from types import SimpleNamespace
        from v4_training import ChunkedPolicyLogprobs,_tr_optimizer
        engine=ChunkedPolicyLogprobs({"model":model},cfg["head_chunk_tokens"])
        parity=engine.verify_native(examples[0],cfg["native_parity_tolerance"])
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=_tr_optimizer(parameters,SimpleNamespace(optimizer=cfg["optimizer"],weight_decay=cfg["weight_decay"]),cfg["sft_learning_rate"])
        if resuming:
            state=stored
            if state["admitted_fingerprint"]!=admitted_fingerprint or state["dev_cohort_sha256"]!=cohort_hash:
                raise RuntimeError("Admitted examples or fixed development cohort changed across resume.")
            _restore_training_payload(_within(output,state["resume_state_path"]),state,optimizer,torch)
            last_checkpoint_step=state["global_step"]
            state["status"]="running"
        else:
            state={"schema":SCHEMA,"corpus_fingerprint":fingerprints[0],"config_fingerprint":fingerprints[1],"dev_fingerprint":fingerprints[2],
                "admitted_fingerprint":admitted_fingerprint,"dev_cohort_sha256":cohort_hash,"epoch":0,"order":balanced_order(examples,0,cfg["seed"]),
                "cursor":0,"global_step":0,"attempted_windows":0,"supervised_token_presentations":0,"unique_example_ids_seen":[],
                "quarantined_ids":[],"best_dev_nll":None,"best_step":0,"bad_evaluations":0,"status":"running",
                "planned_steps":cfg["sft_epochs"]*math.ceil(len(examples)/cfg["gradient_accumulation_steps"]),
                "planned_epochs":cfg["sft_epochs"],"admitted_examples":len(examples),"dev_examples":len(cohort),
                "selection_type":"best_trained_fixed_dev_nll","baseline_step":0,
                "maximum_admitted_sequence_tokens":max(len(x["input_ids"]) for x in examples),
                "maximum_attempted_training_sequence_tokens":0,"maximum_successfully_trained_sequence_tokens":0,"native_parity":parity,
                "latest_adapter_path":"training_resume/latest_adapter","best_adapter_path":"training_resume/best_adapter",
                "resume_state_path":"training_resume/state.pt","report_path":"training_resume/training_report.json"}
            initial=_evaluate_loss(model,engine,cohort,torch)
            report["dev_history"].append({"step":0,**initial})
            if initial["status"]!="valid":raise RuntimeError("Initial fixed-cohort dev loss could not be evaluated: "+json.dumps(initial))
            state["initial_dev_nll"]=initial["nll"]
            _record_dev(state,initial,cfg["early_stopping_min_delta"])
            _checkpoint_training(cfg,output,state,report,model,processor,optimizer,torch,store,best_changed=True,label="initialized",publish=False)
            last_checkpoint_step=0
        print(f"[SFT] {len(examples)} complete examples; {state['planned_steps']} planned updates across {cfg['sft_epochs']} epochs; fixed dev={len(cohort)}",flush=True)
        report.update(data_admission=admission,native_parity=parity)
        last_window_seconds=state.get("last_window_seconds",0.);last_eval_step=state.get("last_eval_step",0)
        last_checkpoint_time=time.monotonic()
        while state["epoch"]<cfg["sft_epochs"]:
            if not _time_available(cfg,max(60.,last_window_seconds*1.15)):
                state["status"]="partial_time_budget";break
            order=state["order"]
            if sorted(order)!=list(range(len(examples))) or not 0<=state["cursor"]<=len(order):raise RuntimeError("Invalid saved epoch order/cursor.")
            cursor=state["cursor"];window=[];quarantined=set(state["quarantined_ids"])
            while cursor<len(order) and len(window)<cfg["gradient_accumulation_steps"]:
                example=examples[order[cursor]];cursor+=1
                if example["task_id"] not in quarantined:window.append(example)
            if window:
                step=state["global_step"]+1;lr=learning_rate(step,state["planned_steps"],cfg)
                for group in optimizer.param_groups:group["lr"]=lr
                state["maximum_attempted_training_sequence_tokens"]=max(state.get("maximum_attempted_training_sequence_tokens",0),max(len(x["input_ids"]) for x in window))
                started=time.monotonic();result=_run_gradient_window(window,engine,optimizer,model,parameters,torch,cfg)
                last_window_seconds=time.monotonic()-started;state["last_window_seconds"]=last_window_seconds
                state["attempted_windows"]+=1
                for event in result["oom_events"]:
                    state["quarantined_ids"].append(event["offending_task_id"]);report["oom_events"].append({"step_before":state["global_step"],**event})
                if result["updated"]:
                    state["global_step"]+=1;state["supervised_token_presentations"]+=result["tokens"]
                    successful=set(result["task_ids"])
                    state["maximum_successfully_trained_sequence_tokens"]=max(state.get("maximum_successfully_trained_sequence_tokens",0),max(len(x["input_ids"]) for x in window if x["task_id"] in successful))
                    state["unique_example_ids_seen"]=sorted(set(state["unique_example_ids_seen"])|set(result["task_ids"]))
                _append_event(directory/"steps.jsonl",{"type":"accumulation_window","epoch":state["epoch"],"cursor_start":state["cursor"],
                    "cursor_end":cursor,"global_step":state["global_step"],"learning_rate":lr,"seconds":last_window_seconds,**result})
                print(f"[SFT] step={state['global_step']}/{state['planned_steps']} epoch={state['epoch']+1} cursor={cursor}/{len(order)} tokens={result['tokens']} quarantines={len(state['quarantined_ids'])}",flush=True)
            state["cursor"]=cursor
            # Protect the first successful update and elapsed-time checkpoints
            # before a potentially long full-cohort development evaluation.
            if state["global_step"]>last_checkpoint_step and (state["global_step"]==1 or
                state["global_step"]%cfg["checkpoint_every_steps"]==0 or time.monotonic()-last_checkpoint_time>=cfg["checkpoint_every_seconds"]):
                _checkpoint_training(cfg,output,state,report,model,processor,optimizer,torch,store,best_changed=False)
                last_checkpoint_step=state["global_step"];last_checkpoint_time=time.monotonic()
            end_epoch=cursor==len(order)
            need_eval=state["global_step"]>last_eval_step and (state["global_step"]%cfg["sft_eval_every_steps"]==0 or end_epoch)
            if need_eval:
                dev_result=_evaluate_loss(model,engine,cohort,torch);report["dev_history"].append({"step":state["global_step"],**dev_result})
                last_eval_step=state["global_step"];state["last_eval_step"]=last_eval_step
                if dev_result["status"]!="valid":
                    state["status"]="blocked_dev_memory";break
                best_changed=_record_dev(state,dev_result,cfg["early_stopping_min_delta"])
                print(f"[SFT] fixed dev NLL={dev_result['nll']:.6f}; best step={state['best_step']}",flush=True)
            if end_epoch:
                state["epoch"]+=1;state["cursor"]=0
                state["order"]=balanced_order(examples,state["epoch"],cfg["seed"])
            if len(state["quarantined_ids"])>=cfg["max_oom_quarantines"]:
                state["status"]="blocked_excessive_oom";break
            if len(state["quarantined_ids"])==len(examples):state["status"]="blocked_all_examples_oom";break
            if state["bad_evaluations"]>=cfg["early_stopping_patience"]:state["status"]="early_stopped";break
            if best_changed:
                _checkpoint_training(cfg,output,state,report,model,processor,optimizer,torch,store,best_changed=best_changed)
                last_checkpoint_step=state["global_step"];best_changed=False;last_checkpoint_time=time.monotonic()
        if state["status"]=="running":
            state["status"]="completed_with_quarantines" if state["quarantined_ids"] else "completed"
        if state["global_step"]==0 and state["status"]!="partial_time_budget":state["status"]="blocked_no_updates"
        if state["global_step"]>last_eval_step and _time_available(cfg):
            final_dev=_evaluate_loss(model,engine,cohort,torch);report["dev_history"].append({"step":state["global_step"],**final_dev})
            state["last_eval_step"]=state["global_step"]
            if final_dev["status"]=="valid":best_changed=_record_dev(state,final_dev,cfg["early_stopping_min_delta"]) or best_changed
            else:state["status"]="blocked_dev_memory"
        report["selected_beats_initial_dev_loss"]=bool(state.get("best_step",0)>0 and state["best_dev_nll"]<state["initial_dev_nll"])
        _checkpoint_training(cfg,output,state,report,model,processor,optimizer,torch,store,best_changed=best_changed,label="final")
        if state["status"] in {"completed","completed_with_quarantines","early_stopped"}:_final_selected(cfg,output,state,report,store)
        return report
    except Exception as exc:
        report.update(status="failed_with_diagnostics",fatal_error={"type":type(exc).__name__,"message":safe_error(exc),"traceback":safe_error(traceback.format_exc())})
        if state is not None:report["uncommitted_training_state"]=copy.deepcopy(state)
        # Never overwrite the verified optimizer/adapter state with a possibly partial update.
        failure=directory/"training_failure.json";write_json(failure,report)
        try:verified_receipt(store.save([failure],{"training_failure":{"path":_relative(output,failure),"error":report["fatal_error"]["message"]}},"SFT failure diagnostics"))
        except Exception as persistence:report["diagnostics_upload_error"]=safe_error(persistence)
        raise RuntimeError("SFT worker failed; verified prior state is retained. "+safe_error(exc)) from exc
    finally:
        if torch is not None and model is not None:_clear_memory(torch,model,optimizer)
        del engine,optimizer,tokenizer,processor,model
        gc.collect()

def _generation_request(tasks,checkpoints,cfg):
    profile=_generation_profile()
    policies=[{"label":label,"adapter_sha256":value["sha256"],"base_revision":BASE_REVISION} for label,value in checkpoints.items()]
    contract={"schema":SCHEMA,"base_model":BASE_MODEL,"base_revision":BASE_REVISION,"enable_thinking":True,
        "context":262144,"max_new_tokens":cfg["generation_max_new_tokens"],"max_seconds":cfg["max_generation_seconds"],
        "seed":cfg["seed"],"sampling":profile.to_dict(),"attempts":1,
        "tasks":[{"task_id":row_id(task,i),"prompt_sha256":json_sha256(canonical_messages(task,False))} for i,task in enumerate(tasks)],
        "policies":policies}
    return contract,json_sha256(contract)

def _generation_profile():
    from dataclasses import replace
    from v5_generation import DIRECT_PROFILE
    return replace(DIRECT_PROFILE,name="v5_paper_matched",temperature=.6,top_p=.9,top_k=20)

def collect_generations(cfg,output,tasks,store,checkpoints=None):
    """Collect matched, individually durable candidates for the external judge.

    checkpoints maps a label to an output-relative restored adapter directory;
    None means the pinned base. Default labels: base and trained. Candidates
    receive independent full token/time allowances. A partner may be deferred
    to another session; remaining session time never reduces its allowance.
    """
    cfg=resolve_config(cfg);output=Path(output).resolve();tasks=list(tasks)
    if not tasks:raise RuntimeError("Generation collection requires held-out tasks.")
    if len({row_id(task,i) for i,task in enumerate(tasks)})!=len(tasks):raise RuntimeError("Generation task IDs are not unique.")
    if any(task.get("partition") not in (None,"dev","test") for task in tasks):raise RuntimeError("This collector is for held-out development/test tasks.")
    training=store.state.get("training",{})
    if checkpoints is None:
        if training.get("selected_step",training.get("best_step",0))<=0:raise RuntimeError("No trained selected checkpoint is available for comparison.")
        checkpoints={"base":None,"trained":training.get("selected_adapter_path",training.get("best_adapter_path"))}
    if not isinstance(checkpoints,dict) or not checkpoints:raise ValueError("checkpoints must map labels to restored adapter paths or None for base.")
    descriptors={}
    for label,relative in checkpoints.items():
        if not isinstance(label,str) or not label or not re.fullmatch(r"[A-Za-z0-9_-]+",label):raise ValueError("Invalid checkpoint label.")
        path=None if relative is None else _within(output,relative)
        descriptors[label]={"path":path,"sha256":BASE_REVISION if path is None else _adapter_digest(path)}
    if sum(value["path"] is None for value in descriptors.values())!=1 or len(descriptors)<2:
        raise ValueError("Matched collection requires exactly one base policy and at least one trained policy.")
    contract,request_id=_generation_request(tasks,descriptors,cfg)
    directory=output/"generations"/request_id[:16];directory.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for i,task in enumerate(tasks):
        for label in descriptors:
            key=json_sha256({"request":request_id,"task_id":row_id(task,i),"checkpoint":label})
            jobs.append({"key":key,"task":task,"task_id":row_id(task,i),"label":label,"seed":cfg["seed"]+i})
    prior_jobs=store.state.get("generation",{}).get("jobs",{})
    report={"schema":SCHEMA,"status":"running","request_id":request_id,"contract":contract,"candidates":[],"pending_jobs":[],
        "model_id":BASE_MODEL,"model_revision":BASE_REVISION,"attempts_per_policy":1,
        "comparison_budget_policy":"equal full per-candidate allowances; verified candidates survive cross-session pair completion",
        "judge":"external worker after this learner process exits"}
    pending=[]
    for job in jobs:
        item=prior_jobs.get(job["key"])
        if item:
            if item.get("request_id")!=request_id:raise RuntimeError("Generation resume request fingerprint mismatch.")
            path=_within(output,item["path"])
            if not path.is_file() or file_sha256(path)!=item["sha256"]:raise RuntimeError("Verified generation cache is missing or changed.")
            report["candidates"].append(copy.deepcopy(item))
        else:pending.append(job)
    model=processor=tokenizer=torch=fast=None
    stopped_for_budget=False;gpu_error=False
    try:
        if pending and _time_available(cfg,cfg["max_generation_seconds"]):
            first=next(value["path"] for value in descriptors.values() if value["path"] is not None)
            model,processor,tokenizer,torch,fast=_load_student(cfg,first,False)
            from v5_generation import SceneGenerator
            profile=_generation_profile()
            adapter_names={};first_used=False
            for label,descriptor in descriptors.items():
                if descriptor["path"] is None:continue
                if descriptor["path"]==first and not first_used:adapter_names[label]="default";first_used=True
                else:
                    adapter_name="eval_"+label
                    model.load_adapter(str(descriptor["path"]),adapter_name=adapter_name,is_trainable=False,local_files_only=True)
                    adapter_names[label]=adapter_name
            for job in pending:
                if not _time_available(cfg,cfg["max_generation_seconds"]):stopped_for_budget=True;break
                label=job["label"];descriptor=descriptors[label];task=job["task"]
                if descriptor["path"] is None:context=model.disable_adapter()
                else:model.set_adapter(adapter_names[label]);context=nullcontext()
                for parameter in model.parameters():parameter.requires_grad_(False)
                model.eval()
                generation_config={"model_id":BASE_MODEL,"checkpoint_id":label,"max_seq_length":262144,"enable_thinking":True,
                    "max_new_tokens":cfg["generation_max_new_tokens"],"max_generation_seconds":cfg["max_generation_seconds"],"chunk_size":0}
                generator=SceneGenerator(model,tokenizer,generation_config,provenance_provider=lambda label=label,descriptor=descriptor:{
                    "base_revision":BASE_REVISION,"verified_adapter_sha256":descriptor["sha256"],"policy_label":label})
                started=time.monotonic()
                try:
                    with context:
                        record=generator.generate(canonical_messages(task,False),job["seed"],mode="direct",profile=profile,
                            candidate_id=job["key"][:24],max_new_tokens=cfg["generation_max_new_tokens"],max_seconds=cfg["max_generation_seconds"])
                    status="generated" if record.get("complete_html") else "incomplete_generation"
                except Exception as exc:
                    oom=_is_oom(exc);gpu_error=oom or "cuda" in str(exc).lower()
                    record={"complete_html":False,"html":"","html_code":"","raw_response":"","prompt_ids":[],"completion_ids":[],
                        "error":{"type":type(exc).__name__,"message":safe_error(exc),"traceback":safe_error(traceback.format_exc())},
                        "stop_reason":"cuda_oom" if oom else "cuda_runtime_error" if gpu_error else "generation_error","elapsed_seconds":time.monotonic()-started,
                        "requested_max_new_tokens":cfg["generation_max_new_tokens"],"max_generation_seconds":cfg["max_generation_seconds"],
                        "token_ids_available":False,"performance_score":None,"enable_thinking":True}
                    status="generation_error"
                    if gpu_error:_clear_memory(torch,model)
                record.update(schema=SCHEMA,request_id=request_id,job_key=job["key"],task_id=job["task_id"],checkpoint=label,
                    adapter_sha256=descriptor["sha256"],base_revision=BASE_REVISION,status=status,attempt=1,
                    source_split=task.get("source_split"),partition=task.get("partition"),source_id=task.get("source_id"),
                    component_id=task.get("component_id"),benchmark_split=task.get("benchmark_split",task.get("partition")),
                    prompt_sha256=json_sha256(canonical_messages(task,False)),session_id=cfg.get("session_id"),
                    generation_runtime={"gpu":cfg.get("hardware",{}).get("gpu"),
                        "memory_GiB":cfg.get("hardware",{}).get("memory_GiB"),"precision":"bfloat16",
                        "torch_version":str(getattr(torch,"__version__","unknown")),
                        "cuda_version":str(getattr(getattr(torch,"version",None),"cuda","unknown"))})
                path=directory/(job["key"]+".json");write_json(path,record)
                item={"request_id":request_id,"job_key":job["key"],"task_id":job["task_id"],"checkpoint":label,"status":status,
                    "path":_relative(output,path),"sha256":file_sha256(path),"complete_html":bool(record.get("complete_html")),
                    "completion_tokens":len(record.get("completion_ids",[])),"elapsed_seconds":record["elapsed_seconds"],
                    "adapter_sha256":descriptor["sha256"],"partition":task.get("partition"),
                    "benchmark_split":task.get("benchmark_split",task.get("partition")),
                    "comparable_generation":status!="generation_error" and not record.get("context_reduced_budget",False)}
                verified_receipt(store.save([path],{"generation":{"jobs":{job["key"]:item}}},"matched generation "+label+" "+job["task_id"]))
                report["candidates"].append(item)
                print(f"[generation] {label} {job['task_id']} {status}; {item['completion_tokens']} tokens in {item['elapsed_seconds']:.1f}s; verified",flush=True)
                del generator,record
                if gpu_error:break
        elif pending:stopped_for_budget=True
        completed_keys={item["job_key"] for item in report["candidates"]}
        report["pending_jobs"]=[{"job_key":job["key"],"task_id":job["task_id"],"checkpoint":job["label"]} for job in jobs if job["key"] not in completed_keys]
        report["expected_candidates"]=len(jobs);report["attempted_candidates"]=len(report["candidates"])
        report["complete_html_candidates"]=sum(item["complete_html"] for item in report["candidates"])
        report["generation_errors"]=sum(item["status"]=="generation_error" for item in report["candidates"])
        if gpu_error:report["status"]="partial_gpu_error"
        elif stopped_for_budget or report["pending_jobs"]:report["status"]="partial_time_budget"
        elif report["generation_errors"]:report["status"]="failed_with_diagnostics" if report["generation_errors"]==len(jobs) else "completed_with_generation_errors"
        else:report["status"]="completed"
        index={item["task_id"]+"::"+item["checkpoint"]:{"result_path":item["path"],"sha256":item["sha256"],
            "request_id":request_id,"comparable_generation":item.get("comparable_generation",False),"status":item["status"],
            "benchmark_split":item.get("benchmark_split")} for item in report["candidates"]}
        index_path=output/"generations/generation_index.json";write_json(index_path,index)
        report_path=directory/"generation_report.json";write_json(report_path,report)
        verified_receipt(store.save([report_path,index_path],{"generation":{"requests":{request_id:{"status":report["status"],
            "report_path":_relative(output,report_path),"pending":len(report["pending_jobs"]),"attempted":report["attempted_candidates"]}}}},"matched generation report"))
        return report
    finally:
        if torch is not None and model is not None:_clear_memory(torch,model)
        del model,processor,tokenizer
        gc.collect()

