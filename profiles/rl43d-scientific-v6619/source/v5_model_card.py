"""Evidence-bound full-model card and a fixed preregistered test gallery.

No network calls or third-party packages. Publication remains the caller's job.
The internal training adapters must not be described as a standalone release.
"""
from __future__ import annotations
import hashlib
import html
import json
import math
from pathlib import Path
import re
import tempfile
from v5_generation import SCENE_SYSTEM_PROMPT

MODEL_REPO="TimeLordRaps/Qwen3.5-9B-3D-AGENT"
FILTERED_DATASET="TimeLordRaps/ThreeJS-3D-Scenes-Filtered"
BASE_MODEL="Qwen/Qwen3.5-9B"
BASE_REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SOURCE_DATASET="ccore/ThreeJS-3D-Scenes"
SOURCE_REVISION="103af5209f88ce1db0c409593513639a44b6e39c"
JUDGE="Qwen/Qwen3.8-27B"
JUDGE_REVISION="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MISSING="Not recorded"

def _dict(value):return value if isinstance(value,dict) else {}
def _number(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
def _count(value):return str(int(value)) if _number(value) and value>=0 and int(value)==value else MISSING
def _decimal(value,digits=3):return f"{value:.{digits}f}" if _number(value) else MISSING
def _cell(value):
    if value is None:return MISSING
    text=html.escape(str(value),quote=False).replace("\r\n","\n").replace("\r","\n")
    for char,replacement in (("|","&#124;"),("`","&#96;"),("[","&#91;"),("]","&#93;"),("*","&#42;"),("_","&#95;")):
        text=text.replace(char,replacement)
    return text.replace("\n","<br>")
def _table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
        ["| "+" | ".join(_cell(value) for value in row)+" |" for row in rows])
def _slug(value):
    raw=str(value or "unrecorded");safe=re.sub(r"[^A-Za-z0-9_.-]","_",raw)[:100].strip(".") or "unrecorded"
    if safe!=raw:safe+="_"+hashlib.sha256(raw.encode()).hexdigest()[:8]
    return safe
def _owned(root,value):
    if not isinstance(value,(str,Path)) or not str(value):return None
    root=Path(root).resolve();candidate=Path(value)
    if not candidate.is_absolute():candidate=root/candidate
    try:
        relative=candidate.relative_to(root);current=root
        for part in relative.parts:
            if part in ("..",""):return None
            current=current/part
            if current.is_symlink():return None
        resolved=candidate.resolve(strict=True);resolved.relative_to(root)
        return resolved if resolved.is_file() else None
    except (ValueError,OSError):return None
def _read(root,name,default=None):
    path=_owned(root,name)
    if path is None or path.stat().st_size>64*1024*1024:return default
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError,UnicodeError):return default
def _sha(value):return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",value) is not None
def _full_files(receipt):
    files=receipt.get("files",{})
    names={name for name in files if isinstance(name,str)} if isinstance(files,(dict,list)) else set()
    return (not any(Path(name).name.startswith("adapter_") for name in names) and
        "config.json" in names and "tokenizer_config.json" in names and
        any(re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors",name) for name in names) and
        ("tokenizer.json" in names or {"vocab.json","merges.txt"}.issubset(names)) and
        ("model.safetensors" in names or "model.safetensors.index.json" in names) and
        any(name in names for name in ("processor_config.json","preprocessor_config.json")))
def _receipts(value):
    if not isinstance(value,dict):return []
    result=[value]
    for key in ("receipt","publication","publication_receipt","published_receipt","checkpoint_receipt","full_model_receipt"):
        result.extend(_receipts(value.get(key)))
    return result

def _evidence(config,binding,output,stage,tag,metadata,checkpoint_receipt):
    run_id=str(config.get("run_id") or binding.get("run_id") or "unrecorded")
    state=_dict(_read(output,"campaign_state.json",{}));run=_dict(_read(output,"RUN_REPORT.json",{}))
    expected_hash=config.get("campaign_hash")
    mismatch=any((v.get("campaign_hash") and expected_hash and v["campaign_hash"]!=expected_hash) or
        (v.get("run_id") and v["run_id"]!=run_id) for v in (state,run))
    if mismatch:state={};run={}
    def report(name,fallback=None):return {} if mismatch else _dict(_read(output,name,fallback or {}))
    training=report("training_resume/training_report.json",run.get("training"));train={**_dict(training.get("training")),**_dict(state.get("training"))}
    supplied=_dict(metadata);supplied_train=_dict(supplied.get("training")) or supplied
    for key in ("global_step","best_step","best_dev_nll","initial_dev_nll","supervised_token_presentations"):
        if _number(supplied_train.get(key)):train[key]=supplied_train[key]
    export={**report("export/full_model_manifest.json"),**report("export/full_model_export.json"),
        **report("full_model_export.json"),**_dict(run.get("export")),**_dict(run.get("full_model_export")),**_dict(state.get("full_model_export"))}
    candidates=_receipts(export)+_receipts(supplied.get("export"))+_receipts(supplied.get("full_model_export"))+_receipts(checkpoint_receipt)
    receipt=None
    for candidate in candidates:
        recorded_run=candidate.get("run_id",export.get("run_id"))
        if recorded_run is not None and recorded_run!=run_id:continue
        if candidate.get("requires_peft_to_load") is True:continue
        if candidate.get("verified") is not True or candidate.get("repo_id")!=MODEL_REPO or not _sha(candidate.get("commit_sha")):continue
        explicit_full=candidate.get("status") in {"FULL_MODEL_VERIFIED","FULL_MODEL_EXPORT_VERIFIED","FULL_CHECKPOINT_VERIFIED"} or candidate.get("artifact_type") in {"full_model","merged_full_model"}
        if _full_files(candidate) and (explicit_full or candidate.get("stage") in {"full_model","full_model_export","merged_full_model","export"}):receipt=candidate
    dataset=_dict(state.get("dataset_publication")) or _dict(run.get("dataset_publication")) or report("dataset_publication.json") or report("dataset_release/dataset_receipt.json")
    data_receipt=None
    for candidate in _receipts(dataset):
        if candidate.get("verified") is True and candidate.get("repo_id")==FILTERED_DATASET and _sha(candidate.get("commit_sha")):
            if candidate.get("run_id",run_id)==run_id:data_receipt=candidate
    data_manifest={};manifest_path=_owned(output,"dataset_release/export_manifest.json")
    if not mismatch and data_receipt and manifest_path and data_receipt.get("manifest_sha256")==hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        data_manifest=report("dataset_release/export_manifest.json")
    evaluation=report("evaluation/evaluation_report.json",run.get("evaluation"));source=report("data/prepare_report.json",run.get("source"))
    curation=report("curation/curation_report.json",run.get("curation"));preview=_dict(_dict(state.get("curation")).get("preview")) or _dict(run.get("preview_screening"))
    if receipt and evaluation.get("status")=="completed" and evaluation.get("splits"):phase="evaluated"
    elif receipt:phase="released"
    elif stage=="sft_selected" or train.get("selected_adapter_path"):phase="selected"
    elif _number(train.get("global_step")) and train["global_step"]>0:phase="in_progress"
    elif source or curation or preview:phase="data_only"
    else:phase="planned"
    return dict(run_id=run_id,state=state,run=run,training=training,train=train,evaluation=evaluation,source=source,
        curation=curation,preview=preview,export=export,receipt=receipt,dataset=dataset,data_receipt=data_receipt,data_manifest=data_manifest,phase=phase,
        mismatch=mismatch,stage=stage,tag=tag)

def _png(root,value):
    path=_owned(root,value)
    if path is None or path.suffix.lower()!=".png" or path.stat().st_size>16*1024*1024:return None
    try:
        with path.open("rb") as handle:
            if handle.read(8)!=b"\x89PNG\r\n\x1a\n":return None
    except OSError:return None
    return path

def _examples(output,evidence):
    if evidence["mismatch"]:return []
    benchmark=_read(output,"data/benchmark_tasks.json",[])
    benchmark=benchmark if isinstance(benchmark,list) else []
    lookup={item.get("task_id"):item for item in benchmark if isinstance(item,dict)}
    fixed=_dict(_read(output,"data/fixed_panels.json",{}))
    registered=_dict(fixed.get("tasks")).get("test")
    if not isinstance(registered,list):registered=[item for item in benchmark if isinstance(item,dict) and item.get("benchmark_split")=="test"]
    index=_dict(_read(output,"evaluation/evaluation_index.json",{}));result=[]
    for i,entry in enumerate(registered[:3]):
        entry=_dict(entry);ident=str(entry.get("task_id") or "missing-test-id-"+str(i+1));task=lookup.get(ident,entry)
        item={"task_id":ident,"prompt":task.get("prompt_text",task.get("prompt")),"policies":{}}
        for policy in ("base","trained"):
            record=_dict(index.get(ident+"::"+policy));render=_dict(record.get("render"));judge=_dict(record.get("judge"))
            status=render.get("status")
            outcome=("Rendered successfully" if render.get("success") is True else "Observed program error" if status=="program_error"
                else "Unknown / infrastructure failure" if status else "Evaluation pending")
            reason=render.get("reason")
            if reason and render.get("success") is not True:outcome+=" — "+str(reason)
            score=judge.get("quality_100")
            valid=judge.get("valid") is True and render.get("success") is True and _number(score) and 0<=score<=100
            frames=render.get("frame_paths")
            source=_png(output,frames[0]) if isinstance(frames,list) and frames else None
            destination="examples/"+_slug(evidence["run_id"])+"/"+_slug(ident)+"/"+policy+".png" if source else None
            item["policies"][policy]={"outcome":outcome,"score":f"{score:.1f} / 100" if valid else "Unavailable",
                "source":source,"destination":destination}
        result.append(item)
    return result

def _gallery(examples):
    lines=["## Fixed test examples","","These are the first three tasks in the preregistered **test** panel, in its original order. "
        "They are not selected by score or by whether generation succeeded. Each image is the first recorded capture for that policy.",""]
    if not examples:
        return "\n".join(lines+["The test panel or its captures are not available yet. No successful examples have been substituted."])
    for index,item in enumerate(examples,1):
        lines.extend(["### "+str(index)+". "+_cell(item["task_id"]),"","**Task:** "+_cell(item["prompt"]),"",
            _table(["Policy","Observed outcome","Valid VLM score"],[(label,item["policies"][label]["outcome"],item["policies"][label]["score"]) for label in ("base","trained")]),""])
        cells=[]
        for label in ("base","trained"):
            policy=item["policies"][label]
            cells.append("!["+label+" scene]("+policy["destination"]+")" if policy["destination"] else _cell(policy["outcome"]+"; capture unavailable"))
        lines.extend(["| Base | Trained |","| --- | --- |","| "+" | ".join(cells)+" |",""])
    return "\n".join(lines)

def _render(config,binding,output,evidence,examples):
    header="""---
license: apache-2.0
language:
  - en
base_model: Qwen/Qwen3.5-9B
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
  - TimeLordRaps/ThreeJS-3D-Scenes-Filtered
  - ccore/ThreeJS-3D-Scenes
tags:
  - threejs
  - 3d
  - code-generation
  - reasoning
  - vision-language
  - full-model
  - quality-filtered
---

# Qwen3.5-9B-3D-AGENT

A Qwen3.5-9B model for generating complete, interactive Three.js scenes from text descriptions, trained with visually screened source reasoning and code. This model card is generated from the current campaign's local reports and verified publication receipts; planned settings and observed results are distinguished throughout.
"""
    purpose="""## Intended use and scope

Use this model to prototype browser-rendered 3D scenes, study quality-filtered reasoning/code SFT, and reproduce controlled base-versus-trained scene comparisons. The scene contract asks for one complete standalone HTML document using Three.js core, with camera controls and interactions implemented in that document.

The repository name does not imply an independently validated autonomous agent. This experiment does not measure autonomous tool use, broad agentic reliability, physical simulation accuracy, robotics, or general vision-language improvement. Generated HTML and JavaScript require inspection and execution in an appropriate isolated renderer before use.
"""
    limitations="""## Limitations

- Visual scores come from a VLM proxy that is also involved in curation and optional repair. This can reward that model's preferences and miss functional or visual defects.
- Quality admission reduces available training data and changes its distribution. Coverage balancing helps retain variety; it does not make accepted data representative of every scene or real-world use case.
- Native base-model overlap with the public source dataset is not ruled out. Split isolation protects this experiment's train/dev/test separation; it is not a pretraining-contamination audit.
- Whole-example training and long generations can exceed available GPU memory or runtime. Quarantined, unprocessed, invalid-judge, and infrastructure outcomes are reported explicitly.
- Fixed dev-loss selection and small visual panels provide limited evidence. Improved NLL does not imply improved rendered quality; a visual proxy improvement does not establish broad capability gains.
- The student receives text reasoning/code supervision with a frozen vision encoder. Retaining a multimodal model architecture is not evidence of additional image-conditioned training or improved visual understanding.
- The renderer and captured viewpoints cover only part of an interactive scene. A successful capture does not prove that every interaction, animation, or requested behavior is correct.
"""
    sources="""## Primary sources

- [Qwen3.5-9B base model](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Qwen3.8-27B judge model](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Original ThreeJS-3D-Scenes dataset](https://huggingface.co/datasets/ccore/ThreeJS-3D-Scenes)
- [Filtered dataset publication](https://huggingface.co/datasets/TimeLordRaps/ThreeJS-3D-Scenes-Filtered)
- [Qwen3.5-4B-3D-Coder technical report](https://huggingface.co/ccore/Qwen3.5-4B-3D-Coder/blob/main/Qwen3.5-4B-3D-Coder_Technical_Report.pdf)
- [Author discussion of data quality and complexity](https://huggingface.co/ccore/Qwen3.5-4B-3D-Coder/discussions/10#6ae624b134feb27a1a578ca3)

This is a separate 9B experiment inspired by those sources. Reported outcomes belong to this campaign and are not the original author's benchmark results.
"""
    return "\n\n".join([header.rstrip(),_status(evidence),purpose.rstrip(),_data_section(config,evidence),
        _training_section(config,evidence),_evaluation_section(config,evidence),_gallery(examples),
        _usage(config,evidence),_reproducibility(config,evidence),limitations.rstrip(),sources.rstrip()])+"\n"

def build_model_card(config,binding,output,stage=None,tag=None,metadata=None,checkpoint_receipt=None):
    """Return a complete Markdown card without modifying files or using the network.

    Full-model verification requires a matching public repo, immutable commit,
    verified=True, an explicit full-model stage/type/status, and an inventory with
    config, full safetensors (and shard index if needed), tokenizer, and processor.
    Receipts may be direct or nested under receipt/publication/published_receipt.
    Missing evidence is reported as unrecorded, not inferred from configuration.
    """
    config=_dict(config);binding=_dict(binding);output=Path(output)
    evidence=_evidence(config,binding,output,stage,tag,metadata,checkpoint_receipt)
    return _render(config,binding,output,evidence,_examples(output,evidence))

def _destination(folder,relative):
    """Constrain each asset to a real nonsymlink destination under folder."""
    folder=Path(folder)
    if any(parent.is_symlink() for parent in (folder.absolute(),*folder.absolute().parents)):
        raise ValueError("The model-card destination cannot traverse a symlink.")
    folder.mkdir(parents=True,exist_ok=True);root=folder.resolve()
    parts=Path(relative).parts
    if Path(relative).is_absolute() or any(part in ("..","") for part in parts):raise ValueError("Invalid model-card asset path.")
    current=root
    for part in parts:
        current=current/part
        if current.is_symlink():raise ValueError("Model-card assets cannot traverse symlinks.")
    current.parent.mkdir(parents=True,exist_ok=True)
    current.resolve(strict=False).relative_to(root)
    return current

def _atomic_bytes(path,content):
    with tempfile.NamedTemporaryFile(prefix=path.name+".",suffix=".tmp",dir=path.parent,delete=False) as handle:
        temp=Path(handle.name);handle.write(content)
    try:temp.replace(path)
    finally:temp.unlink(missing_ok=True)

def prepare_card_files(folder,config,binding,output,stage=None,tag=None,metadata=None,checkpoint_receipt=None):
    """Write README.md and owned fixed-test PNGs; return generated path metadata.

    Call this inside the full-model publication staging folder. It does not upload,
    change repository visibility, or copy adapters/private campaign state.
    """
    config=_dict(config);binding=_dict(binding);output=Path(output)
    evidence=_evidence(config,binding,output,stage,tag,metadata,checkpoint_receipt)
    examples=_examples(output,evidence);written=[]
    for item in examples:
        for policy in item["policies"].values():
            if policy["source"] is None:continue
            # Recheck ownership at the copy boundary, not just at gallery discovery.
            source=_png(output,policy["source"])
            if source is None:
                policy["source"]=None;policy["destination"]=None;continue
            target=_destination(folder,policy["destination"])
            _atomic_bytes(target,source.read_bytes());written.append(str(target))
    readme=_destination(folder,"README.md")
    _atomic_bytes(readme,_render(config,binding,output,evidence,examples).encode("utf-8"))
    return {"readme":str(readme),"example_files":written,"phase":evidence["phase"],"run_id":evidence["run_id"],
        "full_model_verified":evidence["receipt"] is not None,"dataset_verified":evidence["data_receipt"] is not None}


def _usage(config,evidence):
    revision=evidence["receipt"]["commit_sha"] if evidence["receipt"] else None
    profile={"temperature":config.get("generation_temperature",.6),"top_p":config.get("generation_top_p",.9),"top_k":config.get("generation_top_k",20)}
    budget=int(config.get("generation_max_new_tokens",65536));seconds=float(config.get("max_generation_seconds",7200));seed=int(config.get("seed",3407))
    code='''import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

MODEL_REPO = __REPO__
MODEL_REVISION = __REVISION__
if MODEL_REVISION is None:
    raise RuntimeError("The current V5 full merged model is pending verification. Use the refreshed model card after export; earlier repository files may be an older adapter.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("This example uses a CUDA GPU with native BF16 support.")

# This repository supplies all model weights and processor/tokenizer files.
# No adapter loading or separate base-model download is required.
token = os.environ.get("HF_TOKEN")  # Optional for a public repository.
processor = AutoProcessor.from_pretrained(
    MODEL_REPO, revision=MODEL_REVISION, token=token, trust_remote_code=False
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_REPO, revision=MODEL_REVISION, token=token,
    dtype=torch.bfloat16, device_map="auto", trust_remote_code=False,
)
model.eval()
tokenizer = getattr(processor, "tokenizer", processor)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

SYSTEM_PROMPT = __SYSTEM_PROMPT__
scene_task = "Create a small harbor at sunset with three boats, a wooden pier, gently moving water, and pointer-controlled camera orbit."
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": scene_task},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
max_new_tokens = __TOKEN_BUDGET__
context_limit = 262144
if len(prompt_ids) + max_new_tokens > context_limit:
    raise ValueError("The complete prompt and requested generation exceed the context ceiling; no prompt was truncated.")
device = model.get_input_embeddings().weight.device
input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
attention_mask = torch.ones_like(input_ids)
eos = model.generation_config.eos_token_id
if eos is None:
    eos = tokenizer.eos_token_id

# Fresh native GenerationConfig: the same explicit matched sampling profile.
generation_config = GenerationConfig(
    max_new_tokens=max_new_tokens, max_time=__TIME_BUDGET__,
    do_sample=True, temperature=__TEMPERATURE__, top_p=__TOP_P__, top_k=__TOP_K__,
    min_p=None, typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
    repetition_penalty=1.0, no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0,
    bad_words_ids=None, force_words_ids=None, constraints=None,
    suppress_tokens=None, begin_suppress_tokens=None, sequence_bias=None,
    forced_bos_token_id=None, forced_eos_token_id=None,
    min_length=0, min_new_tokens=0, renormalize_logits=False,
    remove_invalid_values=False, token_healing=False,
    exponential_decay_length_penalty=None, num_beams=1, num_return_sequences=1,
    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
    use_cache=True, output_scores=False, return_dict_in_generate=False,
)
torch.manual_seed(__SEED__)
torch.cuda.manual_seed_all(__SEED__)
started = time.monotonic()
with torch.inference_mode():
    output_ids = model.generate(
        input_ids=input_ids, attention_mask=attention_mask,
        generation_config=generation_config,
    )
completion_ids = output_ids[0, len(prompt_ids):].tolist()
response = tokenizer.decode(completion_ids, skip_special_tokens=True)
record = {
    "model_repo": MODEL_REPO, "model_revision": MODEL_REVISION,
    "prompt_ids": prompt_ids, "completion_ids": completion_ids,
    "raw_response": response, "elapsed_seconds": time.monotonic() - started,
    "enable_thinking": True, "requested_max_new_tokens": max_new_tokens,
}
Path("generation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
Path("generation.txt").write_text(response, encoding="utf-8")
print(response)
'''
    replacements={"__REPO__":repr(MODEL_REPO),"__REVISION__":repr(revision),"__SYSTEM_PROMPT__":repr(SCENE_SYSTEM_PROMPT),
        "__TOKEN_BUDGET__":str(budget),"__TIME_BUDGET__":str(seconds),"__TEMPERATURE__":repr(profile["temperature"]),
        "__TOP_P__":repr(profile["top_p"]),"__TOP_K__":repr(profile["top_k"]),"__SEED__":str(seed)}
    for marker,value in replacements.items():code=code.replace(marker,value)
    return """## Load and generate

The release format is a **complete merged model**, loaded with native Transformers;
PEFT and a separate base-model download are not required. When available, the
example pins the verified release commit. Before that receipt exists, it stops
explicitly instead of loading older repository artifacts as though they were this release.

Use a fresh CUDA environment with a compatible PyTorch installation:

```bash
python -m pip install "transformers==5.17.0" accelerate torch pillow
```

```python
"""+code+"```\n\nThe prompt and thinking setting match the experiment. The response and exact token IDs are saved; browser execution and visual grading are separate steps. This text-input example does not demonstrate new image-conditioned SFT capability."

def _status(evidence):
    phase=evidence["phase"];receipt=evidence["receipt"]
    names={"planned":"Experiment planned", "data_only":"Data preparation / quality curation",
        "in_progress":"Training in progress", "selected":"Trained checkpoint selected; full export pending",
        "released":"Full merged model verified", "evaluated":"Full merged model verified; evaluation recorded"}
    lines=["## Release status","","**"+names[phase]+".** Campaign: `"+_slug(evidence["run_id"])+"`.",""]
    if receipt:
        commit=receipt["commit_sha"]
        lines.append("The current campaign has a verified complete-model publication at [immutable commit `"+commit+"`](https://huggingface.co/"+MODEL_REPO+"/tree/"+commit+"). "
            "Its recorded inventory contains the full model weights, configuration, and tokenizer/processor files. "
            "The loading example below uses this exact commit.")
    else:
        lines.append("**The current V5 merged full model is pending verified export.** Data screening, an internal adapter checkpoint, or local files alone are not a published full-model release. "
            "If this repository already contains artifacts from an earlier experiment, those files may still be a previous adapter; they are not evidence of this campaign's full model. "
            "No V5 full-model commit is asserted here.")
    if evidence["mismatch"]:
        lines.extend(["","Local report identities did not match the current campaign, so their results and images were excluded."])
    return "\n".join(lines)

def _data_section(config,evidence):
    source=evidence["source"];cur=evidence["curation"];preview=evidence["preview"];data=evidence["dataset"];receipt=evidence["data_receipt"]
    quality=config.get("minimum_data_quality",70);adherence=config.get("minimum_data_adherence",7);confidence=config.get("minimum_judge_confidence",.6)
    lines=["## Data and quality criteria","",
        "The source is [ccore/ThreeJS-3D-Scenes](https://huggingface.co/datasets/"+SOURCE_DATASET+") at revision `"+str(config.get("dataset_revision",SOURCE_REVISION))+"`. "
        "The campaign screens the pinned source collection and retains source identifiers, split membership, prompt/code lineage, execution evidence, and judge records. "
        "The upstream validation split remains outside the training pool. Development and test panels are fixed before candidate quality scores are observed.","",
        "Configured reference admission requires complete executable HTML, successful browser rendering, a valid structured external-VLM judgment, "
        "quality of at least **"+_cell(quality)+" / 100**, prompt adherence of at least **"+_cell(adherence)+" / 10**, confidence of at least **"+_cell(confidence)+"**, "
        "and no disqualifying severe visual defects. Invalid judgment or infrastructure failure is an unknown result, not a zero-quality sample. "
        "The thresholds are not relaxed to reach a desired sample count.","",
        "Candidates are selected with coverage across domain, source complexity band, voxel status, and length, then balanced for training. "
        "The source's complexity labels are dataset annotations used for coverage; they are not a measured difficulty scale or proof that a task is harder. "
        "The configured target is "+_count(config.get("train_target",2048))+" training examples, with a minimum admission gate of "+_count(config.get("minimum_train_examples",512))+". "
        "The actual retained count may be lower than the target, and training is blocked if its minimum gate is unmet.","",
        "The configured teacher-repair budget is "+_count(config.get("teacher_repair_budget",16))+" attempts, only for training candidates. The 27B teacher can propose a complete improved HTML response; it must be rendered again and pass a fresh, blind quality judgment. "
        "When both original and revised scores are valid, acceptance also requires at least "+_cell(config.get("repair_minimum_improvement",5))+" points of improvement with no reduced adherence. Otherwise no numeric improvement over an unknown original score is claimed. "
        "Accepted repairs keep lineage to the original sample but use an answer-only target when no genuine new reasoning trace is available. "
        "They do not reuse a stale reasoning trace for changed code. Held-out generated scenes are not repaired.","",
        _table(["Recorded data evidence","Observed value"],[
            ("Source rows",_count(source.get("source_rows"))),("Screening denominator",_count(source.get("screening_denominator"))),
            ("Preview-screened candidates",_count(preview.get("processed",preview.get("screened")))),
            ("References judged",_count(cur.get("references_attempted"))),("Accepted training examples",_count(cur.get("accepted"))),
            ("Teacher repairs attempted",_count(cur.get("repair_attempts"))),("Teacher repairs accepted",_count(cur.get("repair_accepted"))),
            ("Observed admission outcomes",json.dumps(cur["observed_outcomes"],sort_keys=True) if isinstance(cur.get("observed_outcomes"),dict) else MISSING),
        ]),"","### Reproducible filtered dataset","",
        "Destination: ["+FILTERED_DATASET+"](https://huggingface.co/datasets/"+FILTERED_DATASET+")."]
    if receipt:
        commit=receipt["commit_sha"]
        lines.extend(["","A dataset upload has been verified at [immutable commit `"+commit+"`](https://huggingface.co/datasets/"+FILTERED_DATASET+"/tree/"+commit+"). "
            "Use that revision when reproducing this release; source rows and teacher changes must be distinguished using the published provenance fields."])
        configs=data.get("configs",receipt.get("configs",evidence["data_manifest"].get("configs")))
        if isinstance(configs,dict):configs=sorted(configs)
        counts=data.get("counts",receipt.get("counts",data.get("row_counts",receipt.get("row_counts",data.get("split_counts",receipt.get("split_counts"))))))
        lines.extend(["",_table(["Dataset publication field","Recorded value"],[
            ("Configurations",json.dumps(configs,sort_keys=True) if isinstance(configs,(list,dict)) else configs),
            ("Row counts",json.dumps(counts,sort_keys=True) if isinstance(counts,(list,dict)) else counts),
        ])])
    else:lines.extend(["","The current campaign's dataset publication is pending verification. A destination name is not an upload receipt; no published row count or commit is inferred."])
    coverage=_dict(cur.get("coverage"));rows=[]
    for dimension in ("domain","complexity_band","voxel","length_band"):
        values=coverage.get(dimension)
        if isinstance(values,dict):
            for label,count in sorted(values.items(),key=lambda pair:str(pair[0])):rows.append((dimension,label,_count(count)))
    if rows:lines.extend(["","### Observed accepted-data coverage","",_table(["Dimension","Label","Examples"],rows)])
    return "\n".join(lines)

def _training_section(config,evidence):
    train=evidence["train"];report=evidence["training"];export=evidence["export"]
    lines=["## Model and training method","",
        "The base is [Qwen/Qwen3.5-9B](https://huggingface.co/"+BASE_MODEL+") at revision `"+BASE_REVISION+"`. "
        "The trainable part is a language-side LoRA adapter, with rank "+_count(config.get("lora_r",64))+" and alpha "+_count(config.get("lora_alpha",128))+". "
        "The selected adapter is merged into the pinned BF16 base for release, preserving the complete multimodal architecture and its processor. "
        "The public release format is full merged safetensors, not an adapter that requires PEFT. Internal adapters, optimizer state, and RNG/cursor resume files belong to the private campaign cache.","",
        "The vision encoder is frozen during this experiment. Student supervision consists of **text prompts, source reasoning, and complete Three.js HTML/code**; "
        "there is no claim of new image-conditioned student SFT. Rendered images are used by the separate curation/evaluation judge. "
        "The base's visual input interface is retained in the merged model, but its capability changes are not established by a text-to-scene benchmark.","",
        "The objective is supervised fine-tuning only; this revision adds no reinforcement-learning stage. Original source reasoning is retained when present. "
        "The native chat template uses `enable_thinking=True`, and the same canonical scene system prompt is used for training and paired generation. "
        "Only complete examples are admitted: no partial reasoning/code targets are created by truncation. Overlength samples and GPU-memory failures are recorded explicitly.","",
        "Updates use token-weighted accumulation across "+_count(config.get("gradient_accumulation_steps",4))+" examples, with up to "+_count(config.get("sft_epochs",2))+" corpus epochs. "
        "The configured learning rate is "+str(config.get("sft_learning_rate",2e-5))+", its floor is "+str(config.get("sft_min_learning_rate",2e-6))+", and warmup is "+str(config.get("warmup_ratio",.05))+" of planned updates. "
        "The schedule derives from the admitted corpus; it is not a fixed number of repeated updates on a tiny arbitrary subset. "
        "A fixed development-loss cohort selects the best positive-step trained checkpoint. Beating the initial base-model loss is reported separately and is not assumed. "
        "Development NLL selects a checkpoint; it is not a visual-quality metric.","",
        _table(["Training evidence","Observed value"],[
            ("Training status",report.get("status",train.get("status"))),
            ("Admitted training examples",_count(train.get("admitted_examples"))),
            ("Development-loss examples",_count(train.get("dev_examples"))),
            ("Completed optimizer updates",_count(train.get("global_step"))),
            ("Planned optimizer updates",_count(train.get("planned_steps"))),
            ("Selected trained step",_positive_step(train.get("selected_step",train.get("best_step")))),
            ("Initial fixed-dev NLL",_decimal(train.get("initial_dev_nll"),6)),
            ("Best trained fixed-dev NLL",_decimal(train.get("best_dev_nll"),6)),
            ("Selected beats initial fixed-dev NLL",_boolean(report.get("selected_beats_initial_dev_loss",train.get("selected_beats_initial_dev_loss")))),
            ("Supervised token presentations",_count(train.get("supervised_token_presentations"))),
            ("OOM-quarantined examples",_count(len(train["quarantined_ids"])) if isinstance(train.get("quarantined_ids"),list) else MISSING),
        ]),"","### Context and actual sequence lengths","",
        "The configured context ceiling and whole-example admission ceiling are both **262,144 tokens**. "
        "This is a configuration limit, not evidence that training exercised sequences of that length. "
        "The counters below distinguish admitted lengths, attempted training lengths, and examples that contributed to a successful optimizer update. "
        "An OOM offender can raise the attempted maximum without raising the successfully trained maximum.","",
        _table(["Sequence-length evidence","Tokens"],[
            ("Configured context ceiling",_count(config.get("max_seq_length",262144))),
            ("Configured whole-example admission ceiling",_count(config.get("max_training_sequence_tokens",262144))),
            ("Maximum admitted complete example",_count(train.get("maximum_admitted_sequence_tokens"))),
            ("Maximum attempted training example",_count(train.get("maximum_attempted_training_sequence_tokens"))),
            ("Maximum successfully trained example",_count(train.get("maximum_successfully_trained_sequence_tokens"))),
        ]),"","### Full-model merge and reload evidence",""]
    if evidence["receipt"]:
        lines.append("Full-model publication was verified at the commit shown above. The merge/reload checks below are separate evidence; an upload receipt by itself does not establish numerical equivalence.")
    else:lines.append("No complete merged checkpoint publication is verified for this campaign yet. A private adapter checkpoint does not satisfy this release requirement.")
    checks=[]
    for label,keys in (("Export status",("status",)),("Selected source step",("selected_step","source_step")),
        ("Merged weight dtype",("dtype","weight_dtype")),("Native full-model reload",("fresh_reload_verified","reload_verified","native_reload_verified")),
        ("Merge parity",("merge_verification","merge_parity","parity")),("Reload verification",("reload_verification","reload_parity"))):
        value=next((export[key] for key in keys if key in export),None)
        if isinstance(value,dict):
            allowed={key:value[key] for key in ("verified","passed","max_abs_logprob_error","max_abs_logit_error","mean_abs_logit_error","tolerance","status",
                "top1_agreement","sampled_logit_relative_rmse","sampled_logit_max_abs_error","minimum_top1_agreement","maximum_relative_rmse",
                "fresh_process","native_config_preserved","chat_template_preserved","requires_peft_to_load") if key in value}
            value=json.dumps(allowed,sort_keys=True) if allowed else MISSING
        elif isinstance(value,bool):value=_boolean(value)
        elif isinstance(value,(list,tuple)):value=MISSING
        checks.append((label,value))
    lines.extend(["",_table(["Export check","Recorded result"],checks)])
    return "\n".join(lines)

def _boolean(value):return "Yes" if value is True else "No" if value is False else MISSING
def _positive_step(value):return _count(value) if _number(value) and value>0 else MISSING

def _evaluation_section(config,evidence):
    evaluation=evidence["evaluation"];splits=_dict(evaluation.get("splits"));receipt=evidence["receipt"]
    lines=["## Evaluation protocol and recorded results","",
        "The frozen pinned base and trained candidate receive the same canonical prompt, thinking setting, generation sampling profile, token ceiling, time allowance, renderer, and judge rubric. "
        "Generation is one unassisted attempt per policy and task; failed scenes are not repaired for the held-out comparison. "
        "Policy identities are hidden from the visual judge. The registered development and test panels are disjoint from student training.","",
        "The external judge is ["+JUDGE+"](https://huggingface.co/"+JUDGE+") at revision `"+str(config.get("judge_revision",JUDGE_REVISION))+"`. "
        "It is independent of the student's weights, but the same judge family also filters training references and can act as a repair teacher. "
        "Its score is a model-based visual proxy with correlated selection preferences; it is not an independent human evaluation or proof of general capability.","",
        _table(["Matched generation setting","Configured value"],[
            ("Temperature",config.get("generation_temperature",.6)),("Top-p",config.get("generation_top_p",.9)),("Top-k",config.get("generation_top_k",20)),
            ("Maximum new tokens per candidate",_count(config.get("generation_max_new_tokens",65536))),
            ("Maximum seconds per candidate",config.get("max_generation_seconds",7200)),
            ("Judge precision",evaluation.get("judge_precision",config.get("judge_precision"))),
        ]),""]
    trained_commit=evaluation.get("trained_model_commit",evaluation.get("trained_model_revision"))
    provenance=_dict(evaluation.get("trained_model"))
    if trained_commit is None:trained_commit=provenance.get("commit_sha",provenance.get("revision"))
    if receipt and trained_commit==receipt["commit_sha"]:
        lines.append("The evaluation report identifies the same immutable full-model commit as the verified release.")
    elif splits:
        lines.append("The available evaluation report does not yet establish that its trained candidate is this exact verified full-model commit. "
            "The recorded results below must not be attributed to a different checkpoint or earlier repository artifact.")
    else:lines.append("No paired evaluation results are recorded for this campaign yet. No visual improvement, render success rate, or win rate is inferred.")
    policy_rows=[];delta_rows=[]
    for split in ("dev","test"):
        summary=_dict(splits.get(split))
        if not summary:continue
        for policy in ("base","trained"):
            metric=_dict(_dict(summary.get("policies")).get(policy))
            policy_rows.append((split,policy,_count(metric.get("expected_tasks",summary.get("expected_pairs"))),_count(metric.get("processed")),
                _count(metric.get("complete_html")),_count(metric.get("render_successes")),_count(metric.get("program_errors")),
                _count(metric.get("render_unknowns")),_count(metric.get("valid_judgments"))))
        interval=summary.get("paired_bootstrap_95_percent_interval")
        ci="["+_decimal(interval[0])+", "+_decimal(interval[1])+"]" if isinstance(interval,(list,tuple)) and len(interval)==2 and all(_number(x) for x in interval) else MISSING
        delta_rows.append((split,_count(summary.get("expected_pairs")),_count(summary.get("valid_quality_pairs")),
            _decimal(summary.get("quality_delta_mean_on_valid_pairs")),_decimal(summary.get("quality_delta_median_on_valid_pairs")),ci,
            _count(summary.get("trained_wins")),_count(summary.get("ties")),_count(summary.get("base_wins"))))
    if policy_rows:
        lines.extend(["","### Outcomes across all registered tasks","",
            _table(["Split","Policy","Expected","Processed","Complete HTML","Render successes","Program errors","Unknown render outcomes","Valid grades"],policy_rows),"",
            "Expected-task denominators are shown even when processing or grading is incomplete. Program errors are recorded execution failures; infrastructure, invalid-judge, and unprocessed outcomes remain unknown. "
            "Unknown results are not imputed as zero-quality scenes.","","### Visual quality on valid pairs only","",
            _table(["Split","Expected pairs","Valid pairs","Mean trained − base","Median delta","Paired bootstrap 95% interval","Trained wins","Ties","Base wins"],delta_rows),"",
            "Quality differences use only tasks where both policies rendered successfully and received valid grades. The denominator can therefore be smaller than the registered panel and is subject to survivorship selection. "
            "The bootstrap interval describes sampling uncertainty on those valid paired proxy scores; it does not cover judge bias or generalization beyond this small task panel. "
            "All-task execution outcomes and conditional quality differences must be considered together."])
    return "\n".join(lines)

def _reproducibility(config,evidence):
    train=evidence["train"];hardware=_dict(config.get("hardware"));rows=[
        ("Campaign",evidence["run_id"]),("Campaign fingerprint",config.get("campaign_hash")),
        ("Base revision",BASE_REVISION),("Source dataset revision",config.get("dataset_revision",SOURCE_REVISION)),
        ("Judge revision",config.get("judge_revision",JUDGE_REVISION)),
        ("Training corpus fingerprint",train.get("corpus_fingerprint")),("Fixed dev-loss cohort fingerprint",train.get("dev_cohort_sha256")),
        ("Held-out panel fingerprint",evidence["source"].get("panel_sha256")),("Random seed",config.get("seed",3407)),
        ("GPU",hardware.get("gpu_name",hardware.get("gpu",hardware.get("name")))),("GPU memory, GiB",hardware.get("memory_GiB")),
        ("PyTorch",hardware.get("torch_version",hardware.get("torch"))),("CUDA",hardware.get("cuda_version",hardware.get("cuda"))),
    ]
    lines=["## Runtime and reproducibility","",
        "Training, external judging, and native full-model generation run in separate GPU processes. The campaign is resumable: private checkpoint snapshots include the latest/best adapters, optimizer state, RNG states, epoch order, cursor, and evidence files. "
        "Checkpoints are committed after the first successful update and then by step/time triggers at safe accumulation boundaries, with remote verification before advancing persisted state. "
        "A final public full-model export is a distinct publication step.","",
        "The runtime uses the pinned notebook environment, including Unsloth 2026.10.10, Transformers 5.17.0, and PEFT 0.21.2 for internal training. "
        "PEFT is not required to load the merged public model. The 27B judge is loaded in the campaign's recorded precision; BF16 and NF4 judgments should not be treated as interchangeable experiments. "
        "Full-context limits do not reserve enough GPU memory by themselves: actual memory use depends on complete sequence length and generation, and an OOM is recorded instead of silently truncating the sample.","",
        _table(["Reproducibility field","Recorded value"],rows)]
    hashes=_dict(config.get("source_hashes"));hashrows=[(name,value) for name,value in sorted(hashes.items()) if isinstance(name,str) and _sha(value)]
    if hashrows:lines.extend(["","<details>","<summary>Notebook source file hashes</summary>","",_table(["Source file","SHA-256"],hashrows),"","</details>"])
    return "\n".join(lines)
