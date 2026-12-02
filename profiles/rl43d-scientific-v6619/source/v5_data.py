"""Quality-first source data and split contract for the complete RL43D V5 notebook.

No GPU or model weights are loaded here. Source reasoning and complete responses
are retained; source previews are historical images, not execution certificates.
Quality decisions and empirical model difficulty are separate from complexity.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

from v5_generation import build_messages, extract_complete_html

DATA_VERSION = "rl43d-data-v5.0"
DATASET_ID = "ccore/ThreeJS-3D-Scenes"
DATASET_REVISION = "103af5209f88ce1db0c409593513639a44b6e39c"
STUDENT_ID = "Qwen/Qwen3.5-9B"
STUDENT_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CONTEXT_LIMIT = 262144
THREE_MODULE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
LEGACY_THREE_URLS = (
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.js",
)
PREVIOUS_HOLDOUT_IDS = frozenset({
    "scene_5a06835ca07d168f555e", "scene_9218e26a745357b7b07e",
    "scene_b097535945451ab7b419", "scene_00301ec4a5ad9683d035",
})
QUALITY_AXES = ("prompt_adherence", "geometry", "spatial_coherence", "materials_lighting", "composition")
QUALITY_KEYS = frozenset({"axes", "confidence", "severe_defects", "visible_evidence", "temporal_observation"})


def sha256(value):
    if not isinstance(value, bytes):
        value = str(value).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _cfg(cfg, name, default=None, aliases=()):
    for key in (name, *aliases):
        if isinstance(cfg, dict) and key in cfg:
            return cfg[key]
    return default


def normalize_dependency_urls(text):
    """Only the two recorded legacy 0.160.0 module URLs are replaced."""
    if not isinstance(text, str):
        raise TypeError("Dependency normalization requires text.")
    edits = []
    for old in LEGACY_THREE_URLS:
        pattern = re.compile(re.escape(old) + r"(?=$|[\s\"'`<>)\],;}]|\.(?:\s|$))")
        count = len(pattern.findall(text))
        if count:
            text = pattern.sub(THREE_MODULE_URL, text)
            edits.append({"old_url": old, "new_url": THREE_MODULE_URL, "occurrences": count})
    return text, edits


def _nonempty_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " must be nonempty text.")
    return value


def normalize_preserving_source(row, split="train", index=0):
    """Return complete target plus source metadata, with old task IDs preserved.

    `reasoning_content` and `target_response` are the full normalized supervised
    fields. Original bytes/text remain in `source_*` fields and the raw row file.
    `reference_html` is only the executable HTML projection of that response.
    """
    row = dict(row)
    messages = row.get("messages")
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError("Source messages must be a list of message objects.")
    roles = [m.get("role") for m in messages]
    if any(role not in {"system", "user", "assistant"} for role in roles):
        raise ValueError("Only source system, user and assistant messages are supported.")
    if [role for role in roles if role != "system"] != ["user", "assistant"]:
        raise ValueError("Source must supply exactly one ordered user/assistant pair.")
    users = [m for m in messages if m["role"] == "user"]
    assistants = [m for m in messages if m["role"] == "assistant"]
    systems = [m.get("content") for m in messages if m["role"] == "system"]
    if any(not isinstance(text, str) for text in systems):
        raise ValueError("Source system context must be text.")
    prompt = _nonempty_text(users[0].get("content"), "Source prompt")
    source_response = _nonempty_text(assistants[0].get("content"), "Source response")
    source_reasoning = assistants[0].get("reasoning_content")
    if source_reasoning is None:
        source_reasoning = ""
    if not isinstance(source_reasoning, str):
        raise ValueError("Source reasoning_content must be text or null.")
    target_response = source_response
    reasoning = source_reasoning
    leading_reasoning = re.fullmatch(r"\s*<think>(.*?)</think>\s*(.+)", source_response, re.S)
    if leading_reasoning:
        if source_reasoning.strip():
            raise ValueError("Ambiguous duplicate reasoning fields/tags; retain source for diagnosis.")
        reasoning, target_response = leading_reasoning.group(1), leading_reasoning.group(2)
    html = extract_complete_html(target_response)
    if not html:
        raise ValueError("Source target does not contain exactly one complete HTML document.")
    if any(text.strip() for text in systems):
        prompt_text = "Dataset instruction context:\n" + "\n\n".join(systems) + "\n\nScene request:\n" + prompt
    else:
        prompt_text = prompt
    prompt_text, prompt_edits = normalize_dependency_urls(prompt_text.strip())
    target_response, response_edits = normalize_dependency_urls(target_response)
    reference_html, html_edits = normalize_dependency_urls(html)
    reasoning, reasoning_edits = normalize_dependency_urls(reasoning)
    source_id = row.get("id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("A stable source scene id is required.")
    level = row.get("level")
    if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 10:
        raise ValueError("Source complexity level must be an integer from 1 to 10.")
    if type(row.get("voxel")) is not bool:
        raise ValueError("Source voxel annotation must be Boolean.")
    domain = _nonempty_text(row.get("domain"), "Source domain")
    title = _nonempty_text(row.get("title"), "Source title")
    objects = row.get("expected_objects", [])
    if objects is None:
        objects = []
    if not isinstance(objects, list) or any(not isinstance(o, str) or not o.strip() for o in objects):
        raise ValueError("Explicit expected_objects must be a list of names; no names are inferred.")
    objects = list(dict.fromkeys(objects))
    task = {
        "task_id": "scene_" + sha256(prompt_text + "\x00" + reference_html)[:20],
        "source_id": source_id, "id": source_id, "title": title, "label": title,
        "source_split": str(split), "source_index": int(index),
        "level": level, "domain": domain, "voxel": row["voxel"],
        "complexity_band": "1-3" if level <= 3 else "4-7" if level <= 7 else "8-10",
        "complexity_semantics": "descriptive_relative_annotation_not_empirical_model_difficulty",
        "prompt_text": prompt_text, "expected_objects": objects,
        "reference_html": reference_html, "target_response": target_response,
        "reasoning_content": reasoning, "source_reasoning_content": source_reasoning,
        "source_response": source_response, "source_prompt": prompt,
        "source_system_context": systems, "reasoning_kind": "original_teacher_trace" if reasoning else "absent_in_source",
        "target_kind": "original_complete_teacher_target", "synthetic_reasoning": False,
        "prompt_sha256": sha256(prompt_text), "reference_sha256": sha256(reference_html),
        "target_response_sha256": sha256(target_response), "reasoning_sha256": sha256(reasoning),
        "sequence_tokens": None, "prompt_tokens": None, "completion_tokens": None,
        "source_revision": DATASET_REVISION,
        "provenance": {
            "normalization_version": DATA_VERSION, "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
            "source_row_sha256": canonical_hash(row), "source_prompt_sha256": sha256(prompt),
            "source_response_sha256": sha256(source_response), "source_reasoning_sha256": sha256(source_reasoning),
            "source_system_context_preserved": bool(systems), "reasoning_extracted_from_leading_tags": bool(leading_reasoning),
            "objects_inferred": False, "truncation_applied": False,
            "dependency_edits": [{"field": field, **edit} for field, edits in (
                ("prompt_text", prompt_edits), ("target_response", response_edits),
                ("reference_html", html_edits), ("reasoning_content", reasoning_edits)) for edit in edits],
        },
    }
    task["messages"] = build_training_messages(task)
    return task


def build_training_messages(task):
    """Canonical actor prompt followed by one complete assistant training target."""
    response = task.get("target_response")
    if not isinstance(response, str) or not response.strip():
        response = "```html\n" + _nonempty_text(task.get("reference_html"), "Target HTML") + "\n```"
    reasoning = task.get("reasoning_content", "")
    if not isinstance(reasoning, str):
        raise ValueError("Training reasoning must be text.")
    return build_messages(task) + [{"role": "assistant", "content": response, "reasoning_content": reasoning}]


def _flat_ids(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list) or any(isinstance(item, (list, tuple, dict)) for item in value):
        raise ValueError("Tokenizer must produce one flat token sequence.")
    return value


def _cpu_tokenizer_limit():
    """Bound the requested Rust pool before this fresh data worker first uses it.

    Rayon initializes its pool once per process. An already initialized pool
    cannot be resized by this function; the value is recorded as a request,
    never as a measured count of busy CPU threads.
    """
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    limit = max(1, min(8, available))
    prior = os.environ.get("RAYON_NUM_THREADS")
    if prior is not None:
        try:
            limit = max(1, min(limit, int(prior)))
        except (TypeError, ValueError):
            pass
    os.environ["RAYON_NUM_THREADS"] = str(limit)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    return {"available_cpu_count": available, "requested_rayon_threads": limit,
            "tokenizers_parallelism_setting": os.environ["TOKENIZERS_PARALLELISM"],
            "gpu_execution_performed": False}


def _length_counter(tokenizer):
    """Use an isolated Rust tokenizer for lengths without Python token-ID lists.

    The clone retains the exact vocabulary, added tokens, normalizer and
    pretokenizer. It disables padding/truncation only on that clone. The first
    bounded batch is checked against the public tokenizer.encode() contract;
    any disagreement is a hard error, never a silent approximation.
    """
    if not getattr(tokenizer, "is_fast", False):
        return None
    try:
        from tokenizers import Tokenizer as RustTokenizer
    except ImportError:
        return None
    original = getattr(tokenizer, "backend_tokenizer", None)
    if not isinstance(original, RustTokenizer):
        return None
    public_copy = deepcopy(tokenizer)
    clone = public_copy.backend_tokenizer
    if clone is original:
        raise RuntimeError("Fast tokenizer copy did not isolate its mutable backend settings.")
    clone.no_truncation()
    clone.no_padding()
    if hasattr(original, "encode_special_tokens"):
        clone.encode_special_tokens = original.encode_special_tokens
    checked = False

    def count(texts):
        nonlocal checked
        encoded = clone.encode_batch(texts, add_special_tokens=False)
        if len(encoded) != len(texts):
            raise ValueError("Fast tokenizer changed the bounded batch row count.")
        lengths = [len(item) for item in encoded]
        if not checked:
            expected = [len(_flat_ids(public_copy.encode(text, add_special_tokens=False,
                                                       truncation=False, padding=False))) for text in texts]
            if lengths != expected:
                raise ValueError("Fast batch lengths differ from the public tokenizer encoding contract.")
            checked = True
        return lengths
    return count


class _PreparationProgress:
    """Accurate CPU-stage progress; no repeated stale dataset progress bars."""
    def __init__(self, stage, total=None):
        self.stage, self.total = stage, total
        self.started = self.last = time.monotonic()
        self.completed = 0
        suffix = "" if total is None else " (" + str(total) + " rows)"
        print("[data] " + stage + ": starting" + suffix + "; CPU/I/O work", flush=True)

    def update(self, completed, *, force=False):
        self.completed = completed
        now = time.monotonic()
        if not force and now - self.last < 5:
            return
        seconds = max(0., now - self.started)
        count = str(completed) + ("/" + str(self.total) if self.total is not None else "")
        detail = f"{seconds:.1f}s elapsed"
        if completed and seconds:
            rate = completed / seconds
            detail += f"; {rate:.1f} rows/s"
            if self.total is not None:
                detail += f"; estimated {max(0, self.total-completed)/rate:.1f}s remaining"
        print("[data] " + self.stage + ": " + count + "; " + detail, flush=True)
        self.last = now

    def finish(self, completed=None):
        self.update(self.completed if completed is None else completed, force=True)
        return {"stage": self.stage, "seconds": max(0., time.monotonic()-self.started),
                "completed_rows": self.completed, "total_rows": self.total,
                "gpu_execution_performed": False}


def measure_task_lengths(tasks, tokenizer, max_seq_length=CONTEXT_LIMIT, *, batch_size=8,
                         progress=None, cpu_runtime=None):
    """Measure full reasoning+response; quarantine above cap rather than truncate."""
    if max_seq_length != CONTEXT_LIMIT:
        raise ValueError("This experiment retains the explicit 262144-token context ceiling.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 16:
        raise ValueError("Token-length batches must contain 1 through 16 complete examples.")
    cpu_runtime = _cpu_tokenizer_limit() if cpu_runtime is None else cpu_runtime
    count_batch = _length_counter(tokenizer)
    accepted, rejected = [], []
    started = time.monotonic()
    for offset in range(0, len(tasks), batch_size):
        chunk = tasks[offset:offset+batch_size]
        texts = []
        for task in chunk:
            messages = build_training_messages(task)
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=True)
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            if not isinstance(full, str) or not isinstance(prompt, str):
                raise ValueError("Tokenizer chat serialization did not return text.")
            if task.get("reasoning_content", "").strip() and task["reasoning_content"].strip() not in full:
                raise ValueError("Active chat template omitted the source reasoning trace.")
            if task["target_response"].strip() not in full:
                raise ValueError("Active chat template omitted the complete source response.")
            texts.extend((full, prompt))
        counts = count_batch(texts) if count_batch is not None else [
            len(_flat_ids(tokenizer.encode(text, add_special_tokens=False))) for text in texts]
        for position, task in enumerate(chunk):
            total, prompt_count = counts[2*position:2*position+2]
            task.update(sequence_tokens=total, prompt_tokens=prompt_count,
                        completion_tokens=max(0, total-prompt_count), length_band=length_band(total))
            task["length_admission"] = {"accepted": total <= max_seq_length, "sequence_tokens": total,
                "max_seq_length": max_seq_length, "reason": "complete_sequence_within_context" if total<=max_seq_length else "complete_sequence_exceeds_context",
                "truncation_applied": False}
            (accepted if total<=max_seq_length else rejected).append(task)
        if progress is not None:
            progress(offset+len(chunk))
    values = sorted(t["sequence_tokens"] for t in tasks)
    stats = {"count": len(values), "minimum": min(values) if values else None, "maximum": max(values) if values else None,
             "median": statistics.median(values) if values else None,
             "p95": values[min(len(values)-1, math.ceil(.95*len(values))-1)] if values else None,
             "total": sum(values), "context_limit": max_seq_length, "truncation_applied": False,
             "includes_original_reasoning_and_response": True, "above_context": len(rejected),
             "measurement": {"backend": "isolated_rust_encoding_lengths" if count_batch is not None else "public_tokenizer_encode",
                "complete_examples_per_batch": batch_size, "elapsed_seconds": max(0., time.monotonic()-started),
                "first_batch_public_encode_length_parity": bool(count_batch is not None and tasks),
                "token_id_lists_exported_for_remaining_fast_batches": False if count_batch is not None else True,
                "cpu_runtime": cpu_runtime}}
    return accepted, rejected, stats


def length_band(tokens):
    if tokens is None:
        return "unmeasured"
    for maximum, label in ((8192,"<=8K"),(16384,"8K-16K"),(32768,"16K-32K"),(65536,"32K-64K"),(131072,"64K-128K"),(262144,"128K-262K")):
        if tokens <= maximum:
            return label
    return ">262K"


def _source_partition(split):
    return "train" if split == "train" else "validation" if split == "validation" else "unsupported"


def group_duplicates_before_split(tasks, previous_holdout_ids=PREVIOUS_HOLDOUT_IDS):
    """Transitive identical-prompt OR identical-HTML components, before judgments.

    Cross-official-split components are entirely quarantined, not reassigned.
    Previously tested synthetic holdouts are excluded from new training/evaluation.
    """
    parent = list(range(len(tasks)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen_prompt, seen_html, seen_id = {}, {}, {}
    for i, task in enumerate(tasks):
        for table, key in ((seen_prompt,task["prompt_sha256"]),(seen_html,task["reference_sha256"]),(seen_id,task["source_id"])):
            if key in table:union(i,table[key])
            else:table[key]=i
    groups=defaultdict(list)
    for i in range(len(tasks)):groups[find(i)].append(i)
    representatives,audit,quarantine=[],[],[]
    for indices in groups.values():
        members=[tasks[i] for i in indices]
        member_keys=sorted((t["source_split"],t["source_id"],t["task_id"],t["source_index"]) for t in members)
        component_id="component_v5_"+canonical_hash(member_keys)[:20]
        partitions={_source_partition(t["source_split"]) for t in members}
        if len(partitions)>1:
            reason="cross_official_split_duplicate"
        elif "unsupported" in partitions:
            reason="unsupported_official_split"
        elif any(t["task_id"] in previous_holdout_ids for t in members):
            reason="previously_evaluated_synthetic_holdout"
        elif any(t.get("length_admission",{}).get("accepted") is False for t in members):
            reason="complete_sequence_exceeds_context"
        else:
            reason=None
        selected=min(members,key=lambda t:(t["source_index"],t["source_id"],t["task_id"]))
        for task in members:
            task.update(component_id=component_id,component_size=len(members),
                        duplicate_representative=task is selected,component_partition=next(iter(partitions)) if len(partitions)==1 else "quarantine",
                        is_training_eligible=False)
            if reason or task is not selected:
                task.update(partition="quarantine",quarantine_reason=reason or "duplicate_nonrepresentative")
                quarantine.append({"source_id":task["source_id"],"task_id":task["task_id"],"component_id":component_id,
                    "source_split":task["source_split"],"reason":task["quarantine_reason"]})
        if not reason:
            representatives.append(selected)
        audit.append({"component_id":component_id,"member_keys":member_keys,"official_partitions":sorted(partitions),
                      "selected_task_id":selected["task_id"] if not reason else None,"quarantine_reason":reason})
    return representatives,audit,quarantine


def stratification(task):
    return {"domain":task["domain"],"complexity_band":task["complexity_band"],
            "voxel":str(bool(task["voxel"])),"length_band":task.get("length_band",length_band(task.get("sequence_tokens")))}


def select_balanced_panel(tasks, count, seed=3407):
    """Deterministic marginal coverage, independent of quality scores or outcomes."""
    if isinstance(count,bool) or not isinstance(count,int) or count<1:
        raise ValueError("Panel count must be a positive integer.")
    if len(tasks)<count:
        raise ValueError(f"Only {len(tasks)} eligible tasks for a fixed panel of {count}; refusing outcome-dependent replacement.")
    pool=list(tasks); selected=[]; seen=defaultdict(Counter)
    weights={"domain":1.,"complexity_band":1.,"voxel":.5,"length_band":.75}
    def priority(task):
        strata=stratification(task)
        gain=sum(weights[k]/(1+seen[k][v]) for k,v in strata.items())
        return (-gain,sha256(str(seed)+"|"+task["component_id"]),task["task_id"])
    for _ in range(count):
        task=min(pool,key=priority);pool.remove(task);selected.append(task)
        for key,value in stratification(task).items():seen[key][value]+=1
    return selected


def stratified_order(tasks, seed=3407):
    """Round-robin complete joint strata; coverage, not easy-to-hard difficulty."""
    buckets=defaultdict(list)
    for task in tasks:
        key=tuple(stratification(task).items());buckets[key].append(task)
    keys=sorted(buckets,key=lambda key:sha256(str(seed)+repr(key)))
    for key in keys:buckets[key].sort(key=lambda t:sha256(str(seed)+t["component_id"]))
    output=[];round_index=0
    while True:
        added=False
        for key in keys:
            if round_index<len(buckets[key]):output.append(buckets[key][round_index]);added=True
        if not added:return output
        round_index+=1


def partition_and_preregister(tasks, cfg):
    reps,components,quarantine=group_duplicates_before_split(tasks)
    seed=int(_cfg(cfg,"seed",3407));ratio=float(_cfg(cfg,"validation_test_fraction",.5))
    if not 0<ratio<1:raise ValueError("validation_test_fraction must be strictly between zero and one.")
    pools={"train":[],"dev":[],"test":[]}
    for task in reps:
        if task["source_split"]=="train":partition="train"
        else:
            fraction=int(sha256(f"v5-validation-partition|{seed}|{task['component_id']}")[:16],16)/2**64
            partition="test" if fraction<ratio else "dev"
        task.update(partition=partition,is_training_eligible=partition=="train")
        pools[partition].append(task)
    for name in pools:pools[name]=stratified_order(pools[name],seed)
    panels={"dev":select_balanced_panel(pools["dev"],int(_cfg(cfg,"dev_panel_size",12)),seed),
            "test":select_balanced_panel(pools["test"],int(_cfg(cfg,"test_panel_size",16)),seed+1)}
    for name,items in panels.items():
        for task in items:task["preregistered_panel"]=name
    panel_manifest={"schema":"rl43d-fixed-panels-v5.0","seed":seed,"selection_before_quality_judgments":True,
        "validation_test_fraction":ratio,"official_train_never_used_for_new_dev_or_test":True,
        "tasks":{name:[{"source_id":t["source_id"],"task_id":t["task_id"],"component_id":t["component_id"],
                        "prompt_sha256":t["prompt_sha256"],"reference_sha256":t["reference_sha256"],"strata":stratification(t)} for t in items]
                 for name,items in panels.items()},
        "selection_rule":"Deterministic marginal domain/complexity/style/length coverage; never consult judge scores or model outcomes.",
        "replacement_rule":"No outcome-dependent substitutions; failures and unknowns remain in the registered denominator."}
    panel_manifest["panel_sha256"]=canonical_hash(panel_manifest)
    assert_disjoint(pools)
    return {"pools":pools,"panels":panels,"components":components,"quarantine":quarantine,"panel_manifest":panel_manifest}


def assert_disjoint(pools):
    for key in ("component_id","prompt_sha256","reference_sha256"):
        seen={}
        for partition,tasks in pools.items():
            for task in tasks:
                if key in task and task[key] in seen and seen[task[key]]!=partition:
                    raise AssertionError("Cross-split leakage by "+key)
                seen[task[key]]=partition
                if partition=="train" and task["source_split"]!="train":raise AssertionError("Official validation entered training.")
                if partition in {"dev","test"} and task["source_split"]!="validation":raise AssertionError("New evaluation panel did not come from official validation.")


def quality_payload(score):
    """Validate the external judge's five-axis schema; invalid results stay unknown."""
    if not isinstance(score,dict) or score.get("valid") is False:
        raise ValueError("No valid external judge score.")
    payload=score
    for key in ("rubric","parsed","payload","judgment"):
        if isinstance(score.get(key),dict) and "axes" in score[key]:payload=score[key];break
    if not QUALITY_KEYS <= set(payload):raise ValueError("Judge score is missing required schema fields.")
    if set(payload["axes"])!=set(QUALITY_AXES):raise ValueError("Judge axes must match the exact five-axis rubric.")
    def number(value,lo,hi,label):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(label+" is not a finite in-range number.")
        return float(value)
    axes={key:number(payload["axes"][key],0,10,key) for key in QUALITY_AXES}
    confidence=number(payload["confidence"],0,1,"confidence")
    defects=payload["severe_defects"]
    if not isinstance(defects,list) or any(not isinstance(x,str) or not x.strip() for x in defects):
        raise ValueError("severe_defects must be a list of nonempty strings.")
    for key in ("visible_evidence","temporal_observation"):
        if not isinstance(payload[key],str) or not payload[key].strip():raise ValueError(key+" must contain explicit evidence or an explicit limitation.")
    return {"axes":axes,"quality_100":sum(axes.values())/len(axes)*10,"confidence":confidence,
            "severe_defects":list(defects),"visible_evidence":payload["visible_evidence"],"temporal_observation":payload["temporal_observation"]}


def quality_thresholds(cfg):
    values={
        "quality_100":float(_cfg(cfg,"minimum_data_quality",70,aliases=("quality_threshold","minimum_quality_100"))),
        "prompt_adherence":float(_cfg(cfg,"minimum_data_adherence",7,aliases=("adherence_threshold","minimum_prompt_adherence"))),
        "confidence":float(_cfg(cfg,"minimum_judge_confidence",.6,aliases=("confidence_threshold",))),
    }
    if not all(math.isfinite(v) for v in values.values()) or not 0<=values["quality_100"]<=100 or not 0<=values["prompt_adherence"]<=10 or not 0<=values["confidence"]<=1:
        raise ValueError("Invalid fixed data-quality thresholds.")
    return values


def assess_quality(score,cfg):
    """Score-only triage. This is not fresh-render admission."""
    thresholds=quality_thresholds(cfg)
    try:parsed=quality_payload(score)
    except (ValueError,TypeError,KeyError) as exc:
        return {"accepted":False,"status":"unknown","reason":"invalid_or_missing_judgment","detail":str(exc),"quality_100":None,"thresholds":thresholds}
    reasons=[]
    if parsed["quality_100"]<thresholds["quality_100"]:reasons.append("quality_below_threshold")
    if parsed["axes"]["prompt_adherence"]<thresholds["prompt_adherence"]:reasons.append("adherence_below_threshold")
    if parsed["confidence"]<thresholds["confidence"]:reasons.append("judge_confidence_below_threshold")
    if parsed["severe_defects"]:reasons.append("severe_defects_observed")
    return {"accepted":not reasons,"status":"accepted" if not reasons else "rejected","reason":"quality_thresholds_passed" if not reasons else reasons[0],
            "reasons":reasons,"quality_100":parsed["quality_100"],"score":parsed,"thresholds":thresholds,
            "complexity_changes_threshold":False,"fresh_render_verified":False}


def accept_quality(score,render,cfg):
    """Require both a valid quality judgment and a fresh successful execution."""
    decision=assess_quality(score,cfg)
    if hasattr(render,"to_dict"):render=render.to_dict()
    if not isinstance(render,dict) or render.get("success") is not True or render.get("status")!="ok":
        status="rejected" if isinstance(render,dict) and render.get("status")=="program_error" else "unknown"
        decision.update(accepted=False,status=status,reason="observed_program_error" if status=="rejected" else "fresh_render_not_verified",
                        render_status=render.get("status") if isinstance(render,dict) else None,
                        render_reason=render.get("reason") if isinstance(render,dict) else None,fresh_render_verified=False)
        return decision
    decision["fresh_render_verified"]=True
    return decision


def accept_repair(original_task,proposal,new_score,new_render,cfg,*,old_score=None,teacher_identity=None):
    """Train-only teacher proposal gate; never retain stale reasoning for new HTML."""
    if original_task.get("partition")!="train" or original_task.get("source_split")!="train" or not original_task.get("is_training_eligible"):
        return {"accepted":False,"status":"rejected","reason":"teacher_repair_is_train_only","task":None}
    decision=accept_quality(new_score,new_render,cfg)
    if not decision["accepted"]:return {**decision,"task":None}
    text=proposal if isinstance(proposal,str) else next((proposal[k] for k in ("raw_response","target_response","response","html_code","reference_html","html") if isinstance(proposal.get(k),str)),None) if isinstance(proposal,dict) else None
    html=extract_complete_html(text or "")
    if not html:return {**decision,"accepted":False,"status":"rejected","reason":"repair_missing_complete_html","task":None}
    if html==original_task["reference_html"]:
        return {**decision,"accepted":False,"status":"rejected","reason":"repair_did_not_change_target","task":None}
    try:old=quality_payload(old_score)
    except (ValueError,TypeError,KeyError):old=None
    margin=float(_cfg(cfg,"repair_minimum_improvement",5,aliases=("repair_quality_margin",)))
    if not math.isfinite(margin) or margin<0:raise ValueError("Repair improvement margin must be finite and nonnegative.")
    if old is not None:
        if decision["quality_100"] < old["quality_100"]+margin:
            return {**decision,"accepted":False,"status":"rejected","reason":"repair_quality_margin_not_met","task":None}
        if decision["score"]["axes"]["prompt_adherence"] < old["axes"]["prompt_adherence"]:
            return {**decision,"accepted":False,"status":"rejected","reason":"repair_adherence_regressed","task":None}
    target=deepcopy(original_task)
    old_id=target["task_id"]
    target.update(task_id=old_id+"_repair_"+sha256(html)[:12],reference_html=html,reference_sha256=sha256(html),
                  target_response="```html\n"+html+"\n```",reasoning_content="",reasoning_kind="answer_only_repair_no_inherited_trace",
                  target_kind="teacher_improved_complete_target",synthetic_reasoning=False,
                  sequence_tokens=None,prompt_tokens=None,completion_tokens=None,length_band="unmeasured")
    target["target_response_sha256"]=sha256(target["target_response"]);target["reasoning_sha256"]=sha256("")
    target.pop("length_admission",None)
    target["source_preview_path"]=target.get("preview_path")
    target["source_preview_sha256"]=target.get("preview_sha256")
    target["source_preview_provenance"]=target.get("preview_provenance")
    rendered=new_render.to_dict() if hasattr(new_render,"to_dict") else new_render
    target["preview_path"]=(rendered.get("frame_paths") or [None])[0]
    preview=Path(target["preview_path"]) if target["preview_path"] else None
    target["preview_sha256"]=sha256(preview.read_bytes()) if preview and preview.is_file() else None
    target["preview_kind"]="fresh_render_of_accepted_teacher_revision"
    target["preview_provenance"]={"kind":target["preview_kind"],"path":target["preview_path"],
                                  "sha256":target["preview_sha256"],"fresh_execution_verified":True}
    target["repair_lineage"]={"original_task_id":old_id,"original_reference_sha256":original_task["reference_sha256"],
        "new_reference_sha256":target["reference_sha256"],"teacher_identity":teacher_identity,
        "source_split":original_task["source_split"],"component_id":original_task["component_id"],
        "original_reasoning_preserved_for_audit_only":True,"old_reasoning_reused_for_supervision":False,
        "old_valid_quality_100":old["quality_100"] if old else None,"new_quality_100":decision["quality_100"],
        "quality_delta":decision["quality_100"]-old["quality_100"] if old else None,"required_margin_if_old_valid":margin,
        "new_render":rendered,"acceptance":decision,"requires_retokenization_before_training":True}
    target["messages"]=build_training_messages(target)
    return {**decision,"reason":"teacher_revision_verified_and_accepted","task":target}


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]","_",str(value))[:120]


def _save_preview(image,root,source_id,split):
    from PIL import Image
    exact_bytes=True
    if isinstance(image,dict):
        if image.get("bytes") is not None:raw=bytes(image["bytes"])
        elif image.get("path"):raw=Path(image["path"]).read_bytes()
        else:raise ValueError("Preview image has no bytes/path.")
    elif hasattr(image,"save"):
        handle=io.BytesIO();image.save(handle,format="PNG");raw=handle.getvalue();exact_bytes=False
    else:raise ValueError("Unsupported preview image representation.")
    with Image.open(io.BytesIO(raw)) as opened:
        width,height=opened.size;fmt=(opened.format or "PNG").upper();opened.verify()
    extension={"JPEG":"jpg","PNG":"png","WEBP":"webp"}.get(fmt,"img")
    digest=sha256(raw);path=Path(root)/_safe_name(split)/(_safe_name(source_id)+"_"+digest[:16]+"."+extension)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(raw)
    if path.stat().st_size!=len(raw) or sha256(path.read_bytes())!=digest:raise RuntimeError("Preview byte verification failed.")
    return {"path":str(path),"sha256":digest,"bytes":len(raw),"width":width,"height":height,"format":fmt,
            "original_encoded_bytes_preserved":exact_bytes,"kind":"published_historical_single_frame","fresh_execution_verified":False}


def load_source_dataset(cfg,output,*,dataset_loader=None,tokenizer=None):
    """Download, preserve, measure, deduplicate and preregister all source rows.

    Returns `tasks`/`all_tasks` for full-dataset preview scoring (including audit
    quarantines), `pools` for legal split membership, fixed `panels`, and aliases
    `train`, `dev`, `test` (the latter two are fixed panels). No quality score is
    consulted here. Use `is_training_eligible` and later accept_quality before SFT.
    """
    dataset_id=_cfg(cfg,"dataset_id",DATASET_ID)
    revision=_cfg(cfg,"dataset_revision",DATASET_REVISION)
    if dataset_id!=DATASET_ID or revision!=DATASET_REVISION:
        raise ValueError("This source contract is pinned to the verified 4146-scene dataset revision.")
    root=Path(output)/"data";root.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();timings=[]
    # This worker is a fresh process. Configure the bounded Rust pool before
    # loading/tokenizing data; GPU work starts in the subsequent judge worker.
    cpu_runtime=_cpu_tokenizer_limit()
    if dataset_loader is None:
        from datasets import load_dataset
        dataset_loader=load_dataset
    stage=_PreparationProgress("load pinned source rows")
    data=dataset_loader(dataset_id,"default",revision=revision)
    source_total=sum(len(rows) for rows in data.values())
    timings.append(stage.finish(source_total))
    stage=_PreparationProgress("load pinned published previews")
    previews=dataset_loader(dataset_id,"previews",revision=revision)
    preview_total=sum(len(rows) for rows in previews.values())
    timings.append(stage.finish(preview_total))
    preview_index={};preview_failures=[]
    stage=_PreparationProgress("verify and preserve original preview bytes",preview_total)
    preview_done=0
    for split,rows in previews.items():
        try:
            from datasets import Image as DatasetImage
            if hasattr(rows,"cast_column"):rows=rows.cast_column("image",DatasetImage(decode=False))
        except ImportError:pass
        for index,row in enumerate(rows):
            key=str(split)+":"+str(row.get("id"))
            if key in preview_index:raise ValueError("Duplicate preview source key: "+key)
            try:
                evidence=_save_preview(row.get("image"),root/"previews",row["id"],split)
                preview_index[key]={"source_id":row["id"],"source_split":split,"source_index":index,**evidence}
            except Exception as exc:
                preview_failures.append({"source_key":key,"reason":type(exc).__name__+": "+str(exc)})
            preview_done+=1;stage.update(preview_done)
    timings.append(stage.finish(preview_done))
    write_json(root/"preview_index.json",preview_index)
    tasks=[];normalization_failures=[];source_rows=[]
    stage=_PreparationProgress("preserve and normalize complete source conversations",source_total)
    for split,rows in data.items():
        for index,row in enumerate(rows):
            row=dict(row);source_id=row.get("id",f"row_{index}")
            source_path=root/"source_rows"/_safe_name(split)/(_safe_name(source_id)+".json")
            if source_path.exists():
                prior=json.loads(source_path.read_text())
                if prior!=row:raise ValueError("Conflicting raw rows share source file identity: "+str(source_id))
            write_json(source_path,row)
            source_rows.append({"source_id":source_id,"source_split":split,"source_index":index,"path":str(source_path),"sha256":canonical_hash(row)})
            try:
                task=normalize_preserving_source(row,split,index)
                task["source_row_path"]=str(source_path)
                preview=preview_index.get(str(split)+":"+source_id)
                task.update(preview_path=preview["path"] if preview else None,preview_sha256=preview["sha256"] if preview else None,
                            preview_kind="published_historical_single_frame",preview_provenance=preview,
                            preview_status="available" if preview else "unknown_missing_or_invalid_preview")
                tasks.append(task)
            except Exception as exc:
                normalization_failures.append({"source_id":source_id,"source_split":split,"source_index":index,
                    "source_row_path":str(source_path),"reason":type(exc).__name__+": "+str(exc)})
            stage.update(len(source_rows))
    timings.append(stage.finish(len(source_rows)))
    if tokenizer is None:
        stage=_PreparationProgress("load pinned learner tokenizer")
        from transformers import AutoTokenizer
        model_id=_cfg(cfg,"student_model_id",STUDENT_ID,aliases=("model_id",))
        model_revision=_cfg(cfg,"student_revision",STUDENT_REVISION,aliases=("model_revision",))
        tokenizer=AutoTokenizer.from_pretrained(model_id,revision=model_revision,trust_remote_code=False)
        timings.append(stage.finish(1))
    stage=_PreparationProgress("measure full reasoning and code token lengths",len(tasks))
    _,too_long,lengths=measure_task_lengths(tasks,tokenizer,int(_cfg(cfg,"max_seq_length",CONTEXT_LIMIT)),
        batch_size=_cfg(cfg,"preparation_token_batch_size",8),progress=stage.update,cpu_runtime=cpu_runtime)
    timings.append(stage.finish(len(tasks)))
    stage=_PreparationProgress("deduplicate and preregister fixed evaluation panels",len(tasks))
    partitioned=partition_and_preregister(tasks,cfg)
    timings.append(stage.finish(len(tasks)))
    stage=_PreparationProgress("write complete source evidence and manifests",len(tasks))
    write_json(root/"source_rows_index.json",source_rows)
    write_json(root/"duplicate_components.json",partitioned["components"])
    write_json(root/"quarantine.json",partitioned["quarantine"])
    write_json(root/"fixed_panels.json",partitioned["panel_manifest"])
    write_json(root/"tasks.json",tasks)
    def coverage(items):
        result={key:dict(Counter(stratification(t)[key] for t in items)) for key in ("domain","complexity_band","voxel","length_band")}
        result["level"]=dict(Counter(str(t["level"]) for t in items));return result
    timings.append(stage.finish(len(tasks)))
    manifest={"schema":DATA_VERSION,"dataset_id":dataset_id,"dataset_revision":revision,
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"source_counts":{str(k):len(v) for k,v in data.items()},
        "source_row_count":len(source_rows),"normalized_count":len(tasks),"all_normalized_rows_available_for_preview_scoring":True,
        "normalization_failures":normalization_failures,"preview_failures":preview_failures,"previews_available":len(preview_index),
        "lengths":lengths,"no_short_answer_cutoff":True,"truncation_applied":False,"above_context_count":len(too_long),
        "pools":{key:len(value) for key,value in partitioned["pools"].items()},
        "panels":{key:len(value) for key,value in partitioned["panels"].items()},
        "panel_sha256":partitioned["panel_manifest"]["panel_sha256"],"quarantine_counts":dict(Counter(q["reason"] for q in partitioned["quarantine"])),
        "coverage":{key:coverage(value) for key,value in partitioned["pools"].items()},
        "quality_selection_occurred":False,"complexity_is_empirical_difficulty":False,
        "reasoning_policy":"Preserve full original teacher reasoning and complete response. Changed teacher revisions never inherit old reasoning.",
        "preview_policy":"Single published image supports quality triage; fresh rendering is separately required for accepted training examples.",
        "preparation_runtime":{"elapsed_seconds_before_manifest":max(0.,time.monotonic()-started),
            "stages":timings,"cpu_runtime":cpu_runtime,"gpu_execution_performed":False,
            "interpretation":"Measured CPU/I/O preparation only. Campaign archive creation, upload and remote verification occur after this loader returns."},
        "paths":{"tasks":str(root/"tasks.json"),"source_rows_index":str(root/"source_rows_index.json"),
                 "preview_index":str(root/"preview_index.json"),"fixed_panels":str(root/"fixed_panels.json")}}
    write_json(root/"source_manifest.json",manifest)
    print(f"[data] CPU preparation complete in {time.monotonic()-started:.1f}s; "
          "ready for campaign archive upload and verification. No model generation has occurred.",flush=True)
    return {"tasks":tasks,"all_tasks":tasks,"pools":partitioned["pools"],"splits":partitioned["pools"],
            "panels":partitioned["panels"],"train":partitioned["pools"]["train"],
            "dev":partitioned["panels"]["dev"],"test":partitioned["panels"]["test"],
            "quarantine":partitioned["quarantine"],"panel_manifest":partitioned["panel_manifest"],
            "manifest":manifest,"manifest_path":str(root/"source_manifest.json"),"preview_index":preview_index}
