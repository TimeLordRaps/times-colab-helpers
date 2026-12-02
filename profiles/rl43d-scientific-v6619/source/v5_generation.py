"""Shared task and generation contract for the complete RL43D V5 experiment.

Stdlib imports only until SceneGenerator initialization. Every generation
returns exact sampled token IDs and an explicit sampling profile. No global
model monkeypatches, invented reasoning traces, or text insertions are used.
"""
from __future__ import annotations
import hashlib
import importlib
import json
import math
import re
import time
from html.parser import HTMLParser
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace

GENERATION_CONTRACT_VERSION = "rl43d-v5.0"
THREE_MODULE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
SCENE_SYSTEM_PROMPT = (
    "You are an expert developer of interactive Three.js scenes. Fulfill the scene "
    "description, its objects, spatial relationships, materials, and requested interactions. "
    "Return one complete standalone HTML document in a single fenced html code block. "
    "Use Three.js as an ES module from " + THREE_MODULE_URL + ". "
    "Use only the Three.js core module. Do not import addons, examples/js or examples/jsm modules, or other libraries. "
    "Implement camera controls and requested interactions directly in the document. "
    "Do not claim that a scene has rendered or passed tests unless execution feedback establishes it."
)

def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def _config(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)

def build_scene_messages(task, *, history=None, feedback_turns=None, system_prompt=SCENE_SYSTEM_PROMPT):
    """Canonical prompt. Objects are provided by the task, never inferred here."""
    if history is not None and feedback_turns is not None:
        raise ValueError("Pass history or feedback_turns, not both.")
    if isinstance(task, str):
        prompt, objects = task, []
    elif isinstance(task, Mapping):
        prompt, objects = task.get("prompt_text", task.get("prompt", "")), task.get("expected_objects") or []
    else:
        raise TypeError("task must be a prompt string or task dictionary.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty task prompt is required.")
    if not isinstance(objects, (list, tuple)) or any(not isinstance(o, str) or not o.strip() for o in objects):
        raise ValueError("expected_objects must contain nonempty strings provided by the task.")
    content = prompt
    if objects:
        content += "\n\nRequired scene objects from the task specification:\n" + "\n".join("- " + item for item in objects)
    messages = [{"role": "system", "content": str(system_prompt)}, {"role": "user", "content": content}]
    for turn in history if history is not None else feedback_turns or []:
        if turn.get("role") not in ("assistant", "user") or not isinstance(turn.get("content"), str):
            raise ValueError("Repair history must contain actual text assistant/user turns.")
        messages.append({"role": turn["role"], "content": turn["content"]})
    if messages[-1]["role"] != "user":
        raise ValueError("Generation messages must end with a user task or feedback turn.")
    return messages

build_messages = build_scene_messages

def encode_scene_prompt(tokenizer, messages, *, enable_thinking=False):
    """Serialize once, without added special tokens or silent truncation."""
    if not isinstance(enable_thinking, bool):
        raise TypeError("V2 requires enable_thinking to be explicit True or False.")
    options = dict(tokenize=False, enable_thinking=enable_thinking)
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **options)
    without = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options)
    if not isinstance(text, str) or not isinstance(without, str):
        raise TypeError("apply_chat_template(tokenize=False) must return text.")
    if text.startswith(without):
        prefix = text[len(without):]
    else:
        marker = "<|im_start|>assistant\n"
        if marker not in text:
            raise ValueError("Cannot isolate the assistant prefix from the active template.")
        prefix = text.rsplit(marker, 1)[1]
    open_thinking = prefix.rfind("<think>") > prefix.rfind("</think>")
    if not enable_thinking and open_thinking:
        raise ValueError("The template ignored enable_thinking=False and opened reasoning.")
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids.tolist() if hasattr(ids, "tolist") else ids
    if not isinstance(ids, list) or any(isinstance(token, (list, tuple)) for token in ids):
        raise TypeError("tokenizer.encode must produce one flat token-ID list.")
    ids = [int(token) for token in ids]
    return {
        "prompt_text": text, "prompt_ids": ids, "assistant_prefix": prefix,
        "inherited_thinking_open": open_thinking, "enable_thinking": enable_thinking,
        "prompt_ids_sha256": _hash(ids), "messages_sha256": _hash(messages),
        "chat_template_sha256": _hash(str(getattr(tokenizer, "chat_template", "unavailable"))),
    }

@dataclass(frozen=True)
class SamplingProfile:
    name: str = "direct"
    temperature: float = 0.78
    top_p: float = 0.95
    top_k: int = 25
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    adaptive: bool = False
    switch_interval: int = 64
    entropy_threshold: float = 3.2
    repetition_threshold: float = 0.30
    repetition_window: int = 128

    def __post_init__(self):
        if not self.name or not math.isfinite(float(self.temperature)) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")
        if not 0 < self.top_p <= 1 or not 0 <= self.min_p < 1:
            raise ValueError("Require 0 < top_p <= 1 and 0 <= min_p < 1.")
        if isinstance(self.top_k, bool) or int(self.top_k) != self.top_k or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer.")
        if self.repetition_penalty < 1 or not math.isfinite(float(self.repetition_penalty)):
            raise ValueError("repetition_penalty must be finite and at least 1.")
        if self.switch_interval < 1 or self.repetition_window < 4:
            raise ValueError("Require switch_interval >= 1 and repetition_window >= 4.")
        if self.adaptive and (self.top_p != 1.0 or self.top_k != 0):
            raise ValueError("Adaptive V2 owns temperature/min-P/repetition transforms: top_p must be 1 and top_k 0.")
        if not self.adaptive and self.min_p != 0:
            raise ValueError("Nonadaptive profiles use temperature/top-p/top-k; min_p must be 0.")

    def to_dict(self): return asdict(self)
    def asdict(self): return asdict(self)
    @property
    def sha256(self): return _hash(self.to_dict())
    @property
    def rl_eligible(self):
        return (not self.adaptive and self.temperature == 1.0 and self.top_p == 1.0
                and self.top_k == 0 and self.min_p == 0 and self.repetition_penalty == 1.0)

DIRECT_PROFILE = SamplingProfile()
RL_PROFILE = SamplingProfile(name="rl_full_softmax", temperature=1.0, top_p=1.0, top_k=0)
TTC_PROFILE = SamplingProfile(name="ttc_adaptive_temperature_minp_repetition", temperature=0.82,
                              top_p=1.0, top_k=0, min_p=0.02, repetition_penalty=1.02, adaptive=True)
ADAPTIVE_PROFILE = TTC_PROFILE

def make_diversity_profile(index):
    grid = ((0.72, 0.90), (0.85, 0.95), (1.0, 0.98))
    temperature, top_p = grid[int(index) % len(grid)]
    return SamplingProfile(name=f"diversity_{int(index)%len(grid)}", temperature=temperature, top_p=top_p, top_k=0)

class _SceneDocumentParser(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.text, self.offsets = text, [0]
        self.offsets.extend(match.end() for match in re.finditer("\n", text))
        self.starts, self.ends, self.doctypes = [], [], []
    def _offset(self):
        line, col = self.getpos()
        return self.offsets[line-1]+col
    def handle_decl(self, decl):
        if decl.lower().startswith("doctype html"): self.doctypes.append(self._offset())
    def handle_starttag(self, tag, attrs):
        if tag.lower() == "html": self.starts.append(self._offset())
    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "html": self.starts.extend([self._offset(), self._offset()])
    def handle_endtag(self, tag):
        if tag.lower() == "html":
            start = self._offset()
            match = re.match(r"</html\s*>", self.text[start:], re.IGNORECASE)
            if match: self.ends.append(start+match.end())

def extract_complete_html(response):
    """Return exactly one supplied document or ''; preserve script string bytes."""
    if not isinstance(response, str): return ""
    parser = _SceneDocumentParser(response)
    try:
        parser.feed(response)
        parser.close()
    except Exception:
        return ""
    if len(parser.starts) != 1 or len(parser.ends) != 1 or parser.ends[0] <= parser.starts[0]:
        return ""
    start, end = parser.starts[0], parser.ends[0]
    preceding = [index for index in parser.doctypes if index < start]
    if preceding:
        begin = preceding[-1]
        close = response.find(">", begin)+1
        if close and not response[close:start].strip(): start = begin
    return response[start:end].strip()

def _duplicate_fourgram_fraction(ids):
    grams = [tuple(ids[i:i+4]) for i in range(max(0, len(ids)-3))]
    return (len(grams)-len(set(grams))) / len(grams) if grams else 0.0

def choose_adaptive_state(profile, entropy, duplicate_fraction):
    """Transparent heuristic; token entropy is not calibrated task success."""
    if duplicate_fraction >= profile.repetition_threshold:
        return dict(state="repetition_control", temperature=profile.temperature*1.08,
                    min_p=profile.min_p*0.5, repetition_penalty=max(1.15, profile.repetition_penalty))
    if entropy >= profile.entropy_threshold:
        return dict(state="uncertainty_cooling", temperature=profile.temperature*0.82,
                    min_p=min(0.08, profile.min_p*2), repetition_penalty=profile.repetition_penalty)
    return dict(state="balanced", temperature=profile.temperature, min_p=profile.min_p,
                repetition_penalty=profile.repetition_penalty)

class AdaptiveSamplingProcessor:
    """Actual temperature, repetition penalty, and min-P filtering.

    Routes on raw full-vocabulary entropy and repeated generated fourgrams.
    This heuristic does not implement DeepConf, MCTS, Mirostat, or a PRM.
    """
    def __init__(self, torch_module, profile, prompt_length):
        self.torch, self.profile, self.prompt_length = torch_module, profile, prompt_length
        self.current = choose_adaptive_state(profile, 0.0, 0.0)
        self.last_route = -profile.switch_interval
        self.trace, self.calls = [], 0

    def __call__(self, input_ids, scores):
        torch, profile = self.torch, self.profile
        if scores.shape[0] != 1:
            raise ValueError("Adaptive sampling supports one candidate at a time.")
        step = int(input_ids.shape[1]) - self.prompt_length
        self.calls += 1
        logits = scores.float().clone()
        recent = input_ids[0, max(self.prompt_length, input_ids.shape[1]-profile.repetition_window):]
        if step - self.last_route >= profile.switch_interval:
            logp = torch.log_softmax(logits, dim=-1)
            probabilities = torch.exp(logp)
            entropy = float(torch.where(probabilities > 0, -probabilities*logp, torch.zeros_like(logp)).sum().item())
            duplicate = _duplicate_fourgram_fraction([int(x) for x in recent.tolist()])
            self.current = choose_adaptive_state(profile, entropy, duplicate)
            self.trace.append(dict(token_offset=step, raw_token_entropy_nats=entropy,
                                   duplicate_fourgram_fraction=duplicate, **self.current))
            self.last_route = step
        penalty = self.current["repetition_penalty"]
        if recent.numel() and penalty != 1.0:
            ids = torch.unique(recent)
            selected = logits[0, ids]
            logits[0, ids] = torch.where(selected > 0, selected/penalty, selected*penalty)
        logits = logits / self.current["temperature"]
        min_p = self.current["min_p"]
        if min_p > 0:
            cutoff = logits.max(dim=-1, keepdim=True).values + math.log(min_p)
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        return logits

def _finite_limit(value):
    if isinstance(value, bool): return None
    try: number = int(value)
    except (TypeError, ValueError, OverflowError): return None
    return number if 0 < number < 1_000_000_000 else None

@contextmanager
def _isolated_torch_seed(torch, seed):
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(int(seed))
        yield

def _snapshot_runtime_state(model, tokenizer=None):
    """Capture known mode/cache flags changed by optimized generate wrappers."""
    modules = list(model.modules()) if callable(getattr(model, "modules", None)) else [model]
    attributes = []
    for module in modules:
        for name in ("training", "gradient_checkpointing", "_flag_for_generation", "_unsloth_training"):
            attributes.append((module, name, hasattr(module, name), getattr(module, name, None)))
    configs, seen = [], set()
    for module in modules:
        config = getattr(module, "config", None)
        for item in (config, getattr(config, "text_config", None)):
            if item is not None and id(item) not in seen:
                seen.add(id(item))
                configs.append((item, hasattr(item, "use_cache"), getattr(item, "use_cache", None)))
    tokenizers, seen = [], set()
    for item in [tokenizer]+[getattr(module, "_saved_temp_tokenizer", None) for module in modules]:
        if item is not None and id(item) not in seen and hasattr(item, "padding_side"):
            seen.add(id(item)); tokenizers.append((item, item.padding_side))
    return dict(attributes=attributes, configs=configs, tokenizers=tokenizers)

def _restore_runtime_state(state):
    for obj, name, existed, value in state["attributes"]:
        if existed: setattr(obj, name, value)
        elif hasattr(obj, name): delattr(obj, name)
    for obj, existed, value in state["configs"]:
        if existed: obj.use_cache = value
        elif hasattr(obj, "use_cache"): delattr(obj, "use_cache")
    for tokenizer, padding_side in state["tokenizers"]: tokenizer.padding_side = padding_side

def _adapter_state(model):
    modules = model.modules() if callable(getattr(model, "modules", None)) else [model]
    flags = [getattr(module, "disable_adapters") for module in modules if isinstance(getattr(module, "disable_adapters", None), bool)]
    if not flags: return {"status": "not_observable", "layers_observed": 0}
    return {"status": "all_disabled" if all(flags) else "all_enabled" if not any(flags) else "mixed",
            "layers_observed": len(flags), "disabled_layers": sum(flags)}

class SceneGenerator:
    """Shared API for SFT evaluation, TTC bootstrap, RL, and benchmarks.

    Config keys: max_seq_length=262144, max_new_tokens=16384,
    enable_thinking=False, chunk_size=0, max_generation_seconds=600,
    checkpoint_id, model_id. A zero chunk size uses one native generation call.
    Dependency overrides are provided for CPU-only regression tests.
    """
    def __init__(self, model, tokenizer, config, *, torch_module=None,
                 generation_config_class=None, logits_processor_list_class=None,
                 raw_generate=None, provenance_provider=None):
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.torch = torch_module or importlib.import_module("torch")
        if generation_config_class is None or logits_processor_list_class is None:
            transformers = importlib.import_module("transformers")
            generation_config_class = generation_config_class or transformers.GenerationConfig
            logits_processor_list_class = logits_processor_list_class or transformers.LogitsProcessorList
        self.generation_config_class = generation_config_class
        self.logits_processor_list_class = logits_processor_list_class
        self.raw_generate = raw_generate or model.generate
        self.provenance_provider = provenance_provider
        self.last_generation = None
        if getattr(self.raw_generate, "__name__", "") == "_ttc_mid_token_aware_generate":
            raise RuntimeError("The old Stage 3 generate wrapper is installed. Run V4 in a fresh runtime.")

    capture_runtime_state = staticmethod(_snapshot_runtime_state)
    restore_runtime_state = staticmethod(_restore_runtime_state)

    def _limits(self):
        cfg = getattr(self.model, "config", None)
        values = {
            "configured_cap": _config(self.config, "max_seq_length", 262144),
            "tokenizer_cap": getattr(self.tokenizer, "model_max_length", None),
            "model_cap": getattr(cfg, "max_position_embeddings", None),
            "model_text_cap": getattr(getattr(cfg, "text_config", None), "max_position_embeddings", None),
        }
        limits = {name: limit for name, value in values.items() if (limit := _finite_limit(value)) is not None}
        if not limits:
            raise ValueError("No finite context cap is available.")
        return min(limits.values()), limits

    def _special_ids(self):
        cfg = getattr(self.model, "generation_config", None)
        eos = getattr(cfg, "eos_token_id", None)
        if eos is None:
            eos = getattr(self.tokenizer, "eos_token_id", None)
        if eos is None:
            raise ValueError("An explicit EOS token ID is required.")
        eos_ids = [int(t) for t in eos] if isinstance(eos, (list, tuple)) else [int(eos)]
        if not eos_ids:
            raise ValueError("EOS token ID list is empty.")
        pad = getattr(self.tokenizer, "pad_token_id", None)
        return eos_ids, int(pad) if pad is not None else eos_ids[0]

    def _generation_config(self, profile, budget, eos_ids, pad_id, remaining_seconds):
        # Fresh explicit config clears inherited hidden suppression/forced-token
        # and sampling policies. This is essential for raw-softmax RL replay.
        return self.generation_config_class(
            max_new_tokens=budget, max_time=remaining_seconds, do_sample=True,
            temperature=1.0 if profile.adaptive else float(profile.temperature),
            top_p=1.0 if profile.adaptive else float(profile.top_p),
            top_k=0 if profile.adaptive else int(profile.top_k),
            min_p=None, typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
            repetition_penalty=1.0 if profile.adaptive else float(profile.repetition_penalty),
            no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0,
            bad_words_ids=None, force_words_ids=None, constraints=None,
            suppress_tokens=None, begin_suppress_tokens=None, sequence_bias=None,
            forced_bos_token_id=None, forced_eos_token_id=None,
            min_length=0, min_new_tokens=0, renormalize_logits=False,
            remove_invalid_values=False, token_healing=False,
            exponential_decay_length_penalty=None,
            num_beams=1, num_return_sequences=1,
            eos_token_id=eos_ids, pad_token_id=pad_id,
            use_cache=True, output_scores=False, return_dict_in_generate=False,
        )

    def generate(self, messages, seed, max_new_tokens=None, mode=None, profile=None,
                 candidate_id=None, chunk_size=None, max_seconds=None):
        started = time.monotonic()
        if mode is None:
            adaptive = profile.get("adaptive", False) if isinstance(profile, Mapping) else getattr(profile, "adaptive", False)
            mode = "ttc" if adaptive else "direct"
        if mode not in ("direct", "ttc"):
            raise ValueError("mode must be 'direct' or 'ttc'.")
        if profile is None:
            profile = TTC_PROFILE if mode == "ttc" else DIRECT_PROFILE
        if isinstance(profile, Mapping):
            profile = SamplingProfile(**profile)
        if not isinstance(profile, SamplingProfile) or profile.adaptive != (mode == "ttc"):
            raise ValueError("Direct mode requires a nonadaptive profile; TTC mode requires an adaptive profile.")
        requested = _config(self.config, "max_new_tokens", 16384) if max_new_tokens is None else max_new_tokens
        chunk = _config(self.config, "chunk_size", 0) if chunk_size is None else chunk_size
        configured_seconds = _config(self.config, "max_generation_seconds", 600)
        requested_seconds = max_seconds
        for value in (configured_seconds, max_seconds):
            if value is not None and (isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError("Generation time limits must be finite, positive seconds or None.")
        max_seconds = configured_seconds if max_seconds is None else (float(max_seconds) if configured_seconds is None else min(float(max_seconds), float(configured_seconds)))
        if isinstance(requested, bool) or int(requested) != requested or requested < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        if isinstance(chunk, bool) or int(chunk) != chunk or chunk < 0:
            raise ValueError("chunk_size must be a nonnegative integer; zero uses one native call.")
        if max_seconds is not None and (not math.isfinite(float(max_seconds)) or float(max_seconds) <= 0):
            raise ValueError("max_generation_seconds must be positive or None.")
        requested, chunk = int(requested), int(chunk)
        deadline = started + float(max_seconds) if max_seconds is not None else None
        encoded = encode_scene_prompt(self.tokenizer, messages, enable_thinking=_config(self.config, "enable_thinking", False))
        prompt_ids = encoded["prompt_ids"]
        if not prompt_ids:
            raise ValueError("The serialized prompt is empty.")
        limit, limit_sources = self._limits()
        if len(prompt_ids) > limit:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens, exceeding context cap {limit}; V4 never silently truncates prompts.")
        budget = min(requested, limit-len(prompt_ids))
        eos_ids, pad_id = self._special_ids()
        if candidate_id is None:
            candidate_id = _hash({"prompt": encoded["prompt_ids_sha256"], "seed": int(seed), "profile": profile.sha256,
                                  "requested_tokens": requested, "mode": mode})[:20]
        torch, model = self.torch, self.model
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        mask = torch.ones_like(ids)
        processor = AdaptiveSamplingProcessor(torch, profile, len(prompt_ids)) if profile.adaptive else None
        complete_ids, segments, returned_count, prefill_count, calls = [], [], 0, 0, 0
        peak_tokens = len(prompt_ids)
        stop_reason = "context_limit" if not budget else "running"
        previous_training = getattr(model, "training", None)
        runtime_state = _snapshot_runtime_state(model, self.tokenizer)
        live_provenance = dict(self.provenance_provider() or {}) if self.provenance_provider else {}
        adapters = _adapter_state(model)
        progress = None
        if _config(self.config, 'generation_progress', False):
            from v5_telemetry import GenerationProgress
            progress = GenerationProgress(str(candidate_id), len(prompt_ids), budget)
        try:
            if callable(getattr(model, "eval", None)):
                model.eval()
            with _isolated_torch_seed(torch, seed), torch.no_grad():
                while len(complete_ids) < budget:
                    remaining_seconds = deadline-time.monotonic() if deadline is not None else None
                    if remaining_seconds is not None and remaining_seconds <= 0:
                        stop_reason = "time_limit"
                        break
                    remaining = budget-len(complete_ids)
                    allowance = min(remaining, chunk) if chunk else remaining
                    input_length = int(ids.shape[1])
                    prefill_count += input_length
                    calls += 1
                    generation_config = self._generation_config(profile, allowance, eos_ids, pad_id, remaining_seconds)
                    progress_kwargs = {'stopping_criteria': [progress]} if progress is not None else {}
                    output = self.raw_generate(
                        input_ids=ids, attention_mask=mask, generation_config=generation_config,
                        logits_processor=self.logits_processor_list_class([processor] if processor else []),
                        **progress_kwargs,
                    )
                    output = output.sequences if hasattr(output, "sequences") else output
                    if len(output.shape) != 2 or output.shape[0] != 1 or output.shape[1] < input_length:
                        raise RuntimeError("Generation must return one input-plus-continuation sequence.")
                    if not torch.equal(output[:, :input_length], ids):
                        raise RuntimeError("Generation changed prompt IDs; exact policy accounting is invalid.")
                    new = [int(t) for t in output[0, input_length:].tolist()]
                    if len(new) > allowance:
                        raise RuntimeError("Generation exceeded its explicit token allowance.")
                    returned_count += len(new)
                    peak_tokens = max(peak_tokens, input_length+len(new))
                    if not new:
                        stop_reason = "empty_generation"
                        break
                    eos_offset = next((i for i, token in enumerate(new) if token in eos_ids), None)
                    retained = len(new) if eos_offset is None else eos_offset+1
                    complete_ids.extend(new[:retained])
                    ids = output[:, :input_length+retained]
                    mask = torch.cat((mask, mask.new_ones((1, retained))), dim=1)
                    segments.append({"input_tokens": input_length, "assigned_output_tokens": allowance,
                                     "returned_tokens": len(new), "retained_tokens": retained,
                                     "eos_seen": eos_offset is not None})
                    if eos_offset is not None:
                        stop_reason = "eos"
                        break
                    if len(complete_ids) >= budget:
                        stop_reason = "context_limit" if budget < requested else "token_budget"
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        stop_reason = "time_limit"
                        break
                    # A short unchunked call means another native stopping rule
                    # fired. Never restart that outcome silently.
                    if not chunk:
                        stop_reason = "model_stop_without_eos"
                        break
        except BaseException:
            if progress is not None:
                progress.finish(status='failed_or_interrupted')
            raise
        finally:
            _restore_runtime_state(runtime_state)
            if progress is not None and not progress.finished:
                progress.finish(len(complete_ids), stop_reason)
        response = self.tokenizer.decode(complete_ids, skip_special_tokens=True)
        html = extract_complete_html(response)
        profile_dict = profile.to_dict()
        eligible = bool(profile.rl_eligible and mode == "direct")
        elapsed = time.monotonic()-started
        record = {
            "candidate_id": str(candidate_id), "contract_version": GENERATION_CONTRACT_VERSION,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "prompt_ids": prompt_ids, "completion_ids": complete_ids,
            "raw_response": response, "response": response, "text": response,
            "html_code": html, "html": html, "complete_html": bool(html),
            "finish_reason": stop_reason, "stop_reason": stop_reason,
            "seed": int(seed), "mode": mode, "profile": profile_dict, "sampling_profile": profile_dict,
            "sampling_profile_sha256": profile.sha256,
            "rl_logprob_contract": {
                "eligible": eligible,
                "distribution": "softmax(raw_model_logits)" if eligible else "transformed_sampling_distribution",
                "temperature": float(profile.temperature), "completion_ids_are_model_actions": True,
                "teacher_forced_input": "prompt_ids + completion_ids", "structural_injections": False,
                "custom_html_stop": False, "include_sampled_eos_in_logprob": True,
                "attention": "untruncated_causal_prefix",
            },
            "enable_thinking": encoded["enable_thinking"], "assistant_prefix": encoded["assistant_prefix"],
            "inherited_thinking_open": encoded["inherited_thinking_open"],
            "prompt_ids_sha256": encoded["prompt_ids_sha256"], "messages_sha256": encoded["messages_sha256"],
            "chat_template_sha256": encoded["chat_template_sha256"],
            "prompt_tokens": len(prompt_ids), "completion_tokens": len(complete_ids),
            "requested_max_new_tokens": requested, "effective_max_new_tokens": budget,
            "context_cap": limit, "context_limit_sources": limit_sources,
            "context_reduced_budget": budget < requested, "no_prompt_truncation": True,
            "eos_token_ids": eos_ids, "eos_seen": bool(complete_ids and complete_ids[-1] in eos_ids),
            "token_budget_exhausted": len(complete_ids) >= requested,
            "context_limit_reached": len(prompt_ids)+len(complete_ids) >= limit,
            "elapsed_seconds": elapsed, "max_generation_seconds": max_seconds,
            "configured_max_generation_seconds": configured_seconds,
            "requested_max_generation_seconds": requested_seconds,
            "tokens_per_second": len(complete_ids)/elapsed if elapsed > 0 else None,
            "token_accounting": {
                "model_returned_tokens": returned_count, "retained_model_tokens": len(complete_ids),
                "discarded_after_eos_tokens": returned_count-len(complete_ids),
                "injected_tokens": 0, "selected_fork_tokens": 0, "discarded_fork_tokens": 0,
                "prefill_tokens_processed": prefill_count, "generate_calls": calls,
                "peak_sequence_tokens": peak_tokens, "token_ids_retained_between_chunks": True,
                "cache_retained_between_chunks": False, "chunk_size": chunk, "segments": segments,
            },
            "adaptive_sampling_trace": processor.trace if processor else [],
            "provenance": {
                "checkpoint_id": _config(self.config, "checkpoint_id", "unspecified"),
                "checkpoint_identity_status": "caller_supplied_label",
                "model_id": _config(self.config, "model_id", getattr(getattr(model, "config", None), "_name_or_path", "unspecified")),
                "active_adapter": str(getattr(model, "active_adapter", "unspecified")),
                "model_training_before": previous_training, "generation_model_eval": True,
                "seed_scope": "restored_torch_rng", "generator_mutated_model_generate": False,
                "known_runtime_flags_restored": True,
                **live_provenance,
                "adapter_state": adapters,
                "effective_policy": "base_with_adapters_disabled" if adapters["status"] == "all_disabled" else "active_model_policy",
            },
        }
        if progress is not None:
            record['decode_progress'] = progress.summary()
        self.last_generation = record
        return record


def compact_generation_diagnostic(record, *, stage=None, task_id=None, text_chars=1600):
    """Keep actual termination and bounded response evidence without token arrays."""
    if not isinstance(record, Mapping):
        raise TypeError("A generation record is required.")
    text_chars = max(0, min(4096, int(text_chars)))
    text = str(record.get("raw_response", record.get("response", "")) or "")
    keys = ("candidate_id", "stop_reason", "finish_reason", "completion_tokens", "prompt_tokens",
            "requested_max_new_tokens", "effective_max_new_tokens", "context_cap", "eos_seen",
            "complete_html", "elapsed_seconds", "max_generation_seconds", "configured_max_generation_seconds",
            "requested_max_generation_seconds", "tokens_per_second", "sampling_profile_sha256", "provenance")
    result = {key: record.get(key) for key in keys if key in record}
    result.update(stage=stage, task_id=task_id,
                  html_extraction="complete_document" if record.get("complete_html") else "missing_or_ambiguous_complete_html",
                  response_characters=len(text), response_head=text[:text_chars],
                  response_tail=text[-text_chars:] if text_chars else "",
                  response_excerpt_only=len(text) > 2*text_chars)
    return result
