"""Local native-model checks and inference; no training, adapters, or remote fetches."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import time

from .contracts import (encode_scene_prompt, extract_complete_html, model_context_limit,
                        remaining_generation_budget, validate_generation_budgets,
                        HTML_EXTRACTION_VERSION, THREE_SHA256, THREE_SIZE)

MODEL_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
NATIVE_MANIFEST_SHA256 = 'a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44'
CAMPAIGN = '48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6'
CHECKPOINT = 'fbffac30c6d3b8ad53ea3cdbeae2ae89bd04337c900756e393f89cc0d8773ef1'
WEIGHTS = {f'model-{i:05d}-of-00010.safetensors' for i in range(1, 11)}
NATIVE_NAMES = WEIGHTS | {'config.json', 'generation_config.json', 'chat_template.jinja',
    'full_parameter_training_receipt.json', 'model.safetensors.index.json', 'parameter_update_evidence.json',
    'processor_config.json', 'tokenizer.json', 'tokenizer_config.json'}
ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _small_json(path, maximum=2 * 1024**2):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('Missing or oversized local metadata: ' + path.name)
    return json.loads(path.read_text(encoding='utf-8'))


def bundled_three(root=ROOT):
    path = Path(root) / 'harness' / 'assets' / 'three_0.160.0.module.js'
    if not path.is_file() or path.stat().st_size != THREE_SIZE or sha256_file(path) != THREE_SHA256:
        raise ValueError('Bundled Three.js is absent or fails its pinned size/SHA256. Download the complete harness from this model repository.')
    return path.read_bytes()


def check_harness(root=ROOT):
    root = Path(root)
    value = _small_json(root / 'harness_manifest.json')
    if (value.get('schema') != 'rl43d-consumer-harness.v1' or value.get('model_repo_id') != MODEL_ID
            or value.get('native_source_manifest_sha256') != NATIVE_MANIFEST_SHA256):
        raise ValueError('Harness manifest has a different model or source identity.')
    records = value.get('files')
    if not isinstance(records, dict) or not records or len(records) > 256:
        raise ValueError('Invalid harness file inventory.')
    for name, record in records.items():
        p = PurePosixPath(name)
        if p.is_absolute() or '\\' in name or ':' in name or any(s in {'', '.', '..'} for s in name.split('/')):
            raise ValueError('Invalid harness-relative path.')
        file = root / name
        if (not file.is_file() or file.stat().st_size != record.get('size')
                or sha256_file(file) != record.get('sha256')):
            raise ValueError('Harness file differs from its inventory: ' + name)
    return {'verified': True, 'file_count': len(records), 'version': value.get('version'),
            'manifest_sha256': sha256_file(root / 'harness_manifest.json')}


def check_model(model_dir, *, verify_weights=False):
    """Always hash small assets; optionally stream all ten native weight hashes."""
    folder = Path(model_dir).resolve()
    manifest_path = folder / 'native_release_manifest.json'
    if not manifest_path.is_file() or sha256_file(manifest_path) != NATIVE_MANIFEST_SHA256:
        raise ValueError('The model directory needs the exact native_release_manifest.json from this repository.')
    value = _small_json(manifest_path)
    if (value.get('campaign_hash') != CAMPAIGN or value.get('checkpoint_sha256') != CHECKPOINT
            or value.get('selected_step') != 256 or set(value.get('files', {})) != NATIVE_NAMES):
        raise ValueError('The local native model inventory has a different checkpoint identity.')
    forbidden = [p.name for p in folder.iterdir() if p.is_file() and
        (p.name.startswith('adapter_') or (p.suffix == '.safetensors' and p.name not in WEIGHTS)
         or p.name.startswith('pytorch_model'))]
    if forbidden:
        raise ValueError('Conflicting adapter or alternative weight files are present: ' + ', '.join(sorted(forbidden)))
    checked, unhashed = [], []
    for name, record in sorted(value['files'].items()):
        path = folder / name
        if not path.is_file() or path.stat().st_size != record['size']:
            raise ValueError('Native file is absent or truncated: ' + name)
        if verify_weights or name not in WEIGHTS:
            if sha256_file(path) != record['sha256']:
                raise ValueError('Native file checksum differs: ' + name)
            checked.append(name)
        else:
            unhashed.append(name)
    config = _small_json(folder / 'config.json')
    if (config.get('model_type') != 'qwen3_5'
            or config.get('architectures') != ['Qwen3_5ForConditionalGeneration']):
        raise ValueError('This harness requires the complete native Qwen3.5 conditional-generation architecture.')
    index = _small_json(folder / 'model.safetensors.index.json')
    if set(index.get('weight_map', {}).values()) != WEIGHTS:
        raise ValueError('The native index does not reference exactly the ten exported weight shards.')
    return {'ready': True, 'model_dir': str(folder), 'model_repo_id': MODEL_ID,
        'checkpoint_sha256': CHECKPOINT, 'selected_step': 256, 'native_file_count': len(NATIVE_NAMES),
        'native_bytes': sum(r['size'] for r in value['files'].values()),
        'source_manifest_sha256': NATIVE_MANIFEST_SHA256,
        'byte_verified_files': checked, 'size_only_files': unhashed, 'all_native_bytes_verified': not unhashed}


def doctor(model_dir=ROOT, *, root=ROOT, verify_weights=False):
    """Read local files and installed package metadata; never import a model backend."""
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'accelerate', 'pillow', 'playwright'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    checks, errors = {}, []
    for name, operation in (
        ('harness', lambda: check_harness(root)),
        ('three', lambda: {'verified': True, 'bytes': len(bundled_three(root)), 'sha256': THREE_SHA256}),
        ('model', lambda: check_model(model_dir, verify_weights=verify_weights))):
        try:
            checks[name] = operation()
        except Exception as exc:
            checks[name] = {'verified': False, 'error': str(exc)}
            errors.append(name + ': ' + str(exc))
    missing = [name for name, value in packages.items() if value is None]
    if missing:
        errors.append('Missing packages: ' + ', '.join(missing) + '. Run setup_harness.py.')
    if packages.get('transformers') not in (None, '5.17.0'):
        errors.append('Use transformers==5.17.0 for this exported architecture and harness.')
    if packages.get('playwright') not in (None, '1.64.1'):
        errors.append('Use playwright==1.64.1 and its matching Chromium browser.')
    return {'schema': 'rl43d-consumer-doctor.v1', 'ready': not errors, 'checks': checks, 'errors': errors,
        'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
        'gpu_allocation_performed': False, 'model_loaded': False, 'external_requests_performed': False,
        'browser_launch_checked': False, 'next_browser_check': 'python run_harness.py smoke'}


class LocalGenerator:
    """One local full-model load reused by a bounded sequence of real attempts."""
    def __init__(self, model_dir=ROOT, *, device='auto', attention='sdpa', emit=lambda message: None):
        if device not in {'auto', 'cuda', 'cpu'} or attention not in {'sdpa', 'eager'}:
            raise ValueError('Device must be auto/cuda/cpu; attention must be sdpa/eager.')
        # Prevent optional Transformers Hub-kernel resolution. Basic native
        # inference uses available local implementations without compilation.
        os.environ['USE_HUB_KERNELS'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig
        if device == 'auto':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable. CPU generation requires explicit --device cpu and enough system RAM; smoke/render need no model or GPU.')
            device = 'cuda'
        if device == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError('CUDA generation requires BF16 support. Choose --device cpu explicitly for slow full-precision CPU generation.')
        emit('Checking all native file SHA256 values before loading the model.')
        self.identity = check_model(model_dir, verify_weights=True)
        source = self.identity['model_dir']
        emit('Loading the complete local model on ' + device + '; no base-model or Drive fetch is permitted.')
        started = time.monotonic()
        self.processor = AutoProcessor.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        self.tokenizer = getattr(self.processor, 'tokenizer', self.processor)
        self.model = AutoModelForImageTextToText.from_pretrained(source,
            dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
            device_map={'': 0} if device == 'cuda' else {'': 'cpu'}, attn_implementation=attention,
            local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True)
        if getattr(self.model, 'peft_config', None):
            raise RuntimeError('The model unexpectedly contains a PEFT adapter.')
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for config in (self.model.config, getattr(self.model.config, 'text_config', None)):
            if config is not None:
                config.use_cache = True
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.torch, self.GenerationConfig = torch, GenerationConfig
        self.device, self.attention, self.emit = device, attention, emit
        self.load_seconds = time.monotonic() - started

    def generate(self, messages, *, seed=3407, max_new_tokens=None, max_seconds=None,
                 temperature=.6, top_p=.9, top_k=20, thinking=True):
        validate_generation_budgets(max_new_tokens, max_seconds)
        if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError('Invalid explicit sampling parameters.')
        encoded = encode_scene_prompt(self.tokenizer, messages, enable_thinking=thinking)
        cap, prompt_ids = model_context_limit(self.tokenizer, self.model.config), encoded['prompt_ids']
        budget = remaining_generation_budget(cap, len(prompt_ids), max_new_tokens)
        eos = getattr(self.model.generation_config, 'eos_token_id', None)
        eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos if eos is not None else self.tokenizer.eos_token_id]
        if any(value is None for value in eos_ids):
            raise ValueError('The local model must declare EOS token IDs.')
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_ids[0]
        torch = self.torch
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.model.device)
        config = self.GenerationConfig(max_new_tokens=budget,
            max_time=None if max_seconds is None else float(max_seconds), do_sample=True,
            temperature=float(temperature), top_p=float(top_p), top_k=int(top_k), repetition_penalty=1.0,
            num_beams=1, num_return_sequences=1, eos_token_id=eos_ids, pad_token_id=pad,
            use_cache=True, output_scores=False, return_dict_in_generate=False)
        timing = ('no generation deadline' if max_seconds is None else
                  '%g-second cooperative generation budget' % max_seconds)
        self.emit('Generating one attempt: %d prompt tokens, %d available output tokens (%s), %s.' %
                  (len(prompt_ids), budget, 'remaining context' if max_new_tokens is None else 'operator/context limit', timing))
        started = time.monotonic()
        devices = [torch.cuda.current_device()] if self.device == 'cuda' else []
        with torch.random.fork_rng(devices=devices, enabled=True), torch.inference_mode():
            torch.manual_seed(seed)
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                generation_config=config, logits_to_keep=1)
        output = output.sequences if hasattr(output, 'sequences') else output
        if len(output.shape) != 2 or output.shape[0] != 1 or not torch.equal(output[:, :len(prompt_ids)], ids):
            raise RuntimeError('Native generation did not return the unchanged prompt plus one continuation.')
        completion_ids = [int(x) for x in output[0, len(prompt_ids):].tolist()]
        if len(completion_ids) > budget:
            raise RuntimeError('Native generation exceeded its explicit token budget.')
        elapsed = time.monotonic() - started
        eos_seen = bool(completion_ids and completion_ids[-1] in eos_ids)
        reason = ('eos' if eos_seen else 'context_limit' if len(completion_ids) >= cap - len(prompt_ids)
                  else 'token_budget' if len(completion_ids) >= budget
                  else 'time_limit' if max_seconds is not None and elapsed >= max_seconds
                  else 'empty_generation' if not completion_ids else 'model_stop_without_eos')
        raw = self.tokenizer.decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        html = extract_complete_html(raw, inherited_thinking_open=encoded['inherited_thinking_open'])
        if self.device == 'cuda':
            device_index = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(device_index)
            hardware = {'device': 'cuda', 'device_index': device_index,
                'name': torch.cuda.get_device_name(device_index), 'free_vram_bytes': int(free),
                'total_vram_bytes': int(total), 'observation': 'after_generation_with_model_loaded'}
        else:
            hardware = {'device': 'cpu', 'name': platform.processor() or platform.machine(),
                        'observation': 'CPU inference explicitly requested'}
        return {'schema': 'rl43d-consumer-generation.v1', 'messages': messages, 'prompt_ids': prompt_ids,
            'completion_ids': completion_ids, 'raw_response': raw, 'html': html, 'complete_html': bool(html),
            'finish_reason': reason, 'generation_limit_reached': reason in {'token_budget', 'context_limit', 'time_limit'},
            'eos_seen': eos_seen, 'generation_complete': eos_seen, 'eos_token_ids': eos_ids, 'seed': seed, 'enable_thinking': thinking,
            'sampling': {'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'do_sample': True},
            'prompt_tokens': len(prompt_ids), 'completion_tokens': len(completion_ids),
            'max_new_tokens_requested': max_new_tokens, 'max_new_tokens_effective': budget,
            'output_budget_policy': 'remaining_context' if max_new_tokens is None else 'explicit_operator_limit',
            'context_cap': cap, 'prompt_truncated': False, 'max_generation_seconds': max_seconds,
            'time_budget_kind': 'none' if max_seconds is None else 'transformers_max_time_cooperative',
            'time_budget_scope': 'Generation only; model loading and an in-flight forward pass can exceed the requested budget.',
            'elapsed_seconds': elapsed, 'model_load_seconds': self.load_seconds,
            'tokens_per_second': len(completion_ids) / elapsed if elapsed else None,
            'device': self.device, 'dtype': 'bfloat16' if self.device == 'cuda' else 'float32',
            'attention': self.attention, 'hardware': hardware, 'uses_peft': False, 'use_cache': True,
            'chat_template_sha256': encoded['chat_template_sha256'], 'model': self.identity,
            'inherited_thinking_open': encoded['inherited_thinking_open'],
            'html_extraction_version': HTML_EXTRACTION_VERSION,
            'quality_benchmark_claimed': False}
