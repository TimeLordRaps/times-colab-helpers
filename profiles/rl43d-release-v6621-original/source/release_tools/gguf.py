"""Export one verified Q4_K_M derivative, or run its local inference backend.

Export reads the exact existing native checkpoint. It never downloads weights,
publishes to a repository, alters native files, or calls the training workflow.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import zlib

from .llama_tools import COMMIT, TAG, SOURCE as SOURCE_ARCHIVE, describe, ensure_tools, emit, run_command

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = Path(__file__).with_name('native_contract.json')
CONTRACT_SHA256 = 'df1d610a4fa8dd664e85710714da3a274f8c8323e920b02b2557f8cda3841c85'
TOKENIZER_FILES = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
QWEN2_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
MODEL_NAME = 'model-Q4_K_M.gguf'
PROJECTOR_NAME = 'mmproj-F16.gguf'
MANIFEST_NAME = 'gguf_manifest.json'
SCHEMA = 'rl43d-gguf-export.v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _write_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refusing a symbolic-link output.')
    fd, name = tempfile.mkstemp(prefix='.json_', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8') + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _contract():
    raw = CONTRACT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTRACT_SHA256:
        raise ValueError('Bundled native source identity/file hashes changed.')
    value = json.loads(raw)
    if value.get('schema') != 'rl43d-gguf-native-contract.v1' or len(value.get('files', {})) != 19:
        raise ValueError('Invalid bundled native file contract.')
    return value


def source_identity():
    value = _contract()
    return {key: value[key] for key in ('repo_id', 'revision', 'campaign_hash', 'checkpoint_sha256',
            'training_identity_sha256', 'selected_step', 'native_source_manifest_sha256')}


def verify_native(native_dir, *, tokenizer_only=False):
    native_dir = Path(native_dir).resolve()
    expected = _contract()['files']
    selected = TOKENIZER_FILES if tokenizer_only else sorted(expected)
    for name in selected:
        path = native_dir / name
        if not tokenizer_only:
            emit('Verifying canonical source ' + name)
        if describe(path) != expected[name]:
            raise ValueError('Native source bytes differ from the selected step256 export: ' + name)
    config = json.loads((native_dir / 'config.json').read_text())
    if config.get('architectures') != ['Qwen3_5ForConditionalGeneration'] or config.get('model_type') != 'qwen3_5':
        raise ValueError('This recipe is bound to the exact Qwen3.5 conditional-generation architecture.')
    tokenizer = json.loads((native_dir / 'tokenizer.json').read_text())
    pre = tokenizer.get('pre_tokenizer', {}).get('pretokenizers', [])
    if (tokenizer.get('normalizer') != {'type': 'NFC'} or not pre
            or pre[0].get('pattern', {}).get('Regex') != QWEN2_PATTERN):
        raise ValueError('The asserted MiMo Qwen2 split/NFC tokenizer contract changed.')
    generation = json.loads((native_dir / 'generation_config.json').read_text())
    if generation.get('eos_token_id') != [248046, 248044]:
        raise ValueError('The canonical pair of end-of-generation token IDs changed.')
    if not tokenizer_only:
        index = json.loads((native_dir / 'model.safetensors.index.json').read_text())['weight_map']
        if len(index) != 760 or sum(x.startswith('model.visual.') for x in index) != 333:
            raise ValueError('The canonical text/vision tensor inventory changed.')
        if any(x.startswith('mtp.') for x in index):
            raise ValueError('This native export unexpectedly contains MTP tensors.')
    return source_identity()


def recipe():
    # No timestamps, host paths, hardware measurements or output hashes here:
    # the immutable path identifies the exact conversion recipe, not a session.
    return {'schema': 'rl43d-gguf-recipe.v1', 'quantization': 'Q4_K_M',
            'llama_cpp_commit': COMMIT, 'llama_cpp_tag': TAG,
            'source_archive_sha256': SOURCE_ARCHIVE['sha256'],
            'source_native_revision': source_identity()['revision'],
            'text_conversion_type': 'bf16', 'projector_conversion_type': 'f16',
            'no_mtp': True, 'vision_scope': 'qwen3vl_matching_native_projector',
            'text_tensor_scope': 'all_canonical_text_tensors_without_speculative_MTP',
            'projector_tensor_scope': 'all_333_canonical_vision_tensors',
            'tokenizer_metadata_override': {'tokenizer.ggml.pre': 'qwen2'},
            'tokenizer_override_basis': 'exact_pinned_tokenizer_json_split_regex_and_NFC',
            'consumer_tokenization': 'canonical_transformers_5.17.0_token_ids',
            'consumer_tokenizers_version': '0.23.3',
            'raw_text_runtime_limitation': 'llama.cpp_b12774_BPE_does_not_apply_NFC; use_supplied_token_ID_backend',
            'converter_transformers': '4.57.6', 'converter_torch': '2.11.0+cpu',
            'quantizer_max_buffer_mib': 512}


def validate_export(output_dir, *, verify_files=True):
    output = Path(output_dir).resolve()
    path = output / MANIFEST_NAME
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024**2:
        raise ValueError('A complete, bounded GGUF export manifest is required.')
    value = json.loads(path.read_text(encoding='utf-8'))
    if (value.get('schema') != SCHEMA or value.get('status') != 'verified'
            or value.get('source') != source_identity() or value.get('recipe') != recipe()
            or value.get('recipe_sha256') != digest(recipe())
            or value.get('repo_prefix') != 'gguf/' + digest(recipe())):
        raise ValueError('GGUF export identity, source, recipe or completion state differs.')
    checks = value.get('validation', {})
    if (any(checks.get(k) is not True for k in ('metadata_verified', 'tokenizer_verified', 'cpu_smoke_verified'))
            or checks.get('quality_benchmark_claimed') is not False):
        raise ValueError('GGUF metadata/tokenizer/runtime validation is incomplete.')
    files = value.get('files', {})
    if set(files) != {MODEL_NAME, PROJECTOR_NAME, 'validation.json'}:
        raise ValueError('Unexpected derivative inventory; native tensors and intermediates must not be republished.')
    for name, spec in files.items():
        if type(spec.get('size')) is not int or spec['size'] <= 0 or not re.fullmatch('[0-9a-f]{64}', str(spec.get('sha256', ''))):
            raise ValueError('Invalid GGUF artifact byte inventory.')
        if verify_files and describe(output / name) != {k: spec[k] for k in ('size', 'sha256')}:
            raise ValueError('Verified derivative bytes changed: ' + name)
    return value


def _field(reader, key, default=None):
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def inspect_gguf(model_path, native_dir, *, projector=False):
    """Runs in the converter environment with pinned gguf-py on PYTHONPATH."""
    import gguf
    path = Path(model_path)
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) < 1:
        raise ValueError('A vocabulary-only GGUF is not a usable model artifact.')
    names = [t.name for t in reader.tensors]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate GGUF tensor names.')
    spans = sorted((int(t.data_offset), int(t.data_offset) + int(t.n_bytes)) for t in reader.tensors)
    if any(end > path.stat().st_size or begin < reader.data_offset or begin >= end for begin, end in spans):
        raise ValueError('GGUF tensor payload falls outside the actual file.')
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError('GGUF tensor payloads overlap.')
    if projector:
        expected = {'general.architecture': 'clip', 'general.file_type': int(gguf.LlamaFileType.MOSTLY_F16),
                    'clip.projector_type': 'qwen3vl_merger',
                    'clip.vision.projection_dim': 4096, 'clip.vision.block_count': 27,
                    'clip.vision.patch_size': 16, 'clip.has_vision_encoder': True}
        if len(reader.tensors) != 334:
            raise ValueError('The matching vision projector must include all333 tensors plus the split temporal patch kernel.')
        if any(n.startswith('blk.') or n in {'token_embd.weight', 'output.weight'} for n in names):
            raise ValueError('The projector unexpectedly contains text-model tensors.')
    else:
        expected = {'general.architecture': 'qwen35', 'general.file_type': int(gguf.LlamaFileType.MOSTLY_Q4_K_M),
                    'qwen35.block_count': 32, 'qwen35.embedding_length': 4096,
                    'qwen35.context_length': 262144, 'tokenizer.ggml.model': 'gpt2',
                    'tokenizer.ggml.pre': 'qwen2', 'tokenizer.ggml.eos_token_id': 248046,
                    'tokenizer.ggml.padding_token_id': 248044, 'tokenizer.ggml.add_bos_token': False,
                    'tokenizer.ggml.add_eos_token': False, 'tokenizer.ggml.normalizer.nfc': True}
        blocks = {int(m.group(1)) for name in names if (m := re.match(r'blk\.(\d+)\.', name))}
        if blocks != set(range(32)) or any(name.startswith(('mtp.', 'v.', 'mm.')) for name in names):
            raise ValueError('Text GGUF layer inventory is not the32-layer native text model.')
        by_name = {t.name: t for t in reader.tensors}
        for name in ('token_embd.weight', 'output.weight'):
            if name not in by_name or list(map(int, by_name[name].shape)) != [4096, 248320]:
                raise ValueError('Text GGUF vocabulary/embedding tensor shape changed.')
        if not any(t.tensor_type == gguf.GGMLQuantizationType.Q4_K for t in reader.tensors):
            raise ValueError('Q4_K_M metadata was present without Q4_K tensor payloads.')
        template = _field(reader, 'tokenizer.chat_template')
        native_template = (Path(native_dir) / 'chat_template.jinja').read_bytes().decode('utf-8')
        if template != native_template:
            raise ValueError('The GGUF did not preserve the exact native chat template.')
        tokens = _field(reader, 'tokenizer.ggml.tokens', [])
        if len(tokens) != 248320:
            raise ValueError('Wrong GGUF vocabulary size.')
        tokenizer_json = json.loads((Path(native_dir) / 'tokenizer.json').read_text())
        vocab = dict(tokenizer_json['model']['vocab'])
        vocab.update({entry['content']: entry['id'] for entry in tokenizer_json['added_tokens']})
        for token, index in vocab.items():
            if tokens[index] != token:
                raise ValueError('GGUF token-ID mapping differs from canonical tokenizer at ID%d.' % index)
    actual = {key: _field(reader, key) for key in expected}
    if actual != expected:
        raise ValueError('GGUF metadata mismatch: ' + json.dumps({k: {'expected': v, 'actual': actual[k]} for k, v in expected.items() if actual[k] != v}))
    result = {'verified': True, 'role': 'vision_projector' if projector else 'text_model',
              'fields': actual, 'tensor_count': len(reader.tensors),
              'tensor_types': sorted({t.tensor_type.name for t in reader.tensors}),
              'tensor_inventory_sha256': digest([{'name': t.name, 'shape': list(map(int, t.shape)),
                    'type': t.tensor_type.name, 'bytes': int(t.n_bytes)} for t in reader.tensors])}
    if not projector:
        result.update(vocabulary_ids_verified=True, vocabulary_size=248320,
                      chat_template_sha256=hashlib.sha256(native_template.encode()).hexdigest())
    return result


TOKENIZER_SAMPLES = [
    'Hello 🌎', '\n \n\n\t🚀 😶\u200d🌫️ ✅ 🦙 3333333 3.3 3..3',
    'Café café Å Å देवनागरी កាន់តែពិសេសអាច😁',
    '我想在apple工作1314151天～ нещо на Български', "I've been 'told he's there, 'RE you sure?",
    '<|im_start|>user\nReturn one HTML scene.\n<|im_end|>',
    'console.log(1 < 2); const x = `a${3}`;\n<!doctype html><html></html>',
]


def verify_tokenizer_runtime(native_dir, model_path, tools, *, timeout=240):
    from .gguf_backend import load_tokenizer
    from harness.contracts import encode_scene_prompt, build_scene_messages
    tokenizer = load_tokenizer(native_dir)
    cases = [{'text': text, 'kind': 'unicode_or_code'} for text in TOKENIZER_SAMPLES]
    messages = build_scene_messages('Return a rotating cube.')
    for thinking in (True, False):
        encoded = encode_scene_prompt(tokenizer, messages, enable_thinking=thinking)
        cases.append({'text': encoded['prompt_text'], 'kind': 'chat', 'thinking': thinking,
                      'prompt_ids_sha256': encoded['prompt_ids_sha256']})
    reports = []
    started = time.monotonic()
    for case in cases:
        text = case['text']
        expected = tokenizer.encode(text, add_special_tokens=False)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Canonical tokenizer validation exceeded its time budget.')
        # This additional raw-runtime parity probe is NFC-normalized explicitly.
        # Production sends canonical IDs and never needs runtime text tokenizing.
        result = subprocess.run([tools['tokenize'], '-m', str(model_path), '--stdin', '--ids',
            '--no-bos', '--no-escape', '--offline'], input=unicodedata.normalize('NFC', text),
            encoding='utf-8', capture_output=True, env=tools['env'], timeout=min(60, remaining), check=True)
        actual = json.loads(result.stdout)
        if actual != expected:
            raise ValueError('Corrected GGUF tokenizer failed the actual canonical Unicode/chat parity check.')
        reports.append({'input_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                        'token_ids_sha256': digest(expected), 'token_count': len(expected),
                        'kind': case['kind'], 'thinking': case.get('thinking'), 'matched': True})
    return {'verified': True, 'method': 'canonical_HF_token_ID_input_plus_actual_normalized_llama_tokenizer_parity',
            'transformers': '5.17.0', 'tokenizers': '0.23.3', 'cases': reports,
            'runtime_text_normalization_applied_for_parity_probe': 'NFC',
            'production_uses_raw_runtime_text_tokenization': False}


def _png_fixture():
    """A constant256px red diagnostic image, not generated model output."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    pixels = (b'\x00' + b'\xff\x00\x00' * 256) * 256
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 256, 256, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')


def runtime_smoke(output, native_dir, tools, *, seconds=600):
    from .gguf_backend import _LocalServer, completion, load_tokenizer, verify_runtime_template
    tokenizer = load_tokenizer(native_dir)
    output = Path(output)
    deadline = time.monotonic() + seconds
    def left(cap):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('The combined model/projector smoke deadline expired.')
        return min(cap, remaining)
    with _LocalServer(tools, output / MODEL_NAME, mmproj=output / PROJECTOR_NAME,
                      threads=2, context_size=2048, startup_seconds=left(600),
                      log_dir=output / 'logs' / ('smoke_' + str(time.time_ns()))) as server:
        template_validation = verify_runtime_template(server.props, tokenizer.chat_template)
        if not server.props.get('modalities', {}).get('vision'):
            raise ValueError('Runtime did not load the matching vision projector.')
        messages = [{'role': 'user', 'content': 'Reply with the word READY.'}]
        text = completion(server, tokenizer, messages, seed=3407, max_new_tokens=8,
                          max_seconds=left(180), temperature=.1, top_p=.9, top_k=20, thinking=False)
        if not text['completion_ids'] or not text['raw_response'].strip():
            raise ValueError('CPU model smoke produced no actual token/text output.')
        # A small ASCII-only prompt exercises the projector via its official
        # multimodal endpoint. No claim of a semantic image benchmark is made.
        png = _png_fixture()
        request = {'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Name one visible color.'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}}]}],
            'max_tokens': 4, 'seed': 3407, 'temperature': .1, 'top_k': 20, 'top_p': .9,
            'min_p': 0, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}, 'reasoning_format': 'none'}
        image_seconds = left(240)
        with server.deadline(image_seconds):
            image = server.request('/v1/chat/completions', request, timeout=image_seconds + 5)
        choices = image.get('choices', [])
        if (not choices or not isinstance(choices[0].get('message', {}).get('content'), str)
                or not choices[0]['message']['content'].strip()
                or int(image.get('usage', {}).get('completion_tokens', 0)) < 1):
            raise ValueError('Matching vision projector smoke produced no actual completion.')
        return {'verified': True, 'backend': 'cpu', 'text_token_budget': 8, 'vision_token_budget': 4,
                'chat_template': template_validation,
                'text_generation': text, 'vision_generation': image,
                'fixture_sha256': hashlib.sha256(png).hexdigest(),
                'vision_scope': 'matching_projector_load_and_one256px_image_forward',
                'quality_benchmark_claimed': False,
                'scope': 'Model/projector load and actual short CPU forwards; no quality score or native-equivalence claim.'}


def _converter_python(value=None):
    path = Path(value) if value else ROOT / '.venv-gguf-convert' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    # Resolving a POSIX venv's Python symlink selects the base interpreter and
    # silently bypasses its isolated conversion dependencies. Keep that link.
    path = path.expanduser().absolute()
    if not path.is_file():
        raise ValueError('Converter environment is missing. Run python release_tools/setup_extensions.py --export first.')
    return path


@contextmanager
def _export_lock(output):
    path = output / '.export.lock'
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError('An export lock already exists. Do not start concurrent conversions in the same output directory.') from exc
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _cleanup_owned_intermediate(output, state):
    intermediate = output / 'text-BF16.gguf'
    if intermediate.exists():
        saved = state.get('completed', {}).get('text_bf16')
        if saved is None or describe(intermediate) != saved:
            raise ValueError('Owned intermediate changed before safe cleanup; it was retained.')
        intermediate.unlink()
    state['temporary_bf16_removed_after_verified_derivative'] = True
    _write_json(output / 'export_state.json', state)


def export(native_dir, output_dir, *, tools_cache=None, converter_python=None, max_seconds=14400):
    started = time.monotonic()
    if not math.isfinite(max_seconds) or not 60 <= max_seconds <= 28800:
        raise ValueError('Export budget must be finite and between60 and28800seconds.')
    native, output = Path(native_dir).resolve(), Path(output_dir).resolve()
    if output == native or native in output.parents or output in native.parents:
        raise ValueError('Native checkpoint and derivative output must be separate directories.')
    if (output / MANIFEST_NAME).exists():
        result = validate_export(output)
        state_path = output / 'export_state.json'
        if state_path.is_file() and not state_path.is_symlink():
            state = json.loads(state_path.read_text())
            if state.get('recipe') == recipe() and state.get('source') == source_identity():
                with _export_lock(output):
                    _cleanup_owned_intermediate(output, state)
        return result
    current_recipe = recipe()
    marker = {'schema': 'rl43d-gguf-export-work.v1', 'source': source_identity(), 'recipe': current_recipe,
              'recipe_sha256': digest(current_recipe)}
    if output.exists():
        if output.is_symlink() or not (output / 'export_state.json').is_file():
            raise ValueError('Output exists without this recipe\'s ownership record; choose a new directory.')
        state = json.loads((output / 'export_state.json').read_text())
        if any(state.get(k) != v for k, v in marker.items()):
            raise ValueError('Existing output belongs to a different model or conversion recipe.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        state = {**marker, 'completed': {}}
        _write_json(output / 'export_state.json', state)
    with _export_lock(output):
        source = verify_native(native)
        python = _converter_python(converter_python)
        tools = ensure_tools(tools_cache or ROOT / '.llama-tools', backend='cpu', need_source=True)
        source_dir = Path(tools['source_dir'])
        env = tools['env'].copy()
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(source_dir / 'gguf-py')])
        # Keep spooled writer data on the filesystem covered by this budget.
        writer_tmp = output / 'writer_tmp'
        if writer_tmp.is_symlink():
            raise ValueError('Unsafe converter temporary directory.')
        writer_tmp.mkdir(exist_ok=True)
        env['TMPDIR'] = env['TEMP'] = env['TMP'] = str(writer_tmp)
        # A lazy conversion with --use-temp-file can temporarily hold a writer
        # file and BF16 output together. This bound includes those, Q4+projector,
        # and2GB margin, after already-retained verified intermediates.
        stage_names = {'text_bf16': 'text-BF16.gguf', 'text_q4': MODEL_NAME, 'vision_projector': PROJECTOR_NAME}
        for name, filename in stage_names.items():
            target = output / filename
            saved = state.get('completed', {}).get(name)
            if target.exists() and (saved is None or describe(target) != saved):
                raise ValueError('Unreceipted or changed stage output is retained: ' + filename)
            if saved is not None and not target.exists():
                partial = output / (filename + '.incomplete')
                if not partial.exists() or describe(partial) != saved:
                    raise ValueError('Completed stage is absent or changed: ' + filename)
        completed = state.get('completed', {})
        budget = (2 * 18819720304 if 'text_bf16' not in completed else 0)
        budget += (9 * 1024**3 if 'text_q4' not in completed else 0)
        budget += (3 * 1024**3 if 'vision_projector' not in completed else 0) + 2 * 1024**3
        free = shutil.disk_usage(output).free
        if free < budget:
            raise RuntimeError('Insufficient local staging space for bounded conversion: %.2fGB free, %.2fGB required. Native files were preserved.' % (free / 1e9, budget / 1e9))
        def remaining(cap):
            value = max_seconds - (time.monotonic() - started)
            if value <= 0:
                raise TimeoutError('Overall GGUF export budget expired; verified stage files were retained.')
            return min(cap, value)
        def stage(name, filename, command, cap):
            target = output / filename
            partial = output / (filename + '.incomplete')
            saved = state.get('completed', {}).get(name)
            if saved is not None:
                existing = target if target.exists() else partial
                if describe(existing) != saved:
                    raise ValueError('Previously completed conversion stage bytes changed: ' + name)
                if existing == partial:
                    os.link(partial, target)
                    partial.unlink()
                emit('Reusing verified ' + name)
                return
            if target.exists():
                raise ValueError('Unreceipted stage output exists; retained for inspection: ' + str(target))
            # Only this exact recipe's own unfinished output may be replaced.
            if partial.exists():
                if partial.is_symlink() or not partial.is_file():
                    raise ValueError('Unsafe partial stage file.')
                partial.unlink()
            emit('Starting ' + name)
            cmd = [str(x).replace('{OUTPUT}', str(partial)) for x in command]
            run_command(cmd, output / 'logs' / (name + '.log'), timeout=remaining(cap), env=env)
            if not partial.is_file() or partial.stat().st_size < 100000:
                raise ValueError('Conversion did not create a substantial GGUF: ' + name)
            spec = describe(partial)
            # Receipt before promotion makes an interrupted atomic promotion
            # recoverable without redoing a completed multi-GB conversion.
            state.setdefault('completed', {})[name] = spec
            _write_json(output / 'export_state.json', state)
            os.link(partial, target)
            partial.unlink()
        converter = [python, source_dir / 'convert_hf_to_gguf.py', native]
        # Never use --no-lazy or load the canonical model in Transformers.
        stage('text_bf16', 'text-BF16.gguf', converter + ['--no-mtp', '--outtype', 'bf16',
            '--use-temp-file', '--outfile', '{OUTPUT}'], 7200)
        stage('text_q4', MODEL_NAME, [tools['quantize'], '--max-buffer-size', '512',
            '--override-kv', 'tokenizer.ggml.pre=str:qwen2', output / 'text-BF16.gguf', '{OUTPUT}', 'Q4_K_M', '2'], 3600)
        stage('vision_projector', PROJECTOR_NAME, converter + ['--mmproj', '--outtype', 'f16',
            '--use-temp-file', '--outfile', '{OUTPUT}'], 3600)
        metadata = {}
        for filename, is_projector in ((MODEL_NAME, False), (PROJECTOR_NAME, True)):
            report = output / ('metadata_projector.json' if is_projector else 'metadata_model.json')
            cmd = [python, '-m', 'release_tools.gguf', '_inspect', '--model', output / filename,
                   '--native-dir', native, '--report', report]
            if is_projector:
                cmd.append('--projector')
            run_command(cmd, output / 'logs' / (report.stem + '.log'), timeout=remaining(300), env=env)
            metadata[filename] = json.loads(report.read_text())
        tokenizer_proof = verify_tokenizer_runtime(native, output / MODEL_NAME, tools, timeout=remaining(240))
        smoke = runtime_smoke(output, native, tools, seconds=remaining(600))
        validation = {'schema': 'rl43d-gguf-validation.v1', 'metadata': metadata,
                      'tokenizer': tokenizer_proof, 'cpu_runtime_smoke': smoke,
                      'quality_benchmark_claimed': False}
        _write_json(output / 'validation.json', validation)
        roles = {MODEL_NAME: 'quantized_text_model', PROJECTOR_NAME: 'matching_vision_projector', 'validation.json': 'observed_validation'}
        files = {name: {**describe(output / name), 'role': role} for name, role in roles.items()}
        result = {'schema': SCHEMA, 'status': 'verified', 'source': source,
                  'recipe': current_recipe, 'recipe_sha256': digest(current_recipe),
                  'repo_prefix': 'gguf/' + digest(current_recipe), 'files': files,
                  'validation': {'metadata_verified': True, 'tokenizer_verified': True,
                                 'cpu_smoke_verified': True, 'quality_benchmark_claimed': False},
                  'tools': tools['provenance'], 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                  'canonical_native_files_preserved': True,
                  'raw_text_client_limitation': current_recipe['raw_text_runtime_limitation'],
                  'benchmark_status': 'No benchmark score was produced by conversion or load/forward smoke.'}
        _write_json(output / MANIFEST_NAME, result)
        # Publishable derivative receipt exists and all payload bytes are checked
        # before removing the sole owned text intermediate. Native files remain.
        validate_export(output)
        _cleanup_owned_intermediate(output, state)
        emit('GGUF export verified locally; Q4_K_M and matching projector are ready for an independent private upload.')
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    exp = commands.add_parser('export')
    exp.add_argument('--native-dir', required=True)
    exp.add_argument('--output', required=True)
    exp.add_argument('--tools-cache', default=str(ROOT / '.llama-tools'))
    exp.add_argument('--converter-python')
    exp.add_argument('--max-seconds', type=float, default=14400)
    inspect = commands.add_parser('_inspect', help=argparse.SUPPRESS)
    inspect.add_argument('--model', required=True)
    inspect.add_argument('--native-dir', required=True)
    inspect.add_argument('--report', required=True)
    inspect.add_argument('--projector', action='store_true')
    for name in ('generate', 'run'):
        child = commands.add_parser(name)
        child.add_argument('--manifest', required=True)
        child.add_argument('--tokenizer-dir', default=str(ROOT))
        prompt = child.add_mutually_exclusive_group(required=True)
        prompt.add_argument('--prompt')
        prompt.add_argument('--prompt-file')
        child.add_argument('--output', required=True)
        child.add_argument('--tools-cache', default=str(ROOT / '.llama-tools'))
        child.add_argument('--backend', choices=('cpu', 'cuda', 'vulkan'), default='cpu')
        child.add_argument('--threads', type=int, default=2)
        child.add_argument('--context-size', type=int, default=None,
            help='Optional GGUF context budget. Default: verified native model context.')
        child.add_argument('--seed', type=int, default=3407)
        child.add_argument('--max-new-tokens', type=int, default=None,
            help='Optional output budget. Default: remaining configured context, ending at EOS.')
        child.add_argument('--max-seconds', type=float, default=None,
            help='Optional generation deadline. Default: no time cap.')
        child.add_argument('--no-thinking', dest='thinking', action='store_false', default=True)
    args = parser.parse_args(argv)
    if args.command == 'export':
        result = export(args.native_dir, args.output, tools_cache=args.tools_cache,
                        converter_python=args.converter_python, max_seconds=args.max_seconds)
    elif args.command == '_inspect':
        result = inspect_gguf(args.model, args.native_dir, projector=args.projector)
        _write_json(Path(args.report), result)
    else:
        from .gguf_backend import GGUFGenerator
        from harness.contracts import build_scene_messages
        from harness.cli import _render
        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
        prompt = args.prompt if args.prompt is not None else Path(args.prompt_file).read_text(encoding='utf-8')
        with GGUFGenerator(args.manifest, args.tokenizer_dir, tools_cache=args.tools_cache, backend=args.backend,
                           threads=args.threads, context_size=args.context_size, log_dir=output / 'runtime') as generator:
            result = generator.generate(build_scene_messages(prompt), seed=args.seed,
                max_new_tokens=args.max_new_tokens, max_seconds=args.max_seconds, thinking=args.thinking)
        (output / 'raw_response.txt').write_text(result['raw_response'], encoding='utf-8')
        if result['complete_html']:
            (output / 'scene.html').write_text(result['html'], encoding='utf-8')
            if args.command == 'run':
                result['render'] = _render(result['html'], output, run_id='gguf_generated_scene')
        result['success'] = result['complete_html'] and result['generation_complete'] and not result['generation_limit_reached']
        if args.command == 'run':
            result['success'] = result['success'] and result.get('render', {}).get('success', False)
        _write_json(output / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result.get('success', True) else 2


if __name__ == '__main__':
    if os.name != 'nt':
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        emit('Stopped by cancellation; owned conversion/server processes have been closed. No model publication was performed.')
        raise SystemExit(130)
