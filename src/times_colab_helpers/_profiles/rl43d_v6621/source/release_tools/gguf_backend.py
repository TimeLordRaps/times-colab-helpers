"""Local llama-server inference using canonical native chat/tokenizer IDs.

This module never downloads a model, starts a remote server, or uses a private
training/Drive cache. Transformers is used only for its CPU tokenizer; Torch is
not required. Raw llama.cpp text tokenization is deliberately bypassed.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

from .llama_tools import COMMIT, ensure_tools, emit as default_emit


def load_tokenizer(native_tokenizer_dir):
    from .gguf import verify_native
    verify_native(native_tokenizer_dir, tokenizer_only=True)
    if importlib.metadata.version('transformers') != '5.17.0':
        raise RuntimeError('The canonical tokenizer requires transformers==5.17.0 in the consumer environment.')
    if importlib.metadata.version('tokenizers') != '0.23.3':
        raise RuntimeError('The canonical tokenizer requires tokenizers==0.23.3 in the consumer environment.')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(native_tokenizer_dir), local_files_only=True, trust_remote_code=False)
    expected = (Path(native_tokenizer_dir) / 'chat_template.jinja').read_bytes().decode('utf-8')
    if tokenizer.chat_template != expected:
        raise ValueError('Canonical chat template was not loaded byte-for-byte.')
    return tokenizer


def verify_runtime_template(props, canonical_template):
    """Verify /props against the exact source representation of the pinned lexer.

    b12774 returns common_chat_template::source(), not raw GGUF metadata:
    common/jinja/lexer.cpp normalizes CRLF/CR to LF, then removes exactly one
    final LF when the original source ended in LF. common/chat.cpp retains
    lexer_result.source and tools/server/server-context.cpp exposes it in
    /props. The canonical template and GGUF metadata stay byte-exact; this
    comparison does not strip whitespace from either side or change a prompt.

    Source: https://github.com/ggml-org/llama.cpp/blob/
    171527522610996f5f0acf12334e185156ca8f44/common/jinja/lexer.cpp
    """
    if COMMIT != '171527522610996f5f0acf12334e185156ca8f44':
        raise ValueError('The runtime template representation must be reviewed for this llama.cpp commit.')
    if not isinstance(canonical_template, str) or not canonical_template:
        raise ValueError('A nonempty verified canonical chat template is required.')
    expected = canonical_template.replace('\r\n', '\n').replace('\r', '\n')
    if canonical_template.endswith('\n'):
        expected = expected[:-1]
    observed = props.get('chat_template')
    if not isinstance(observed, str):
        raise ValueError('The runtime did not expose its parsed chat template.')
    canonical_bytes, expected_bytes, observed_bytes = (
        text.encode('utf-8') for text in (canonical_template, expected, observed))
    canonical_sha = hashlib.sha256(canonical_bytes).hexdigest()
    expected_sha = hashlib.sha256(expected_bytes).hexdigest()
    observed_sha = hashlib.sha256(observed_bytes).hexdigest()
    if observed != expected:
        raise ValueError('Runtime chat template differs from the exact pinned lexer representation; '
                         'canonical SHA256=%s, expected runtime SHA256=%s, observed SHA256=%s.'
                         % (canonical_sha, expected_sha, observed_sha))
    return {'schema': 'rl43d-runtime-chat-template.v1', 'verified': True,
            'llama_cpp_commit': COMMIT,
            'representation': 'b12774_jinja_lexer_source',
            'canonical_template_sha256': canonical_sha,
            'canonical_template_bytes': len(canonical_bytes),
            'runtime_template_sha256': observed_sha,
            'runtime_template_bytes': len(observed_bytes),
            'canonical_source_modified': False}


class _LocalServer:
    def __init__(self, tools, model_path, *, mmproj=None, threads=2, context_size=None,
                 startup_seconds=600, log_dir=None, emit=default_emit):
        self.tools, self.model_path, self.mmproj = tools, Path(model_path).resolve(), mmproj
        if type(context_size) is not int or context_size < 1:
            raise ValueError('A resolved model context size is required before starting llama-server.')
        self.threads, self.context_size = int(threads), context_size
        self.startup_seconds, self.emit = float(startup_seconds), emit
        if not 1 <= self.threads <= 256:
            raise ValueError('Invalid CPU thread count or context size.')
        if not math.isfinite(self.startup_seconds) or self.startup_seconds <= 0:
            raise ValueError('A finite positive model-loading budget is required.')
        self.log_dir = Path(log_dir) if log_dir else Path(tempfile.mkdtemp(prefix='rl43d_llama_'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / 'llama-server.log'
        self.process, self._log = None, None
        self._close_lock = threading.Lock()
        self.props = None
        self.api_key = secrets.token_hex(32)
        # Deliberately bypass proxy environment variables for loopback traffic.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def start(self):
        with socket.socket() as port_socket:
            port_socket.bind(('127.0.0.1', 0))
            self.port = port_socket.getsockname()[1]
        self.url = 'http://127.0.0.1:%d' % self.port
        cmd = [self.tools['server'], '--model', str(self.model_path), '--host', '127.0.0.1',
               '--port', str(self.port), '--alias', 'rl43d-private-gguf', '--offline', '--no-webui',
               '--no-context-shift', '--fit', 'off', '--parallel', '1', '--ctx-size', str(self.context_size),
               '--threads', str(self.threads), '--threads-batch', str(self.threads),
               '--batch-size', '256', '--ubatch-size', '128', '--cache-ram', '0', '--ctx-checkpoints', '0',
               '--no-warmup', '--jinja', '--reasoning-format', 'none', '--skip-chat-parsing',
               '--gpu-layers', '0' if self.tools['provenance']['backend'] == 'cpu' else 'all']
        if self.mmproj:
            cmd += ['--mmproj', str(Path(self.mmproj).resolve()), '--no-mmproj-offload']
        else:
            cmd += ['--no-mmproj']
        env = {k: v for k, v in self.tools['env'].items()
               if not k.startswith('LLAMA_') and k not in {'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'}}
        env['LLAMA_API_KEY'] = self.api_key
        if self.tools['provenance']['backend'] == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        self._log = self.log_path.open('xb')
        started, last = time.monotonic(), time.monotonic()
        # Stay in the caller's process group: an MCP worker cancellation must
        # also reach this process. llama-server launches threads, not workers.
        self.process = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        try:
            while time.monotonic() - started < self.startup_seconds:
                if self.process.poll() is not None:
                    raise RuntimeError('llama-server failed to load the GGUF; inspect ' + str(self.log_path))
                try:
                    health = self.request('/health', timeout=1)
                    if health.get('status') == 'ok':
                        self.props = self.request('/props', timeout=10)
                        if (Path(self.props.get('model_path', '')).resolve() != self.model_path
                                or self.props.get('total_slots') != 1
                                or int(self.props.get('default_generation_settings', {}).get('n_ctx', 0)) != self.context_size):
                            raise ValueError('Local server identity or context did not match the requested GGUF.')
                        self.load_seconds = time.monotonic() - started
                        return self
                except urllib.error.HTTPError as exc:
                    if exc.code != 503:
                        raise
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                if time.monotonic() - last > 15:
                    self.emit('Loading the local GGUF (%ds); log %s' % (time.monotonic() - started, self.log_path))
                    last = time.monotonic()
                time.sleep(.25)
            raise TimeoutError('Local GGUF load exceeded its startup budget; no generation was started.')
        except BaseException:
            self.close()
            raise

    def request(self, path, value=None, *, timeout=30):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8') if value is not None else None
        request = urllib.request.Request(self.url + path, data=body,
            headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=timeout) as response:
            data = response.read(32 * 1024**2 + 1)
        if len(data) > 32 * 1024**2:
            raise ValueError('Local server response exceeded its bounded size.')
        return json.loads(data)

    @contextmanager
    def deadline(self, seconds):
        if seconds is None:
            # Owner did not set a time limit. MCP cancellation still terminates
            # the worker process group, including this owned llama-server.
            yield
            return
        expired = threading.Event()
        def stop():
            expired.set()
            self.close()
        timer = threading.Timer(seconds, stop)
        timer.daemon = True
        timer.start()
        try:
            yield
            if expired.is_set():
                raise TimeoutError('Generation deadline expired; the owned local server was stopped.')
        except Exception as exc:
            if expired.is_set():
                raise TimeoutError('Generation deadline expired; the owned local server was stopped.') from exc
            raise
        finally:
            timer.cancel()
            timer.join(timeout=10)
            if timer.is_alive():
                raise RuntimeError('Generation deadline watcher did not acknowledge exit.')

    def close(self):
        with self._close_lock:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            if self._log is not None:
                self._log.close()
                self._log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


def completion(server, tokenizer, messages, *, seed=3407, max_new_tokens=None, max_seconds=None,
               temperature=.6, top_p=.9, top_k=20, thinking=True):
    from harness.contracts import (encode_scene_prompt, extract_complete_html,
        remaining_generation_budget, validate_generation_budgets, HTML_EXTRACTION_VERSION)
    validate_generation_budgets(max_new_tokens, max_seconds)
    if (not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1
            or type(top_k) is not int or top_k < 0 or type(thinking) is not bool):
        raise ValueError('Invalid generation parameters or finite budgets.')
    encoded = encode_scene_prompt(tokenizer, messages, enable_thinking=thinking)
    prompt_ids = encoded['prompt_ids']
    available = server.context_size - len(prompt_ids)
    if available < 1:
        raise ValueError('The complete prompt exceeds the configured context; no prompt was truncated.')
    effective = remaining_generation_budget(server.context_size, len(prompt_ids), max_new_tokens)
    payload = {'prompt': prompt_ids, 'n_predict': effective, 'n_keep': len(prompt_ids),
               'seed': int(seed), 'temperature': float(temperature), 'top_p': float(top_p), 'top_k': top_k,
               'min_p': 0.0, 'typical_p': 1.0, 'repeat_penalty': 1.0, 'presence_penalty': 0.0,
               'frequency_penalty': 0.0, 'samplers': ['temperature', 'top_k', 'top_p'],
               'cache_prompt': False, 'stream': False, 'return_tokens': True, 'ignore_eos': False, 'stop': []}
    started = time.monotonic()
    with server.deadline(max_seconds):
        result = server.request('/completion', payload, timeout=None if max_seconds is None else max_seconds + 5)
    if not isinstance(result, dict) or not isinstance(result.get('content'), str):
        raise ValueError('The local server returned no completion record.')
    if result.get('truncated') is not False:
        raise ValueError('The local server did not establish an untruncated prompt/context.')
    tokens = result.get('tokens')
    if not isinstance(tokens, list) or any(type(i) is not int or not 0 <= i < 248320 for i in tokens):
        raise ValueError('The local server did not return valid generated token IDs.')
    if len(tokens) > effective:
        raise ValueError('The local server exceeded the requested completion token budget.')
    if 'tokens_evaluated' in result and result['tokens_evaluated'] != len(prompt_ids):
        raise ValueError('The local server evaluated a different number of prompt tokens.')
    stop = result.get('stop_type')
    if stop not in {'eos', 'limit', 'word'}:
        raise ValueError('The local server did not report a terminal completion state.')
    html = extract_complete_html(result['content'], inherited_thinking_open=encoded.get('inherited_thinking_open', False))
    elapsed = time.monotonic() - started
    return {'schema': 'rl43d-gguf-generation.v1', 'backend': 'llama.cpp', 'messages': messages,
            'prompt_ids': prompt_ids, 'prompt_ids_sha256': encoded['prompt_ids_sha256'],
            'completion_ids': tokens, 'raw_response': result['content'], 'html': html,
            'complete_html': bool(html), 'finish_reason': stop,
            'generation_limit_reached': stop == 'limit', 'eos_seen': stop == 'eos',
            'generation_complete': stop == 'eos', 'eos_token_ids': [248046, 248044],
            'seed': int(seed), 'enable_thinking': thinking,
            'sampling': {'temperature': temperature, 'top_p': top_p, 'top_k': top_k,
                         'sampler_order': ['temperature', 'top_k', 'top_p']},
            'prompt_tokens': len(prompt_ids), 'completion_tokens': len(tokens),
            'max_new_tokens_requested': max_new_tokens, 'max_new_tokens_effective': effective,
            'output_budget_policy': 'remaining_context' if max_new_tokens is None else 'explicit_operator_limit',
            'limit_reason': ('context_limit' if stop == 'limit' and effective == available else
                             'token_budget' if stop == 'limit' else None),
            'context_cap': server.context_size, 'prompt_truncated': False,
            'max_generation_seconds': max_seconds,
            'time_budget_kind': 'none' if max_seconds is None else 'owned_process_deadline',
            'time_budget_scope': 'generation request; excludes verified model loading',
            'elapsed_seconds': elapsed, 'model_load_seconds': server.load_seconds,
            'tokens_per_second': len(tokens) / elapsed if elapsed else None,
            'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode('utf-8')).hexdigest(),
            'tokenization_mode': 'canonical_transformers_5.17.0_token_ids',
            'raw_server_text_tokenizer_used': False, 'uses_peft': False,
            'inherited_thinking_open': encoded.get('inherited_thinking_open', False),
            'html_extraction_version': HTML_EXTRACTION_VERSION,
            'quality_benchmark_claimed': False, 'server_timings': result.get('timings', {})}


class GGUFGenerator:
    """One persistent, serialized local model instance; call close at shutdown."""
    def __init__(self, manifest_path, native_tokenizer_dir, *, tools_cache=None, backend='cpu', threads=2,
                 context_size=None, startup_seconds=600, log_dir=None, emit=default_emit):
        from .gguf import validate_export
        self.manifest_path = Path(manifest_path).resolve()
        if self.manifest_path.name != 'gguf_manifest.json':
            raise ValueError('Pass the exact gguf_manifest.json artifact, not another file in its directory.')
        self.emit = emit
        self.emit('Verifying the GGUF artifact and canonical tokenizer before loading.')
        self.manifest = validate_export(self.manifest_path.parent)
        self.tokenizer = load_tokenizer(native_tokenizer_dir)
        self.native_tokenizer_dir = Path(native_tokenizer_dir).resolve()
        from harness.contracts import model_context_limit
        model_config = json.loads((self.native_tokenizer_dir / 'config.json').read_text(encoding='utf-8'))
        self.model_context_cap = model_context_limit(self.tokenizer, model_config)
        if context_size is not None and (type(context_size) is not int or not 0 < context_size <= self.model_context_cap):
            raise ValueError('GGUF context size must be positive and no larger than the verified model context.')
        context_size = self.model_context_cap if context_size is None else context_size
        self.tools_cache = tools_cache or Path(__file__).resolve().parents[1] / '.llama-tools'
        self.options = dict(backend=backend, threads=threads, context_size=context_size,
                            startup_seconds=startup_seconds, log_dir=log_dir)
        self.server = None
        self._generation_lock = threading.Lock()
        self.identity = {'repo_id': self.manifest['source']['repo_id'],
                         'source_revision': self.manifest['source']['revision'],
                         'recipe_sha256': self.manifest['recipe_sha256'],
                         'quantization': 'Q4_K_M', 'storage_format': 'gguf',
                         'canonical_native_model': False, 'llama_cpp_commit': COMMIT,
                         'model_sha256': self.manifest['files']['model-Q4_K_M.gguf']['sha256'],
                         'model_context_cap': self.model_context_cap,
                         'quality_benchmark_claimed': False}

    def _load(self):
        if self.server is None:
            tools = ensure_tools(self.tools_cache, backend=self.options['backend'])
            self.server = _LocalServer(tools, self.manifest_path.parent / 'model-Q4_K_M.gguf',
                threads=self.options['threads'], context_size=self.options['context_size'],
                startup_seconds=self.options['startup_seconds'], log_dir=self.options['log_dir'], emit=self.emit).start()
            try:
                self.template_validation = verify_runtime_template(self.server.props, self.tokenizer.chat_template)
            except Exception:
                self.close()
                raise
        if self.server.process.poll() is not None:
            raise RuntimeError('The local server stopped; create a new generator before retrying.')

    def generate(self, messages, **kwargs):
        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError('This GGUF generator is already serving a request.')
        try:
            self._load()
            result = completion(self.server, self.tokenizer, messages, **kwargs)
            result['model'] = self.identity
            return result
        finally:
            self._generation_lock.release()

    def load(self):
        """Load once before an MCP worker announces readiness to its caller."""
        self._load()
        return self

    def close(self):
        if self.server is not None:
            self.server.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
