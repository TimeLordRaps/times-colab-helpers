"""CPU tests for the consumer contract; no model downloads or remote writes."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from harness import cli, contracts, inference


VALID_HTML = '<!doctype html><html><body><script type="module">const text="<not-html>";</script></body></html>'


def test_canonical_html_and_prompt_contract():
    messages = contracts.build_scene_messages({'prompt': 'A blue tower.', 'expected_objects': ['tower', 'ground']})
    assert messages[0]['role'] == 'system'
    assert contracts.THREE_MODULE_URL in messages[0]['content']
    assert 'Do not import addons' in messages[0]['content']
    assert messages[-1]['content'].endswith('- tower\n- ground')
    raw = 'some model reasoning\n```html\n' + VALID_HTML + '\n```'
    assert contracts.extract_complete_html(raw) == VALID_HTML
    assert contracts.extract_complete_html(VALID_HTML + VALID_HTML) == ''
    assert contracts.extract_complete_html('<think>' + VALID_HTML + '</think>\n```html\n' + VALID_HTML + '\n```') == VALID_HTML
    assert contracts.extract_complete_html('<html><body>truncated') == ''


@pytest.mark.parametrize('reasoning', [
    '<think><html>example</html></think>',
    '<think>Use a <script> and then <html><body>example</body></html>.</think>',
    ' \n<think>Plan a café with two cubes.</think>\n'])
def test_final_html_is_selected_after_valid_thinking(reasoning):
    assert contracts.extract_complete_html(reasoning + '\n```html\n' + VALID_HTML + '\n```') == VALID_HTML


@pytest.mark.parametrize('reasoning', [
    '<think>unclosed', '<think><think>nested</think>', '</think>orphan',
    '<THINK>malformed</THINK>', '<think attr="bad">bad</think>',
    '<think>one</think><think>two</think>', '<think>bad</think >',
    '<think>bad< /think>', '<think>bad</Think>'])
def test_malformed_or_ambiguous_thinking_boundaries_reject(reasoning):
    assert contracts.extract_complete_html(reasoning + '\n```html\n' + VALID_HTML + '\n```') == ''


def test_inherited_thinking_requires_explicit_flag_and_preserves_html_literals():
    raw = 'Plan <html>sample</html>.</think>\n```html\n' + VALID_HTML + '\n```'
    assert contracts.extract_complete_html(raw) == ''
    assert contracts.extract_complete_html(raw, inherited_thinking_open=True) == VALID_HTML
    assert contracts.extract_complete_html('<think>' + raw, inherited_thinking_open=True) == ''
    literal = '<html><body><script>const s="<think>unclosed";</script></body></html>'
    assert contracts.extract_complete_html('<think>plan</think>' + literal) == literal
    assert contracts.extract_complete_html(literal + '</think>') == ''


def test_context_resolution_uses_declared_text_model_and_tokenizer_limits():
    tok = SimpleNamespace(model_max_length=10**30)
    assert contracts.model_context_limit(tok, {'text_config': {'max_position_embeddings': 400000}}) == 400000
    tok.model_max_length = 100000
    assert contracts.model_context_limit(tok, {'text_config': {'max_position_embeddings': 400000}}) == 100000
    assert contracts.model_context_limit(tok, SimpleNamespace(max_position_embeddings=50000)) == 50000
    with pytest.raises(ValueError, match='max_position_embeddings'):
        contracts.model_context_limit(tok, {})
    assert contracts.remaining_generation_budget(262144, 999) == 261145
    assert contracts.remaining_generation_budget(262144, 999, 131072) == 131072
    assert contracts.remaining_generation_budget(100, 99, 131072) == 1
    for prompt in (0, 100, 101):
        with pytest.raises(ValueError, match='no prompt truncation'):
            contracts.remaining_generation_budget(100, prompt)


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))
    def __getitem__(self, key):
        row, column = key
        if isinstance(row, slice):
            return FakeTensor([r[column] for r in self.rows[row]])
        return SimpleNamespace(tolist=lambda: self.rows[row][column])


class FakeTokenizer:
    model_max_length = 262144
    pad_token_id = None
    eos_token_id = 248044
    eos_token = '<|im_end|>'
    chat_template = 'retained local template'
    calls = []
    @property
    def pad_token(self):
        return self.eos_token
    @pad_token.setter
    def pad_token(self, value):
        assert value == self.eos_token
        self.pad_token_id = self.eos_token_id
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        self.calls.append((add_generation_prompt, tokenize, enable_thinking))
        prefix = '<|im_start|>assistant\n' + ('' if enable_thinking else '<think></think>')
        return 'serialized prompt\n' + (prefix if add_generation_prompt else '')
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [11, 12, 13]
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is True and clean_up_tokenization_spaces is False
        return '```html\n' + VALID_HTML + '\n```'


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    root = tmp_path / 'model'
    root.mkdir()
    data = {name: ('fixture ' + name).encode() for name in inference.NATIVE_NAMES}
    data['config.json'] = json.dumps({'model_type': 'qwen3_5', 'architectures': ['Qwen3_5ForConditionalGeneration'],
        'use_cache': False, 'text_config': {'use_cache': False}}).encode()
    data['model.safetensors.index.json'] = json.dumps({'weight_map': {str(i): name for i, name in enumerate(sorted(inference.WEIGHTS))}}).encode()
    files = {}
    for name, raw in data.items():
        (root / name).write_bytes(raw)
        files[name] = {'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    manifest = {'campaign_hash': inference.CAMPAIGN, 'checkpoint_sha256': inference.CHECKPOINT,
                'selected_step': 256, 'files': files}
    raw = json.dumps(manifest, sort_keys=True).encode()
    (root / 'native_release_manifest.json').write_bytes(raw)
    monkeypatch.setattr(inference, 'NATIVE_MANIFEST_SHA256', hashlib.sha256(raw).hexdigest())
    return root


def test_native_inventory_validation_and_no_adapter_fallback(local_model):
    result = inference.check_model(local_model)
    assert result['ready'] and len(result['size_only_files']) == 10 and not result['all_native_bytes_verified']
    full = inference.check_model(local_model, verify_weights=True)
    assert full['all_native_bytes_verified'] and len(full['byte_verified_files']) == 19
    (local_model / 'adapter_config.json').write_text('{}')
    with pytest.raises(ValueError, match='Conflicting adapter'):
        inference.check_model(local_model, verify_weights=True)


def test_corrupt_weight_cannot_load(local_model):
    path = local_model / sorted(inference.WEIGHTS)[0]
    original = path.read_bytes()
    path.write_bytes(b'!' + original[1:])
    with pytest.raises(ValueError, match='checksum differs'):
        inference.check_model(local_model, verify_weights=True)


@pytest.fixture
def backend(monkeypatch):
    calls = {'processor': [], 'model': [], 'generate': [], 'seed': []}
    tokenizer = FakeTokenizer()
    tokenizer.calls = []
    model = SimpleNamespace(device='cpu', config=SimpleNamespace(use_cache=False,
        text_config=SimpleNamespace(use_cache=False, max_position_embeddings=262144)),
        generation_config=SimpleNamespace(eos_token_id=[248046, 248044]), peft_config=None)
    model.eval = lambda: calls.update(eval=True)
    model.parameters = lambda: [SimpleNamespace(requires_grad_=lambda flag: calls.update(requires_grad=flag))]
    def generate(**kwargs):
        calls['generate'].append(kwargs)
        return FakeTensor([kwargs['input_ids'].rows[0] + [101, 102, 248044]])
    model.generate = generate
    def processor_load(source, **kwargs):
        calls['processor'].append((source, kwargs))
        return SimpleNamespace(tokenizer=tokenizer)
    def model_load(source, **kwargs):
        calls['model'].append((source, kwargs))
        return model
    torch = SimpleNamespace(bfloat16='bf16', float32='fp32', long='long',
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True, current_device=lambda: 0,
            mem_get_info=lambda device: (5_000_000_000, 24_000_000_000), get_device_name=lambda device: 'fixture CUDA GPU'),
        tensor=lambda rows, **kwargs: FakeTensor(rows), ones_like=lambda x: FakeTensor([[1] * x.shape[1]]),
        equal=lambda x, y: x.rows == y.rows, manual_seed=lambda seed: calls['seed'].append(seed),
        random=SimpleNamespace(fork_rng=lambda **kwargs: nullcontext()), inference_mode=lambda: nullcontext())
    transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=processor_load),
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=model_load),
        GenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    return SimpleNamespace(calls=calls, model=model, tokenizer=tokenizer, torch=torch)


def test_local_native_loader_and_actual_generation_contract(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cuda')
    for key in ('processor', 'model'):
        source, kwargs = backend.calls[key][0]
        assert source == str(local_model) and kwargs['local_files_only'] is True and kwargs['trust_remote_code'] is False
    assert backend.calls['model'][0][1]['dtype'] == 'bf16'
    assert backend.calls['model'][0][1]['attn_implementation'] == 'sdpa'
    assert backend.calls['eval'] and backend.calls['requires_grad'] is False
    assert backend.model.config.use_cache and backend.model.config.text_config.use_cache
    result = generator.generate(contracts.build_scene_messages('A blue tower.'))
    assert result['complete_html'] and result['finish_reason'] == 'eos' and not result['generation_limit_reached']
    assert result['enable_thinking'] and result['sampling'] == {'temperature': .6, 'top_p': .9, 'top_k': 20, 'do_sample': True}
    assert result['prompt_truncated'] is False and result['completion_ids'] == [101, 102, 248044]
    assert result['time_budget_kind'] == 'none' and result['max_generation_seconds'] is None
    assert result['output_budget_policy'] == 'remaining_context'
    assert result['hardware']['name'] == 'fixture CUDA GPU' and result['hardware']['total_vram_bytes'] == 24_000_000_000
    config = backend.calls['generate'][0]['generation_config']
    assert config.use_cache is True and config.max_new_tokens == 262144 - 3 and config.eos_token_id == [248046, 248044]
    assert config.max_time is None
    assert backend.tokenizer.calls == [(True, False, True), (False, False, True)]
    assert backend.calls['seed'] == [3407]


def test_cpu_is_explicit_and_full_precision(local_model, backend):
    backend.torch.cuda.is_available = lambda: False
    with pytest.raises(RuntimeError, match='explicit --device cpu'):
        inference.LocalGenerator(local_model, device='auto')
    inference.LocalGenerator(local_model, device='cpu')
    assert backend.calls['model'][0][1]['dtype'] == 'fp32'
    assert backend.calls['model'][0][1]['device_map'] == {'': 'cpu'}


def test_prompt_limit_is_not_silently_truncated(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cpu')
    backend.tokenizer.model_max_length = 3
    with pytest.raises(ValueError, match='no prompt truncation'):
        generator.generate(contracts.build_scene_messages('too long'))
    assert backend.calls['generate'] == []


def test_generation_limit_does_not_claim_complete_generation(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cpu')
    backend.model.generate = lambda **kwargs: FakeTensor([kwargs['input_ids'].rows[0] + [101, 102]])
    result = generator.generate(contracts.build_scene_messages('scene'), max_new_tokens=2)
    assert result['complete_html'] and result['generation_limit_reached'] and result['finish_reason'] == 'token_budget'


def test_native_context_exhaustion_is_not_success_without_eos(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cpu')
    backend.tokenizer.model_max_length = 5
    backend.model.generate = lambda **kwargs: FakeTensor([kwargs['input_ids'].rows[0] + [101, 102]])
    result = generator.generate(contracts.build_scene_messages('scene'))
    assert result['max_new_tokens_effective'] == 2 and result['max_new_tokens_requested'] is None
    assert result['finish_reason'] == 'context_limit' and result['generation_limit_reached'] is True


def test_explicit_native_limits_are_recorded_and_not_capped_at_8192(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cpu')
    result = generator.generate(contracts.build_scene_messages('scene'), max_new_tokens=131072, max_seconds=20000)
    config = backend.calls['generate'][0]['generation_config']
    assert config.max_new_tokens == 131072 and config.max_time == 20000
    assert result['output_budget_policy'] == 'explicit_operator_limit'
    assert result['time_budget_kind'] == 'transformers_max_time_cooperative'


def test_no_thinking_is_explicit(local_model, backend):
    generator = inference.LocalGenerator(local_model, device='cpu')
    result = generator.generate(contracts.build_scene_messages('scene'), thinking=False)
    assert result['enable_thinking'] is False
    assert backend.tokenizer.calls == [(True, False, False), (False, False, False)]


def test_existing_output_is_preserved(tmp_path, capsys):
    path = tmp_path / 'existing'
    path.mkdir()
    (path / 'sentinel').write_text('unchanged')
    assert cli.main(['smoke', '--output', str(path)]) == 1
    assert list(path.iterdir()) == [path / 'sentinel'] and (path / 'sentinel').read_text() == 'unchanged'
    assert json.loads(capsys.readouterr().out)['status'] == 'error'


def test_bad_html_does_not_get_replaced_with_fixture(tmp_path, capsys, monkeypatch):
    source = tmp_path / 'truncated.html'
    source.write_text('<html>truncated')
    called = []
    monkeypatch.setattr(cli, '_render', lambda *args, **kwargs: called.append(True))
    output = tmp_path / 'render'
    assert cli.main(['render', '--html', str(source), '--output', str(output)]) == 1
    assert not called and not (output / 'scene.html').exists()
    assert 'No substitute scene' in json.loads(capsys.readouterr().out)['error']['message']


def generation(complete=True, limited=False):
    return {'raw_response': ('```html\n' + VALID_HTML + '\n```') if complete else 'incomplete real output',
            'html': VALID_HTML if complete else '', 'complete_html': complete,
            'finish_reason': 'token_budget' if limited else 'eos', 'generation_limit_reached': limited}


def test_bounded_repairs_preserve_actual_outputs_and_feedback(tmp_path, monkeypatch, capsys):
    calls = []
    class Stub:
        identity = {'native': True}
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return generation()
    render_calls = []
    def render(*args, **kwargs):
        render_calls.append(True)
        return {'success': len(render_calls) > 1, 'status': 'program_error' if len(render_calls) == 1 else 'ok',
            'reason': 'javascript_exception' if len(render_calls) == 1 else 'webgl_canvas_captured',
            'page_errors': ['ReferenceError: camera is not defined'] if len(render_calls) == 1 else [],
            'frame_paths': []}
    monkeypatch.setattr(cli, 'LocalGenerator', Stub)
    monkeypatch.setattr(cli, '_render', render)
    output = tmp_path / 'run'
    assert cli.main(['run', '--prompt', 'A scene.', '--repair-attempts', '2', '--output', str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['attempt_count'] == 2 and result['quality_benchmark_claimed'] is False
    assert calls[0][1]['seed'] == 3407 and calls[1][1]['seed'] == 3408
    assert calls[1][0][-2]['content'] == generation()['raw_response']
    assert 'camera is not defined' in calls[1][0][-1]['content']
    assert (output / 'attempt_00/raw_response.txt').read_text() == generation()['raw_response']
    assert (output / 'attempt_00/repair_feedback.json').is_file()
    assert (output / 'attempt_01/generation.json').is_file()


def test_infrastructure_failure_does_not_spend_another_generation(tmp_path, monkeypatch, capsys):
    calls = []
    class Stub:
        identity = {}
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, *args, **kwargs):
            calls.append(True)
            return generation()
    monkeypatch.setattr(cli, 'LocalGenerator', Stub)
    monkeypatch.setattr(cli, '_render', lambda *args, **kwargs: {'success': False, 'status': 'infrastructure_error',
        'reason': 'renderer_startup_failed', 'failure_scope': 'environment', 'frame_paths': []})
    assert cli.main(['run', '--prompt', 'scene', '--repair-attempts', '3', '--output', str(tmp_path / 'run')]) == 2
    assert len(calls) == 1 and json.loads(capsys.readouterr().out)['success'] is False


def test_default_has_no_hidden_repair_loop(tmp_path, monkeypatch, capsys):
    calls = []
    class Stub:
        identity = {}
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, *args, **kwargs):
            calls.append(True)
            return generation(complete=False, limited=True)
    monkeypatch.setattr(cli, 'LocalGenerator', Stub)
    assert cli.main(['run', '--prompt', 'scene', '--output', str(tmp_path / 'run')]) == 2
    result = json.loads(capsys.readouterr().out)
    assert len(calls) == 1 and result['repair_attempts_requested'] == 0
    assert result['status'] == 'incomplete_generation' and result['html_path'] is None


def test_unknown_stop_without_eos_is_not_claimed_complete(tmp_path, monkeypatch, capsys):
    class Stub:
        identity = {}
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, *args, **kwargs):
            result = generation()
            result['finish_reason'] = 'model_stop_without_eos'
            return result
    monkeypatch.setattr(cli, 'LocalGenerator', Stub)
    monkeypatch.setattr(cli, '_render', lambda *args, **kwargs: {'success': True, 'status': 'ok', 'frame_paths': []})
    assert cli.main(['run', '--prompt', 'scene', '--output', str(tmp_path / 'run')]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'incomplete_generation' and result['html_path'] is not None
    assert result['attempts'][0]['render']['success'] is True and result['success'] is False


def test_doctor_uses_package_metadata_without_backend_imports(local_model, monkeypatch):
    before = set(sys.modules)
    monkeypatch.setattr(inference, 'check_harness', lambda root: {'verified': True})
    monkeypatch.setattr(inference, 'bundled_three', lambda root: b'verified fixture')
    monkeypatch.setattr(inference.importlib.metadata, 'version', lambda name: {'transformers': '5.17.0', 'playwright': '1.64.1'}.get(name, '1'))
    report = inference.doctor(local_model)
    assert report['ready'] and not report['gpu_allocation_performed'] and not report['model_loaded']
    assert not ({'torch', 'transformers'} & (set(sys.modules) - before))


def test_cli_rejects_unbounded_repairs():
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args(['run', '--prompt', 'scene', '--repair-attempts', '4'])
    assert error.value.code == 2
