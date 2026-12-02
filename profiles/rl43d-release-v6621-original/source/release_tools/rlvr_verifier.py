"""Executable HTML RL verification with typed unknown outcomes and frozen evidence.

Positive reward requires response format, Nu HTML conformance, Acorn JavaScript
syntax, restricted browser execution, nonblank captures, and visual checklist
acceptance. A browser's error recovery is never called HTML conformance.
"""
from __future__ import annotations

import asyncio
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

from .rlvr_judge import compile_checklist, digest, judge_frames, write_json

THINK_OPEN, THINK_CLOSE = 248068, 248069
THINK_LIKE = re.compile(r'<\s*/?\s*think(?=[^A-Za-z0-9_:-]|$)', re.IGNORECASE)


def strict_response(sample, config=None):
    """Token-aware thinking count; final fenced document is opaque after split."""
    config = config or {}
    contract = config.get('response_contract', {})
    open_id = contract.get('think_open_token_id', THINK_OPEN)
    close_id = contract.get('think_close_token_id', THINK_CLOSE)
    raw, ids = sample.get('raw'), sample.get('completion_ids')
    inherited = sample.get('inherited_thinking_open', False)
    if not isinstance(raw, str) or not isinstance(ids, list) or any(type(v) is not int or v < 0 for v in ids):
        return {'valid': False, 'reason': 'missing_canonical_response_tokens'}
    if type(inherited) is not bool:
        return {'valid': False, 'reason': 'malformed_inherited_thinking_flag'}
    if not sample.get('eos_seen') or sample.get('finish_reason') != 'eos':
        return {'valid': False, 'reason': 'incomplete_generation'}
    text = raw.lstrip()
    if inherited:
        prompt_ids = sample.get('prompt_ids')
        if not isinstance(prompt_ids, list) or open_id not in prompt_ids:
            return {'valid': False, 'reason': 'inherited_opening_without_prompt_evidence'}
        last_open = len(prompt_ids)-1-prompt_ids[::-1].index(open_id)
        if close_id in prompt_ids[last_open+1:] or open_id in ids[:ids.index(close_id) if close_id in ids else len(ids)]:
            return {'valid': False, 'reason': 'ambiguous_inherited_opening'}
        start = 0
    elif text.startswith('<think>'):
        start = len('<think>')
    else:
        return {'valid': False, 'reason': 'missing_thinking_open'}
    boundary = THINK_LIKE.search(text, start)
    if boundary is None or not text.startswith('</think>', boundary.start()):
        return {'valid': False, 'reason': 'malformed_nested_or_unclosed_thinking'}
    thought = text[start:boundary.start()]
    final = text[boundary.start()+len('</think>'):].strip()
    fence = re.fullmatch(r'```html[ \t]*\r?\n(.*?)\r?\n```', final, re.DOTALL)
    if fence is None:
        return {'valid': False, 'reason': 'final_answer_must_be_one_html_fence'}
    document = fence.group(1)
    from harness.contracts import extract_complete_html
    extracted = extract_complete_html(document)
    if not extracted or extracted.strip() != document.strip():
        return {'valid': False, 'reason': 'missing_or_ambiguous_complete_document'}
    if close_id not in ids:
        return {'valid': False, 'reason': 'missing_thinking_close_token'}
    end = ids.index(close_id)
    if inherited:
        thinking_count = end
    else:
        if open_id not in ids[:end]:
            return {'valid': False, 'reason': 'missing_thinking_open_token'}
        begin = ids.index(open_id)
        if open_id in ids[begin+1:end]:
            return {'valid': False, 'reason': 'nested_thinking_tokens'}
        thinking_count = end-begin-1
    maximum = config.get('operator_budgets', {}).get('maximum_thinking_tokens', 49152)
    if thinking_count > maximum:
        return {'valid': False, 'reason': 'registered_thinking_budget_exceeded', 'thinking_tokens': thinking_count}
    return {'valid': True, 'reason': 'strict_format_valid', 'html': document, 'thinking': thought,
            'thinking_tokens': thinking_count, 'html_sha256': hashlib.sha256(document.encode()).hexdigest()}


class ScriptCollector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.scripts, self.current = [], None

    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            if self.current is not None:
                raise ValueError('Nested script element.')
            self.current = {'attrs': dict(attrs), 'body': ''}

    def handle_endtag(self, tag):
        if tag == 'script' and self.current is not None:
            self.scripts.append(self.current)
            self.current = None

    def handle_data(self, data):
        if self.current is not None:
            self.current['body'] += data

    def handle_entityref(self, name):
        if self.current is not None:
            self.current['body'] += '&' + name + ';'

    def handle_charref(self, name):
        if self.current is not None:
            self.current['body'] += '&#' + name + ';'


def scripts_from_html(document):
    parser = ScriptCollector()
    parser.feed(document)
    parser.close()
    if parser.current is not None:
        raise ValueError('Unclosed script element.')
    return parser.scripts


# This is parser code, not eval of generated JavaScript. Acorn never executes it.
ACORN_ANALYSIS = r'''
const fs=require('fs'); const input=JSON.parse(fs.readFileSync(0,'utf8'));
let acorn; try {acorn=require(input.acorn_module||'acorn')} catch(e) {
 process.stdout.write(JSON.stringify({infrastructure_error:'Acorn module unavailable: '+e.message})); process.exit(2);}
function tokenRows(code,sourceType) {let tokens=[];acorn.parse(code,{ecmaVersion:'latest',sourceType,onToken:tokens});
 return tokens.filter(t=>t.type.label!=='eof').map(t=>({label:t.type.label,raw:code.slice(t.start,t.end),start:t.start,end:t.end}));}
function nodeCount(node) {if(!node||typeof node!=='object')return 0;let n=typeof node.type==='string'?1:0;
 for(const [k,v]of Object.entries(node)){if(k==='start'||k==='end'||k==='loc')continue;
  if(Array.isArray(v)){for(const x of v)n+=nodeCount(x)}else if(v&&typeof v==='object')n+=nodeCount(v)}return n;}
function eligible(code,sourceType){let ast=acorn.parse(code,{ecmaVersion:'latest',sourceType});let tokens=tokenRows(code,sourceType);let nodes=[];
 function walk(n){if(!n||typeof n!=='object')return;
  if(n.type&&(/Statement$|Declaration$/.test(n.type))&&n.type!=='ImportDeclaration'&&n.type!=='EmptyStatement'){
   const ts=tokens.filter(t=>t.start>=n.start&&t.end<=n.end);const fragment=code.slice(n.start,n.end);
   const boilerplate=/^(?:renderer\.(?:setSize|setPixelRatio|render)|document\.body\.appendChild)\s*\(/.test(fragment.trim())||
     /^\s*(?:const|let|var)\s+\w+\s*=\s*new\s+THREE\.(?:Scene|WebGLRenderer)\s*\(/.test(fragment);
   if(!boilerplate&&nodeCount(n)>=input.min_ast_nodes&&ts.length>=input.min_lexical_tokens)nodes.push({start:n.start,end:n.end,nodes:nodeCount(n),tokens:ts});}
  for(const [k,v]of Object.entries(n)){if(k==='start'||k==='end'||k==='loc')continue;
   if(Array.isArray(v)){for(const x of v)walk(x)}else if(v&&typeof v==='object')walk(v)}}walk(ast);
 // Innermost qualifying units avoid rewarding a whole copied document as many nested spans.
 const leaves=nodes.filter(n=>!nodes.some(m=>m!==n&&m.start>=n.start&&m.end<=n.end));
 return {tokens,units:leaves};}
let result={parser:'acorn',version:acorn.version,scripts:[],thought_tokens:[]};
try {for(const s of input.scripts){const x=eligible(s.body,s.source_type);result.scripts.push(x)}}
catch(e){const syntax=e instanceof SyntaxError;
 process.stdout.write(JSON.stringify(syntax?{syntax_error:String(e.message),parser:'acorn',version:acorn.version}:
 {infrastructure_error:'Acorn analysis failure: '+String(e.message),parser:'acorn',version:acorn.version}));process.exit(syntax?1:2)}
for(const s of input.thought_scripts){try{result.thought_tokens.push(tokenRows(s.body,s.source_type))}catch(e){}}
process.stdout.write(JSON.stringify(result));
'''


def javascript_and_consistency(document, thought, config):
    verification, trace = config.get('verification', {}), config.get('trace_consistency', {})
    scripts = []
    try:
        for record in scripts_from_html(document):
            attrs, body = record['attrs'], record['body']
            kind = attrs.get('type', '').strip().lower()
            if attrs.get('src'):
                continue  # The renderer independently enforces the external dependency contract.
            if kind in ('application/json', 'importmap', 'application/ld+json'):
                json.loads(body)
            elif kind in ('', 'module', 'text/javascript', 'application/javascript'):
                scripts.append({'body': body, 'source_type': 'module' if kind == 'module' else 'script'})
            elif body.strip():
                return {'status': 'fail', 'reason': 'unsupported_inline_script_type'}
    except (ValueError, json.JSONDecodeError) as exc:
        return {'status': 'fail', 'reason': 'script_extraction_or_json_error', 'error': str(exc)}
    if not scripts:
        return {'status': 'fail', 'reason': 'no_inline_executable_scene_script'}
    thought_scripts = []
    for kind, body in re.findall(r'```(javascript|js|html)\s*\n(.*?)\n```', thought, flags=re.DOTALL|re.IGNORECASE):
        if kind.lower() == 'html':
            try:
                thought_scripts.extend({'body': r['body'], 'source_type': 'module' if r['attrs'].get('type') == 'module' else 'script'}
                                       for r in scripts_from_html(body))
            except ValueError:
                continue
        else:
            thought_scripts.append({'body': body, 'source_type': 'module'})
    # Unfenced whole-code thoughts are admitted only if Acorn parses them. Prose
    # never undergoes regex-based lossy pseudo-code normalization.
    thought_scripts.append({'body': thought, 'source_type': 'module'})
    node = verification.get('node', 'node')
    payload = {'scripts': scripts, 'thought_scripts': thought_scripts,
        'min_ast_nodes': trace.get('min_ast_nodes', 8), 'min_lexical_tokens': trace.get('min_lexical_tokens', 16),
        'acorn_module': verification.get('acorn_module')}
    try:
        result = subprocess.run([node, '-e', ACORN_ANALYSIS], input=json.dumps(payload),
            text=True, capture_output=True, timeout=verification.get('timeout_seconds', 60), check=False)
        parsed = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {'status': 'unknown', 'reason': 'javascript_checker_unavailable', 'error': str(exc)}
    if result.returncode == 2 or 'infrastructure_error' in parsed:
        return {'status': 'unknown', 'reason': 'javascript_checker_unavailable', 'error': parsed.get('infrastructure_error')}
    if result.returncode == 1 and 'syntax_error' in parsed:
        return {'status': 'fail', 'reason': 'javascript_syntax_error', 'error': parsed['syntax_error']}
    if result.returncode != 0 or 'scripts' not in parsed:
        return {'status': 'unknown', 'reason': 'javascript_checker_invalid_protocol'}
    if parsed.get('version') != verification.get('acorn_version', '8.15.0'):
        return {'status': 'unknown', 'reason': 'javascript_checker_version_mismatch'}
    thought_rows = [[(v['label'], v['raw']) for v in rows] for rows in parsed['thought_tokens']]
    covered, eligible, matches = set(), set(), []
    seen_units = set()
    for script_index, script in enumerate(parsed['scripts']):
        for unit in script['units']:
            tokens = unit['tokens']
            signature = [(v['label'], v['raw']) for v in tokens]
            indices = {(script_index, v['start'], v['end']) for v in tokens}
            eligible.update(indices)
            # Identical copied snippets do not generate multiple rewarded spans.
            key = tuple(signature)
            if key in seen_units:
                continue
            found = any(any(rows[start:start+len(signature)] == signature
                            for start in range(max(0, len(rows)-len(signature)+1))) for rows in thought_rows)
            if found:
                seen_units.add(key)
                covered.update(indices)
                matches.append({'script_index': script_index, 'span': [unit['start'], unit['end']],
                                'ast_nodes': unit['nodes'], 'token_count': len(tokens)})
    coverage_target, span_target = trace.get('partial_coverage_target', .2), trace.get('distinct_span_target', 3)
    if not 0 < coverage_target <= 1 or type(span_target) is not int or span_target < 1:
        raise ValueError('Invalid registered consistency score parameters.')
    score = min(len(covered)/len(eligible)/coverage_target, 1)*min(len(matches)/span_target, 1) if eligible else 0.
    return {'status': 'pass', 'reason': 'javascript_syntax_valid', 'parser': parsed['parser'], 'parser_version': parsed['version'],
        'C': score, 'consistency': {'name': 'parser_verified_javascript_trace_consistency',
            'claim': 'text/code consistency only; not causal faithfulness', 'matched_final_tokens': len(covered),
            'eligible_final_tokens': len(eligible), 'distinct_matches': matches,
            'eligible_units': 'innermost qualifying JavaScript AST statement/declaration',
            'html_css_units_implemented': False, 'trivia_normalization': 'Acorn token boundaries only; literal lexemes preserved'}}


def find_vnu(config):
    explicit = config.get('verification', {}).get('vnu_jar')
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    spec = importlib.util.find_spec('html5validator')
    if spec and spec.origin:
        for path in (Path(spec.origin).parent / 'vnu.jar',
                     Path(spec.origin).parent.parent / 'vnujar' / 'vnu.jar'):
            if path.is_file():
                return path
    return None


def html_conformance(document_path, config):
    verification = config.get('verification', {})
    jar = find_vnu(config)
    if jar is None:
        return {'status': 'unknown', 'reason': 'nu_html_checker_unavailable'}
    expected = verification.get('vnu_jar_sha256')
    jar_sha = hashlib.sha256(jar.read_bytes()).hexdigest()
    if expected and jar_sha != expected:
        return {'status': 'unknown', 'reason': 'nu_html_checker_hash_mismatch'}
    try:
        result = subprocess.run([verification.get('java', 'java'), '-jar', str(jar),
            '--format', 'json', '--stdout', '--errors-only', '--html', str(document_path)],
            text=True, capture_output=True, timeout=verification.get('timeout_seconds', 60), check=False)
        report = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {'status': 'unknown', 'reason': 'nu_html_checker_execution_error', 'error': str(exc)}
    if result.returncode not in (0, 1) or not isinstance(report, dict) or not isinstance(report.get('messages'), list):
        return {'status': 'unknown', 'reason': 'nu_html_checker_protocol_error', 'stderr': result.stderr[-4000:]}
    errors = [v for v in report['messages'] if v.get('type') in ('error', 'non-document-error')]
    if any(v.get('type') == 'non-document-error' for v in errors):
        return {'status': 'unknown', 'reason': 'nu_html_checker_non_document_error', 'messages': errors}
    if result.returncode and not errors:
        return {'status': 'unknown', 'reason': 'nu_html_checker_exit_without_document_error'}
    return {'status': 'fail' if errors else 'pass', 'reason': 'html_conformance_error' if errors else 'nu_html_conformance_pass',
            'checker': 'Nu HTML Checker', 'checker_jar_sha256': jar_sha, 'messages': report['messages']}


def nonblank_frames(paths):
    from PIL import Image, ImageStat
    records = []
    for path in paths:
        with Image.open(path) as original:
            image = original.convert('RGB')
            deviation = max(ImageStat.Stat(image).stddev)
            extrema = image.getextrema()
            dynamic = max(hi-lo for lo, hi in extrema)
            # This gate only rules out flat/near-flat captures. Visual judgment
            # decides whether actual requested objects are visible.
            passed = deviation >= 3 and dynamic >= 16
            records.append({'path': str(path), 'max_channel_stddev': deviation,
                            'max_channel_range': dynamic, 'nonblank': passed})
    return {'status': 'pass' if records and all(v['nonblank'] for v in records) else 'fail',
            'reason': 'nonblank_captures' if records and all(v['nonblank'] for v in records) else 'blank_or_missing_capture',
            'captures': records}


class Verifier:
    def __init__(self, config, output_dir, judge):
        self.config, self.output_dir, self.judge = config, Path(output_dir), judge
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._preflight = None

    def _renderer(self, directory):
        from harness.inference import bundled_three
        from harness.rendering import ThreeJSRenderer
        return ThreeJSRenderer(directory, dependency_bytes=bundled_three(), preflight_attempts=1, frame_count=3)

    def preflight(self):
        directory = self.output_dir / 'verifier_preflight'
        directory.mkdir(exist_ok=True)
        document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Canary</title></head><body><script>const x = 1;</script></body></html>'
        path = directory / 'known_valid.html'
        path.write_text(document, encoding='utf-8')
        html = html_conformance(path, self.config)
        invalid_path = directory / 'known_invalid.html'
        invalid_path.write_text('<!doctype html><html><head><title>x</title></head><body><p><div>broken nesting</p></div></body></html>', encoding='utf-8')
        invalid_html = html_conformance(invalid_path, self.config)
        javascript = javascript_and_consistency(document, '', self.config)
        invalid_javascript = javascript_and_consistency(document.replace('const x = 1;', 'const = ;'), '', self.config)
        renderer = self._renderer(directory / 'browser')
        browser = asyncio.run(renderer.preflight())
        self._preflight = {'schema': 'rl43d-rlvr-verifier-health.v1', 'html': html, 'javascript': javascript,
            'invalid_html_canary': invalid_html, 'invalid_javascript_canary': invalid_javascript,
            'browser': browser, 'ok': html['status'] == 'pass' and invalid_html['status'] == 'fail' and javascript['status'] == 'pass' and invalid_javascript['status'] == 'fail' and browser.get('valid') is True,
            'checked_at_unix': time.time()}
        write_json(directory / 'receipt.json', self._preflight)
        if not self._preflight['ok']:
            raise RuntimeError('Verifier environment canaries failed; see ' + str(directory / 'receipt.json'))
        return self._preflight

    def prepare_tasks(self, tasks):
        prepared = []
        for index, task in enumerate(tasks):
            if task.get('mandatory_checks'):
                raise ValueError('This registered static-scene verifier does not implement additional behavior checks.')
            identity = digest({'prompt': task['prompt'], 'task_id': task.get('task_id', task.get('id', index))})
            path = self.output_dir / 'frozen_checklists' / (identity + '.json')
            if path.is_file():
                checklist = json.loads(path.read_text())
                body = {key: value for key, value in checklist.items() if key != 'sha256'}
                if checklist.get('sha256') != digest(body) or checklist.get('prompt_sha256') != hashlib.sha256(task['prompt'].encode()).hexdigest():
                    raise ValueError('Frozen checklist identity differs; refusing silent regeneration.')
            else:
                checklist = compile_checklist(self.judge, task)
                write_json(path, checklist)
            prepared.append({**task, 'frozen_checklist': checklist, 'checklist_path': str(path)})
        return prepared

    def render_document(self, document, directory):
        renderer = self._renderer(directory)
        outcome = asyncio.run(renderer.render(document, run_id='attempt'))
        return outcome.to_dict()

    @staticmethod
    def frame_manifest(render):
        return [{'frame_id': f'frame_{index+1}', 'path': str(path),
                 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                 'camera_action': render['view_actions'][index],
                 'camera_action_is_attempted_input_not_guaranteed_camera_motion': True,
                 'captured_file_mtime_unix': Path(path).stat().st_mtime,
                 'capture_timestamp_source': 'PNG file completion time',
                 'time_evidence': 'ordered capture after 1200ms settle, then 350ms per registered input action'}
                for index, path in enumerate(render['frame_paths'])]

    def evaluate(self, sample, task, attempt_dir):
        directory = Path(attempt_dir)
        directory.mkdir(parents=True, exist_ok=True)
        result = {'schema': 'rl43d-rlvr-attempt-verification.v1', 'outcome': 'unknown', 'reason': 'not_evaluated',
                  'thinking_tokens': None, 'C': None, 'J': None, 'checks': {}, 'evidence': [], 'training_mask': 0}
        def finish(outcome, reason):
            result.update(outcome=outcome, reason=reason, training_mask=int(outcome != 'unknown'))
            write_json(directory / 'verification.json', result)
            return result
        try:
            if self._preflight is None:
                self.preflight()
            if not self._preflight.get('ok'):
                return finish('unknown', 'verifier_preflight_failed')
            if sample.get('operator_interrupted') or sample.get('finish_reason') in ('time_limit', 'operator_wall_budget'):
                return finish('unknown', 'operator_wall_budget')
            parsed = strict_response(sample, self.config)
            result['checks']['response_format'] = {k: v for k, v in parsed.items() if k not in ('html', 'thinking')}
            result['thinking_tokens'] = parsed.get('thinking_tokens')
            if not parsed['valid']:
                unknown_reasons = {'missing_canonical_response_tokens', 'malformed_inherited_thinking_flag',
                                   'inherited_opening_without_prompt_evidence'}
                return finish('unknown' if parsed['reason'] in unknown_reasons else 'rejected', parsed['reason'])
            path = directory / 'scene.html'
            path.write_text(parsed['html'], encoding='utf-8')
            result['evidence'].append(str(path))
            html = result['checks']['html_conformance'] = html_conformance(path, self.config)
            if html['status'] != 'pass':
                return finish('rejected' if html['status'] == 'fail' else 'unknown', html['reason'])
            js = result['checks']['javascript'] = javascript_and_consistency(parsed['html'], parsed['thinking'], self.config)
            if js['status'] != 'pass':
                return finish('rejected' if js['status'] == 'fail' else 'unknown', js['reason'])
            result['C'] = js['C']
            render = result['checks']['browser'] = self.render_document(parsed['html'], directory / 'render')
            if not render['success']:
                return finish('rejected' if render.get('status') == 'program_error' else 'unknown', render.get('reason', 'render_unknown'))
            blank = result['checks']['nonblank'] = nonblank_frames(render['frame_paths'])
            if blank['status'] != 'pass':
                return finish('rejected', blank['reason'])
            checklist = task.get('frozen_checklist')
            if not isinstance(checklist, dict) or checklist.get('prompt_sha256') != hashlib.sha256(task['prompt'].encode()).hexdigest():
                return finish('unknown', 'missing_frozen_checklist')
            if checklist.get('sha256') != digest({k: v for k, v in checklist.items() if k != 'sha256'}):
                return finish('unknown', 'frozen_checklist_modified')
            frames = self.frame_manifest(render)
            write_json(directory / 'frame_manifest.json', frames)
            result['evidence'].extend([str(directory / 'frame_manifest.json'), *render['frame_paths']])
            visual = judge_frames(self.judge, task, checklist, frames,
                                  self.config.get('visual_judge', {}).get('minimum_confidence', .8))
            result['checks']['visual'] = visual
            result['J'] = visual['J']
            return finish(visual['outcome'], visual['reason'])
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            result['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            deadline = getattr(self.judge, 'deadline', None)
            if isinstance(exc, TimeoutError) and deadline is not None and time.monotonic() >= deadline:
                return finish('unknown', 'operator_wall_budget')
            return finish('unknown', 'verifier_or_judge_protocol_error')
