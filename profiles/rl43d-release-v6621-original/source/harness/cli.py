"""Agent-facing CLI. Standard-library-only imports until a command needs a backend."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

from .contracts import build_scene_messages, extract_complete_html
from .inference import ROOT, bundled_three, doctor, LocalGenerator


def _emit(message):
    print('[harness] ' + message, file=sys.stderr, flush=True)


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _new_output(value, command):
    path = Path(value).expanduser() if value else Path.cwd() / 'runs' / (
        command + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    # Never silently replace an existing attempt or a user's requested output.
    if path.exists() or path.is_symlink():
        raise ValueError('Output already exists; choose a new directory: ' + str(path))
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def _read_text(path, *, maximum=8 * 1024**2):
    path = Path(path).expanduser()
    if not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('Input file is missing or exceeds the 8 MiB limit: ' + str(path))
    return path.read_text(encoding='utf-8')


def _safe_error(exc):
    value = re.sub(r'\bhf_[A-Za-z0-9_-]+', '[REDACTED_TOKEN]', str(exc))
    return {'type': type(exc).__name__, 'message': value[:4000]}


def _render(html, output, *, run_id):
    from .rendering import ThreeJSRenderer
    engine = ThreeJSRenderer(output, dependency_bytes=bundled_three(), width=640, height=480,
        frame_count=3, total_timeout_seconds=90, navigation_timeout_ms=30000,
        canvas_timeout_ms=20000, capture_timeout_ms=15000, settle_ms=1500, preflight_attempts=1)
    return asyncio.run(engine.render(html, run_id=run_id)).to_dict()


def _feedback(generation, render):
    observed = {'complete_html': generation.get('complete_html'),
                'finish_reason': generation.get('finish_reason')}
    if render is not None:
        for key in ('status', 'reason', 'page_errors', 'console_errors', 'blocked_requests', 'network_errors', 'exception'):
            observed[key] = render.get(key)
    return ('The actual local execution of your previous response produced the following observations. '
            'Return a corrected complete HTML document under the original Three.js-only contract. '
            'The observations are execution feedback, not a quality score.\n\n'
            + json.dumps(observed, ensure_ascii=False)[:12000])


def _generate(args, output, *, render_after):
    prompt = args.prompt if args.prompt is not None else _read_text(args.prompt_file)
    if not prompt.strip():
        raise ValueError('Prompt must be nonempty.')
    messages = build_scene_messages(prompt)
    _write_json(output / 'request.json', {'schema': 'rl43d-consumer-request.v1', 'prompt': prompt,
        'model_dir': str(Path(args.model_dir).resolve()), 'sampling': {'temperature': args.temperature,
        'top_p': args.top_p, 'top_k': args.top_k}, 'seed': args.seed, 'enable_thinking': args.thinking,
        'max_new_tokens': args.max_new_tokens, 'max_seconds': args.max_seconds,
        'repair_attempts': args.repair_attempts if render_after else 0})
    generator = LocalGenerator(args.model_dir, device=args.device, attention=args.attention, emit=_emit)
    attempts = []
    budget = 1 + (args.repair_attempts if render_after else 0)
    for index in range(budget):
        attempt_dir = output / ('attempt_%02d' % index)
        attempt_dir.mkdir()
        _emit('Starting generation attempt %d of %d.' % (index + 1, budget))
        generation = generator.generate(messages, seed=args.seed + index, max_new_tokens=args.max_new_tokens,
            max_seconds=args.max_seconds, temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, thinking=args.thinking)
        _write_json(attempt_dir / 'generation.json', generation)
        (attempt_dir / 'raw_response.txt').write_text(generation['raw_response'], encoding='utf-8')
        html_path = None
        render = None
        if generation['complete_html']:
            html_path = attempt_dir / 'scene.html'
            html_path.write_text(generation['html'], encoding='utf-8')
            if render_after:
                _emit('Rendering the exact generated document with the bundled Three.js module.')
                render = _render(generation['html'], attempt_dir, run_id='generated_scene')
        attempt = {'index': index, 'seed': args.seed + index, 'directory': str(attempt_dir),
            'generation_json': str(attempt_dir / 'generation.json'), 'raw_response_path': str(attempt_dir / 'raw_response.txt'),
            'html_path': str(html_path) if html_path else None, 'complete_html': generation['complete_html'],
            'finish_reason': generation['finish_reason'], 'generation_limit_reached': generation['generation_limit_reached'],
            'render': render, 'is_repair': index > 0}
        attempts.append(attempt)
        complete = (generation['complete_html'] and generation['finish_reason'] == 'eos'
                    and not generation['generation_limit_reached'])
        success = complete and (not render_after or bool(render and render['success']))
        if success:
            break
        # A local environment/dependency outage is not corrected by buying
        # another model generation. Preserve it and stop this bounded run.
        if render and (render.get('status') == 'infrastructure_error' or render.get('failure_scope') == 'environment'):
            break
        if index + 1 < budget:
            messages = messages + [{'role': 'assistant', 'content': generation['raw_response']},
                                   {'role': 'user', 'content': _feedback(generation, render)}]
            _write_json(attempt_dir / 'repair_feedback.json', messages[-1])
    latest = attempts[-1]
    return {'success': success, 'status': 'completed' if success else 'incomplete_generation' if not complete else 'render_failed',
        'attempts': attempts, 'attempt_count': len(attempts), 'repair_attempts_requested': budget - 1,
        'html_path': latest['html_path'], 'frame_paths': (latest.get('render') or {}).get('frame_paths', []),
        'model': generator.identity, 'quality_benchmark_claimed': False,
        'validation_scope': 'One local generation and optional WebGL execution; no rubric or semantic quality judgment.'}


def parser():
    value = argparse.ArgumentParser(description='Generate and render Three.js scenes entirely from this private model repository.')
    commands = value.add_subparsers(dest='command', required=True)
    for name in ('doctor', 'smoke', 'generate', 'render', 'run'):
        child = commands.add_parser(name)
        child.add_argument('--output', help='New output directory; an existing path is never overwritten.')
        if name in {'doctor', 'generate', 'run'}:
            child.add_argument('--model-dir', default=str(ROOT), help='Local root containing this repository and its full native model.')
        if name == 'doctor':
            child.add_argument('--verify-weights', action='store_true', help='Stream all ten weight SHA256 checks; no model/GPU load.')
        if name == 'render':
            child.add_argument('--html', required=True, help='UTF8 HTML file or a response containing exactly one HTML document.')
        if name in {'generate', 'run'}:
            prompts = child.add_mutually_exclusive_group(required=True)
            prompts.add_argument('--prompt')
            prompts.add_argument('--prompt-file')
            child.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
            child.add_argument('--attention', choices=('sdpa', 'eager'), default='sdpa')
            child.add_argument('--seed', type=int, default=3407)
            child.add_argument('--max-new-tokens', type=int, default=None,
                help='Optional output budget. Default: remaining model context, ending at EOS.')
            child.add_argument('--max-seconds', type=float, default=None,
                help='Optional cooperative Transformers deadline. Default: no time cap. Excludes model loading; an in-flight forward pass may exceed it.')
            child.add_argument('--temperature', type=float, default=.6)
            child.add_argument('--top-p', type=float, default=.9)
            child.add_argument('--top-k', type=int, default=20)
            child.add_argument('--no-thinking', dest='thinking', action='store_false', default=True)
            if name == 'run':
                child.add_argument('--repair-attempts', type=int, choices=range(4), default=0,
                    help='At most 3 extra generations using actual recorded execution feedback; default 0.')
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    output = None
    started = time.monotonic()
    try:
        if args.command in {'generate', 'run'}:
            from .contracts import validate_generation_budgets
            validate_generation_budgets(args.max_new_tokens, args.max_seconds)
            if not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1 or args.top_k < 0:
                raise ValueError('Invalid sampling parameters.')
        output = _new_output(args.output, args.command)
        if args.command == 'doctor':
            result = doctor(args.model_dir, verify_weights=args.verify_weights)
            result.update(success=result['ready'], status='ready' if result['ready'] else 'not_ready')
        elif args.command in {'smoke', 'render'}:
            if args.command == 'smoke':
                from .rendering import three_dependency_canary
                html = three_dependency_canary()
                source_kind = 'known_good_diagnostic_fixture_not_model_output'
            else:
                raw = _read_text(args.html)
                (output / 'input_response.txt').write_text(raw, encoding='utf-8')
                html = extract_complete_html(raw)
                source_kind = 'user_supplied_document'
                if not html:
                    raise ValueError('Input does not contain exactly one complete HTML document. No substitute scene was created.')
            (output / 'scene.html').write_text(html, encoding='utf-8')
            render = _render(html, output, run_id=args.command)
            result = {'success': render['success'], 'status': 'completed' if render['success'] else 'render_failed',
                'source_kind': source_kind, 'html_path': str(output / 'scene.html'), 'render': render,
                'frame_paths': render['frame_paths'], 'quality_benchmark_claimed': False,
                'validation_scope': 'Observed WebGL canvas screenshots and JavaScript/runtime errors only.'}
        else:
            result = _generate(args, output, render_after=args.command == 'run')
        result.update(command=args.command, output_dir=str(output), result_json=str(output / 'result.json'),
                      elapsed_seconds=time.monotonic() - started)
        _write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if result['success'] else 2
    except (Exception, KeyboardInterrupt) as exc:
        result = {'success': False, 'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
            'command': args.command, 'error': _safe_error(exc), 'output_dir': str(output) if output else None,
            'elapsed_seconds': time.monotonic() - started, 'quality_benchmark_claimed': False}
        if output is not None:
            result['result_json'] = str(output / 'result.json')
            _write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
