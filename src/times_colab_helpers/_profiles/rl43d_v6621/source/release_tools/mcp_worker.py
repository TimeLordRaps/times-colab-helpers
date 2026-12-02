#!/usr/bin/env python3
"""Private persistent inference worker; JSON lines are not an exposed MCP tool."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LIMIT = 1024**2


def read_message(stream):
    value = stream.readline(LIMIT + 1)
    if not value:
        return None
    if len(value) > LIMIT or not value.endswith('\n'):
        raise ValueError('Worker request exceeded its framing budget.')
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError('Worker request must be an object.')
    return parsed


def main():
    # Preserve a private protocol FD, then divert Python and native library
    # stdout to stderr before importing any model runtime.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(value):
        protocol.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        protocol.flush()

    from release_tools.mcp_server import ServerConfig, complete_html, safe_error
    engine = None
    try:
        initial = read_message(sys.stdin)
        config = ServerConfig(**initial['config']).validate()
        from harness.contracts import build_scene_messages
        from harness.inference import check_harness
        check_harness(config.repo_dir)
        emit = lambda value: print('[model worker] ' + str(value), file=sys.stderr, flush=True)
        if config.backend == 'native':
            from harness.inference import LocalGenerator
            engine = LocalGenerator(config.model_dir, device=config.device, emit=emit)
        else:
            from release_tools.gguf_backend import GGUFGenerator
            if not config.gguf_manifest:
                from release_tools.gguf import recipe, digest
                config.gguf_manifest = str(Path(config.repo_dir) / 'gguf' / digest(recipe()) / 'gguf_manifest.json')
            engine = GGUFGenerator(config.gguf_manifest, config.model_dir, tools_cache=config.tools_cache,
                backend=config.llama_backend, threads=config.threads, context_size=config.context_size,
                startup_seconds=config.load_timeout, emit=emit)
            engine.load()
        send({'status': 'ready', 'backend': config.backend})
        while True:
            request = read_message(sys.stdin)
            if request is None:
                break
            request_id = request.get('request_id')
            output = None
            try:
                if not isinstance(request_id, str) or len(request_id) != 32 or any(c not in '0123456789abcdef' for c in request_id):
                    raise ValueError('Invalid local request identity.')
                description = request.get('description')
                if not isinstance(description, str) or not description.strip() or len(description) > 32768:
                    raise ValueError('Invalid scene description.')
                output = Path(config.records_dir) / (request_id + '_' + uuid.uuid4().hex[:8])
                output.mkdir(parents=True, exist_ok=False)
                (output / 'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                generation = engine.generate(build_scene_messages(description), seed=config.seed,
                    max_new_tokens=config.max_new_tokens, max_seconds=config.max_seconds, thinking=config.thinking)
                (output / 'generation.json').write_text(json.dumps(generation, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
                html = complete_html(generation)
                (output / 'scene.html').write_text(html, encoding='utf-8')
                if config.validate_render:
                    from harness.cli import _render
                    render = _render(html, output, run_id='mcp_scene')
                    (output / 'render.json').write_text(json.dumps(render, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    if render.get('success') is not True:
                        raise RuntimeError('The generated document failed the requested local renderer check. Inspect local attempt records.')
                send({'request_id': request_id, 'html': html, 'complete_html': True,
                      'finish_reason': 'eos', 'generation_limit_reached': False})
            except Exception as exc:
                if output:
                    (output / 'error.json').write_text(json.dumps({'error': safe_error(exc)}) + '\n', encoding='utf-8')
                send({'request_id': request_id, 'error': safe_error(exc)})
    except Exception as exc:
        send({'error': safe_error(exc)})
        return 2
    finally:
        if engine is not None and hasattr(engine, 'close'):
            engine.close()
        protocol.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
