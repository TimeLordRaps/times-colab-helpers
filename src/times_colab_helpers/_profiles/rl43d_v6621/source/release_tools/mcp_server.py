#!/usr/bin/env python3
"""A local stdio MCP tool: scene description in, complete HTML text out."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MAX_MESSAGE = 16 * 1024**2


def safe_error(exc):
    message = str(exc) or ('Local model time budget expired; its worker was stopped.' if isinstance(exc, TimeoutError) else '')
    text = re.sub(r'\bhf_[A-Za-z0-9_-]+', '[REDACTED]', message)
    text = re.sub(r'(?i)(bearer\s+)[^\s]+', r'\1[REDACTED]', text)
    return (type(exc).__name__ + ': ' + text)[:1500]


def env_python(folder):
    return Path(folder) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


@dataclass
class ServerConfig:
    repo_dir: str = str(ROOT)
    backend: str = 'native'
    model_dir: str = str(ROOT)
    gguf_manifest: str = ''
    tools_cache: str = str(ROOT / '.llama-tools')
    llama_backend: str = 'cpu'
    device: str = 'auto'
    worker_python: str = ''
    records_dir: str = str(ROOT / 'runs/mcp')
    context_size: int | None = None
    threads: int = 4
    max_new_tokens: int | None = None
    max_seconds: float | None = None
    load_timeout: float = 1200
    seed: int = 3407
    thinking: bool = True
    validate_render: bool = False

    def validate(self):
        if self.backend not in ('native', 'gguf') or self.device not in ('auto', 'cuda', 'cpu'):
            raise ValueError('Choose native or gguf, and auto/cuda/cpu for the native device.')
        if self.llama_backend not in ('cpu', 'cuda'):
            raise ValueError('Choose cpu or cuda for the GGUF backend.')
        if ((self.max_new_tokens is not None and (type(self.max_new_tokens) is not int or self.max_new_tokens < 1))
                or (self.context_size is not None and (type(self.context_size) is not int or self.context_size < 1))
                or type(self.threads) is not int or not 1 <= self.threads <= 128):
            raise ValueError('Invalid token, context, or CPU thread budget.')
        if (self.max_seconds is not None and (isinstance(self.max_seconds, bool)
                or not isinstance(self.max_seconds, (int, float))
                or not math.isfinite(self.max_seconds) or self.max_seconds <= 0)):
            raise ValueError('Generation deadline must be positive and finite, or omitted.')
        if not (not isinstance(self.load_timeout, bool) and isinstance(self.load_timeout, (int, float))
                and math.isfinite(self.load_timeout) and 1 <= self.load_timeout <= 3600):
            raise ValueError('Invalid generation or loading deadline.')
        if not isinstance(self.thinking, bool) or not isinstance(self.validate_render, bool):
            raise ValueError('Thinking and rendering switches must be boolean.')
        return self

    def executable(self):
        if self.worker_python:
            return Path(self.worker_python).expanduser().absolute()
        name = '.venv-harness' if self.backend == 'native' else '.venv-release'
        # POSIX venv interpreters are symlinks. Resolving the final symlink
        # bypasses pyvenv.cfg and launches the base interpreter without deps.
        return env_python(Path(self.repo_dir) / name).absolute()


class WorkerRunner:
    """Reuse one backend process, while cancellation can actually stop inference."""
    def __init__(self, config):
        self.config = config.validate()
        self.process = None
        self.job = None

    async def _receive(self, timeout):
        process = self.process
        if process is None or process.stdout is None:
            raise RuntimeError('Inference worker is not running.')
        line = await asyncio.wait_for(process.stdout.readline(), timeout=timeout)
        if not line:
            raise RuntimeError('Inference worker exited; inspect its local stderr log and request records.')
        if len(line) > MAX_MESSAGE:
            raise RuntimeError('Inference worker reply exceeded its maximum size.')
        value = json.loads(line)
        if not isinstance(value, dict):
            raise RuntimeError('Inference worker returned an invalid envelope.')
        if value.get('error'):
            raise RuntimeError(str(value['error']))
        return value

    async def _start(self):
        if self.process is not None and self.process.returncode is None:
            return
        await self.close()
        executable = self.config.executable()
        if not executable.is_file():
            flag = ' --native' if self.config.backend == 'native' else ''
            raise RuntimeError('The worker environment is missing. Run python release_tools/setup_extensions.py' + flag)
        environment = os.environ.copy()
        environment.pop('PYTHONPATH', None)
        # Inference only reads verified local model assets. Do not send account
        # credentials to the backend process or an owned llama-server.
        for name in list(environment):
            if any(part in name.upper() for part in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(name, None)
        environment.update(PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           PLAYWRIGHT_BROWSERS_PATH=str(Path(self.config.repo_dir) / '.harness-browser-cache'))
        group = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
        self.process = await asyncio.create_subprocess_exec(
            str(executable), '-u', str(Path(self.config.repo_dir) / 'release_tools/mcp_worker.py'),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, limit=MAX_MESSAGE, cwd=self.config.repo_dir, env=environment, **group)
        if os.name == 'nt':
            from release_tools.process_control import WindowsJob
            self.job = WindowsJob(self.process.pid)
        self.process.stdin.write((json.dumps({'config': asdict(self.config)}, allow_nan=False) + '\n').encode())
        await self.process.stdin.drain()
        result = await self._receive(self.config.load_timeout)
        if result.get('status') != 'ready' or result.get('backend') != self.config.backend:
            raise RuntimeError('Inference worker failed its startup handshake.')

    async def generate(self, description):
        try:
            await self._start()
            request_id = uuid.uuid4().hex
            request = {'request_id': request_id, 'description': description}
            self.process.stdin.write((json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n').encode())
            await self.process.stdin.drain()
            # Backend cooperative limit is backed by a process deadline. Rendering,
            # if explicitly enabled by the owner, gets its own bounded allowance.
            allowance = 120 if self.config.validate_render else 15
            deadline = None if self.config.max_seconds is None else self.config.max_seconds + allowance
            result = await self._receive(deadline)
            if result.get('request_id') != request_id:
                raise RuntimeError('Inference worker returned the wrong request identity.')
            return result
        except BaseException:
            # AnyIO cancellation (MCP disconnect/cancel) must not leave the GPU
            # worker generating after the larger agent stopped waiting.
            import anyio
            with anyio.CancelScope(shield=True):
                await self.close()
            raise

    async def close(self):
        process, self.process = self.process, None
        job, self.job = self.job, None
        if job is not None:
            job.close()
        if process is None:
            return
        # Even if the worker exited first, its owned subprocesses may remain in
        # the original group. Kill only the group created for this worker.
        if os.name == 'nt' and job is None:
            if process.returncode is None:
                killer = await asyncio.create_subprocess_exec('taskkill', '/PID', str(process.pid), '/T', '/F',
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                try:
                    await asyncio.wait_for(killer.wait(), 5)
                except asyncio.TimeoutError:
                    killer.kill()
                    await killer.wait()
                    process.kill()
        elif os.name != 'nt':
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), 5)
        except asyncio.TimeoutError:
            if os.name == 'nt':
                process.kill()
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await asyncio.wait_for(process.wait(), 5)
        if os.name != 'nt':
            # Clear a descendant that ignored SIGTERM after its parent exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def complete_html(result):
    from harness.contracts import extract_complete_html
    if (result.get('complete_html') is not True or result.get('finish_reason') != 'eos'
            or result.get('generation_limit_reached') is not False):
        raise ValueError('Generation did not finish with a complete document and EOS; no partial HTML was returned.')
    value = result.get('html')
    if not isinstance(value, str) or len(value.encode('utf-8')) > 8 * 1024**2:
        raise ValueError('Generated HTML is missing or exceeds the output budget.')
    extracted = extract_complete_html(value)
    if not extracted or extracted != value.strip():
        raise ValueError('Generated response is not exactly one complete HTML document.')
    return extracted


def create_server(config, *, runner=None):
    import anyio
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    config.validate()
    engine = runner if runner is not None else WorkerRunner(config)
    busy = anyio.Lock()

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            with anyio.CancelScope(shield=True):
                await engine.close()

    server = MCPServer('RL43D Scene Agent', version='1.1.0', lifespan=lifespan,
        instructions='Call generate_scene_html with a scene description. Success is one HTML text block. '
        'Errors contain no usable document. The tool does not execute or publish HTML unless its owner enabled render validation.',
        log_level='WARNING')

    # Keep the callable schema small. Backend selection, paths and budgets are
    # controlled by the server owner, never arbitrary tool-call arguments.
    @server.tool(name='generate_scene_html', title='Generate a Three.js scene', structured_output=False,
                 annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                             idempotent_hint=False, open_world_hint=False))
    async def generate_scene_html(description: str) -> str:
        """Generate one complete Three.js HTML document from a natural-language scene description.

        On success the only text content is HTML, with no Markdown fence, JSON,
        explanation, or file path. Local attempt records stay on the host.
        Completion is not a semantic-quality or render-success claim. The owner
        can enable render validation. A busy worker or incomplete output is an error.
        """
        if not isinstance(description, str) or not description.strip() or len(description) > 32768:
            raise ToolError('Provide a nonempty scene description of at most 32768 characters.')
        try:
            busy.acquire_nowait()
        except anyio.WouldBlock:
            raise ToolError('The local model is busy. Wait for its current call to finish before requesting another scene.')
        try:
            try:
                result = await engine.generate(description)
                return complete_html(result)
            except Exception as exc:
                raise ToolError(safe_error(exc)) from None
        finally:
            busy.release()

    return server


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--backend', choices=('native', 'gguf'), default='native')
    result.add_argument('--model-dir', default=str(ROOT), help='Native model folder, or exact native tokenizer folder for GGUF.')
    result.add_argument('--gguf-manifest', default='', help='Defaults to the exact recipe-addressed GGUF folder published by this package.')
    result.add_argument('--tools-cache', default=str(ROOT / '.llama-tools'))
    result.add_argument('--llama-backend', choices=('cpu', 'cuda'), default='cpu')
    result.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    result.add_argument('--worker-python', default='')
    result.add_argument('--records-dir', default=str(ROOT / 'runs/mcp'))
    result.add_argument('--context-size', type=int, default=None,
        help='Optional GGUF runtime context budget. Default: verified model context. Native uses its model context.')
    result.add_argument('--threads', type=int, default=4)
    result.add_argument('--max-new-tokens', type=int, default=None,
        help='Optional operator output budget. Default: all remaining model context, ending at EOS.')
    result.add_argument('--max-seconds', type=float, default=None,
        help='Optional generation deadline. Default: no time cap; client cancellation still stops the worker.')
    result.add_argument('--load-timeout', type=float, default=1200)
    result.add_argument('--seed', type=int, default=3407)
    result.add_argument('--no-thinking', action='store_true')
    result.add_argument('--validate-render', action='store_true')
    result.add_argument('--print-client-config', action='store_true', help='Print an absolute-path mcpServers entry, then exit.')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    from release_tools.publish_extensions import _package
    _package(ROOT, lambda msg: print('[MCP] ' + msg, file=sys.stderr, flush=True))
    values = vars(args).copy()
    print_config = values.pop('print_client_config')
    values['thinking'] = not values.pop('no_thinking')
    if not values['gguf_manifest']:
        from release_tools.gguf import recipe, digest
        values['gguf_manifest'] = str(ROOT / 'gguf' / digest(recipe()) / 'gguf_manifest.json')
    for field in ('model_dir', 'gguf_manifest', 'tools_cache', 'records_dir'):
        values[field] = str(Path(values[field]).expanduser().resolve())
    config = ServerConfig(**values).validate()
    if print_config:
        arguments = [str(ROOT / 'release_tools/mcp_server.py'), '--backend', config.backend]
        for key, value in vars(args).items():
            if key in ('backend', 'print_client_config', 'no_thinking', 'validate_render'):
                continue
            if value is not None and (value != '' or key == 'gguf_manifest'):
                value = values.get(key, value)
                arguments.extend(['--' + key.replace('_', '-'), str(value)])
        if args.no_thinking:
            arguments.append('--no-thinking')
        if args.validate_render:
            arguments.append('--validate-render')
        command = env_python(ROOT / '.venv-release').absolute()
        print(json.dumps({'mcpServers': {'rl43d-scene-agent': {'command': str(command), 'args': arguments,
              'cwd': str(ROOT)}}}, indent=2))
        return 0
    create_server(config).run(transport='stdio')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
