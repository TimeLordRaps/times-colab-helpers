#!/usr/bin/env python3
"""Call the local MCP tool and write only its HTML to stdout."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys


async def call(description, backend, extra):
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters
    root = Path(__file__).resolve().parents[1]
    parameters = StdioServerParameters(command=sys.executable,
        args=[str(root / 'release_tools/mcp_server.py'), '--backend', backend] + extra, cwd=str(root))
    # Context-length reasoning can exceed a fixed wall-clock deadline. The
    # server defaults to EOS/context termination; --max-seconds remains an
    # explicit owner option passed through in extra. Cancellation still closes
    # the MCP process and its owned inference worker.
    async with Client(parameters, read_timeout_seconds=None) as client:
        result = await client.call_tool('generate_scene_html', {'description': description})
        if result.is_error:
            raise RuntimeError('; '.join(getattr(block, 'text', '') for block in result.content))
        if len(result.content) != 1 or result.content[0].type != 'text' or result.structured_content is not None:
            raise RuntimeError('The server violated its one-text-block HTML response contract.')
        return result.content[0].text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('description')
    parser.add_argument('--backend', choices=('native', 'gguf'), default='native')
    args, extra = parser.parse_known_args()
    try:
        html = asyncio.run(call(args.description, args.backend, extra))
        print(html)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
