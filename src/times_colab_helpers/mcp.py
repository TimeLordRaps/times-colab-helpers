"""Explicit MCP exposure for a configured scene agent; no import-time server."""

from __future__ import annotations

import asyncio
from typing import Any

from .scenes import SceneAgent


class MCPServer:
    """Expose ``generate_scene_html(description)`` as one HTML text response."""

    def __init__(self, agent: SceneAgent, *, name: str = "HTML scene agent") -> None:
        if not isinstance(agent, SceneAgent):
            raise TypeError("agent must be a configured SceneAgent")
        self.agent = agent
        self.name = name

    def build(self) -> Any:
        try:
            from mcp.server import MCPServer as SDKServer
            from mcp.server.mcpserver.exceptions import ToolError
        except ImportError as error:
            raise ImportError("Install times-colab-helpers[mcp] to serve MCP") from error
        server = SDKServer(self.name)

        @server.tool(name="generate_scene_html", structured_output=False)
        async def generate_scene_html(description: str) -> str:
            """Generate complete HTML for the requested scene; successful output is only HTML."""
            try:
                result = await asyncio.to_thread(self.agent.generate, description)
            except Exception as error:
                # Arbitrary callbacks may include credentials or input data in
                # their errors; do not send those details over the tool boundary.
                raise ToolError(f"HTML generation failed ({type(error).__name__})") from None
            return result.html

        return server

    def serve(self) -> None:
        self.build().run(transport="stdio")
