"""MCP client used by the agents. The agents never import Blender code directly:
every generation, render and export goes through the MCP server."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client, StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ToolCallError(RuntimeError):
    pass


class McpTools:
    def __init__(self, client: Client):
        self.client = client

    async def list(self) -> list[str]:
        return [t.name for t in (await self.client.list_tools()).tools]

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.client.call_tool(name, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.is_error:
            raise ToolCallError(f"{name} failed: {text}")
        if getattr(result, "structured_content", None):
            return dict(result.structured_content)
        return json.loads(text)

    @classmethod
    @asynccontextmanager
    async def stdio(cls, workspace: Path, engine: str = "WORKBENCH"):
        """Launch `python -m urban.mcp_server` as a subprocess and talk to it over stdio."""
        env = {**os.environ, "URBAN_WORKSPACE": str(Path(workspace).resolve()), "URBAN_ENGINE": engine}
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "urban.mcp_server"], env=env, cwd=str(PROJECT_ROOT)
        )
        async with Client(params) as client:
            yield cls(client)

    @classmethod
    @asynccontextmanager
    async def in_process(cls, server):
        """Connect to an MCPServer instance in the same process (used by tests)."""
        async with Client(server) as client:
            yield cls(client)
