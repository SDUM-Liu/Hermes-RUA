"""MCP stdio entry for desktop clients. Device writes share the Unix broker."""

import asyncio
import json
import os
from pathlib import Path

from mcp import stdio_server
import mcp.types as types
from mcp.server.lowlevel import Server
from .broker import call
from .integration import build
from .results import result_schema


def server():
    home = Path(os.environ.get("EMBODIED_HOME", ".state"))
    catalog = build(home)
    address = os.environ.get("EMBODIED_SOCKET")
    if not address and catalog.runtime.backend.name == "piper":
        address = str(home / "runtime.sock")

    async def list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=name,
                    description=schema["description"],
                    input_schema=schema["parameters"],
                    output_schema={"type": "object", **result_schema(name)},
                )
                for name, (schema, _) in catalog.entries.items()
            ]
        )

    async def invoke(ctx, params):
        args = params.arguments or {}
        if address:
            result = await asyncio.to_thread(
                call, address, params.name, args, catalog.runtime.store.context
            )
        else:
            result = await asyncio.to_thread(catalog.call, params.name, args)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result))],
            structured_content=result,
            is_error=not result["ok"],
        )

    return Server(
        "embodied-agent-framework",
        version="0.1.0",
        on_list_tools=list_tools,
        on_call_tool=invoke,
    )


async def main():
    app = server()
    async with stdio_server() as (reader, writer):
        await app.run(reader, writer, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
