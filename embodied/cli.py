"""Use the upstream CLI for chat, providers, sessions, plugins and gateway."""

import os
from pathlib import Path
import sys


def main():
    os.environ.setdefault(
        "HERMES_HOME",
        str(Path(os.environ.get("EMBODIED_HOME", ".state")).resolve() / "hermes"),
    )
    if sys.argv[1:2] == ["mcp"]:
        import asyncio
        from .mcp_server import main as serve_mcp

        return asyncio.run(serve_mcp())
    if sys.argv[1:2] == ["run"]:
        from .agent import main as run

        del sys.argv[1]
        return run()
    if sys.argv[1:2] == ["serve"]:
        from .broker import serve

        return serve()
    if sys.argv[1:2] == ["demo"]:
        from .demo import main as demo

        return demo()
    from hermes_cli.main import main as hermes

    sys.argv[0] = "hermes"
    return hermes()
