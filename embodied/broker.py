"""Serve a single execution manager to CLI, desktop and gateway processes over Unix JSON RPC."""

import json
import os
from pathlib import Path
import socket
import socketserver

MAX_LINE = 4 * 1024 * 1024


def call(socket_path, name, args, expected_backend=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(15)
        try:
            client.connect(str(socket_path))
            from .record_events import enabled, context

            message = [name, args, expected_backend]
            if enabled():
                message.append(context.get())
            client.sendall(json.dumps(message).encode() + b"\n")
            with client.makefile("rb") as stream:
                return json.loads(stream.readline(MAX_LINE))
        except (TimeoutError, ConnectionError, ValueError) as exc:
            return dict(
                ok=False, code="communication_unknown", message=f"{name}: {exc}"
            )


def serve():
    from .integration import build

    home = Path(os.environ.get("EMBODIED_HOME", ".state")).resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = Path(os.environ.get("EMBODIED_SOCKET", home / "runtime.sock"))
    catalog = build(home, os.environ.get("EMBODIED_DEVICE"))

    class Request(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(15)
            try:
                name, args, *selection = json.loads(self.rfile.readline(MAX_LINE))
                expected = selection[0] if selection else None
                actual = (
                    catalog.runtime.store.context
                    if isinstance(expected, dict)
                    else catalog.runtime.backend.name
                )
                if expected is not None and expected != actual:
                    raise ValueError(
                        "selected backend or configuration differs from broker"
                    )
                from .record_events import scope

                with scope(**(selection[1] if len(selection) > 1 else {})):
                    result = catalog.call(name, args)
            except Exception as exc:
                result = dict(ok=False, code=type(exc).__name__, message=str(exc))
            self.wfile.write(json.dumps(result).encode() + b"\n")

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = False

    old_mask = os.umask(0o077)
    try:
        server = Server(str(path), Request)
    finally:
        os.umask(old_mask)
    try:
        with server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        path.unlink(missing_ok=True)
