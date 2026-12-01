"""Serve a single execution manager to CLI, desktop and gateway processes over Unix JSON RPC."""

import json
import os
from pathlib import Path
import socket
import socketserver

MAX_LINE = 4 * 1024 * 1024


def call(socket_path, name, args):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(15)
        client.connect(str(socket_path))
        client.sendall(json.dumps([name, args]).encode() + b"\n")
        with client.makefile("rb") as stream:
            return json.loads(stream.readline(MAX_LINE))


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
                name, args = json.loads(self.rfile.readline(MAX_LINE))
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
