"""No hardware or provider access. Exercise the real Unix transport and SDK serialization."""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from embodied import record_events as tap
from embodied.recorder import Archive, receive


@unittest.skipUnless(hasattr(socket, "SCM_RIGHTS"), "Linux recording transport")
class Recording(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = str(root / "feed")
        env = patch.dict(os.environ, EAF_RECORD_SOCKET=self.path)
        env.start()
        self.addCleanup(env.stop)
        self.archive = Archive(root / "record", 10000000, 1500)
        self.sockets = []
        for suffix in ("", ".media"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(self.path + suffix)
            sock.setblocking(False)
            self.addCleanup(sock.close)
            self.sockets.append(sock)

    def drain(self):
        for sock in self.sockets:
            while True:
                try:
                    receive(sock, self.archive)
                except BlockingIOError:
                    break
        return [
            json.loads(line)
            for f in sorted(self.archive.root.glob("events-*.jsonl"))
            for line in f.read_text().splitlines()
        ]

    def test_pressure_and_disconnected_sink(self):
        previous = tap.drops["media"]
        start = time.monotonic()
        for i in range(200):
            tap.event("unused", blob=b"x")
        self.assertGreater(tap.drops["media"], previous)
        self.assertLess(time.monotonic() - start, 2)
        self.assertTrue(any(r["kind"] == "recording.gap" for r in self.drain()))
        self.sockets[1].close()
        tap.event("missing", blob=b"x")
        self.assertGreater(tap.drops["media"], previous)
        with patch.object(Path, "open", side_effect=OSError("disk fault")):
            tap.event("camera.frame", blob=b"copy")
        self.archive.limit = 1
        tap.event("event")
        with self.assertRaises(OSError):
            receive(self.sockets[0], self.archive)

    def test_fixed_actions_survive_sink_faults(self):
        from embodied.fake import FakeBackend
        from embodied.runtime import Runtime
        from embodied.store import Store

        def sequence(endpoint):
            with (
                TemporaryDirectory() as home,
                patch.dict(os.environ, EAF_RECORD_SOCKET=endpoint),
            ):
                runtime = Runtime(FakeBackend(), Store(home))
                ep = runtime.store.begin("fixture", "fixed sequence")
                items = []
                for width in (0.01, 0.02, 0.03):
                    receipt = runtime.submit(ep, "left", "grip", width_m=width)
                    data = runtime.progress(receipt["id"])["feedback"]
                    items.append(
                        (receipt["status"], receipt["target"], data["width_m"])
                    )
                return items

        baseline = sequence("")
        # Never drain the event lane: a stalled sink cannot stop new actions.
        for _ in range(100):
            tap.event("pressure")
        self.assertEqual(sequence(self.path), baseline)
        self.assertEqual(sequence(self.path + "-no-recorder"), baseline)

    def test_encoder_and_disk_failures_are_reported_by_process(self):
        import subprocess, sys

        path = self.path + "-sink"
        root = self.archive.root.parent / "bad-sink"
        p = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "embodied.recorder",
                "record",
                str(root),
                "--socket",
                path,
                "--max-mb",
                "1",
            ]
        )
        try:
            for _ in range(100):
                if Path(path + ".media").exists():
                    break
                time.sleep(0.02)
            with patch.dict(os.environ, EAF_RECORD_SOCKET=path):
                tap.event(
                    "camera.frame",
                    pixel_format="RGB",
                    width=100,
                    height=100,
                    blob=b"short",
                )
                tap.event("camera.frame", blob=b"x" * 1200000)
                tap.event("agent.alive")
            for _ in range(100):
                info = json.loads((root / "manifest.json").read_text())
                if info["discarded"] >= 2:
                    break
                time.sleep(0.02)
            self.assertEqual(info["discarded"], 2)
            self.assertGreaterEqual(info["records"], 1)
        finally:
            p.terminate()
            p.wait(timeout=5)
        self.assertTrue(json.loads((root / "manifest.json").read_text())["finalized"])

    def test_viewer_disconnect_only_reads_archive(self):
        from embodied.recorder import Viewer
        from functools import partial
        from http.server import ThreadingHTTPServer
        import threading
        from urllib.request import urlopen

        tap.event("frame.ready")
        rows = self.drain()
        self.archive.status()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Viewer, directory=str(self.archive.root))
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = "http://127.0.0.1:" + str(server.server_port)
            with urlopen(url + "/events-00001.jsonl?offset=0") as resp:
                self.assertEqual(
                    json.loads(resp.read())["event_id"], rows[0]["event_id"]
                )
            with socket.create_connection(server.server_address) as client:
                client.sendall(b"GET /index.html HTTP/1.0\r\n\r\n")
            self.assertEqual(len(self.drain()), 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_concurrent_source_context(self):
        def job(i):
            with tap.scope(tool_call_id=str(i)):
                tap.event("action", action_id="action" + str(i))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(job, range(6)))
        rows = self.drain()
        self.assertEqual(len(set(r["event_id"] for r in rows)), 6)
        self.assertTrue(
            all(r["action_id"] == "action" + r["tool_call_id"] for r in rows)
        )
        self.assertTrue(
            all(
                r["clock_domain"] and r["monotonic_ns"] and r["wall_time_ns"]
                for r in rows
            )
        )

    def test_final_http_body_matches_history_with_sdk_retry(self):
        import httpx
        from openai import OpenAI
        from PIL import Image
        from agent.codex_responses_adapter import _chat_messages_to_responses_input
        from embodied.record_model import install_http
        from embodied.robowild_vision import visual_result

        frame = self.archive.root / "source.png"
        Image.new("RGB", (6, 4), "red").save(frame)
        raw = frame.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        old = {
            "camera": "top",
            "ref": 1,
            "digest": digest,
            "width": 6,
            "height": 4,
            "path": str(frame),
            "source": "robowild",
            "mime": "image/png",
            "capture_id": "first",
        }
        with tap.scope(tool_call_id="old-call"):
            result = visual_result(
                "embodied_frame",
                {"episode": "fixture", "ref": 1},
                {"ok": True, "result": old},
                None,
            )
        history = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "old-call",
                        "type": "function",
                        "function": {"name": "embodied_frame", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old-call", "content": result["content"]},
        ]
        wire = _chat_messages_to_responses_input(history)
        tap.event(
            "camera.frame",
            blob=bytes([0, 255, 0]) * 24,
            width=6,
            height=4,
            pixel_format="RGB",
            camera="top",
            capture_id="new",
            sensor_sequence=1,
            run_id="new-reset",
        )
        seen = []

        def respond(req):
            body = json.loads(req.content)
            seen.append(body)
            if len(seen) == 2:
                return httpx.Response(
                    503,
                    json={"error": {"message": "fixture"}},
                    headers={"retry-after-ms": "1"},
                )
            return httpx.Response(
                200, json={"id": "resp", "object": "response", "output": []}
            )

        install_http()
        with OpenAI(
            api_key="fixture",
            base_url="http://fixture.invalid/v1",
            max_retries=1,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client:
            with patch.dict(os.environ, EAF_RECORD_SOCKET=""):
                client.responses.create(model="fixture", input=wire)
            with tap.scope(model_request_id="logical"):
                client.responses.create(model="fixture", input=wire)
        rows = []
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            rows = self.drain()
            if sum(r["kind"] == "transport.send" for r in rows) == 2:
                break
            time.sleep(0.02)
        requests = [r for r in rows if r["kind"] == "transport.send"]
        self.assertEqual(len(requests), 2)
        self.assertEqual(len({r["transport_attempt_id"] for r in requests}), 2)
        self.assertEqual(seen, [seen[0]] * 3)
        for req in requests:
            (item,) = req["images"]
            self.assertEqual(
                (req["model_request_id"], item["digest"], item["source_frame"]["ref"]),
                ("logical", digest, 1),
            )
            self.assertEqual(
                (self.archive.root / "media" / item["digest"]).read_bytes(), raw
            )
        latest = next(r for r in rows if r["kind"] == "camera.frame")
        self.assertNotEqual(latest["digest"], digest)
        self.assertNotIn(base64.b64encode(raw).decode(), str(rows))
