"""Independent recording sink and localhost replay server. Linux capture, portable replay."""

import argparse
import array
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import socket
import time
import uuid
from collections import OrderedDict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


def public_detail(text):
    """Retain large tool JSON without inline images or provider-only fields."""
    import re

    private = {
        "api_key",
        "access_token",
        "refresh_token",
        "authorization",
        "headers",
        "password",
        "encrypted_content",
        "reasoning_content",
        "thinking",
        "private_key",
        "client_secret",
    }

    def clean(v):
        if isinstance(v, dict):
            return {
                k: clean(value)
                for k, value in v.items()
                if k.lower() not in private and k != "data"
            }
        if isinstance(v, list):
            return [clean(i) for i in v]
        if isinstance(v, str):
            return re.sub(
                r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+",
                "[inline image omitted]",
                v,
            )
        return v

    try:
        return clean(json.loads(text))
    except ValueError:
        return clean(text)


class Archive:
    def __init__(self, root, limit, segment):
        self.root, self.limit, self.segment = root, limit, segment
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
        (root / "media").mkdir()
        self.size = self.count = self.errors = self.discarded = 0
        self.index = self.segment_size = 0
        self.seen = set()
        self.cache = OrderedDict()
        self.sources = {}
        self.sessions = {}
        self.configs = {}
        self.faults = {}
        self.start = time.monotonic()
        self.latency_max_ns = 0
        self.closing = False
        self.frame_count = 0
        self.tool_frames = {}
        self.observations = {}
        self.run = uuid.uuid4().hex
        (root / "index.html").write_bytes(
            Path(__file__).with_name("record_view.html").read_bytes()
        )
        self.status()

    def status(self):
        info = dict(
            version=1,
            run_id=self.run,
            segments=self.index,
            records=self.count,
            frames=self.frame_count,
            bytes_written=self.size,
            capacity_bytes=self.limit,
            segment_bytes=self.segment,
            discarded=self.discarded,
            errors=self.errors,
            sources=self.sources,
            sessions=self.sessions,
            source_configurations=self.configs,
            cameras=["top", "left_wrist", "right_wrist"],
            faults=self.faults,
            updated_at=time.time(),
            sampling="reset and control step, or live camera source",
            clock_mapping="monotonic_ns comparable only within clock_domain; sensor exposure mapping unknown",
        )
        import resource

        cpu = resource.getrusage(resource.RUSAGE_SELF)
        info.update(
            recorder_cpu_s=cpu.ru_utime + cpu.ru_stime,
            recorder_max_rss_kib=cpu.ru_maxrss,
            elapsed_s=time.monotonic() - self.start,
            max_local_delivery_ns=self.latency_max_ns,
            finalized=self.closing,
            unknown_tail_loss=True,
        )
        tmp = self.root / "manifest.tmp"
        tmp.write_text(json.dumps(info))
        tmp.replace(self.root / "manifest.json")

    def budget(self, size):
        if (
            self.size + size > self.limit
            or shutil.disk_usage(self.root).free < size + 32 * 1024**2
        ):
            raise OSError("recording capacity reached")

    def media(self, data):
        digest = hashlib.sha256(data).hexdigest()
        dest = self.root / "media" / digest
        if not dest.exists():
            self.budget(len(data))
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            self.size += len(data)
        return digest

    def request_images(self, row, data):
        if row.get("encoding") == "zstd":
            try:
                from compression import zstd
            except ImportError:
                import zstandard

                data = zstandard.ZstdDecompressor().decompress(
                    data, max_output_size=100 * 1024**2
                )
            else:
                data = zstd.decompress(data)
        body = json.loads(data)
        media = []

        def visit(item, call=None, origin=None):
            if isinstance(item, list):
                origin = None
                for value in item:
                    if isinstance(value, dict) and value.get("type") in (
                        "text",
                        "input_text",
                    ):
                        text = value.get("text", "")
                        origin = None
                        if (
                            isinstance(text, str)
                            and len(text) < 2048
                            and text.startswith("{")
                        ):
                            try:
                                meta = json.loads(text)
                                if (
                                    isinstance(meta, dict)
                                    and {"ref", "digest", "camera"} <= meta.keys()
                                ):
                                    origin = {
                                        k: meta[k] for k in ("ref", "digest", "camera")
                                    }
                            except ValueError:
                                pass
                    else:
                        visit(value, call, origin)
                        origin = None
            elif isinstance(item, dict):
                call = item.get("call_id") or item.get("tool_call_id") or call
                if item.get("type") in ("input_image", "image_url"):
                    url = item.get("image_url", "")
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    entry = {
                        "ordinal": len(media),
                        "tool_call_id": call,
                        "source_frame": origin if call else None,
                    }
                    if (
                        isinstance(url, str)
                        and url.startswith("data:image/")
                        and ";base64," in url
                    ):
                        key = hashlib.sha256(url.encode("ascii")).digest()
                        digest = self.cache.get(key)
                        if digest is None:
                            digest = self.media(
                                base64.b64decode(url.split(",", 1)[1], validate=True)
                            )
                            self.cache[key] = digest
                            if len(self.cache) > 512:
                                self.cache.popitem(last=False)
                        entry.update(
                            digest=digest,
                            previously_sent=digest in self.seen,
                            bytes_changed=(
                                origin["digest"] != digest if origin else None
                            ),
                        )
                    else:
                        entry["unavailable"] = "external or opaque image"
                    media.append(entry)
                else:
                    for k in ("input", "messages", "content", "output"):
                        if k in item:
                            visit(item[k], call)

        visit(body)
        self.seen.update(m["digest"] for m in media if "digest" in m)
        per_call = {}
        for item in media:
            cid = item.get("tool_call_id")
            order = per_call.get(cid, 0)
            per_call[cid] = order + 1
            origin = item.get("source_frame")
            fact = self.tool_frames.get(
                (row["source"], row.get("session_id"), cid, order)
            )
            if fact and (
                not origin or fact["frame"].get("digest") == origin.get("digest")
            ):
                origin = fact["frame"].copy()
                origin.update(
                    {
                        k: fact.get(k)
                        for k in (
                            "capture_id",
                            "sensor_timestamp",
                            "parent_ref",
                            "parent_digest",
                            "crop",
                            "zoom",
                        )
                    }
                )
                item["source_frame"] = origin
                item["source_tool_event_id"] = fact["event_id"]
            if origin:
                meta = self.observations.get(
                    (
                        (fact or row).get("episode_id"),
                        origin.get("ref"),
                        origin.get("digest"),
                    )
                )
                if meta:
                    origin.update(
                        {
                            k: meta.get(k)
                            for k in (
                                "capture_id",
                                "sensor_time_s",
                                "sequence",
                                "run_id",
                            )
                        }
                    )
                item["bytes_changed"] = origin.get("digest") != item.get("digest")
        row["images"] = media

    def append(self, row, data=None):
        row["recording_id"] = self.run
        from .record_events import clock

        row["recorder_receive_monotonic_ns"] = time.monotonic_ns()
        row["recorder_clock_domain"] = clock
        if row["clock_domain"] == clock:
            self.latency_max_ns = max(
                self.latency_max_ns,
                row["recorder_receive_monotonic_ns"] - row["monotonic_ns"],
            )
        info = self.sources.setdefault(
            row["source"], {"last_sequence": 0, "received": 0, "reported_drops": {}}
        )
        info["received"] += 1
        if row.get("loss_bounds") and row["source_seq"] >= info["last_sequence"]:
            info["loss_bounds_monotonic_ns"] = row["loss_bounds"]
        info["last_sequence"] = max(info["last_sequence"], row["source_seq"])
        for k, v in row["dropped"].items():
            info["reported_drops"][k] = max(info["reported_drops"].get(k, 0), v)
        if row.get("session_id") and row["kind"] in (
            "model.start",
            "recording.agent_end",
        ):
            self.sessions[row["session_id"]] = row["kind"]
        payload = row.get("configuration")
        if row["kind"] == "model.start":
            self.configs["model"] = row.get("model")
        if isinstance(payload, dict) and payload.get("robot_config"):
            self.configs["robot"] = payload["robot_config"]
        if row.get("sim_step") is not None:
            self.configs["sampling"] = "reset and existing control steps"
        self.budget(1)
        if row["kind"] == "tool.media":
            self.tool_frames[
                (
                    row["source"],
                    row.get("session_id"),
                    row.get("tool_call_id"),
                    row.get("ordinal"),
                )
            ] = row
        elif row["kind"] == "observation.rgb":
            meta = row.get("provenance", {})
            self.observations[
                (row.get("episode_id"), row.get("ref"), meta.get("digest"))
            ] = meta
        if data is not None:
            if row["kind"] == "transport.send":
                self.request_images(row, data)
            elif row["kind"] == "tool.detail":
                row["result"] = public_detail(data.decode())
            else:
                if row.get("pixel_format") == "RGB":
                    from PIL import Image

                    stream = io.BytesIO()
                    Image.frombytes("RGB", (row["width"], row["height"]), data).save(
                        stream, "PNG"
                    )
                    data = stream.getvalue()
                row["digest"] = self.media(data)
                self.frame_count += 1
        raw = (
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode()
        index = b""
        if row["kind"] == "camera.frame" and row.get("camera") in (
            "top",
            "left_wrist",
            "right_wrist",
        ):
            keys = (
                "event_id",
                "source_seq",
                "clock_domain",
                "monotonic_ns",
                "wall_time_ns",
                "sensor_timestamp",
                "sensor_sequence",
                "sensor_clock_domain",
                "capture_id",
                "run_id",
                "episode_id",
                "sim_time",
                "sim_step",
                "action_id",
                "worker_request_id",
                "digest",
            )
            index = (
                json.dumps({k: row.get(k) for k in keys}, separators=(",", ":")) + "\n"
            ).encode()
        self.budget(len(raw) + len(index))
        if not self.index or self.segment_size + len(raw) > self.segment:
            self.index += 1
            self.segment_size = 0
        with (self.root / f"events-{self.index:05}.jsonl").open("ab") as out:
            out.write(raw)
        self.segment_size += len(raw)
        if index:
            with (self.root / f"frames-{row['camera']}-{self.index:05}.jsonl").open(
                "ab"
            ) as out:
                out.write(index)
        self.size += len(raw) + len(index)
        self.count += 1


def receive(sock, archive):
    packet, control, flags, _ = sock.recvmsg(131072, socket.CMSG_SPACE(4))
    data = None
    for level, typ, raw in control:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            fds = array.array("i")
            fds.frombytes(raw)
            for fd in fds:
                try:
                    size = os.fstat(fd).st_size
                    if size > 96 * 1024**2:
                        raise ValueError("oversize recording payload")
                    data = os.pread(fd, size, 0)
                finally:
                    os.close(fd)
    archive.append(json.loads(packet), data)


def record(args, stopping=lambda: False):
    archive = Archive(args.directory, args.max_mb * 1024**2, args.segment_mb * 1024**2)
    listen = selectors.DefaultSelector()
    paths = []
    try:
        for suffix in ("", ".media"):
            path = args.socket + suffix
            s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            s.bind(path)
            paths.append(path)
            os.chmod(path, 0o600)
            listen.register(s, selectors.EVENT_READ)
        last = 0
        closing_at = None
        while True:
            if stopping() and closing_at is None:
                closing_at = time.monotonic()
            if closing_at is not None and time.monotonic() - closing_at > 1:
                # Continuous camera sources may outlive this recorder.
                break
            ready = listen.select(0 if stopping() else 0.25)
            if stopping() and not ready:
                break
            for key, _ in ready:
                try:
                    receive(key.fileobj, archive)
                except Exception as exc:
                    name = type(exc).__name__
                    archive.faults[name] = archive.faults.get(name, 0) + 1
                    archive.errors += 1
                    archive.discarded += 1
            if time.monotonic() - last > 0.5:
                try:
                    archive.status()
                except OSError:
                    archive.errors += 1
                last = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        for key in list(listen.get_map().values()):
            key.fileobj.close()
        listen.close()
        for path in paths:
            os.unlink(path)
        archive.closing = True
        archive.status()


class Viewer(SimpleHTTPRequestHandler):
    def do_GET(self):
        from urllib.parse import urlsplit, parse_qs
        import re

        url = urlsplit(self.path)
        if re.fullmatch(r"/events-[0-9]{5,}\.jsonl", url.path):
            try:
                offset = int(parse_qs(url.query).get("offset", ["0"])[0])
                if offset < 0:
                    raise ValueError()
                with (Path(self.directory) / url.path[1:]).open("rb") as f:
                    f.seek(offset)
                    data = f.read()
            except (ValueError, OSError, OverflowError):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path in ("/", "/index.html", "/manifest.json") or re.fullmatch(
            r"/media/[a-f0-9]{64}", url.path
        ):
            super().do_GET()
        else:
            self.send_error(404)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("directory", type=Path)
    rec.add_argument("--socket", required=True)
    rec.add_argument("--max-mb", type=int, default=1024)
    rec.add_argument("--segment-mb", type=int, default=4)
    view = sub.add_parser("view")
    view.add_argument("directory", type=Path)
    view.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.command == "record":
        import signal

        stop = False

        def finish(*_):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGTERM, finish)
        signal.signal(signal.SIGINT, finish)
        record(args, lambda: stop)
    else:
        if not (args.directory / "manifest.json").is_file():
            p.error("select a recording directory")
        with ThreadingHTTPServer(
            ("127.0.0.1", args.port), partial(Viewer, directory=str(args.directory))
        ) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
