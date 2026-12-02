"""Best-effort Linux recording taps. The control protocol never waits for an acknowledgement."""

import array
import contextvars
import itertools
import json
import os
import socket
import time
import uuid
from collections import Counter
from contextlib import contextmanager

context = contextvars.ContextVar("recording_context", default={})
source = uuid.uuid4().hex
host = socket.gethostname()
try:
    with open("/proc/sys/kernel/random/boot_id") as stream:
        clock = host + "/" + stream.read().strip()
except OSError:
    clock = host + "/" + source
seq = itertools.count(1)
drops = Counter()
loss_times = {}
sockets = {}


def reset_source():
    global source, seq
    source = uuid.uuid4().hex
    seq = itertools.count(1)
    drops.clear()
    loss_times.clear()
    for sock in sockets.values():
        sock.close()
    sockets.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=reset_source)


def enabled():
    return os.environ.get("EAF_RECORD_SOCKET")


@contextmanager
def scope(**ids):
    token = context.set({**context.get(), **ids})
    try:
        yield
    finally:
        context.reset(token)


def small(value, depth=0):
    """Bound observer work and never copy inline media, credentials or private thinking."""
    if isinstance(value, str):
        if len(value) > 16384 or "base64," in value:
            return {"omitted_chars": len(value)}
        if (
            value.lstrip().startswith(("{", "["))
            and depth <= 7
            and any(
                key in value.lower()
                for key in (
                    '"headers"',
                    '"authorization"',
                    '"api_key"',
                    '"refresh_token"',
                    '"access_token"',
                    '"encrypted_content"',
                    '"reasoning_content"',
                    '"password"',
                    '"data"',
                )
            )
        ):
            try:
                return json.dumps(
                    small(json.loads(value), depth + 1), ensure_ascii=False
                )
            except (ValueError, RecursionError):
                return {"omitted": "unstructured sensitive payload"}
        return value
    if depth > 7:
        return {"omitted": "nesting"}
    if isinstance(value, dict):
        return {
            k: small(v, depth + 1)
            for k, v in itertools.islice(value.items(), 64)
            if k.lower()
            not in {
                "data",
                "api_key",
                "headers",
                "client_secret",
                "private_key",
                "authorization",
                "access_token",
                "refresh_token",
                "password",
                "reasoning_content",
                "thinking",
                "encrypted_content",
            }
        }
    if isinstance(value, (list, tuple)):
        out = [small(v, depth + 1) for v in value[:64]]
        if len(value) > 64:
            out.append({"omitted_items": len(value) - 64})
        return out
    return value if isinstance(value, (int, float, bool, type(None))) else None


def memory_fd():
    if hasattr(os, "memfd_create"):
        return os.memfd_create("eaf-sample", os.MFD_CLOEXEC)
    # Portable Python builds can omit the wrapper on a kernel that supports memfd.
    import ctypes

    fd = ctypes.CDLL(None, use_errno=True).memfd_create(b"eaf-sample", 1)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create")
    return fd


def event(kind, *, blob=None, timestamp=None, reserved_seq=None, **fields):
    endpoint = enabled()
    if not endpoint:
        return
    lane = "media" if blob is not None else "events"
    fd = None
    try:
        mono, wall = timestamp or (time.monotonic_ns(), time.time_ns())
        n = reserved_seq if reserved_seq is not None else next(seq)
        row = context.get().copy()
        row.update(fields)
        row.update(
            kind=kind,
            event_id=f"{source}-{n}",
            source=source,
            source_seq=n,
            clock_domain=clock,
            host=host,
            monotonic_ns=mono,
            wall_time_ns=wall,
            dropped=dict(drops),
            loss_bounds=loss_times.copy(),
            pid=os.getpid(),
        )
        header = json.dumps(small(row), allow_nan=False, separators=(",", ":")).encode()
        if len(header) > 120000:
            raise ValueError("oversize event")
        dest = endpoint + (".media" if lane == "media" else "")
        sock = sockets.get(lane)
        if sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.setblocking(False)
            sockets[lane] = sock
        ancillary = []
        if blob is not None:
            fd = memory_fd()
            if os.write(fd, blob) != len(blob):
                raise OSError("short memory copy")
            ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]
        sock.sendmsg([header], ancillary, 0, dest)
    except Exception:
        drops[lane] += 1
        now = time.monotonic_ns()
        first = loss_times.get(lane, (now, now))[0]
        loss_times[lane] = (first, now)
        if lane == "media" and drops[lane] & (drops[lane] - 1) == 0:
            event("recording.gap", lost_lane=lane, count=drops[lane])
    finally:
        if fd is not None:
            os.close(fd)
