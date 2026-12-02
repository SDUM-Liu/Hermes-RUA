"""Passive adapters for the pinned Hermes lifecycle and synchronous HTTPX transports."""

from collections import deque
from contextlib import contextmanager, ExitStack
import functools
import threading
import time
from uuid import uuid4
from .record_events import context, drops, enabled, event, scope

pending = deque(maxlen=4)
sender = None


def _forward():
    while True:
        try:
            body, fields, stamp = pending.popleft()
        except IndexError:
            time.sleep(0.01)
            continue
        try:
            kind = fields.pop("payload_kind", "transport.send")
            if isinstance(body, str):
                body = body.encode()
            event(kind, blob=body, timestamp=stamp, **fields)
        except Exception:
            drops["transfer"] += 1


class PublicStream:
    """Observe complete SSE data lines as the original client consumes them."""

    def __init__(self, fields):
        self.fields = fields
        self.tail = b""
        self.skip_line = False

    def consume(self, chunk):
        import json

        lines = chunk.split(b"\n")
        lines[0] = self.tail + lines[0]
        self.tail = lines.pop()
        for line in lines:
            if self.skip_line:
                self.skip_line = False
                continue
            if not line.startswith(b"data:") or len(line) > 262144:
                continue
            try:
                packet = json.loads(line[5:])
            except (ValueError, UnicodeError):
                continue
            if not isinstance(packet, dict):
                continue
            typ = packet.get("type")
            if typ in (
                "response.output_text.delta",
                "response.reasoning_summary_text.delta",
            ):
                self.text(
                    "model.delta"
                    if typ == "response.output_text.delta"
                    else "model.summary_delta",
                    packet.get("delta"),
                )
            for choice in packet.get("choices", []):
                delta = choice.get("delta") or {}
                self.text("model.delta", delta.get("content"))
                self.text("model.summary_delta", delta.get("reasoning_summary"))
        if len(self.tail) > 262144:
            self.tail = b""
            self.skip_line = True

    def text(self, kind, value):
        if isinstance(value, str) and value:
            event(kind, text=value, origin="httpx.sse", **self.fields)


def install_http():
    import httpx

    global sender
    if sender is None:
        sender = threading.Thread(
            target=_forward, daemon=True, name="eaf-media-transfer"
        )
        sender.start()
    original = httpx.Client._send_single_request
    if getattr(original, "_eaf_record", False):
        return

    @functools.wraps(original)
    def send(client, request):
        ids = context.get()
        if (
            not enabled()
            or not ids.get("model_request_id")
            or not request.url.path.rstrip("/").endswith(
                ("/responses", "/chat/completions")
            )
        ):
            return original(client, request)
        fields = {**ids, "transport_attempt_id": uuid4().hex}
        stamp = time.monotonic_ns(), time.time_ns()
        event("transport.begin", timestamp=stamp, **fields)
        try:
            body = request.content
            if len(pending) < 4 and len(body) <= 96 * 1024**2:
                from . import record_events

                pending.append(
                    (
                        body,
                        {
                            **fields,
                            "reserved_seq": next(record_events.seq),
                            "encoding": request.headers.get(
                                "content-encoding", "identity"
                            ),
                        },
                        stamp,
                    )
                )
            else:
                drops["request_media"] += 1
                event("transport.media_unavailable", **fields)
        except Exception:
            event("transport.media_unavailable", **fields)
        try:
            response = original(client, request)
        except BaseException as exc:
            event("transport.error", error=type(exc).__name__, **fields)
            raise
        event("transport.headers", status=response.status_code, **fields)
        if (
            "text/event-stream" in response.headers.get("content-type", "")
            and response.headers.get("content-encoding", "identity") == "identity"
        ):
            upstream = response.stream
            observer = PublicStream(fields)

            class ObservedStream(httpx.SyncByteStream):
                def __iter__(self):
                    for chunk in upstream:
                        try:
                            observer.consume(chunk)
                        except Exception:
                            drops["stream_sample"] += 1
                        yield chunk

                def close(self):
                    upstream.close()

            response.stream = ObservedStream()
        return response

    send._eaf_record = True
    httpx.Client._send_single_request = send


@contextmanager
def observing(agent, session):
    if not enabled():
        yield
        return
    try:
        from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager

        manager = get_plugin_manager()
        plugin = PluginContext(PluginManifest(name="embodied-recording"), manager)
    except Exception as exc:
        event("observer.error", error=type(exc).__name__)
        yield
        return
    starts = {}
    calls = {}
    opened = {}
    completed = set()

    def logical_ids(kw):
        return dict(
            session_id=session,
            model_request_id=f"{session}/{kw.get('turn_id')}/{kw.get('api_call_count')}",
            tool_call_id=None,
            hermes_request_id=kw.get("api_request_id"),
        )

    def binding(next_call, **kw):
        if kw.get("session_id") != session:
            return next_call()
        cid = kw.get("tool_call_id")
        ids = (
            {**calls.get(cid, {}), "session_id": session, "tool_call_id": cid}
            if cid
            else logical_ids(kw)
        )
        with scope(**ids):
            return next_call()

    def pre(**kw):
        if kw.get("session_id") != session:
            return
        event("model.start", model=kw.get("model"), retry=kw.get("retry_count"))

    def post(**kw):
        if kw.get("session_id") != session:
            return
        msg = kw.get("assistant_message")
        summary = []
        for item in getattr(msg, "codex_reasoning_items", None) or []:
            if isinstance(item, dict):
                summary.extend(
                    v["text"]
                    for v in item.get("summary", [])
                    if isinstance(v, dict)
                    and v.get("type") == "summary_text"
                    and isinstance(v.get("text"), str)
                )
        event(
            "model.response",
            text=getattr(msg, "content", None),
            reasoning_summary=summary or None,
        )
        for call in getattr(msg, "tool_calls", None) or []:
            calls[call.id] = context.get().copy()
            event(
                "tool.generated",
                tool_call_id=call.id,
                tool=call.function.name,
                arguments=call.function.arguments,
            )
        event("model.end", finish=kw.get("finish_reason"), usage=kw.get("usage"))

    def error(**kw):
        if kw.get("session_id") == session:
            event(
                "model.error",
                status=kw.get("status_code"),
                error_type=(kw.get("error") or {}).get("type"),
            )

    def start(cid, name, args):
        ids = {**calls.get(cid, {"session_id": session}), "tool_call_id": cid}
        opened[cid] = ids
        context.set(ids)
        starts[cid] = time.monotonic_ns()
        event("tool.start", tool=name, arguments=args)

    def complete(cid, name, args, result):
        completed.add(cid)
        with scope(**opened.pop(cid, calls.get(cid, {})), tool=name):
            begin = starts.pop(cid, None)
            if isinstance(result, dict) and result.get("_multimodal"):
                result = {
                    "text": result.get("text_summary"),
                    "frames": result.get("meta", {}).get("frames"),
                }
            if isinstance(result, str) and len(result) > 12000:
                from . import record_events

                if len(pending) < pending.maxlen and len(result) <= 8 * 1024**2:
                    pending.append(
                        (
                            result,
                            {
                                **context.get(),
                                "tool_call_id": cid,
                                "payload_kind": "tool.detail",
                                "reserved_seq": next(record_events.seq),
                            },
                            (time.monotonic_ns(), time.time_ns()),
                        )
                    )
                else:
                    drops["tool_detail"] += 1
            event(
                "tool.end",
                tool_call_id=cid,
                result=result,
                duration_ns=time.monotonic_ns() - begin if begin is not None else None,
            )

    with ExitStack() as stack, scope(session_id=session):
        try:
            install_http()
            for name, fn in (
                ("pre_api_request", pre),
                ("post_api_request", post),
                ("api_request_error", error),
            ):

                def observed(_fn=fn, **kw):
                    if kw.get("session_id") == session:
                        with scope(**logical_ids(kw)):
                            _fn(**kw)

                handle = plugin.register_hook(name, observed)
                stack.callback(handle.dispose)
            for kind in ("tool_execution", "llm_execution"):
                stack.callback(plugin.register_middleware(kind, binding).dispose)
            manager._publish_staged_registrations(plugin)

            def attach(attr, callback):
                old = getattr(agent, attr, None)

                def relay(*args, **kwargs):
                    try:
                        callback(*args, **kwargs)
                    except Exception:
                        drops["callback"] += 1
                    if old:
                        return old(*args, **kwargs)

                setattr(agent, attr, relay)
                stack.callback(setattr, agent, attr, old)

            attach("tool_start_callback", start)
            attach("tool_complete_callback", complete)
            # Preserve the original streaming mode. A callback can enable streaming in Hermes.
            if getattr(agent, "stream_delta_callback", None):
                attach(
                    "stream_delta_callback",
                    lambda text: event("model.callback_delta", text=text),
                )
        except Exception as exc:
            event("observer.error", error=type(exc).__name__)
        try:
            yield
        except BaseException as exc:
            event("agent.error", error=type(exc).__name__)
            raise
        finally:
            for cid, ids in tuple(calls.items()):
                if cid not in completed:
                    with scope(**ids):
                        event(
                            "tool.terminal_unknown",
                            tool_call_id=cid,
                            started=cid in starts,
                        )
            event(
                "recording.agent_end",
                session_id=session,
                pending_transfers=len(pending),
            )
