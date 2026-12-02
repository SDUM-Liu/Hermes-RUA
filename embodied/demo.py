"""A local OpenAI-compatible fixture exercises the actual Hermes conversation loop."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from uuid import uuid4


@contextmanager
def fixture(use_tool=False, scripted_calls=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/responses") and "input" in body:
                requests.append(body)
                response = dict(
                    id="resp_fixture",
                    object="response",
                    created_at=1,
                    status="completed",
                    model=body.get("model", "fixture"),
                    output=[
                        dict(
                            type="message",
                            id="msg_fixture",
                            role="assistant",
                            status="completed",
                            content=[
                                dict(
                                    type="output_text",
                                    text="Hermes offline demo complete.",
                                    annotations=[],
                                )
                            ],
                        )
                    ],
                    usage=dict(input_tokens=10, output_tokens=5, total_tokens=15),
                )
                step = len(requests) - 1
                scripted = scripted_calls is not None and step < len(scripted_calls)
                if scripted:
                    name, args = scripted_calls[step]
                    item = dict(
                        type="function_call",
                        id=f"fc_fixture_{step}",
                        call_id=f"call_fixture_{step}",
                        status="completed",
                        name="embodied_" + name,
                        arguments=json.dumps(args),
                    )
                    response["output"] = [item]
                if body.get("stream") and scripted:
                    events = [
                        (
                            "response.created",
                            dict(
                                response=dict(response, output=[], status="in_progress")
                            ),
                        ),
                        (
                            "response.output_item.added",
                            dict(
                                output_index=0,
                                item=dict(item, arguments="", status="in_progress"),
                            ),
                        ),
                        (
                            "response.function_call_arguments.delta",
                            dict(
                                output_index=0,
                                item_id=item["id"],
                                delta=item["arguments"],
                            ),
                        ),
                        (
                            "response.function_call_arguments.done",
                            dict(
                                output_index=0,
                                item_id=item["id"],
                                arguments=item["arguments"],
                            ),
                        ),
                        ("response.output_item.done", dict(output_index=0, item=item)),
                        ("response.completed", dict(response=response)),
                    ]
                elif body.get("stream"):
                    item = response["output"][0]
                    part = item["content"][0]
                    loc = dict(item_id=item["id"], output_index=0, content_index=0)
                    events = [
                        (
                            "response.created",
                            dict(
                                response=dict(response, output=[], status="in_progress")
                            ),
                        ),
                        (
                            "response.output_item.added",
                            dict(
                                output_index=0,
                                item=dict(item, status="in_progress", content=[]),
                            ),
                        ),
                        (
                            "response.content_part.added",
                            dict(**loc, part=dict(part, text="")),
                        ),
                        (
                            "response.output_text.delta",
                            dict(**loc, delta=part["text"], logprobs=[]),
                        ),
                        (
                            "response.output_text.done",
                            dict(**loc, text=part["text"], logprobs=[]),
                        ),
                        ("response.content_part.done", dict(**loc, part=part)),
                        ("response.output_item.done", dict(output_index=0, item=item)),
                        ("response.completed", dict(response=response)),
                    ]
                if body.get("stream"):
                    data = "".join(
                        "event: "
                        + tag
                        + "\n"
                        + "data: "
                        + json.dumps(dict(type=tag, sequence_number=i, **fields))
                        + "\n\n"
                        for i, (tag, fields) in enumerate(events)
                    ).encode()
                    mime = "text/event-stream"
                else:
                    data = json.dumps(response).encode()
                    mime = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if "model" not in body or "messages" not in body:
                self.send_error(404)
                return
            requests.append(body)
            replies = (
                [
                    json.loads(m["content"])
                    for m in body["messages"]
                    if m.get("role") == "tool"
                ]
                if use_tool
                else []
            )
            step = len(replies)
            plan = [
                (
                    "episode",
                    lambda: dict(
                        session="offline", goal="test a simulated pick observation"
                    ),
                ),
                ("observe", lambda: dict(episode=replies[0]["result"], camera="top")),
                (
                    "move",
                    lambda: dict(
                        episode=replies[0]["result"],
                        arm="left",
                        pose=[0.1, 0, 0.15, 0, 0, 0],
                        speed=5,
                    ),
                ),
                ("progress", lambda: dict(action_id=replies[2]["result"]["id"])),
                (
                    "grip",
                    lambda: dict(
                        episode=replies[0]["result"],
                        arm="left",
                        width_m=0.02,
                        effort=0.1,
                    ),
                ),
                ("progress", lambda: dict(action_id=replies[4]["result"]["id"])),
                (
                    "observe",
                    lambda: dict(episode=replies[0]["result"], camera="left_wrist"),
                ),
                (
                    "model_result",
                    lambda: dict(
                        episode=replies[0]["result"],
                        outcome="unknown",
                        reason="Simulated receipts and a fixture image do not show an object being held.",
                    ),
                ),
            ]
            calling = (
                use_tool and step < len(plan) and all(r.get("ok") for r in replies)
            )
            message = {"role": "assistant", "content": "Hermes offline demo complete."}
            if calling:
                message.update(
                    content=None,
                    tool_calls=[
                        dict(
                            id="call_demo_" + str(step),
                            type="function",
                            function={
                                "name": "embodied_" + plan[step][0],
                                "arguments": json.dumps(plan[step][1]()),
                            },
                        )
                    ],
                )
            base = dict(id="fixture", model=body["model"], created=1)
            reason = "tool_calls" if calling else "stop"
            if body.get("stream"):
                delta = dict(message)
                if calling:
                    delta["tool_calls"][0]["index"] = 0
                part = dict(
                    base,
                    object="chat.completion.chunk",
                    choices=[dict(index=0, delta=delta, finish_reason=None)],
                )
                end = dict(
                    base,
                    object="chat.completion.chunk",
                    choices=[dict(index=0, delta={}, finish_reason=reason)],
                )
                data = (
                    "data: "
                    + json.dumps(part)
                    + "\n\ndata: "
                    + json.dumps(end)
                    + "\n\ndata: [DONE]\n\n"
                ).encode()
                mime = "text/event-stream"
            else:
                data = json.dumps(
                    dict(
                        base,
                        object="chat.completion",
                        choices=[dict(index=0, message=message, finish_reason=reason)],
                        usage=dict(
                            prompt_tokens=10, completion_tokens=5, total_tokens=15
                        ),
                    )
                ).encode()
                mime = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_agent_demo(use_tool=False):
    from unittest.mock import patch
    import tempfile

    with (
        tempfile.TemporaryDirectory() as profile,
        patch.dict(os.environ, HERMES_HOME=profile, EMBODIED_BACKEND="fake"),
        patch.object(tempfile, "tempdir", tempfile.gettempdir()),
    ):
        os.environ.pop("EMBODIED_DEVICE", None)
        os.environ.pop("EMBODIED_SOCKET", None)
        return _run_fake_profile(use_tool)


def _run_fake_profile(use_tool=False):
    from run_agent import AIAgent
    from tools.registry import registry
    from .integration import build

    if use_tool:
        catalog = build(os.environ.get("EMBODIED_HOME", ".state"))
        for name, (schema, _) in catalog.entries.items():
            registry.register(
                name=name,
                toolset="embodied",
                schema=schema,
                handler=lambda args, _name=name, **kw: json.dumps(
                    catalog.call(_name, args)
                ),
            )
    with fixture(use_tool) as (url, requests):
        agent = AIAgent(
            model="fixture-chat",
            provider="custom",
            api_mode="chat_completions",
            base_url=url,
            api_key="offline-placeholder",
            enabled_toolsets=["embodied"] if use_tool else [],
            max_iterations=14,
            quiet_mode=True,
            session_id=uuid4().hex,
        )
        from .record_model import observing

        with observing(agent, agent.session_id):
            result = agent.run_conversation(
                "Run the simulated motion and gripper experiment, inspect the images."
                if use_tool
                else "Reply to the offline smoke test."
            )
        tool_results = [
            m.get("content")
            for m in requests[-1].get("messages", [])
            if m.get("role") == "tool"
        ]
        if result.get("final_response") != "Hermes offline demo complete." or (
            use_tool
            and (
                len(tool_results) != 8
                or any(not json.loads(m).get("ok") for m in tool_results)
            )
        ):
            raise RuntimeError(
                f"Hermes demo failed: {result.get('final_response')}, tool results: {tool_results}"
            )
        return dict(
            response=result["final_response"],
            requests=len(requests),
            tool_results=tool_results,
        )


def main():
    import sys

    print(json.dumps(run_agent_demo("fake" in sys.argv[2:]), ensure_ascii=False))
