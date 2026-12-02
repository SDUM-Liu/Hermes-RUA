"""Replay a saved EAF RGB observation through Hermes and the real SDK, using a local HTTP fixture."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

from embodied.observations import observation
from embodied.record_events import enabled, event, scope
from embodied.record_model import install_http
from embodied.robowild_vision import visual_result
from embodied.store import Store


def main():
    import httpx
    from openai import OpenAI
    from agent.codex_responses_adapter import _chat_messages_to_responses_input

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("episode")
    parser.add_argument("ref", type=int)
    args = parser.parse_args()
    frame = observation(Store(args.home), args.episode, args.ref)
    captured = []

    def respond(req):
        body = json.loads(req.content)
        images = [
            p["image_url"]
            for m in body["input"]
            if isinstance(m.get("output"), list)
            for p in m["output"]
            if p.get("type") == "input_image"
        ]
        captured.extend(
            hashlib.sha256(base64.b64decode(url.split(",", 1)[1])).hexdigest()
            for url in images
        )
        return httpx.Response(
            200, json={"id": "fixture", "object": "response", "output": []}
        )

    install_http()
    with scope(
        session_id="offline-media",
        episode_id=args.episode,
        model_request_id=uuid4().hex,
        tool_call_id="fixture-frame",
    ):
        output = visual_result(
            "embodied_frame",
            {"episode": args.episode, "ref": args.ref},
            {"ok": True, "result": frame},
            None,
        )
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "fixture-frame",
                        "type": "function",
                        "function": {"name": "embodied_frame", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "fixture-frame",
                "content": output["content"],
            },
        ]
        with OpenAI(
            api_key="offline",
            base_url="http://local.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client:
            client.responses.create(
                model="fixture", input=_chat_messages_to_responses_input(messages)
            )
        assert captured == [frame["digest"]], captured
        event("fixture.verified", digest=captured[0], ref=args.ref)
    # Allow the observation-only transfer thread of this short-lived test process to run.
    if enabled():
        time.sleep(0.25)
    print(json.dumps({"fixture_received": captured, "ref": args.ref}))


if __name__ == "__main__":
    main()
