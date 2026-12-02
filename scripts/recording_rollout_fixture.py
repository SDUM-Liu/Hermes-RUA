"""Fixed model-free RoboWild rollout through the normal EAF Hermes entry point."""

import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from embodied.agent import run
from embodied.demo import fixture
from embodied.integration import build


def images(body):
    if isinstance(body, list):
        return [digest for item in body for digest in images(item)]
    if isinstance(body, dict):
        return [digest for value in body.values() for digest in images(value)]
    if isinstance(body, str) and body.startswith("data:image/"):
        return [hashlib.sha256(base64.b64decode(body.split(",", 1)[1])).hexdigest()]
    return []


def main():
    if os.environ.get("EMBODIED_BACKEND") != "robowild":
        raise SystemExit("This fixture requires RoboWild.")
    session = uuid4().hex
    catalog = build(Path(os.environ["EMBODIED_HOME"]))

    def call(name, **args):
        reply = catalog.call("embodied_" + name, args)
        if not reply["ok"]:
            raise RuntimeError(reply)
        return reply["result"]

    ep = call("episode", session=session, goal="offline recording comparison")
    initial = call("sim_reset", episode=ep)
    state = call("state", episode=ep, arm="left")
    target = list(state["joints_rad"])
    target[0] += 0.005
    plan = [
        ("observe", dict(episode=ep, camera="top")),
        ("sim_action", dict(episode=ep, terms={"arm_action_left": target})),
        (
            "observe_views",
            dict(episode=ep, cameras=["top", "left_wrist", "right_wrist"]),
        ),
    ]
    with (
        TemporaryDirectory() as profile,
        patch.dict(os.environ, HERMES_HOME=profile),
        fixture(scripted_calls=plan) as (url, requests),
    ):
        # This temporary test profile exposes the three fixed tools directly in both A/B runs.
        (Path(profile) / "config.yaml").write_text(
            json.dumps(
                {
                    "tools": {"tool_search": {"enabled": "off"}},
                    "toolsets": ["embodied"],
                    "model": {"supports_vision": True},
                    "auxiliary": {
                        "title_generation": {
                            "enabled": False,
                            "model_upgrade_enabled": False,
                        }
                    },
                }
            )
        )
        reply = run(
            "Run the local recording fixture.",
            "fixture",
            session,
            "custom",
            url,
            "codex_responses",
            "offline",
        )
    assert reply.get("final_response") == "Hermes offline demo complete."
    end = call("sim_end", episode=ep)
    outputs = [m for m in reply["messages"] if m.get("role") == "tool"]
    if len(outputs) != len(plan) or end["sim_time"] - initial["sim_time"] < 0.19:
        raise RuntimeError("Fixture did not execute its complete tool sequence.")
    assert [len(images(body)) for body in requests] == [0, 1, 1, 4], (
        "Unexpected Responses image history"
    )
    print(
        json.dumps(
            {
                "session": session,
                "episode": ep,
                "run_id": initial["run_id"],
                "tools": [k for k, _ in plan],
                "requests": len(requests),
                "wire_images": [images(body) for body in requests],
                "returned_tools": len(outputs),
                "target": target,
                "sim_elapsed": end["sim_time"] - initial["sim_time"],
                "final": reply["final_response"],
            }
        )
    )


if __name__ == "__main__":
    main()
