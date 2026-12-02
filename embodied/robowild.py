"""EAF client for the local Isaac process. This module has no simulator dependencies."""

import base64
import json
import math
import os
import socket
from pathlib import Path
from uuid import uuid4

CAMERAS = {
    "top": "mid_cam",
    "left_wrist": "wrist_cam_fl",
    "right_wrist": "wrist_cam_fr",
}
SENSORIMOTOR = "aloha_sensorimotor_v1"
TERMS = {
    "arm_action_left": 6,
    "gripper_action_left": 1,
    "arm_action_right": 6,
    "gripper_action_right": 1,
    "base_action": 3,
}


def validate_targets(terms):
    if not terms or set(terms) - TERMS.keys():
        raise ValueError("expected named ALOHA joint_position action terms")
    for name, values in terms.items():
        if len(values) != TERMS[name] or not all(
            type(v) in (int, float) and math.isfinite(v) for v in values
        ):
            raise ValueError(f"{name} requires {TERMS[name]} finite numbers")
        if name.startswith("gripper") and not 0 <= values[0] <= 1:
            raise ValueError("native closure domain is [0,1]")


class RoboWild:
    name = "robowild"

    def __init__(self, home):
        self.path = Path(
            os.environ.get("ROBOWILD_SOCKET", Path(home) / "robowild.sock")
        )
        self.config = {
            "robot": "Aloha",
            "control_mode": "joint_position",
            "task": os.environ.get("ROBOWILD_TASK", "01-01"),
            "socket": str(self.path.resolve()),
        }

    def request(self, op, **args):
        rid = uuid4().hex
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(float(os.environ.get("ROBOWILD_REPLY_TIMEOUT", "120")))
            try:
                client.connect(str(self.path))
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"RoboWild worker socket missing: {self.path}"
                ) from exc
            wire = dict(request_id=rid, op=op, task=self.config["task"], args=args)
            from .record_events import context, enabled, event

            if enabled():
                wire["trace"] = context.get()
                event(
                    "worker.dispatch",
                    worker_request_id=rid,
                    operation=op,
                    action_id=args.get("action_id"),
                )
            client.sendall(json.dumps(wire, allow_nan=False).encode() + b"\n")
            with client.makefile("rb") as stream:
                line = stream.readline()
        if not line:
            raise ConnectionError("worker closed before reply")
        try:
            reply = json.loads(line)
        except (UnicodeError, ValueError) as exc:
            raise ConnectionError("incomplete worker reply") from exc
        if reply["request_id"] != rid:
            raise ConnectionError("worker reply ID mismatch")
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def submit_action(self, action):
        if action["kind"] != "native":
            raise ValueError(
                "ALOHA joint_position has no Piper TCP speed or gripper effort field"
            )
        terms = action["target"]["terms"]
        validate_targets(terms)
        return self.request("submit", action_id=action["id"], terms=terms)

    def features(self):
        """Read the worker's advertised features without resetting or advancing physics."""
        if not self.path.exists():
            return ()
        try:
            return self.request("capabilities")["features"]
        except (OSError, RuntimeError, KeyError):
            # Workers predating capability negotiation retain their native tool catalog.
            return ()

    def state(self, arm):
        return self.request("state", arm=arm)

    def feedback(self, action_id):
        return self.request("feedback", action_id=action_id)

    def stop(self, arm, kind):
        return self.request("stop", arm=arm, kind=kind)

    def capture(self, camera, channel):
        frame = self.request("capture", camera=camera, channel=channel)
        data = base64.b64decode(frame.pop("data"), validate=True)
        return data, frame.pop("mime"), frame.pop("sim_time"), frame


def add_tools(catalog):
    from .observations import capture
    from .tools import CAM, TEXT, array, fields, command_fields

    runtime = catalog.runtime
    backend = runtime.backend
    terms = {
        "type": "object",
        "minProperties": 1,
        "additionalProperties": False,
        "properties": {name: array(n, {"type": "number"}) for name, n in TERMS.items()},
    }
    catalog.add(
        "sim_action",
        "Submit one native physics control step. Arms: six absolute joint radians. "
        "Grippers: [closure], 0 open, 1 closed. Base: absolute odom x m, y m, yaw rad. "
        "Omitted terms retain their targets.",
        command_fields(terms=terms),
        lambda terms, episode=None: runtime.submit(
            episode, "robot", "native", terms=terms
        ),
    )
    catalog.add(
        "sim_depth",
        "Capture optical-axis depth in metres as a float32 NPY artifact.",
        fields(episode=TEXT, camera=CAM),
        lambda **kw: capture(runtime, channel="depth", **kw),
    )
    for operation, description in (
        ("reset", "Reset the simulator and capture the initial targets."),
        ("end", "End this simulation run, preserving its final observations."),
    ):

        def invoke(episode, op=operation):
            result = backend.request(op, episode=episode)
            runtime.store.record(episode, "sim_" + op, result=result)
            return result

        catalog.add("sim_" + operation, description, fields(episode=TEXT), invoke)

    if SENSORIMOTOR in backend.features():
        try:
            from . import robowild_control, robowild_perception
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "scipy", "PIL"}:
                raise
            import warnings

            warnings.warn(
                "Install the robowild extra to enable RGB-D and TCP tools.",
                stacklevel=2,
            )
            return
        solver = os.environ.get("ROBOWILD_IK", "measured")
        if solver == "bounded":
            from .robowild_bounded_ik import ik_target
        elif solver == "measured":
            ik_target = robowild_control.ik_target
        else:
            raise ValueError("ROBOWILD_IK must be 'measured' or 'bounded'")
        backend.config.update(sensorimotor=SENSORIMOTOR, ik_solver=solver)
        robowild_control.add_tools(catalog, solver=ik_target)
        robowild_perception.add_tools(catalog)
