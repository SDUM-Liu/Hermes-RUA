"""Device-neutral tool contracts. The same dispatch is used by Hermes and offline clients."""

import json
import time
from jsonschema import Draft202012Validator
from .observations import capture, observation

TEXT = {"type": "string", "minLength": 1}
INT = {"type": "integer", "minimum": 1}
ARM = {"enum": ["left", "right"]}
CAM = {"enum": ["top", "left_wrist", "right_wrist"]}


def fields(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def command_fields(**properties):
    schema = fields(**properties)
    schema["properties"]["episode"] = TEXT
    return schema


def array(n, subtype):
    return {"type": "array", "minItems": n, "maxItems": n, "items": subtype}


OUTPUT = {
    "oneOf": [
        fields(ok={"const": True}, result={}),
        fields(ok={"const": False}, code=TEXT, message=TEXT),
    ]
}


class Tools:
    def __init__(self, runtime):
        self.runtime = runtime
        s = runtime.store
        self.entries = {}
        self.add(
            "episode",
            "Start a task episode in a named session.",
            fields(session=TEXT, goal=TEXT),
            s.begin,
        )
        self.add(
            "resume",
            "List persisted episodes in a session.",
            fields(session=TEXT),
            s.sessions,
        )
        self.add(
            "events",
            "Read a bounded event window including errors and receipts.",
            fields(episode=TEXT),
            s.recent,
        )
        self.add(
            "plan",
            "Record the current task phase and goal.",
            fields(episode=TEXT, phase=TEXT, goal=TEXT),
            lambda episode, **kw: s.record(episode, "plan", **kw),
        )
        self.add(
            "stop",
            "Submit a stop command to the selected actuator.",
            command_fields(
                arm={"enum": ["left", "right", "base"]}
                if runtime.backend.name == "robowild"
                else ARM,
                kind={"enum": ["move", "grip"]},
            ),
            lambda arm, kind, episode=None: runtime.stop(episode, arm, kind),
        )
        self.add(
            "state",
            "Read timestamped SDK or simulated state for one arm.",
            command_fields(arm=ARM),
            self.state,
        )
        self.add(
            "move",
            "Submit native TCP pose in arm base, XYZ metres and XYZ Euler degrees.",
            command_fields(
                arm=ARM,
                pose=array(6, {"type": "number"}),
                speed={"type": "integer", "minimum": 1, "maximum": 100},
            ),
            lambda arm, episode=None, **kw: runtime.submit(episode, arm, "move", **kw),
        )
        self.add(
            "grip",
            "Submit independent gripper width (metres) and effort (newton metres).",
            command_fields(
                arm=ARM,
                width_m={"type": "number", "minimum": 0},
                effort={"type": "number", "minimum": 0},
            ),
            lambda arm, episode=None, **kw: runtime.submit(episode, arm, "grip", **kw),
        )
        self.add(
            "progress",
            "Read the dispatch record and current device feedback.",
            fields(action_id=TEXT),
            runtime.progress,
        )
        self.add(
            "observe",
            "Capture a selected RGB view and return its reference.",
            fields(episode=TEXT, camera=CAM),
            lambda **kw: capture(runtime, **kw),
        )
        from .views import capture_views

        self.add(
            "observe_views",
            "Capture selected RGB sources concurrently with their calibration references.",
            fields(
                episode=TEXT,
                cameras={
                    "type": "array",
                    "items": CAM,
                    "minItems": 1,
                    "maxItems": 3,
                    "uniqueItems": True,
                },
            ),
            lambda **kw: capture_views(runtime, **kw),
        )

        def judgment(episode, refs, assessment):
            for ref in refs:
                observation(s, episode, ref)
            return s.record(episode, "model_judgment", refs=refs, assessment=assessment)

        self.add(
            "judge",
            "Record a model assessment citing existing source frames.",
            fields(
                episode=TEXT,
                refs={"type": "array", "items": INT},
                assessment=TEXT,
            ),
            judgment,
        )
        self.add(
            "model_result",
            "Store the model's proposed outcome and rationale.",
            fields(
                episode=TEXT,
                outcome={"enum": ["success", "failure", "unknown"]},
                reason=TEXT,
            ),
            lambda episode, **kw: s.record(episode, "model_result", **kw),
        )
        self.add(
            "frame",
            "Resolve and verify a referenced frame for on-demand image analysis.",
            fields(episode=TEXT, ref=INT),
            lambda **kw: observation(s, **kw),
        )
        self.add(
            "compare",
            "Resolve two same-camera source images in time order.",
            fields(episode=TEXT, earlier=INT, later=INT),
            self.compare,
        )

    def state(self, arm, episode=None):
        sample = self.runtime.backend.state(arm)
        if episode is None:
            episode = self.runtime.store.begin("observation", "state")
        self.runtime.store.record(episode, "state", arm=arm, sample=sample)
        return dict(sample, episode=episode)

    def compare(self, episode, earlier, later):
        frames = [observation(self.runtime.store, episode, i) for i in (earlier, later)]
        if frames[0]["camera"] != frames[1]["camera"] or earlier >= later:
            raise ValueError("need ordered frames from the same camera")
        return frames

    def add(self, name, description, schema, run):
        key = "embodied_" + name
        if key in self.entries:
            raise ValueError("duplicate tool " + key)
        Draft202012Validator.check_schema(schema)
        self.entries[key] = (
            {"name": key, "description": description, "parameters": schema},
            run,
        )

    def call(self, name, args):
        start = time.monotonic()
        try:
            schema, run = self.entries[name]
            Draft202012Validator(schema["parameters"]).validate(args)
            json.dumps(args, allow_nan=False)
            result = {"ok": True, "result": run(**args)}
        except Exception as exc:
            result = {
                "ok": False,
                "code": type(exc).__name__,
                "message": str(exc) or "operation failed",
            }
        episode = args.get("episode")
        if episode:
            try:
                self.runtime.store.record(
                    episode,
                    "tool",
                    name=name,
                    arguments=args,
                    ok=result["ok"],
                    elapsed=time.monotonic() - start,
                    error=result.get("message"),
                )
            except Exception:
                if result["ok"]:
                    raise
        from .results import result_schema

        Draft202012Validator(result_schema(name)).validate(result)
        return result
