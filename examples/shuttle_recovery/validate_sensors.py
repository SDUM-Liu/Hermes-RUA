"""Run registered physical tools on archived sensor packets, without a simulator or CAN."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from embodied.integration import build


class SensorReplay:
    name = "sensor_replay"

    def __init__(self, root, config):
        self.root = root
        self.config = config

    def select(self, frame):
        self.directory = self.root / str(frame)
        self.packet = json.loads((self.directory / "packet.json").read_bytes())

    def state(self, arm):
        return self.packet["arms"][arm]

    def capture(self, camera, channel):
        if channel != "rgb":
            raise ValueError(channel)
        info = self.packet["cameras"][camera].copy()
        return (self.directory / (camera+".png")).read_bytes(), "image/png", info.pop("stamp"), info

    def submit(self, arm, kind, target):
        self.last_command = dict(arm=arm, kind=kind, **target)


def validate(root):
    os.environ["EMBODIED_BACKEND"] = "piper"
    with TemporaryDirectory() as home:
        config = root / "device.json"
        catalog = build(home, config)
        backend = SensorReplay(root, config)
        catalog.runtime.backend = backend
        catalog.runtime.store.context["environment"] = backend.name
        episode = catalog.runtime.store.begin("offline-sensors", "reconstruct two observations")
        def call(tool, **args):
            reply = catalog.call("embodied_"+tool, args)
            if not reply["ok"]:
                raise RuntimeError(reply)
            return reply["result"]

        registered = {item["name"]: item["latest"] for item in call("skills")}
        skills = ["stereo-object-metrology","review-grasp-evidence","measured-object-waypoint"]
        for name in skills:
            call("skill_load",name=name,rev=registered[name])
        measures = []
        for annotation in json.loads((root/"pixels.json").read_bytes()):
            backend.select(annotation["frame"])
            sample = call("scene_metrology",episode=episode,arm="right")
            measures.append(call("scene_metrology",episode=episode,arm="right",sample=sample["sample"],
                                 point="shuttle",origin=annotation["origin"],tip=annotation["tip"]))
        before, after = (m["measurement"] for m in measures)
        evidence = call("grasp_evidence",episode=episode,arm="right",before=before,after=after)
        call("cartesian_waypoint",episode=episode,arm="right",point="shuttle",position_m=[.3,.17,.27],
             orientation=[0,0,1],measurement=after,speed=15)
        return dict(loaded_skills=skills,observations=measures,grasp_evidence=evidence,
                    offline_command=backend.last_command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensor_folder", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(validate(args.sensor_folder), indent=2),encoding="utf8")
