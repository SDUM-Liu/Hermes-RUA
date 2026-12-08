from pathlib import Path
import json, os, tempfile
import mujoco as mj
from embodied.integration import build
from PIL import Image

os.environ.update(EMBODIED_BACKEND="piper_sim", EMBODIED_PIPER_SCENE="shuttle")
import argparse

parser = argparse.ArgumentParser(
    description="Compare archived observations and a re-aimed left wrist"
)
parser.add_argument("output", type=Path)
out = parser.parse_args().output
out.mkdir(exist_ok=True, parents=True)
case = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (case / "trajectory.jsonl").read_text().splitlines()]
marks = json.loads((case / "sensor_fixture/pixels.json").read_text())
with tempfile.TemporaryDirectory() as home:
    c = build(home)
    sim = c.runtime.backend
    ep = c.runtime.store.begin("rgbd", "measure")

    def call(**args):
        r = c.call("embodied_scene_metrology", dict(episode=ep, arm="right", **args))
        if not r["ok"]:
            raise RuntimeError(r)
        return r["result"]

    refs = []
    snapshots = []
    for ann in marks:
        i = ann["frame"]
        sim.data.time, sim.data.qpos[:] = rows[i]
        mj.mj_forward(sim.model, sim.data)
        snap = call()
        snapshots.append(snap)
        refs.append(snap["sample"])
        Image.fromarray(sim.rgb("left_wrist")).save(out / f"left-{i}.png")

    def items(k, roles, depth):
        return [
            dict(
                sample=refs[k],
                camera=role,
                pixel=marks[k]["origin"][role],
                use_depth=depth,
            )
            for role in roles
        ]

    observed = {}
    specs = {
        "current_stereo": items(1, ["top", "right_wrist"], False),
        "history_rgb": items(0, ["top", "right_wrist"], False)
        + items(1, ["top", "right_wrist"], False),
        "history_rgbd": items(0, ["top", "right_wrist"], True)
        + items(1, ["top", "right_wrist"], True),
        "single_wrist_rgbd": items(1, ["right_wrist"], True),
    }
    # Additional diagnostic pose only. Right arm and object coordinates are preserved.
    # The left pixel was annotated on the rendered RGB before scoring.
    idx = [int(sim.model.joint(f"left_joint{i}").qposadr[0]) for i in range(1, 7)]
    sim.data.qpos[idx] = [
        -1.25630674,
        1.92377259,
        -1.18987919,
        -0.66216577,
        -0.16220321,
        -0.76895069,
    ]
    mj.mj_forward(sim.model, sim.data)
    third = call()
    refs.append(third["sample"])
    snapshots.append(third)
    for role in ["top", "left_wrist", "right_wrist"]:
        Image.fromarray(sim.rgb(role)).save(out / f"aimed-{role}.png")
    three = [
        dict(sample=refs[-1], camera=role, pixel=uv, use_depth=False)
        for role, uv in dict(
            top=[317, 248], right_wrist=[367, 291], left_wrist=[320, 252]
        ).items()
    ]
    specs["three_rgb"] = three
    specs["three_rgbd"] = [dict(item, use_depth=True) for item in three]
    specs["three_rgb_history"] = three + items(0, ["top", "right_wrist"], False)
    for label, rays in specs.items():
        observed[label] = call(
            sample=max(ray["sample"] for ray in rays),
            point="shuttle",
            origin=rays,
            history_frame="stationary_world",
        )["origin_fit"]
    import numpy as np

    truth = np.asarray(
        json.loads((case / "sensor_scoring_reference.json").read_text())["60"]["cork"]
    )
    for name, val in observed.items():
        val["distance_to_cork_center_mm"] = float(
            np.linalg.norm(np.subtract(val["point_m"], truth)) * 1000
        )
        print(name, round(val["distance_to_cork_center_mm"], 2))
    (out / "comparison.json").write_text(
        json.dumps(dict(sample_metadata=snapshots, results=observed), indent=2)
    )
