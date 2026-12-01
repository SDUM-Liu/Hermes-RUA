"""Run a single EAF transport experiment against an explicitly selected real simulator."""

import json
import os
import time
from pathlib import Path

from embodied.integration import build


def main():
    if os.environ.get("EMBODIED_BACKEND") != "robowild":
        raise SystemExit(
            "Set EMBODIED_BACKEND=robowild to run this simulator experiment"
        )
    tools = build(Path(os.environ.get("EMBODIED_HOME", ".state")))

    def call(name, **args):
        reply = tools.call("embodied_" + name, args)
        if not reply["ok"]:
            raise RuntimeError(f"{name}: {reply}")
        return reply["result"]

    episode = call(
        "episode", session="robowild-smoke", goal="Measure one simulator control step"
    )
    print("episode", episode, flush=True)
    reset = call("sim_reset", episode=episode)

    def observe(camera):
        item = call("observe", episode=episode, camera=camera)
        frame = call("frame", episode=episode, ref=item["ref"])
        from PIL import Image

        with Image.open(frame["path"]) as image:
            image.load()
            if (
                frame["source"] != "robowild"
                or frame["run_id"] != reset["run_id"]
                or image.format != "PNG"
                or image.mode != "RGB"
                or image.size != (frame["width"], frame["height"])
            ):
                raise ValueError("invalid simulator RGB artifact")
            frame["rgb_extrema"] = image.getextrema()
            if all(low == high for low, high in frame["rgb_extrema"]):
                raise RuntimeError(
                    f"uniform RGB frame; scene rendering unverified: {frame['path']}"
                )
        return frame

    def depth(camera):
        import numpy as np

        item = call("sim_depth", episode=episode, camera=camera)
        frame = call("frame", episode=episode, ref=item["ref"])
        pixels = np.load(frame["path"], allow_pickle=False)
        if (
            frame["source"] != "robowild"
            or frame["run_id"] != reset["run_id"]
            or pixels.dtype != np.float32
            or pixels.shape not in {
                (frame["height"], frame["width"]),
                (frame["height"], frame["width"], 1),
            }
        ):
            raise ValueError(f"invalid simulator depth artifact for {camera}")
        frame["finite_positive_samples"] = int(np.count_nonzero(np.isfinite(pixels) & (pixels > 0)))
        return frame

    before = observe("top")
    wrists = {camera: observe(camera) for camera in ("left_wrist", "right_wrist")}
    depths = {camera: depth(camera) for camera in ("top", *wrists)}
    state = call("state", episode=episode, arm="left")
    target = list(state["joints_rad"])
    lo, hi = state["joint_position_limits_rad"][0]
    midpoint = (lo + hi) / 2
    target[0] += (
        min(0.005, hi - target[0])
        if target[0] <= midpoint
        else -min(0.005, target[0] - lo)
    )
    action = call("sim_action", episode=episode, terms={"arm_action_left": target})
    deadline = time.monotonic() + 120
    while True:
        feedback = call("progress", action_id=action["id"])["feedback"]
        if feedback["status"] != "queued":
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"unknown execution state for {action['id']}")
        time.sleep(0.1)
    if (
        feedback["status"] != "stepped"
        or feedback["execution"]["run_id"] != reset["run_id"]
    ):
        raise RuntimeError(str(feedback))
    after = observe("top")
    measured = call("state", episode=episode, arm="left")
    if after["stamp"] <= before["stamp"] or after["sequence"] <= before["sequence"]:
        raise ValueError("no new simulator RGB frame after physics step")
    end = call("sim_end", episode=episode)
    follow = call("episode", session="robowild-smoke", goal="Verify independent reset")
    second = call("sim_reset", episode=follow)
    if second["run_id"] == reset["run_id"]:
        raise ValueError("reset returned previous run ID")
    call("sim_end", episode=follow)
    print(
        json.dumps(
            dict(
                episode=episode,
                reset=reset,
                before=before,
                wrists=wrists,
                depths=depths,
                state_before=state,
                action=action,
                feedback=feedback,
                after=after,
                state_after=measured,
                end=end,
                next_reset=second,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
