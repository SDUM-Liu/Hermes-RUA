"""On-demand V4L2 RGB capture from a serial-bound source using native frame PTS."""

import base64
import json
from pathlib import Path
import subprocess
import time


def read(config, role):
    options = json.loads(Path(config).read_text())
    import os

    args = [
        os.path.expanduser(options["rgb_python"]),
        __file__,
        role,
        options["serials"][role],
    ]
    frame = json.loads(subprocess.check_output(args, timeout=8))
    return base64.b64decode(frame["data"], validate=True), "image/png", frame["stamp"]


if __name__ == "__main__":
    import av
    import cv2
    import sys

    role, serial = sys.argv[1:]
    if role == "top":
        nodes = list(Path("/dev/v4l/by-id").glob("*_" + serial + "-video-index0"))
        if len(nodes) != 1:
            raise RuntimeError("top camera serial unavailable")
        node = nodes[0]
    else:
        from uvc_identity import color_node

        node = color_node(serial)
    options = {"video_size": "640x480", "framerate": "30"}
    if role != "top":
        options["input_format"] = "yuyv422"
    with av.open(str(node), format="v4l2", options=options, timeout=(3, 2)) as capture:
        frames = (
            frame
            for packet in capture.demux(video=0)
            if packet.size and (role == "top" or packet.size >= 640 * 480 * 2)
            for frame in packet.decode()
        )
        for frame in frames:
            if not frame.pts or not frame.time_base:
                continue
            t = float(frame.pts * frame.time_base)
            wall = time.time()
            if abs(t - wall) > 5:
                t += wall - time.monotonic()
            if abs(wall - t) > 5:
                continue
            ok, jpg = cv2.imencode(".png", frame.to_ndarray(format="bgr24"))
            if not ok:
                continue
            print(json.dumps(dict(stamp=t, data=base64.b64encode(jpg).decode())))
            break
        else:
            raise RuntimeError("no timestamped RGB frame")
