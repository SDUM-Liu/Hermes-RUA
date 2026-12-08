"""Read a registered ROS RGB/depth pair without claiming a RealSense device."""

import base64
import io
import json
from pathlib import Path
import subprocess
import sys


def read(color_topic, depth_topic):
    import numpy as np

    args = [
        "bash",
        "-c",
        'source /opt/ros/noetic/setup.bash && exec /usr/bin/python3 "$@"',
        "aligned-rgbd",
        str(Path(__file__).resolve()),
        color_topic,
        depth_topic,
    ]
    raw = json.loads(subprocess.check_output(args, timeout=7))
    depth = np.load(
        io.BytesIO(base64.b64decode(raw["depth"], validate=True)), allow_pickle=False
    )
    return (
        base64.b64decode(raw["rgb"], validate=True),
        "image/png",
        raw["stamp"],
        dict(clock="ROS header", sequence=raw["sequence"], optical_frame=raw["frame"]),
        depth,
    )


if __name__ == "__main__":
    import time
    import cv2
    import numpy as np
    import rospy
    import message_filters
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    rospy.init_node("embodied_rgbd", anonymous=True, disable_signals=True)
    pair = []
    subs = [message_filters.Subscriber(topic, Image) for topic in sys.argv[1:3]]
    sync = message_filters.TimeSynchronizer(subs, 10)
    sync.registerCallback(lambda a, b: pair.extend((a, b)) if not pair else None)
    end = time.monotonic() + 4
    while not pair and time.monotonic() < end and not rospy.is_shutdown():
        time.sleep(0.01)
    if not pair:
        raise RuntimeError("no timestamp-matched registered RGB-D pair")
    color, depth = pair
    if (
        not color.header.frame_id
        or color.header.frame_id != depth.header.frame_id
        or (color.width, color.height) != (depth.width, depth.height)
        or color.header.stamp.to_sec() <= 0
    ):
        raise ValueError("ROS images must use the same RGB optical frame and grid")
    bridge = CvBridge()
    z = bridge.imgmsg_to_cv2(depth, "passthrough").astype(np.float32)
    if depth.encoding == "16UC1":
        z *= 0.001
    elif depth.encoding != "32FC1":
        raise ValueError("expected mm 16UC1 or metres 32FC1 depth")
    ok, png = cv2.imencode(".png", bridge.imgmsg_to_cv2(color, "bgr8"))
    if not ok:
        raise ValueError("RGB encoding failed")
    out = io.BytesIO()
    np.save(out, z, allow_pickle=False)
    print(
        json.dumps(
            dict(
                rgb=base64.b64encode(png).decode(),
                depth=base64.b64encode(out.getvalue()).decode(),
                stamp=color.header.stamp.to_sec(),
                sequence=color.header.seq,
                frame=color.header.frame_id,
            )
        )
    )
