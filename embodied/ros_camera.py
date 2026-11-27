"""ROS Noetic capture in the ROS interpreter, retaining the Image source timestamp."""

import base64
import json
from pathlib import Path
import subprocess
import sys


def read(config, camera):
    entry = json.loads(Path(config).read_text())["topics"][camera]
    args = [
        "bash",
        "-c",
        'source /opt/ros/noetic/setup.bash && exec /usr/bin/python3 "$@"',
        "capture",
        __file__,
        entry,
    ]
    frame = json.loads(subprocess.check_output(args, timeout=8))
    return base64.b64decode(frame["data"], validate=True), "image/png", frame["stamp"]


if __name__ == "__main__":
    import cv2
    import rospy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    rospy.init_node("embodied_rgb", anonymous=True, disable_signals=True)
    msg = rospy.wait_for_message(sys.argv[1], Image, timeout=4)
    ok, encoded = cv2.imencode(".png", CvBridge().imgmsg_to_cv2(msg, "bgr8"))
    stamp = msg.header.stamp.to_sec()
    if not ok or stamp <= 0:
        raise ValueError("missing source stamp or PNG encoding failed")
    print(json.dumps(dict(stamp=stamp, data=base64.b64encode(encoded).decode())))
