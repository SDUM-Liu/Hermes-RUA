"""Persistent camera acquisition shared by the device backend and optional recorder."""

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import threading
import time
from uuid import uuid4

ROLES = ("top", "left_wrist", "right_wrist")


def read(role):
    path = Path(os.environ["EAF_CAMERA_SOCKET_DIR"]) / (role + ".sock")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(8)
        client.connect(str(path))
        with client.makefile("rb") as stream:
            msg = json.loads(stream.readline(16 * 1024**2))
    if "error" in msg:
        raise RuntimeError(msg["error"])
    data = base64.b64decode(msg.pop("data"), validate=True)
    return data, "image/png", msg.pop("sensor_timestamp"), msg


def serve(role, cfg, directory):
    import cv2
    import numpy as np
    from .record_events import event, enabled

    latest = None

    class Reader(socketserver.StreamRequestHandler):
        def handle(self):
            frame = latest
            try:
                if frame is None:
                    raise RuntimeError("camera has no current sample")
                rgb, meta = frame
                ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise ValueError("PNG encoding failed")
                msg = dict(meta, data=base64.b64encode(png).decode("ascii"))
            except Exception as exc:
                msg = {"error": str(exc)}
            self.wfile.write(json.dumps(msg).encode() + b"\n")

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    path = directory / (role + ".sock")
    server = Server(str(path), Reader)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def sample(rgb, t, sequence, domain, stamp, **sensor_raw):
        nonlocal latest
        rgb = np.array(rgb, copy=True, order="C")
        meta = dict(
            camera=role,
            capture_id=uuid4().hex,
            sensor_timestamp=t,
            sensor_sequence=sequence,
            sensor_clock_domain=domain,
            host_receive_wall_ns=stamp[1],
            host_receive_monotonic_ns=stamp[0],
            **sensor_raw,
        )
        latest = (rgb, meta)
        if enabled():
            try:
                pixels=rgb.tobytes()
            except Exception as exc:
                event("recording.gap",camera=role,error=type(exc).__name__)
            else:
                event("camera.frame",timestamp=stamp,blob=pixels,width=rgb.shape[1],
                      height=rgb.shape[0],pixel_format="RGB",**meta)

    try:
        if cfg.get("camera_transport") != "uvc":
            import rospy
            from sensor_msgs.msg import Image
            from cv_bridge import CvBridge

            bridge = CvBridge()
            rospy.init_node("eaf_camera_" + role, anonymous=True, disable_signals=True)
            connection = [None, None]

            def callback(msg):
                stamp = time.monotonic_ns(), time.time_ns()
                if msg._connection_header is not connection[0]:
                    connection[:] = [msg._connection_header, uuid4().hex]
                domain = (
                    "ros/"
                    + str(msg._connection_header.get("callerid", "unknown"))
                    + "/"
                    + connection[1]
                )
                sample(
                    bridge.imgmsg_to_cv2(msg, "rgb8"),
                    msg.header.stamp.to_sec(),
                    msg.header.seq,
                    domain,
                    stamp,
                    ros_secs=msg.header.stamp.secs,
                    ros_nsecs=msg.header.stamp.nsecs,
                )

            rospy.Subscriber(
                cfg["topics"][role],
                Image,
                callback,
                queue_size=1,
                buff_size=4 * 1024**2,
            )
            rospy.spin()
            return
        import av
        from .uvc_identity import color_node

        serial = cfg["serials"][role]
        while True:
            try:
                if role == "top":
                    (node,) = Path("/dev/v4l/by-id").glob(
                        "*_" + serial + "-video-index0"
                    )
                else:
                    node = color_node(serial)
                options = {"video_size": "640x480", "framerate": "30"}
                if role != "top":
                    options["input_format"] = "yuyv422"
                domain = "v4l2/" + serial + "/" + uuid4().hex
                with av.open(
                    str(node), format="v4l2", options=options, timeout=(3, 2)
                ) as src:
                    for i, frame in enumerate(src.decode(video=0)):
                        stamp = time.monotonic_ns(), time.time_ns()
                        if frame.pts is not None and frame.time_base:
                            sample(
                                frame.to_ndarray(format="rgb24"),
                                float(frame.pts * frame.time_base),
                                i,
                                domain,
                                stamp,
                                pts=frame.pts,
                                time_base=[
                                    frame.time_base.numerator,
                                    frame.time_base.denominator,
                                ],
                            )
            except Exception as exc:
                event("camera.error", camera=role, error=type(exc).__name__)
            latest = None
            time.sleep(1)
    finally:
        server.server_close()
        path.unlink(missing_ok=True)


def main():
    import signal

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--role", choices=ROLES)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    directory = Path(os.environ["EAF_CAMERA_SOCKET_DIR"])
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.role:
        serve(args.role, cfg, directory)
        return
    command = (
        [os.path.expanduser(cfg["rgb_python"])]
        if cfg.get("camera_transport") == "uvc"
        else [
            "bash",
            "-c",
            'source /opt/ros/noetic/setup.bash && exec /usr/bin/python3 "$@"',
            "ros-camera",
        ]
    )
    workers = []
    try:
        for role in ROLES:
            workers.append(
                subprocess.Popen(
                    [
                        *command,
                        "-m",
                        "embodied.camera_source",
                        str(args.config),
                        "--role",
                        role,
                    ]
                )
            )
        for proc in workers:
            proc.wait()
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            proc.wait()


if __name__ == "__main__":
    main()
