"""Per-request interpreter bridge for SDK environments with a different Python ABI."""

import json
import os
from pathlib import Path
import subprocess


class Device:
    name = "piper"

    def __init__(self, config):
        self.config = Path(config).resolve()
        options = json.loads(self.config.read_text())
        self.command = [
            os.path.expanduser(options["sdk_python"]),
            "-m",
            "embodied.sdk_worker",
            str(self.config),
        ]
        self.reply_timeout = 4.0

    def call(self, method, *args):
        from .record_events import context, enabled

        wire = [method, args]
        if enabled():
            wire.append(context.get())
        try:
            response = subprocess.run(
                self.command,
                input=json.dumps(wire),
                text=True,
                capture_output=True,
                timeout=self.reply_timeout,
                check=True,
                cwd=Path(__file__).resolve().parent.parent,
            )
            message = json.loads(response.stdout)
        except (subprocess.CalledProcessError, ValueError) as exc:
            raise ConnectionError(
                f"SDK worker did not return a complete reply for {method}: {exc}"
            ) from exc
        if "error" in message:
            raise RuntimeError(message["error"])
        return message["result"]

    def state(self, arm):
        return self.call("state", arm)

    def submit(self, arm, kind, target):
        return self.call("submit", arm, kind, target)

    def stop(self, arm, kind):
        return self.call("stop", arm, kind)

    def capture_rgbd(self, camera):
        cfg = json.loads(self.config.read_text())
        pair = cfg.get("aligned_rgbd_topics", {}).get(camera)
        if pair is None:
            return None
        from .ros_rgbd import read
        return read(pair["rgb"], pair["depth"])

    def image(self, camera):
        if os.environ.get("EAF_CAMERA_SOCKET_DIR"):
            from .camera_source import read

            return read(camera)[:3]
        if json.loads(self.config.read_text()).get("camera_transport") == "uvc":
            from .uvc_camera import read
        else:
            from .ros_camera import read
        return read(self.config, camera)

    def frame_info(self, role, data):
        import struct

        if data[:8] != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError("expected a lossless PNG")
        width, height = struct.unpack(">II", data[16:24])
        cfg = json.loads(self.config.read_text())
        serial = cfg["serials"][role]
        calibration = json.loads(
            (self.config.parent / cfg["calibration"]).read_text()
        ).get(role, {})
        return dict(
            serial=serial,
            clock="V4L2 source PTS"
            if cfg.get("camera_transport") == "uvc"
            else "ROS header",
            width=width,
            height=height,
            resized=False,
            lossless=True,
            available=True,
            calibration=calibration
            if calibration.get("serial") == serial
            and calibration.get("image_size") == [width, height]
            else None,
        )
