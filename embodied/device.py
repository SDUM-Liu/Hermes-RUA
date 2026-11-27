"""Persistent interpreter bridge for SDK environments with a different Python ABI."""

import atexit
import json
import os
from pathlib import Path
import select
import time
from uuid import uuid4
import subprocess
import threading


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
        self.lock = threading.RLock()
        self.owned = False
        self.child = None
        self.reply_buffer = b""
        self.reply_timeout = 4.0
        atexit.register(self.close)

    def call(self, method, *args):
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                    cwd=Path(__file__).resolve().parent.parent,
                )
            if self.child.poll() is not None:
                raise RuntimeError(
                    "SDK worker exited; inspect device state before reconnecting"
                )
            request = uuid4().hex
            self.child.stdin.write(
                (json.dumps([request, method, args]) + "\n").encode()
            )
            self.child.stdin.flush()
            deadline = time.monotonic() + self.reply_timeout
            while True:
                while b"\n" not in self.reply_buffer:
                    remaining = deadline - time.monotonic()
                    if (
                        remaining <= 0
                        or not select.select([self.child.stdout], [], [], remaining)[0]
                    ):
                        raise TimeoutError("SDK reply deadline exceeded: " + method)
                    data = os.read(self.child.stdout.fileno(), 65536)
                    if not data:
                        raise RuntimeError("lost SDK worker")
                    self.reply_buffer += data
                line, self.reply_buffer = self.reply_buffer.split(b"\n", 1)
                message = json.loads(line)
                if message["request"] != request:
                    continue
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message["result"]

    def acquire(self):
        with self.lock:
            try:
                self.call("open")
            except Exception:
                self.close()
                raise
            self.owned = True

    def release(self):
        with self.lock:
            self.close()
            self.owned = False

    def state(self, arm):
        import time

        with self.lock:
            try:
                for _ in range(16):
                    state = self.call("state", arm)
                    if state["valid"]:
                        return state
                    time.sleep(0.015)
                return state
            finally:
                if not self.owned:
                    self.close()

    def submit(self, arm, kind, target):
        with self.lock:
            if not self.owned:
                raise PermissionError("device not acquired")
            return self.call("submit", arm, kind, target)

    def feedback(self, action):
        return self.call("feedback", action)

    def stop(self, arm, kind):
        return self.call("stop", arm, kind)

    def image(self, camera):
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

    def close(self):
        if self.child and self.child.poll() is None:
            self.child.stdin.close()
            self.child.wait(timeout=8)
        self.child = None
        self.reply_buffer = b""
