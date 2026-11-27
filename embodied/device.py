"""Persistent interpreter bridge for SDK environments with a different Python ABI."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import threading


class Device:
    name = "piper"
    def __init__(self, config):
        self.config = Path(config).resolve()
        options = json.loads(self.config.read_text())
        self.command = [os.path.expanduser(options["sdk_python"]), "-m", "embodied.sdk_worker", str(self.config)]
        self.lock = threading.Lock()
        self.child = None
        atexit.register(self.close)

    def call(self, method, *args):
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    text=True, cwd=Path(__file__).resolve().parent.parent)
            if self.child.poll() is not None:
                raise RuntimeError("SDK worker exited; inspect device state before reconnecting")
            self.child.stdin.write(json.dumps([method,args])+"\n")
            self.child.stdin.flush()
            reply = self.child.stdout.readline()
            if not reply:
                raise RuntimeError("lost SDK worker")
            message = json.loads(reply)
            if "error" in message:
                raise RuntimeError(message["error"])
            return message["result"]

    def state(self, arm): return self.call("state",arm)
    def submit(self, arm, kind, target): return self.call("submit",arm,kind,target)
    def feedback(self, action): return self.call("feedback",action)
    def stop(self, arm, kind): return self.call("stop",arm,kind)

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
        width,height = struct.unpack(">II",data[16:24])
        cfg = json.loads(self.config.read_text())
        serial = cfg["serials"][role]
        calibration = json.loads((self.config.parent/cfg["calibration"]).read_text()).get(role,{})
        return dict(serial=serial,width=width,height=height,resized=False,lossless=True,available=True,
                    calibration=calibration if calibration.get("serial")==serial and calibration.get("image_size")==[width,height] else None)

    def close(self):
        if self.child and self.child.poll() is None:
            self.child.stdin.close()
            self.child.wait(timeout=8)
