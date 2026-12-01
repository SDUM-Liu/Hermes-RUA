import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from embodied.broker import call


class Broker(unittest.TestCase):
    def test_independent_requests_to_one_broker(self):
        with TemporaryDirectory() as home:
            socket = Path(home) / "runtime.sock"
            env = dict(os.environ, EMBODIED_HOME=home, EMBODIED_SOCKET=str(socket))
            env.pop("EMBODIED_DEVICE", None)
            process = subprocess.Popen(
                [sys.executable, "-c", "from embodied.broker import serve; serve()"],
                env=env,
            )
            try:
                for _ in range(100):
                    if socket.exists():
                        break
                    time.sleep(0.05)

                def invoke(name, **args):
                    msg = call(socket, "embodied_" + name, args)
                    self.assertTrue(msg["ok"], msg)
                    return msg["result"]

                mismatch = call(
                    socket,
                    "embodied_grip",
                    dict(arm="right", effort=0, width_m=0.04),
                    "piper",
                )
                self.assertFalse(mismatch["ok"])
                episode = invoke("episode", session="test", goal="inspect")
                a = invoke("grip", episode=episode, arm="right", effort=0, width_m=0.01)
                invoke("stop", episode=episode, arm="right", kind="grip")
                self.assertEqual(
                    invoke("progress", action_id=a["id"])["feedback"]["last_stop"],
                    "grip",
                )
                invoke("plan", episode=episode, phase="inspect", goal="inspect changes")
                views = invoke(
                    "observe_views", episode=episode, cameras=["top", "left_wrist"]
                )
                frame = invoke("frame", episode=episode, ref=views["top"]["ref"])
                self.assertTrue(Path(frame["path"]).is_file())
                invoke(
                    "judge",
                    episode=episode,
                    refs=[views["top"]["ref"]],
                    assessment="simulated",
                )
                invoke(
                    "model_result", episode=episode, outcome="unknown", reason="fixture"
                )
                self.assertTrue(invoke("events", episode=episode))
            finally:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=10)
            self.assertFalse(socket.exists())
