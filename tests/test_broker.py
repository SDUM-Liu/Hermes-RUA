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
    def test_two_clients_stop_the_same_writer(self):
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

                episode = invoke("episode", session="test", goal="inspect")
                token = invoke("acquire", episode=episode)
                a = invoke("grip", token=token, arm="right", effort=0, width_m=0.01)
                invoke("stop")
                self.assertEqual(
                    invoke("progress", action_id=a["id"])["status"], "cancelled"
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
