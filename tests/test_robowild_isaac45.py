import json
import multiprocessing
import os
import signal
import socket
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied.robowild import CAMERAS
from embodied.robowild_worker import Simulation, Worker, camera_pose_isaac45, shutdown_signals


def serve_shutdown_fixture(path, ready):
    worker = Worker(SimpleNamespace(task="fixture", state=lambda: {"ready": True}))
    previous = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    with shutdown_signals(worker.queue, True) as enabled:
        ready.set()
        worker.serve(path, poll_signals=enabled)
    if any(signal.getsignal(signum) != handler for signum, handler in previous.items()):
        raise AssertionError("worker failed to restore the original signal handlers")


class Isaac45ReadbackTests(unittest.TestCase):
    def test_reset_refreshes_all_views_before_advancing_physics(self):
        sim = object.__new__(Simulation)
        sim.isaac45 = True
        sim.env = MagicMock(step_dt=.2)
        sensors = {name: MagicMock() for name in CAMERAS.values()}
        sim.env.scene = sensors
        sim.manager = MagicMock()
        sim.manager.get_term.return_value.odometry_pose = np.zeros((1, 3))
        sim.joints = {}
        sim.stamp = lambda: {}
        with patch("embodied.robowild_worker.lane", side_effect=lambda x: x[0]):
            sim.reset("e")
        self.assertEqual(sim.env.sim.render.call_count, 24)
        sim.env.sim.step.assert_not_called()
        for sensor in sensors.values():
            sensor.update.assert_called_once_with(0.0, force_recompute=True)

    @unittest.skipUnless(os.name == "posix", "Unix process signals and sockets")
    def test_shutdown_signals_close_empty_worker_and_restore_handlers(self):
        ctx = multiprocessing.get_context("spawn")
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum), TemporaryDirectory() as folder:
                path = Path(folder) / "worker.sock"
                ready = ctx.Event()
                process = ctx.Process(target=serve_shutdown_fixture, args=(path, ready))
                process.start()
                try:
                    self.assertTrue(ready.wait(10))
                    deadline = time.monotonic() + 5
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                        client.settimeout(5)
                        while True:
                            try:
                                client.connect(str(path))
                                break
                            except (FileNotFoundError, ConnectionRefusedError):
                                if time.monotonic() >= deadline:
                                    raise
                                time.sleep(.01)
                        client.sendall(b'{"request_id":"r","op":"state","task":"fixture","args":{}}\n')
                        with client.makefile("rb") as reader:
                            self.assertEqual(json.loads(reader.readline())["result"], {"ready": True})
                    os.kill(process.pid, signum)
                    process.join(8)
                    self.assertEqual(process.exitcode, 0)
                    self.assertFalse(path.exists())
                finally:
                    if process.is_alive():
                        process.kill()
                        process.join(5)

    def test_camera_follows_physx_link_with_ros_optical_axes(self):
        half = np.sqrt(.5)
        link = np.array([1., 2., 3., half, 0., 0., half])
        mount = SimpleNamespace(pos=(.1, 0., 0.), rot=(half, 0., half, 0.), convention="opengl")
        position, rotation = camera_pose_isaac45(link, mount)
        np.testing.assert_allclose(position, [1., 2.1, 3.])
        optical = Rotation.from_quat(rotation)
        np.testing.assert_allclose(optical.apply([0, 0, 1]), [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(optical.apply([0, 1, 0]), [1, 0, 0], atol=1e-12)

    def test_state_exposes_native_joint_limits_and_reorders_link_and_tool(self):
        half = np.sqrt(.5)
        data = SimpleNamespace(
            body_link_state_w=np.array([[
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
                [1, 2, 3, half, 0, 0, half],
            ]]),
            joint_limits=np.array([[[-2, 2], [0, .04], [-.04, 0]]]),
            joint_pos=np.array([[.3, .022, -.022]]), joint_pos_target=np.array([[.4, .02, -.02]]),
            joint_effort_target=np.zeros((1, 3)), joint_vel=np.zeros((1, 3)),
        )
        sim = object.__new__(Simulation)
        sim.robot = SimpleNamespace(data=data, joint_names=["fl_joint1", "fl_joint7", "fl_joint8"],
                                    body_names=["fl_base_link", "footprint", "fl_link6"])
        sim.env = SimpleNamespace(cfg=SimpleNamespace(scene=SimpleNamespace(gripper_sensor_names={"left": []})))
        sim.isaac45 = True
        sim.joints, sim.fingers = {"left": [0]}, {"left": [1, 2]}
        sim.targets = {}
        sim.stamp = lambda: {}
        sim.manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(odometry_pose=np.zeros((1, 3))))
        mount = SimpleNamespace(pos=[.1, 0., 0.], rot=[1., 0., 0., 0.])
        actions = SimpleNamespace(arm_action_left=SimpleNamespace(body_offset=mount))
        aloha = SimpleNamespace(AlohaIKActionsCfg=lambda: actions)
        with patch.dict(sys.modules, {"robowild.robots.aloha": aloha}), patch(
            "embodied.robowild_worker.lane", side_effect=lambda tensor: tensor[0]
        ):
            state = sim.state("left")
        self.assertEqual(state["joint_position_limits_rad"], [[-2., 2.]])
        self.assertEqual(state["joint_position_targets_rad"], [.4])
        np.testing.assert_allclose(state["tcp_in"]["footprint"]["position_m"], [1., 2.1, 3.])
        np.testing.assert_allclose(state["tcp_in"]["footprint"]["quaternion_xyzw"], [0., 0., half, half])


if __name__ == "__main__":
    unittest.main()
