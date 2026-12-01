"""No Kit, model provider, CAN bus or physical camera is involved in these tests."""

import ast
import base64
import io
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied.frames import tcp_in_bases
from embodied.integration import build
from embodied.robowild import validate_targets
from embodied.robowild_worker import Simulation, Worker


class FixtureSimulation:
    task = "01-01"

    def step(self, terms):
        time.sleep(0.3)
        if terms.get("arm_action_left", [0])[0] == -9:
            raise ValueError("fixture controller fault")
        return dict(terms=terms, run_id="fixture-run", source="fixture-data")

    def state(self, arm):
        return dict(arm=arm, width_m=0.067, stamp=0)

    def reset(self, episode):
        return dict(episode=episode, run_id="fixture-run")

    def end(self, episode):
        return dict(episode=episode, ended=True)

    def capture(self, camera, channel):
        from PIL import Image

        stream = io.BytesIO()
        if channel == "rgb":
            Image.new("RGB", (2, 1), (12, 34, 56)).save(stream, format="PNG")
            mime = "image/png"
        else:
            np.save(stream, np.array([[1.25]], dtype=np.float32))
            mime = "application/x-npy"
        return dict(
            data=base64.b64encode(stream.getvalue()).decode(),
            mime=mime,
            sim_time=0.0,
            frame_id="/fixture/" + camera,
            channel=channel,
            run_id="fixture-run",
        )

    def stop(self, arm, kind):
        raise RuntimeError("fixture actuator stop fault")


def serve_fixture(socket):
    Worker(FixtureSimulation()).serve(Path(socket))


class RoboWildTests(unittest.TestCase):
    def test_backend_selection_and_unavailable_simulator(self):
        with TemporaryDirectory() as home:
            for backend in ("fake", "piper", "robowild"):
                env = dict(
                    os.environ,
                    EMBODIED_BACKEND=backend,
                    EMBODIED_DEVICE=str(Path("config/jszx2.json").resolve()),
                    ROBOWILD_SOCKET=home + "/absent.sock",
                )
                script = (
                    "from embodied.integration import build; import sys; "
                    "c=build(sys.argv[1]); print(c.runtime.backend.name); "
                    "assert not {'isaaclab','isaacsim','piper_sdk','rclpy'} & sys.modules.keys()"
                )
                out = subprocess.check_output(
                    [sys.executable, "-c", script, home], text=True, env=env
                )
                self.assertEqual(out.strip(), backend)
            with patch.dict(os.environ, env):
                tools = build(home)
                fail = tools.call("embodied_state", {"arm": "right"})
                self.assertFalse(fail["ok"])
                self.assertEqual(fail["code"], "FileNotFoundError")

    def test_queued_actions_and_late_feedback(self):
        with (
            TemporaryDirectory() as home,
            patch.dict(os.environ, EMBODIED_BACKEND="robowild", ROBOWILD_TASK="01-01"),
        ):
            socket = Path(home) / "robowild.sock"
            code = (
                "import runpy,sys; from pathlib import Path; m=runpy.run_path('tests/test_robowild.py'); "
                "m['serve_fixture'](sys.argv[1])"
            )
            worker = subprocess.Popen([sys.executable, "-c", code, str(socket)])
            try:
                deadline = time.monotonic() + 10
                while not socket.exists():
                    if time.monotonic() > deadline or worker.poll() is not None:
                        self.fail("fixture socket did not start")
                    time.sleep(0.02)
                c = build(home)

                def call(name, **args):
                    r = c.call("embodied_" + name, args)
                    self.assertTrue(r["ok"], r)
                    return r["result"]

                ep = call("episode", session="s", goal="fixture")
                call("sim_reset", episode=ep)
                rgb = call("observe", episode=ep, camera="top")
                rgb2 = call("observe", episode=ep, camera="top")
                self.assertEqual(rgb["stamp"], 0)
                self.assertNotEqual(rgb["ref"], rgb2["ref"])
                pair = call(
                    "compare", episode=ep, earlier=rgb["ref"], later=rgb2["ref"]
                )
                self.assertEqual(pair[0]["digest"], pair[1]["digest"])
                depth = call("sim_depth", episode=ep, camera="right_wrist")
                artifact = call("frame", episode=ep, ref=depth["ref"])
                self.assertEqual(artifact["frame_id"], "/fixture/right_wrist")
                self.assertEqual(float(np.load(artifact["path"])[0, 0]), 1.25)
                c.runtime.store.record(
                    ep, "lease", holder="legacy", token="unused", status="pending"
                )
                commands = []
                for value in (1, -9, 0.25):
                    commands.append(
                        call(
                            "sim_action",
                            episode=ep,
                            terms={"arm_action_left": [value] * 6},
                        )
                    )
                ids = [a["id"] for a in commands]
                self.assertEqual(len(set(ids)), 3)
                self.assertEqual(
                    call("progress", action_id=ids[-1])["feedback"]["status"], "queued"
                )
                self.assertFalse(
                    c.call("embodied_stop", dict(episode=ep, arm="left", kind="move"))[
                        "ok"
                    ]
                )
                call("sim_action", episode=ep, terms={"gripper_action_left": [1]})
                call("sim_end", episode=ep)
                for i in (2, 0, 1):
                    fb = call("progress", action_id=ids[i])["feedback"]
                    self.assertEqual(fb["action_id"], ids[i])
                    self.assertEqual(
                        fb["request_id"], commands[i]["receipt"]["request_id"]
                    )
                    if i == 1:
                        self.assertEqual(fb["status"], "execution_error")
                    else:
                        self.assertEqual(
                            fb["execution"]["terms"], commands[i]["target"]["terms"]
                        )
                        self.assertEqual(fb["measurements"]["left"]["width_m"], 0.067)
                restarted = Worker(FixtureSimulation())
                restarted.journal = socket.with_suffix(".executions.sqlite")
                recovered = restarted.receipt(ids[0])
                self.assertEqual(recovered["status"], "stepped")
                self.assertEqual(
                    recovered["request_id"], commands[0]["receipt"]["request_id"]
                )
                self.assertFalse(
                    c.call("embodied_grip", dict(arm="left", width_m=0.03, effort=0.1))[
                        "ok"
                    ]
                )
                self.assertTrue(
                    all(
                        row["payload"]["environment"] == "robowild"
                        for row in c.runtime.store.recent(ep, 100)
                    )
                )
            finally:
                worker.terminate()
                worker.wait(timeout=10)

    def test_geometry_and_native_fields(self):
        q = Rotation.from_euler("z", 90, degrees=True).as_quat()
        common = np.array([0, 0, 0, 0, 0, 0, 1])
        base = np.r_[[1, 0, 0], q]
        link = np.r_[[1, 1, 0], q]
        poses = tcp_in_bases(
            link,
            SimpleNamespace(pos=[0, 0, 0.135], rot=[0, 0, 0, 1]),
            {"fl_base_link": base, "footprint": common},
        )
        np.testing.assert_allclose(
            poses["fl_base_link"]["position_m"], [1, 0, 0.135], atol=1e-12
        )
        np.testing.assert_allclose(
            poses["fl_base_link"]["quaternion_xyzw"], [0, 0, 0, 1], atol=1e-12
        )
        np.testing.assert_allclose(poses["footprint"]["quaternion_xyzw"], q)
        validate_targets(
            {"base_action": [0.5, -0.3, 1.4], "gripper_action_left": [0.35]}
        )
        for terms in (
            {"speed": [1]},
            {"gripper_action_left": [1.1]},
            {"arm_action_left": [1] * 7},
        ):
            with self.assertRaises(ValueError):
                validate_targets(terms)

    def test_timeout_partial_views_and_explicit_stop(self):
        with (
            TemporaryDirectory() as home,
            patch.dict(os.environ, EMBODIED_BACKEND="fake"),
        ):
            c = build(home)
            rt = c.runtime
            ep = rt.store.begin("s", "unavailable feedback")
            rt.backend.stop = MagicMock(side_effect=TimeoutError("lost stop reply"))
            with patch.object(
                rt.backend, "submit", side_effect=TimeoutError("lost reply")
            ):
                a = rt.submit(ep, "left", "grip", width_m=0.02, effort=0.2)
            self.assertEqual(rt.progress(a["id"])["status"], "dispatch_unknown")
            rt.backend.stop.assert_not_called()
            self.assertEqual(rt.stop(ep, "left", "grip")["status"], "dispatch_unknown")
            rt.submit(ep, "left", "grip", width_m=0.06, effort=1)
            original = rt.backend.image

            def image(role):
                if role == "top":
                    raise OSError("source offline")
                return original(role)

            with patch.object(rt.backend, "image", side_effect=image):
                views = c.call(
                    "embodied_observe_views",
                    dict(episode=ep, cameras=["top", "left_wrist"]),
                )["result"]
            self.assertFalse(views["top"]["available"])
            ref = views["left_wrist"]["ref"]
            c.call(
                "embodied_remember",
                dict(episode=ep, kind="reflection", body="selected view", refs=[ref]),
            )
            memory = c.call("embodied_recall", {"query": "selected view"})["result"][0]
            self.assertEqual(memory["provenance"]["observations"][0]["ref"], ref)
            rt.backend.stop.assert_called_once()

    def test_actuator_stop_uses_only_its_measured_position(self):
        sim = object.__new__(Simulation)
        pose = [0.1, 0.7, -0.3, 0.2, 0.35, -0.8]
        sim.robot = SimpleNamespace(
            data=SimpleNamespace(joint_pos=np.array([pose + [0.014, -0.018]]))
        )
        sim.joints, sim.fingers = {"left": list(range(6))}, {"left": [6, 7]}
        sim.step = MagicMock(side_effect=lambda terms: terms)
        sim.state = MagicMock(side_effect=AssertionError("unrelated state read"))
        with patch("embodied.robowild_worker.lane", side_effect=lambda data: data[0]):
            self.assertEqual(sim.stop("left", "move"), {"arm_action_left": pose})
            self.assertAlmostEqual(
                sim.stop("left", "grip")["gripper_action_left"][0], 0.6
            )
        sim.state.assert_not_called()

    def test_external_evaluation_only_at_explicit_end(self):
        sim = object.__new__(Simulation)
        sim.env = MagicMock()
        sim.env.evaluate.return_value = {"benchmark": np.array([0.0])}
        sim.run_id = "fixture-run"
        sim.stamp = lambda: {"run_id": sim.run_id}
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, ROBOWILD_SCORE_DIR=directory),
        ):
            result = sim.end("e")
            self.assertTrue(result["ended"])
            self.assertNotIn("evaluator", result)
            report = json.loads((Path(directory) / "fixture-run.json").read_text())
            self.assertEqual(report["evaluator"], {"benchmark": [0.0]})
            self.assertEqual(report["episode"], "e")
            sim.env.evaluate.assert_called_once()

    def test_no_application_mutex_or_file_lease_in_control_path(self):
        for path in Path("embodied").glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func).split(".")[-1]
                    self.assertNotIn(
                        name,
                        {"Lock", "RLock", "flock", "Semaphore", "BoundedSemaphore"},
                        str(path),
                    )

    def test_step_encodes_native_order_and_retains_other_targets(self):
        sim = object.__new__(Simulation)
        sim.task, sim.run_id, sim.ended = "fixture", "run", False
        sim.order = [
            "arm_action_left",
            "gripper_action_left",
            "arm_action_right",
            "gripper_action_right",
            "base_action",
        ]
        sim.targets = {
            "arm_action_left": [0.5] * 6,
            "gripper_action_left": [0.33],
            "arm_action_right": [-0.7] * 6,
            "gripper_action_right": [0.8],
            "base_action": [1.0, -0.5, 0.4],
        }
        sim.env = SimpleNamespace(
            device="cpu",
            _sim_step_counter=13,
            physics_dt=0.01,
            step=MagicMock(
                return_value=(
                    None,
                    {"hidden_score": 1},
                    [False],
                    [False],
                    {"answer": "hidden"},
                )
            ),
        )
        torch_stub = SimpleNamespace(
            tensor=lambda rows, **kw: np.array(rows, dtype=np.float32),
            float32=np.float32,
        )
        with patch.dict(sys.modules, torch=torch_stub):
            receipt = sim.step(
                {"arm_action_right": [1.1] * 6, "gripper_action_left": [0.71]}
            )
        actual = sim.env.step.call_args.args[0]
        np.testing.assert_allclose(
            actual, [[0.5] * 6 + [0.71] + [1.1] * 6 + [0.8, 1.0, -0.5, 0.4]]
        )
        self.assertEqual(receipt["sim_time"], 0.13)
        self.assertNotIn("hidden_score", str(receipt))
        self.assertNotIn("answer", str(receipt))
