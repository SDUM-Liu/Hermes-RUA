"""Exercise the public catalog and the worker protocol without Kit or a provider."""

import asyncio
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from PIL import Image

from embodied.integration import build, register
from embodied.robowild import RoboWild, SENSORIMOTOR
from embodied.robowild_worker import Worker


def capabilities(features):
    sim = SimpleNamespace(task="fixture", features=features)
    reader, writer = AsyncMock(), MagicMock()
    writer.drain = AsyncMock()
    request = dict(request_id="check", op="capabilities", task="fixture", args={})
    reader.readline.return_value = json.dumps(request).encode() + b"\n"
    asyncio.run(Worker(sim).handle(reader, writer))
    return json.loads(writer.write.call_args.args[0])["result"]


class SensorimotorTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                EMBODIED_BACKEND="robowild",
                EMBODIED_HOME=str(self.home),
                EMBODIED_SOCKET="",
                ROBOWILD_SOCKET=str(self.home / "fixture.sock"),
                ROBOWILD_IK="measured",
            )
        )

    def test_selects_only_advertised_worker_features(self):
        path = self.home / "fixture.sock"
        with patch.object(RoboWild, "request") as request:
            self.assertNotIn("embodied_sim_tcp", build(self.home).entries)
            request.assert_not_called()
            path.touch()
            request.side_effect = RuntimeError("unknown simulation operation")
            self.assertNotIn("embodied_sim_tcp", build(self.home).entries)
            request.side_effect = None
            request.return_value = capabilities(())
            self.assertNotIn("embodied_sim_tcp", build(self.home).entries)
            request.return_value = capabilities((SENSORIMOTOR,))
            catalog = build(self.home)
            self.assertIn("embodied_sim_bimanual_tcp", catalog.entries)
            self.assertIn("embodied_sim_pixel_view", catalog.entries)
            with patch.dict(os.environ, EMBODIED_BACKEND="fake"):
                self.assertNotIn("embodied_sim_tcp", build(self.home).entries)

    def test_native_bimanual_receipts_and_optional_bounded_solver(self):
        from embodied.robowild_control import ik_target

        actions = {}
        tick = 0
        joints = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        jac = np.zeros((6, 6))
        jac[0, :2] = [1.0, 1.0]

        def frame(side):
            return dict(
                arm=side,
                run_id="fixture-run",
                sim_time=tick * 0.2,
                step_dt_s=0.2,
                jacobian_tcp_world=jac.tolist(),
                joints_rad=joints,
                joint_position_limits_rad=[[-1.0, 1.0]] * 6,
                joint_velocity_limits_rad_s=[3.0] * 6,
                tcp_world_m_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                width_m=0.04,
                base_odom_m_rad=[0.0, 0.0, 0.0],
                contact_forces_world_n={},
                targets={"gripper_action_" + side: [0.23]},
            )

        def request(op, **kw):
            nonlocal tick
            if op == "state":
                self.assertEqual(kw, {"arm": "both", "kinematics": True})
                return {arm: frame(arm) for arm in ("left", "right")}
            if op == "submit":
                tick += 1
                actions[kw["action_id"]] = kw["terms"]
                return {"status": "queued"}
            self.assertEqual(op, "feedback")
            return {
                "status": "stepped",
                "execution": {"sim_time": tick * 0.2, "terminated": tick == 2},
            }

        with (
            patch.object(RoboWild, "features", return_value=[SENSORIMOTOR]),
            patch.object(RoboWild, "request", side_effect=request),
        ):
            for solver in ("measured", "bounded"):
                with self.subTest(solver=solver), patch.dict(os.environ, ROBOWILD_IK=solver):
                    tick = 0
                    catalog = build(self.home)
                    episode = catalog.runtime.store.begin("tcp", solver)
                    self.assertEqual(
                        catalog.runtime.store.context["robot_config"]["ik_solver"], solver
                    )
                    result = catalog.call(
                        "embodied_sim_bimanual_tcp",
                        {
                            "episode": episode,
                            "control_steps": 4,
                            "left": {"position_world_m": [0.4, 0.0, 0.0]},
                            "right": {"position_world_m": [0.0, 0.0, 0.0], "gripper_closure": 0.7},
                        },
                    )
                    self.assertTrue(result["ok"], result)
                    report = result["result"]
                    self.assertEqual(report["executed_control_steps"], 2)
                    ids = [row["action_id"] for row in report["steps"]]
                    self.assertEqual(len(set(ids)), 2)
                    self.assertEqual(set(report["before"]), {"left", "right"})
                    for aid in ids:
                        terms = actions[aid]
                        self.assertEqual(
                            set(terms),
                            {
                                "arm_action_left",
                                "arm_action_right",
                                "gripper_action_left",
                                "gripper_action_right",
                            },
                        )
                        self.assertEqual(terms["gripper_action_left"], [0.23])
                        self.assertEqual(terms["gripper_action_right"], [0.7])
                        if solver == "measured":
                            np.testing.assert_allclose(
                                terms["arm_action_left"], ik_target(frame("left"), [0.4, 0.0, 0.0])
                            )
                        else:
                            self.assertGreater(terms["arm_action_left"][1], 0.39)

    def test_retains_action_id_on_readback_failure(self):
        from embodied.robowild_control import execute

        frame = dict(
            arm="left",
            run_id="e",
            sim_time=0,
            step_dt_s=0.2,
            tcp_world_m_xyzw=[0, 0, 0, 0, 0, 0, 1],
            joints_rad=[0] * 6,
            width_m=0.08,
            base_odom_m_rad=[0] * 3,
            contact_forces_world_n={},
        )
        runtime = MagicMock()
        runtime.backend.name = "robowild"
        runtime.backend.request.side_effect = [frame, ConnectionError("readback unavailable")]
        runtime.submit.return_value = {"id": "native-step", "status": "submitted"}
        runtime.progress.return_value = {"feedback": {"status": "queued"}}
        result = execute(
            runtime,
            "episode",
            "hold",
            {"control_steps": 3, "terms": {"gripper_action_left": [0.3]}},
        )
        self.assertEqual(result["steps"][0]["action_id"], "native-step")
        self.assertIsNone(result["after"])
        self.assertEqual(result["executed_control_steps"], 0)
        self.assertIn("readback", result["measurement_error"])
        runtime.submit.assert_called_once()

    def test_physx_body_and_dof_indexing(self):
        from embodied.robowild_kinematics45 import measured_state

        class Tensor(np.ndarray):
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        names = ["fl_link" + str(joint) for joint in range(9)]
        poses = np.zeros((len(names), 13))
        poses[:, 3] = 1  # body-link quaternions are WXYZ in Lab 2.0
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                start = 0 if fixed else 6
                jac = np.zeros((1, len(names) - int(fixed), 6, start + 6)).view(Tensor)
                jac[0, 6 - int(fixed), 5, start:] = 1
                robot = SimpleNamespace(
                    body_names=names,
                    is_fixed_base=fixed,
                    data=SimpleNamespace(
                        body_link_state_w=poses, soft_joint_vel_limits=np.full(6, 3.0)
                    ),
                    root_physx_view=SimpleNamespace(get_jacobians=lambda: jac),
                )
                sim = SimpleNamespace(
                    robot=robot,
                    env=SimpleNamespace(step_dt=0.2),
                    joints={"left": list(range(6))},
                    _anchors={"left": [(i + 1, np.zeros(3)) for i in range(6)]},
                )
                state = {
                    "link_poses_world_m_xyzw": {"fl_base_link": [0, 0, 0, 0, 0, 0, 1]},
                    "tcp_in": {
                        "fl_base_link": {"position_m": [1, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
                    },
                }
                reading = measured_state(sim, "left", state, lambda value: value)
                expected = np.tile([0, 1, 0, 0, 0, 1], (6, 1)).T
                np.testing.assert_allclose(reading["jacobian_tcp_world"], expected)
                self.assertEqual(reading["joint_velocity_limits_rad_s"], [3.0] * 6)

    def test_hermes_crop_embeds_derived_observation(self):
        registry = {}
        bridge = SimpleNamespace(
            register_tool=lambda name, handler, **_: registry.update({name: handler})
        )
        buffer = io.BytesIO()
        Image.new("RGB", (4, 3), "blue").save(buffer, "PNG")
        metadata = dict(width=4, height=3, run_id="fixture", channel="rgb")
        with (
            patch.object(RoboWild, "features", return_value=[SENSORIMOTOR]),
            patch.object(
                RoboWild, "capture", return_value=(buffer.getvalue(), "image/png", 1.0, metadata)
            ),
        ):
            register(bridge)
            episode = json.loads(
                registry["embodied_episode"]({"session": "crop", "goal": "inspect"})
            )["result"]
            captured = registry["embodied_observe"]({"episode": episode, "camera": "top"})
            ref = captured["meta"]["frames"][0]["ref"]
            crop = registry["embodied_sim_pixel_view"](
                {"episode": episode, "rgb_ref": ref, "box": [1, 0, 4, 2], "zoom": 2}
            )
        self.assertTrue(crop["_multimodal"])
        result = json.loads(crop["text_summary"])["result"]
        self.assertEqual(result["parent_rgb_ref"], ref)
        self.assertEqual((result["width"], result["height"]), (6, 4))
        self.assertEqual(result["ref"], crop["meta"]["frames"][0]["ref"])
        self.assertTrue(any(part["type"] == "image_url" for part in crop["content"]))
