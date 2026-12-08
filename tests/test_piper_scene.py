"""Check the actual renderer and articulated frame chain against the site calibration."""

import json
from pathlib import Path
from unittest.mock import patch

import os
import tempfile
import unittest

try:
    import mujoco as mj
    import cv2
    import numpy as np
    from scipy.spatial.transform import Rotation
    from embodied.piper_scene import PiperScene, SCENE
except ImportError as error:
    raise unittest.SkipTest(
        f"PiPER simulation dependencies unavailable: {error}"
    ) from error


def matrix(frame):
    transform = np.eye(4)
    transform[:3, :3] = frame.xmat.reshape(3, 3)
    transform[:3, 3] = frame.xpos
    return transform


class PiperSceneTests(unittest.TestCase):
    def test_left_shuttle_scene_uses_sensor_tools_and_solid_tube(self):
        from embodied.integration import build

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EMBODIED_BACKEND": "piper_sim", "EMBODIED_PIPER_SCENE": "shuttle-left",
        }):
            catalog = build(directory)
            scene = catalog.runtime.backend
            self.assertTrue(scene.sensor_only)
            self.assertIn("embodied_scene_metrology", catalog.entries)
            self.assertEqual(scene.model.opt.timestep, .0005)
            floor = scene.model.geom("bucket_floor")
            np.testing.assert_allclose(floor.size[:2], [.0425, .0015])
            self.assertTrue(all(scene.model.geom(f"Wall_{i:02d}").contype[0] for i in range(64)))
            self.assertTrue(all(scene.model.geom(f"vane_{i}").contype[0] for i in range(16)))
            left = scene.data.body("left_base_link").xpos
            right = scene.data.body("right_base_link").xpos
            for name in ("shuttle", "tube"):
                position = scene.data.body(name).xpos
                self.assertLess(np.linalg.norm(position-left), np.linalg.norm(position-right))

    def test_mounted_frames_and_rendered_pixels(self):
        scene = PiperScene()
        reference = json.loads(
            (Path(__file__).resolve().parents[1] / "config/cameras.json").read_bytes()
        )
        assert scene.cameras == reference
        for angle in (0.0, 0.31):
            for arm in ("left", "right"):
                scene.data.joint(arm + "_joint1").qpos[0] = angle
            mj.mj_forward(scene.model, scene.data)
            for role, profile in reference.items():
                if role == "top":
                    src = profile["right_base_projection"]
                    extrinsic = np.eye(4)
                    extrinsic[:3, :3] = Rotation.from_rotvec(src["rvec"]).as_matrix()
                    extrinsic[:3, 3] = src["tvec_m"]
                    optical = np.linalg.inv(extrinsic)
                else:
                    arm = profile["historical_hand_eye"]["arm"]
                    flange = matrix(scene.data.body(arm + "_link6"))
                    tcp = np.linalg.solve(flange, matrix(scene.data.site(arm + "_tcp")))
                    expected_tcp = np.eye(4)
                    expected_tcp[2, 3] = 0.145
                    np.testing.assert_allclose(tcp, expected_tcp, atol=1e-9)
                    optical = (
                        flange @ profile["historical_hand_eye"]["T_sdk_ee_from_optical"]
                    )
                actual = matrix(scene.data.camera(role)) @ np.diag([1, -1, -1, 1])
                np.testing.assert_allclose(actual, optical, atol=1e-8)
                # Insert colored markers into the render list only. Their expected pixels
                # come independently from OpenCV and the supplied optical frame.
                rays = np.array([[-0.32, -0.22, 1], [0.28, 0.18, 1]]) * 0.085
                points = rays @ optical[:3, :3].T + optical[:3, 3]
                expected = cv2.projectPoints(
                    rays,
                    np.zeros(3),
                    np.zeros(3),
                    np.array(profile["camera_matrix"]),
                    np.array(profile["distortion_coefficients"]),
                )[0][:, 0]
                original_render = mj.Renderer.render

                def marked(renderer):
                    for point in points:
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mj.mjv_initGeom(
                            geom,
                            mj.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.001),
                            point,
                            np.eye(3).ravel(),
                            np.array([1, 0, 1, 1], np.float32),
                        )
                        geom.emission = 1
                        renderer.scene.ngeom += 1
                    return original_render(renderer)

                with patch.object(mj.Renderer, "render", marked):
                    rgb = scene.rgb(role)
                for u, v in expected:
                    x, y = round(u) - 10, round(v) - 10
                    roi = rgb[y : y + 21, x : x + 21]
                    yy, xx = np.nonzero(
                        (roi[:, :, 0] > 200)
                        & (roi[:, :, 1] < 75)
                        & (roi[:, :, 2] > 200)
                    )
                    assert len(xx) > 5
                    np.testing.assert_allclose(
                        [x + xx.mean(), y + yy.mean()], [u, v], atol=1
                    )

    def test_agent_can_see_and_move(self):
        from embodied.integration import build
        from embodied.robowild_vision import visual_result

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        with patch.dict(os.environ, {"EMBODIED_BACKEND": "piper_sim"}):
            catalog = build(Path(temporary.name))
        episode = catalog.runtime.store.begin("simulation", "calibration check")
        args = dict(episode=episode, cameras=["top", "left_wrist", "right_wrist"])
        views = catalog.call("embodied_observe_views", args)
        assert all(v["available"] for v in views["result"].values())
        multimodal = visual_result("embodied_observe_views", args, views, catalog.call)
        if isinstance(multimodal, str):
            multimodal = json.loads(multimodal)
        assert sum(v["type"] == "image_url" for v in multimodal["content"]) == 3
        sim = catalog.runtime.backend
        previous = sim.state("right")
        target = previous["pose"].copy()
        target[0] += 0.03
        move = catalog.call(
            "embodied_move", dict(episode=episode, arm="right", pose=target, speed=45)
        )
        assert move["ok"], move
        assert sim.state("right")["pose"][0] > previous["pose"][0] + 0.005
        grip = catalog.call(
            "embodied_grip",
            dict(episode=episode, arm="right", width_m=0.045, effort=0.6),
        )
        assert grip["ok"], grip
        assert sim.state("right")["width_m"] < previous["width_m"] - 0.01

    def test_scene_contains_only_the_table_and_two_robots(self):
        import xml.etree.ElementTree as ET

        root = ET.parse(SCENE)
        world = root.find("worldbody")
        self.assertEqual([g.get("name") for g in world.findall("geom")], ["worktop"])
        self.assertEqual(
            {b.get("name") for b in world.findall("body")},
            {"left_base_link", "right_base_link"},
        )
        self.assertEqual(
            {b.get("name") for b in world.iter("body")},
            {
                a + "_" + link.get("name")
                for a in ("left", "right")
                for link in ET.parse(
                    SCENE.parent / "urdf/piper_description.urdf"
                ).findall("link")
            },
        )
        refs = [x.get("file") for x in root.iter() if x.get("file")]
        self.assertEqual(len(refs), 10)
        self.assertTrue(all(Path(f).parent == Path("meshes") for f in refs))
        table = world.find("geom")
        height = float(table.get("pos").split()[2]) + float(
            table.get("size").split()[2]
        )
        self.assertAlmostEqual(height, -0.007976072416033791)
