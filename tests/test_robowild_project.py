"""Exercise RoboWild calibrated measurements and derived images through the EAF catalog."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from embodied.robowild_perception import Measurements, add_tools
from embodied.store import Store
from embodied.tools import Tools


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = Store(Path(self.tmp.name))
        self.ep = self.s.begin("offline", "geometry")
        self.catalog = Tools.__new__(Tools)
        self.catalog.runtime = SimpleNamespace(store=self.s)
        self.catalog.entries = {}
        add_tools(self.catalog)
        self.m = Measurements(self.catalog, self.ep)
        self.rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        self.z = np.array(
            [[np.nan, 1, 0, np.inf], [1, 2, 2, 3], [4, 2, 1, -1]], dtype=np.float32
        )
        q = 2**-0.5
        self.cal = {
            "source": "robowild",
            "run_id": "run",
            "frame_id": "/Robot/sensor",
            "camera": "top",
            "stamp": 0.2,
            "sequence": 2,
            "width": 4,
            "height": 3,
            "position_world_m": [1, 2, 3],
            "quaternion_world_ros_xyzw": [0, q, 0, q],
            "intrinsics": [[4, 0, 1], [0, 4, 1], [0, 0, 1]],
        }
        self.rgb_ref = self.frame("rgb")
        self.depth_ref = self.frame("depth")
        self.s.record(
            self.ep,
            "state",
            arm="left",
            sample={
                "source": "robowild",
                "run_id": "run",
                "sim_time": 0.2,
                "arm": "left",
                "link_poses_world_m_xyzw": {"footprint": [1, 1, 0, 0, 0, q, q]},
                "tcp_in": {"footprint": {"position_m": [1, -2, 2.5]}},
            },
        )

    def frame(self, channel, **overrides):
        stream = io.BytesIO()
        if channel == "rgb":
            Image.fromarray(self.rgb).save(stream, format="PNG")
            mime = "image/png"
        else:
            np.save(stream, self.z, allow_pickle=False)
            mime = "application/x-npy"
        data = stream.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        path = self.s.home / "frames" / digest
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        return self.s.record(
            self.ep,
            "observation",
            **(self.cal | overrides),
            mime=mime,
            channel=channel,
            digest=digest,
        )

    def test_known_world_base_and_invalid_depth(self):
        p, invalid = self.m.backproject(self.rgb_ref, [[2, 1], [0, 0]])["samples"]
        np.testing.assert_allclose(p["world_xyz_m"], [3, 2, 2.5])
        np.testing.assert_allclose(p["base_xyz_m"], [1, -2, 2.5])
        self.assertEqual(p["rgb"], self.rgb[1, 2].tolist())
        self.assertIsNone(invalid["world_xyz_m"])

    def test_inverse_tcp_and_behind_camera(self):
        (tcp,) = self.m.project(self.rgb_ref, tcp_arm="left")["projections"]
        np.testing.assert_allclose(tcp["pixel_uv"], [2, 1])
        self.assertAlmostEqual(tcp["camera_z_minus_surface_m"], 0)
        pts = self.m.project(self.rgb_ref, [[3, 2, 2.5], [0, 2, 3]])["projections"]
        self.assertEqual(pts[0]["sample_pixel_uv"], [2, 1])
        self.assertFalse(pts[1]["in_image"])
        self.assertIsNone(pts[1]["pixel_uv"])
        origin = self.m.project(self.rgb_ref, [[1, -2, 2.5]], source_frame="footprint")[
            "projections"
        ][0]
        np.testing.assert_allclose(origin["pixel_uv"], [2, 1])

    def test_region_uses_only_valid_depth(self):
        result = self.m.region(self.rgb_ref, [0, 0, 3, 2])
        self.assertEqual((result["pixel_count"], result["valid_depth_count"]), (6, 4))
        self.assertEqual(result["depth_m"]["median"], 1.5)
        np.testing.assert_allclose(
            result["rgb_0_255"]["mean"], self.rgb[:2, :3].mean(axis=(0, 1))
        )
        self.assertIsNone(self.m.region(self.rgb_ref, [0, 0, 1, 1])["depth_m"])

    def test_derived_pixel_centres_and_provenance(self):
        from embodied.observations import observation
        from embodied.robowild_pixels import render

        raw = render(self.m, self.rgb_ref, [1, 0, 3, 3], zoom=2)
        verified = observation(self.m.store, self.ep, raw["ref"])
        self.assertEqual(
            verified["parent_rgb_sha256"], self.m.rgb(self.rgb_ref)[0]["digest"]
        )
        self.assertEqual(verified["channel"], "derived_rgb")
        with Image.open(verified["path"]) as im:
            expected = np.repeat(np.repeat(self.rgb[:, 1:3], 2, axis=0), 2, axis=1)
            np.testing.assert_array_equal(np.asarray(im), expected)
        marked = render(
            self.m, self.rgb_ref, [1, 0, 3, 3], zoom=2, marks=[[2, 1]], grid_px=2
        )
        self.assertNotEqual(marked["digest"], raw["digest"])
        with self.assertRaises(ValueError):
            self.m.rgb(marked["ref"])

    def test_pairing_and_digest(self):
        for overrides in (
            {"stamp": 0.4},
            {"sequence": 3},
            {"camera": "right_wrist"},
            {"run_id": "later"},
        ):
            ref = self.frame("depth", **overrides)
            with self.assertRaises(ValueError):
                self.m.backproject(self.rgb_ref, [[2, 1]], ref)
        with self.assertRaises(ValueError):
            self.m.backproject(self.rgb_ref, [[-1, 0]])
        p = self.m.rgb(self.rgb_ref)[0]
        Path(p["path"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.m.rgb(self.rgb_ref)

    def test_missing_base_keeps_world_results(self):
        result = self.m.backproject(self.rgb_ref, [[2, 1]], base_frame="fr_base_link")
        self.assertFalse(result["base_pose_available"])
        self.assertIsNone(result["samples"][0]["base_xyz_m"])
        np.testing.assert_allclose(result["samples"][0]["world_xyz_m"], [3, 2, 2.5])

    def test_catalog_routing_and_episode_isolation(self):
        args = {"episode": self.ep, "rgb_ref": self.rgb_ref, "pixels": [[2, 1]]}
        measurement = self.catalog.call("embodied_sim_backproject", args)
        self.assertTrue(measurement["ok"], measurement)
        np.testing.assert_allclose(
            measurement["result"]["samples"][0]["world_xyz_m"], [3, 2, 2.5]
        )
        other = self.s.begin("offline", "other")
        self.assertFalse(
            self.catalog.call("embodied_sim_backproject", {**args, "episode": other})[
                "ok"
            ]
        )
        self.assertFalse(
            self.catalog.call("embodied_sim_pixel_view", {"rgb_ref": self.rgb_ref})[
                "ok"
            ]
        )
        image = self.catalog.call(
            "embodied_sim_pixel_view",
            {
                "episode": self.ep,
                "rgb_ref": self.rgb_ref,
                "box": [0, 0, 2, 2],
                "zoom": 2,
            },
        )["result"]
        self.assertEqual((image["width"], image["height"]), (4, 4))
        self.assertEqual(
            hashlib.sha256(Path(image["path"]).read_bytes()).hexdigest(),
            image["digest"],
        )
