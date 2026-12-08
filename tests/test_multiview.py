"""Sensor fusion tests independent of any simulator."""

import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from embodied.multiview import fit, reading
from test_geometry import camera_pair


class Fusion(unittest.TestCase):
    def test_single_aligned_depth_hole_and_integrity(self):
        frames, arm = camera_pair()
        sample = {"right_state": arm, "tcp": np.eye(4).tolist()}
        with TemporaryDirectory() as tmp:
            frame = dict(
                frames["top"],
                camera="top",
                path=str(Path(tmp) / "rgb"),
                aligned_depth={},
            )
            depth = np.zeros((144, 224), dtype="float32")
            depth[72, 112] = 0.5
            buf = io.BytesIO()
            np.save(buf, depth)
            raw = buf.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            (Path(tmp) / digest).write_bytes(raw)
            frame["aligned_depth"] = dict(
                sha256=digest, kind="axis_z_m", stamp=frame["stamp"]
            )

            def ray(pixel):
                return reading(
                    frame, "top", dict(sample=1, pixel=pixel), sample, sample, {}, None
                )

            np.testing.assert_allclose(
                fit([ray([112, 72])])["point_m"], [0, 0, 0.5], atol=1e-9
            )
            with self.assertRaisesRegex(ValueError, "metric depth"):
                fit([ray([113, 72])])
            (Path(tmp) / digest).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                ray([112, 72])

    def test_moving_gripper_history(self):
        frames, arm = camera_pair()
        cfg = {"transforms": {"right": np.eye(4).tolist()}}
        first = dict(tcp=np.eye(4).tolist(), right_state=arm)
        current_tcp = np.eye(4)
        current_tcp[0, 3] = 0.04
        last = dict(tcp=current_tcp.tolist(), right_state=arm)

        # World's x coordinate moves by 4 cm with the held feature. At the old
        # top exposure x=0; at the new wrist exposure x=.04 with camera x=.1.
        def evaluate(mode):
            rays = []
            for role, pixel, ref, snapshot in [
                ("top", [112, 72], 1, first),
                ("right_wrist", [88, 72], 2, last),
            ]:
                rays.append(
                    reading(
                        dict(frames[role], camera=role),
                        role,
                        dict(sample=ref, pixel=pixel),
                        snapshot,
                        last,
                        cfg,
                        mode,
                    )
                )
            return np.asarray(fit(rays)["point_m"])

        np.testing.assert_allclose(evaluate("held_tcp"), [0.04, 0, 0.5], atol=1e-8)
        self.assertGreater(
            np.linalg.norm(evaluate("stationary_world") - [0.04, 0, 0.5]), 0.1
        )
