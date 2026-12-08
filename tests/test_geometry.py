"""Calibrated synthetic fixtures adapted under licenses/Piper-Craft.txt."""

import cv2
import numpy as np
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from embodied.digest import file_digest
from embodied.integration import build


def transform(x=0, y=0, z=0):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix.tolist()


def camera_row(path, camera, serial, stamp, image_size, pose, *, center=None):
    cx, cy = center or [n / 2 for n in image_size]
    return dict(
        path=path,
        camera_id=camera,
        serial=serial,
        stamp=stamp,
        T_reference_from_optical=pose,
        calibration=dict(
            serial=serial,
            image_size=image_size,
            camera_matrix=[[100, 0, cx], [0, 100, cy], [0, 0, 1]],
            distortion_model="none",
            distortion_coefficients=[],
        ),
    )


def mask_provenance(root, anchor, mask):
    np.save(root / "mask.npy", mask)
    anchor["mask"] = dict(
        path="mask.npy",
        source="sam2",
        rgb_sha256=file_digest(root / anchor["path"]),
        mask_sha256=file_digest(root / "mask.npy"),
    )


def bundle(tmp_path):
    root = tmp_path
    size = [64, 48]
    anchor = camera_row("rgb.png", "color", "COLOR", 100.0, size, transform())
    assert cv2.imwrite(str(root / "rgb.png"), np.zeros((48, 64, 3), dtype=np.uint8))
    mask = np.zeros((48, 64), dtype=bool)
    mask[20:29, 29:36] = True
    mask_provenance(root, anchor, mask)
    first = np.full(mask.shape, 900, dtype=np.uint16)
    first[mask] = 500
    first[20, 29], first[28, 35] = 0, 1188
    second = np.full(mask.shape, 900, dtype=np.uint16)
    second[20:29, 21:28] = 500
    np.save(root / "a.npy", first)
    np.save(root / "b.npy", second)
    rows = [
        dict(
            camera_row(path, name, serial, stamp, size, pose),
            depth_scale_m=0.001,
            depth_kind="axis_z",
        )
        for path, name, serial, stamp, pose in (
            ("a.npy", "aligned", "DEPTH-A", 100.01, transform()),
            ("a.npy", "aligned", "DEPTH-A", 100.02, transform()),
            ("b.npy", "translated", "DEPTH-B", 100.03, transform(x=0.04)),
        )
    ]
    left_base = [[0, -1, 0, 0.1], [1, 0, 0, 0.2], [0, 0, 1, 0], [0, 0, 0, 1]]
    manifest = dict(
        rgb=anchor,
        depth_frames=rows,
        T_base_from_reference={"left": left_base, "right": transform()},
        tcp={
            "left": dict(position_m=[0.105, 0.2, 0.54], source_time=100.04),
            "right": dict(position_m=[0.2, 0.0, 0.5], source_time=100.04),
        },
    )
    return root, manifest


def camera_pair(stamp=100):
    # 100-mm baseline, 200-pixel focal length. (0, 0, 0.5) projects at (112,72) and (72,72).
    common = dict(
        image_size=[224, 144],
        camera_matrix=[[200, 0, 112], [0, 200, 72], [0, 0, 1]],
        distortion_model="plumb_bob",
        distortion_coefficients=[0.0] * 5,
    )
    registered = {
        "top": dict(
            right_base_projection=dict(
                arm_interface="fixture_right",
                rvec=[0.0, 0.0, 0.0],
                tvec_m=[0.0, 0.0, 0.0],
            )
        ),
        "right_wrist": dict(
            historical_hand_eye=dict(
                arm="right",
                T_sdk_ee_from_optical=np.eye(4).tolist(),
                translation_spread_mm_mean=14.0,
            )
        ),
    }
    frames = {}
    for name, extrinsic in registered.items():
        serial = "sim_" + name
        frames[name] = dict(
            available=True,
            lossless=True,
            resized=False,
            stamp=stamp,
            sequence=1,
            serial=serial,
            width=224,
            height=144,
            calibration=dict(common, serial=serial, **extrinsic),
        )
    arm = dict(
        ee_pose={"position_m": [0.1, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]},
        feedback_coherent=True,
        controller={"motion_status": 0, "err_code": 0, "arm_status": 0},
        feedback_stamps={"pose": stamp + 0.02, "status": stamp + 0.01},
    )
    return frames, arm


class Geometry(unittest.TestCase):
    def test_estimates(self):
        with TemporaryDirectory() as temp:
            tools = build(temp)
            root, manifest = bundle(Path(temp))
            (root / "manifest.json").write_text(json.dumps(manifest))
            depth = tools.call("embodied_depth", {"bundle": temp})
            self.assertTrue(depth["ok"], depth)
            frames, arm = camera_pair()
            tri = tools.call(
                "embodied_triangulate",
                dict(
                    metadata=frames,
                    right_arm=arm,
                    top_pixel=[112, 72],
                    right_wrist_pixel=[72, 72],
                ),
            )
            self.assertTrue(tri["ok"], tri)
            np.testing.assert_allclose(
                tri["result"]["point_m"], [0, 0, 0.5], atol=0.001
            )
            plane = tools.call(
                "embodied_project",
                dict(frame=frames["top"], pixel=[132, 72], assumed_z_mm=[500, 600]),
            )
            self.assertTrue(plane["ok"], plane)
            from hashlib import sha256

            store = tools.runtime.store
            episode = store.begin("projection", "resolve an archived top frame")
            ok, png = cv2.imencode(".png", np.zeros((144,224,3),np.uint8))
            self.assertTrue(ok)
            digest = sha256(png.tobytes()).hexdigest()
            (store.home / "frames").mkdir(exist_ok=True)
            (store.home / "frames" / digest).write_bytes(png.tobytes())
            ref = store.record(episode, "observation", **(frames["top"] | {"digest":digest}))
            args = dict(frame={"episode":episode,"ref":ref}, pixel=[132,72], assumed_z_mm=[500,600])
            self.assertEqual(tools.call("embodied_project", args)["result"], plane["result"])
            args["frame"]["episode"] = store.begin("other", "unrelated frame")
            self.assertFalse(tools.call("embodied_project", args)["ok"])
