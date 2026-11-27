"""Adapted from Piper-Craft; see licenses/Piper-Craft.txt."""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_sdk(transform):
    value = np.asarray(transform, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("invalid controller pose")
    xyz = np.rint(value[:3, 3] * 1e6)
    rpy = np.rint(
        Rotation.from_matrix(value[:3, :3]).as_euler("xyz", degrees=True) * 1000
    )
    return tuple(int(x) for x in np.r_[xyz, rpy])


def pose(state):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler(
        "xyz", state["ee_pose"]["rpy_deg"], degrees=True
    ).as_matrix()
    transform[:3, 3] = state["ee_pose"]["position_m"]
    return transform
