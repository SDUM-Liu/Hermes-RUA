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


def tcp_in_bases(link, offset, bases):
    """Compose world<-link<-TCP and express the result in each named base (metres, xyzw)."""
    link_rotation = Rotation.from_quat(link[3:])
    world_point = link[:3] + link_rotation.apply(offset.pos)
    world_orientation = link_rotation * Rotation.from_quat(offset.rot)
    result = {}
    for name, base in bases.items():
        inverse = Rotation.from_quat(base[3:]).inv()
        result[name] = dict(
            position_m=inverse.apply(world_point - base[:3]).tolist(),
            quaternion_xyzw=(inverse * world_orientation).as_quat().tolist(),
        )
    return result
