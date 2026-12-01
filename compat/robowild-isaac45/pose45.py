"""Scalar-first pose composition for the Isaac Lab 2.0 RoboWild port."""

from __future__ import annotations

from typing import Tuple

from scipy.spatial.transform import Rotation as R


def transform_local_to_world(
    parent_pos: Tuple[float, float, float],
    parent_quat: Tuple[float, float, float, float],
    local_pos: Tuple[float, float, float],
    local_quat: Tuple[float, float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """Compose WXYZ poses, converting only at the SciPy boundary."""
    parent_r = R.from_quat((*parent_quat[1:], parent_quat[0]))
    local_r = R.from_quat((*local_quat[1:], local_quat[0]))
    world_pos = tuple((parent_r.apply(local_pos) + parent_pos).tolist())
    x, y, z, w = (parent_r * local_r).as_quat().tolist()
    world_quat = (w, x, y, z)
    return world_pos, world_quat
