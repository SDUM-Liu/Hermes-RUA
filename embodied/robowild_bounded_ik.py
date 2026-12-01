"""Constrained differential IK using the measured TCP, joint bounds and actuator rates."""

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


def ik_target(state, position, quaternion=None, orientation_scale_m=0.135):
    """Return one legal target. The orientation scale converts radians to equivalent metres."""
    pose = np.asarray(state["tcp_world_m_xyzw"], dtype=float)
    jacobian = np.asarray(state["jacobian_tcp_world"], dtype=float)
    residual = np.asarray(position, dtype=float) - pose[:3]
    if residual.shape != (3,) or not np.isfinite(residual).all():
        raise ValueError("position_world_m must have three finite coordinates")
    if quaternion is None:
        jacobian = jacobian[:3]
    else:
        if not np.isfinite(orientation_scale_m) or orientation_scale_m <= 0:
            raise ValueError("orientation_scale_m must be positive and finite")
        difference = Rotation.from_quat(quaternion) * Rotation.from_quat(pose[3:]).inv()
        jacobian = np.vstack((jacobian[:3], jacobian[3:] * orientation_scale_m))
        residual = np.r_[residual, difference.as_rotvec() * orientation_scale_m]

    joints = np.asarray(state["joints_rad"], dtype=float)
    limits = np.asarray(state["joint_position_limits_rad"], dtype=float)
    travel = np.asarray(state["joint_velocity_limits_rad_s"], dtype=float) * state["step_dt_s"]
    # Intersect actuator travel and legal absolute targets around the MEASURED state.
    # If a measured joint lies outside by more than a full period of travel, the
    # intersection is empty. The nearest legal target then minimizes the requested move.
    next_min = np.clip(joints - travel, limits[:, 0], limits[:, 1])
    next_max = np.clip(joints + travel, limits[:, 0], limits[:, 1])
    lower, upper = next_min - joints, next_max - joints
    free = upper > lower
    increment = lower.copy()
    if np.any(free):
        system = np.vstack((jacobian, 0.035 * np.eye(len(joints))))
        desired = np.r_[residual, np.zeros(len(joints))]
        # lsq_linear requires strictly ordered bounds. Remove any fixed DOFs.
        desired -= system[:, ~free] @ increment[~free]
        solution = lsq_linear(
            system[:, free], desired, bounds=(lower[free], upper[free]), method="bvls"
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        increment[free] = solution.x
    return (joints + increment).tolist()
