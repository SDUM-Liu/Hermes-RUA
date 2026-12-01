"""Measured ALOHA TCP kinematics for the Isaac Sim 4.5 worker."""

import numpy as np
from scipy.spatial.transform import Rotation


def world_tcp(state, base_name):
    base = state["link_poses_world_m_xyzw"][base_name]
    local = state["tcp_in"][base_name]
    rotation = Rotation.from_quat(base[3:])
    position = np.asarray(base[:3]) + rotation.apply(local["position_m"])
    orientation = rotation * Rotation.from_quat(local["quaternion_xyzw"])
    return position, orientation


def revolute_tcp_jacobian(position, anchors, angular_columns):
    """Compose a world spatial Jacobian at the TCP from PhysX angular columns."""
    linear = np.cross(angular_columns.T, position - anchors).T
    return np.vstack((linear, angular_columns))


# The flat inward face (local +Z) on each official ALOHA collision hull has
# six boundary vertices. Its area centroid in link coordinates, rounded to
# one micrometre, is shared by the left and right arms.
PAD_CENTERS_LINK_M = ((0.0, -0.000197, 0.0), (0.0, 0.000197, 0.0))


def gripper_geometry(tcp_rotation, fingers):
    """Project pad face centroids using actual body link frames (PhysX WXYZ)."""
    centers = {}
    for (name, pose), local in zip(fingers, PAD_CENTERS_LINK_M):
        orientation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        centers[name] = (pose[:3] + orientation.apply(local)).tolist()
    # The inward normal of link7 stays defined even when both pads touch.
    pose7 = fingers[0][1]
    closing = Rotation.from_quat(pose7[[4, 5, 6, 3]]).apply([0.0, 0.0, 1.0])
    return dict(
        pad_centers_world_m=centers,
        approach_unit_world=tcp_rotation.apply([0.0, 0.0, 1.0]).tolist(),
        link7_closing_unit_world=closing.tolist(),
    )


def load_anchors(robot, joint_names):
    from isaaclab.sim import find_matching_prim_paths
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import UsdPhysics

    stage = get_current_stage()
    (root,) = find_matching_prim_paths(robot.cfg.prim_path)
    anchors = []
    for name in joint_names:
        joint = UsdPhysics.RevoluteJoint.Get(stage, root + "/" + name)
        if not joint:
            raise ValueError(f"Expected revolute joint {name}")
        (child,) = joint.GetBody1Rel().GetTargets()
        anchors.append(
            (robot.body_names.index(child.name), np.array(joint.GetLocalPos1Attr().Get()))
        )
    return anchors


def measured_state(sim, arm, state, lane):
    prefix = {"left": "fl", "right": "fr"}[arm]
    position, rotation = world_tcp(state, prefix + "_base_link")
    robot = sim.robot
    if arm not in sim._anchors:
        sim._anchors[arm] = load_anchors(robot, state["joint_names"])
    poses = lane(robot.data.body_link_state_w)
    finger_names = [prefix + "_link7", prefix + "_link8"]
    fingers = [(name, poses[robot.body_names.index(name)]) for name in finger_names]
    state["gripper_geometry"] = gripper_geometry(rotation, fingers)
    points = []
    for body, local_anchor in sim._anchors[arm]:
        pose = poses[body]
        points.append(pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(local_anchor))
    body_idx = robot.body_names.index(prefix + "_link6")
    fixed = robot.is_fixed_base
    columns = [j if fixed else j + 6 for j in sim.joints[arm]]
    # Lab2 excludes the fixed root's Jacobian row. For a floating root the
    # first six columns describe the root, not the actuated arm joints.
    jac = robot.root_physx_view.get_jacobians()[0, body_idx - int(fixed)]
    angular = jac[3:6, :][:, columns].detach().cpu().numpy()
    spatial = revolute_tcp_jacobian(position, np.asarray(points), angular)
    state.update(
        tcp_world_m_xyzw=[*position.tolist(), *rotation.as_quat().tolist()],
        jacobian_tcp_world=spatial.tolist(),
        step_dt_s=float(sim.env.step_dt),
        joint_velocity_limits_rad_s=lane(robot.data.soft_joint_vel_limits)[
            sim.joints[arm]
        ].tolist(),
    )
    return state
