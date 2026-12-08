"""Follow a Cartesian TCP command with joint actuators and robot-only inverse kinematics."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def move(model, data, arm, target, advance=None):
    names = [f"{arm}_joint{i}" for i in range(1, 7)]
    joints = [model.joint(name) for name in names]
    addresses = [int(joint.qposadr[0]) for joint in joints]
    actuators = [model.actuator(name).id for name in names]
    limits = model.jnt_range[[joint.id for joint in joints]].T
    probe = mujoco.MjData(model)
    seed = data.qpos[addresses].copy()
    probe.qpos[addresses] = seed
    mujoco.mj_forward(model, probe)

    base = probe.body(arm + "_base_link")
    tcp = probe.site(arm + "_tcp")
    start = tcp.xpos.copy()
    initial = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
    basis = Rotation.from_matrix(base.xmat.reshape(3, 3))
    finish = base.xpos + basis.apply(target["pose"][:3])
    orientation = basis * Rotation.from_euler("xyz", target["pose"][3:], degrees=True)
    angle = (orientation * initial.inv()).as_rotvec()
    scale = np.clip(target["speed"] / 40., .2, 1.)
    distance_steps = np.linalg.norm(finish - start) / (.012 * scale)
    angle_steps = np.linalg.norm(angle) / (.065 * scale)
    count = max(1, int(np.ceil(max(distance_steps, angle_steps))))
    substeps = round(.026 / model.opt.timestep)

    for index in range(1, count + 1):
        fraction = index / count
        position = start + fraction * (finish - start)
        rotation = Rotation.from_rotvec(fraction * angle) * initial

        def residual(joint_positions):
            probe.qpos[addresses] = joint_positions
            mujoco.mj_kinematics(model, probe)
            error = rotation * Rotation.from_matrix(tcp.xmat.reshape(3, 3)).inv()
            return np.r_[position - tcp.xpos, .18 * error.as_rotvec()]

        solution = least_squares(residual, np.clip(seed, *limits), bounds=limits,
                                 max_nfev=65, ftol=1e-10, gtol=1e-10).x
        for part in (.25, .5, .75, 1.):
            data.ctrl[actuators] = seed + part * (solution - seed)
            if advance is None:
                mujoco.mj_step(model, data, nstep=substeps)
            else:
                advance(substeps * model.opt.timestep)
        seed = solution
    if advance is None:
        mujoco.mj_step(model, data, nstep=round(.36 / model.opt.timestep))
    else:
        advance(.36)
    mujoco.mj_forward(model, data)
