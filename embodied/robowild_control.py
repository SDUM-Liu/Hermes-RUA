"""Fixed-duration ALOHA joint and Cartesian controls for the Isaac 4.5 RoboWild worker."""

import math
import numpy as np
from scipy.spatial.transform import Rotation


def ticks(args, dt):
    if "control_steps" in args and "duration_s" in args:
        raise ValueError("Choose duration_s or control_steps.")
    if "duration_s" in args:
        seconds = args["duration_s"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("duration_s must be positive and finite.")
        return max(1, math.ceil(seconds / dt - 1.0e-12))
    value = args.get("control_steps", 1)
    if type(value) is not int or value < 1:
        raise ValueError("control_steps must be a positive integer.")
    return value


def unit_vector(value, label):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError(f"{label} must be a finite nonzero world XYZ vector.")
    vector = vector / np.max(np.abs(vector))
    return vector / np.linalg.norm(vector)


def target_orientation(command):
    approach = "approach_world" in command
    closing = "closing_world" in command
    if "quaternion_world_xyzw" in command:
        if approach or closing:
            raise ValueError(
                "Choose a world quaternion or the approach_world and closing_world pair."
            )
        quaternion = np.asarray(command["quaternion_world_xyzw"], dtype=float)
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or not np.any(quaternion):
            raise ValueError(
                "quaternion_world_xyzw must contain four finite components with nonzero norm."
            )
        return Rotation.from_quat(quaternion / np.max(np.abs(quaternion))).as_quat().tolist()
    if approach != closing:
        raise ValueError("Specify approach_world and closing_world together.")
    if not approach:
        return None
    z = unit_vector(command["approach_world"], "approach_world")
    closing_direction = unit_vector(command["closing_world"], "closing_world")
    y = np.cross(z, closing_direction)
    norm = np.linalg.norm(y)
    if norm <= np.sqrt(np.finfo(float).eps):
        raise ValueError("The approach and closing directions must span an orientation plane.")
    y /= norm
    x = np.cross(y, z)
    return Rotation.from_matrix(np.column_stack((x, y, z))).as_quat().tolist()


def ik_target(state, position, quaternion=None):
    measured = np.array(state["tcp_world_m_xyzw"])
    error = np.asarray(position, dtype=float) - measured[:3]
    if error.shape != (3,) or not np.isfinite(error).all():
        raise ValueError("position_world_m must contain three finite coordinates.")
    jac = np.asarray(state["jacobian_tcp_world"])
    if quaternion is not None:
        target = Rotation.from_quat(quaternion)
        angular = (target * Rotation.from_quat(measured[3:]).inv()).as_rotvec()
        error = np.r_[error, angular]
    else:
        jac = jac[:3, :]
    # Damped least squares; velocity and position ranges come from the active articulation.
    damping = 0.035
    delta = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(len(error)), error)
    limit = np.asarray(state["joint_velocity_limits_rad_s"]) * state["step_dt_s"]
    ratios = np.abs(delta) / np.maximum(limit, np.finfo(float).tiny)
    delta /= max(1.0, float(ratios.max()))
    lower, upper = np.asarray(state["joint_position_limits_rad"]).T
    return np.clip(np.asarray(state["joints_rad"]) + delta, lower, upper).tolist()


def compact(frame):
    result = {
        k: frame[k]
        for k in (
            "arm",
            "run_id",
            "sim_time",
            "step_dt_s",
            "tcp_world_m_xyzw",
            "joints_rad",
            "width_m",
            "base_odom_m_rad",
            "contact_forces_world_n",
        )
    }
    if "gripper_geometry" in frame:
        result["gripper_geometry"] = frame["gripper_geometry"]
    return result


def execute(runtime, episode, mode, args, solver=ik_target):
    from embodied.robowild import validate_targets

    arm = args.get("arm", "left")
    if arm not in ("left", "right"):
        raise ValueError("Choose left or right.")
    if runtime.backend.name != "robowild":
        raise RuntimeError("A RoboWild simulation backend is required.")
    paired = mode == "bimanual"
    sides = ("left", "right") if paired else (arm,)

    # Read both arms in one main-thread transaction for a dual-arm command.
    def live():
        frame = runtime.backend.request("state", arm="both" if paired else arm, kinematics=True)
        return frame if paired else {arm: frame}

    def measurements(frames):
        return {side: compact(frames[side]) for side in sides} if paired else compact(frames[arm])

    frames = live()
    before = measurements(frames)
    if mode == "state":
        return before
    step_dt = frames[sides[0]]["step_dt_s"]
    n = ticks(args, step_dt)
    if mode == "hold":
        terms = args["terms"]
        validate_targets(terms)
    else:
        goals = {side: args[side] if paired else args for side in sides}
        orientations = {side: target_orientation(goals[side]) for side in sides}
    records = []
    measurement_error = None
    for _ in range(n):
        if mode != "hold":
            terms = {}
            for side in sides:
                goal, frame = goals[side], frames[side]
                terms["arm_action_" + side] = solver(
                    frame, goal["position_world_m"], orientations[side]
                )
                key = "gripper_action_" + side
                if "gripper_closure" in goal:
                    terms[key] = [goal["gripper_closure"]]
                elif paired:
                    terms[key] = frame["targets"][key]
            validate_targets(terms)
        submitted = runtime.submit(episode, "robot", "native", terms=terms)
        action_id = submitted["id"]
        if submitted["status"] != "submitted":
            records.append({"action_id": action_id, "status": submitted["status"]})
            break
        try:
            frames = live()
        except (OSError, RuntimeError) as exc:
            # The action was already submitted. Return its ID for a later progress query.
            measurement_error = str(exc)
        feedback = runtime.progress(action_id)["feedback"]
        record = feedback.get("execution") or {}
        records.append(
            {
                "action_id": action_id,
                "status": feedback.get("status"),
                "sim_time": record.get("sim_time"),
                "terminated": record.get("terminated"),
                "truncated": record.get("truncated"),
            }
        )
        if (
            measurement_error is not None
            or feedback.get("status") != "stepped"
            or record.get("terminated")
            or record.get("truncated")
        ):
            break
    return {
        "source": "robowild",
        "requested_control_steps": n,
        "requested_duration_s": n * step_dt,
        "executed_control_steps": sum(row["status"] == "stepped" for row in records),
        "before": before,
        "after": measurements(frames) if measurement_error is None else None,
        "steps": records,
        **({"measurement_error": measurement_error} if measurement_error is not None else {}),
    }


def add_tools(catalog, *, solver=ik_target):
    from .robowild import TERMS
    from .tools import ARM, TEXT, array

    number = {"type": "number"}
    clock = {
        "control_steps": {"type": "integer", "minimum": 1},
        "duration_s": {"type": "number", "exclusiveMinimum": 0},
    }
    term_schema = {
        "type": "object",
        "additionalProperties": False,
        "minProperties": 1,
        "properties": {key: array(n, number) for key, n in TERMS.items()},
    }
    tcp_properties = {
        "position_world_m": array(3, number),
        "quaternion_world_xyzw": array(4, number),
        "approach_world": array(3, number),
        "closing_world": array(3, number),
        "gripper_closure": {"type": "number", "minimum": 0, "maximum": 1},
    }
    goal = {
        "type": "object",
        "additionalProperties": False,
        "properties": tcp_properties,
        "required": ["position_world_m"],
    }
    axes = (
        "Give a world XYZW quaternion, or both approach_world (wrist to tip, TCP +Z) and closing_world "
        "(link7 toward link8, TCP +X). Closing is projected perpendicular to approach. Omit orientation "
        "for position-only IK. Gripper closure ranges from 0 open to 1 closed. "
    )
    definitions = [
        (
            "embodied_sim_tcp_state",
            "state",
            "Read measured ALOHA TCP (world metres, quaternion XYZW), joints, width and contact forces. "
            "gripper_geometry gives the world XYZ centers of the two inner collision pad faces (each about "
            "25.4 mm wide and 9.9 mm along approach), the wrist-to-tip unit direction (TCP +Z), and link7's "
            "inward closing unit direction toward link8. These directions are expressed in world axes.",
            {"arm": ARM},
            ["arm"],
        ),
        (
            "embodied_sim_tcp",
            "tcp",
            "Drive one simulated arm to a world XYZ position in metres using measured differential IK. "
            + axes
            + "Choose control_steps or duration_s rounded up to native periods; default one. Returns measurements and receipts.",
            {"arm": ARM, **tcp_properties, **clock},
            ["arm", "position_world_m"],
        ),
        (
            "embodied_sim_bimanual_tcp",
            "bimanual",
            "Command the left and right TCPs together in world metres. Each control period uses one native action "
            "containing both joint targets and both gripper targets. "
            + axes
            + "An omitted closure holds its previous command. Choose control_steps or duration_s; default one. "
            "Returns paired before/after measurements and one receipt per control step.",
            {"left": goal, "right": goal, **clock},
            ["left", "right"],
        ),
        (
            "embodied_sim_hold",
            "hold",
            "Apply absolute native arm (radians), gripper (0 open, 1 closed), or base odometry (metres/radians) targets "
            "for a fixed number of physical control steps. Omitted terms hold previous commands. Choose control_steps "
            "or duration_s rounded up to native control periods; arm selects the measured arm returned.",
            {"arm": ARM, "terms": term_schema, **clock},
            ["terms"],
        ),
    ]
    for name, mode, description, params, required in definitions:
        schema = {
            "type": "object",
            "properties": {"episode": TEXT, **params},
            "required": ["episode", *required],
            "additionalProperties": False,
        }

        def run(episode, _mode=mode, **args):
            return execute(catalog.runtime, episode, _mode, args, solver=solver)

        catalog.add(name.removeprefix("embodied_"), description, schema, run)
