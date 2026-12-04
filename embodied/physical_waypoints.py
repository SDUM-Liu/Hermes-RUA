"""Evidence-based waypoints for the calibrated PiPER station."""
import json
from pathlib import Path

from .tools import ARM, INT, TEXT, array, fields


def station_frames(config, arm):
    import numpy as np
    from scipy.spatial.transform import Rotation

    base = np.eye(4)  # arm base <- right base
    if arm == "left":
        rig = config["right_base_in_left_base"]
        base[:3, :3] = Rotation.from_quat(np.roll(rig["rotation_wxyz"], -1)).as_matrix()
        base[:3, 3] = rig["translation"]
    return base, np.asarray(config["transforms"][arm], dtype=float)


def tcp_target(tcp_at_capture, observed, desired_position, orientation, pads):
    """Map one observed landmark and axis into a target TCP in the right base."""
    import numpy as np
    from scipy.spatial.transform import Rotation as R

    initial = R.from_matrix(tcp_at_capture[:3, :3])
    if pads:
        rotation = R.from_euler("xyz", orientation, degrees=True) * initial.inv()
    else:
        source = np.asarray(observed["axis"], dtype=float)
        target = np.asarray(orientation, dtype=float)
        if np.linalg.norm(target) == 0:
            raise ValueError("target axis must be nonzero")
        rotation, _ = R.align_vectors([target / np.linalg.norm(target)], [source])
    goal = np.eye(4)
    goal[:3, :3] = (rotation * initial).as_matrix()
    goal[:3, 3] = desired_position + rotation.apply(tcp_at_capture[:3, 3] - observed["origin_m"])
    return goal


def add_tools(catalog):
    runtime = catalog.runtime
    store = runtime.store
    vector = array(3, {"type": "number"})
    pixels = fields(top=array(2, {"type": "number"}), right_wrist=array(2, {"type": "number"}))
    point = {"enum": ["pads", "shuttle", "tube"]}

    def event(episode, ref, kind, arm):
        with store.connect() as db:
            row = db.execute("select payload from events where episode=? and seq=? and kind=?",
                             (episode, ref, kind)).fetchone()
        if row is None:
            raise ValueError("unknown measurement reference in this episode")
        data = json.loads(row[0])
        if data["arm"] != arm or data["robot_config"] != store.context["robot_config"]:
            raise ValueError("measurement belongs to another arm or configuration")
        return data

    def measure(episode, arm, sample=None, point=None, origin=None, tip=None):
        import numpy as np
        from .frames import pose
        from .geometry import triangulate_right_base
        from .observations import observation
        from .views import capture_views

        if sample is None:
            if any(x is not None for x in (point, origin, tip)):
                raise ValueError("pixel correspondences require a captured sample")
            frames = capture_views(runtime, episode, ["top", "right_wrist"])
            refs = {camera: frame["ref"] for camera, frame in frames.items()}
            right = runtime.backend.state("right")
            selected = right if arm == "right" else runtime.backend.state(arm)
            base, flange_to_tcp = station_frames(json.loads(runtime.backend.config.read_text()), arm)
            tcp = np.linalg.inv(base) @ pose(selected) @ flange_to_tcp
            data = dict(arm=arm, refs=refs, right_state=right, tcp=tcp.tolist(),
                        width_m=selected.get("width_m"), effort=selected.get("effort"))
            ref = store.record(episode, "metrology_sample", **data)
            return dict(sample=ref, frames=refs, tcp_right_base=tcp.tolist(),
                        width_m=data["width_m"], effort=data["effort"], contacts=None)
        if origin is None or point is None or (point != "pads" and tip is None):
            raise ValueError("supply a point and matching origin pixels; objects also need an axis tip")
        sample_data = event(episode, sample, "metrology_sample", arm)
        frames = {k: observation(store, episode, v) for k, v in sample_data["refs"].items()}
        def triangulate(pair):
            return triangulate_right_base(frames, sample_data["right_state"], pair["top"], pair["right_wrist"])
        start = triangulate(origin)
        observed = dict(origin_m=start["point_m"], origin_fit=start, point=point, sample=sample)
        if tip is not None:
            end = triangulate(tip)
            delta = np.subtract(end["point_m"], start["point_m"])
            if np.linalg.norm(delta) == 0:
                raise ValueError("axis endpoints coincide")
            observed.update(axis=(delta / np.linalg.norm(delta)).tolist(), tip_fit=end)
        ref = store.record(episode, "visual_landmark", arm=arm, **observed)
        return dict(measurement=ref, source="stereo_estimate", contacts=None, **observed)

    def waypoint(episode, arm, point, position_m, orientation, measurement, speed):
        import numpy as np
        from scipy.spatial.transform import Rotation
        landmark = event(episode, measurement, "visual_landmark", arm)
        if point != landmark["point"]:
            raise ValueError("measurement identifies a different landmark")
        sample = event(episode, landmark["sample"], "metrology_sample", arm)
        goal = tcp_target(np.asarray(sample["tcp"]), landmark, np.asarray(position_m),
                          orientation, point == "pads")
        base, _ = station_frames(json.loads(runtime.backend.config.read_text()), arm)
        local = base @ goal
        target = local[:3, 3].tolist() + Rotation.from_matrix(local[:3, :3]).as_euler("xyz", degrees=True).tolist()
        return runtime.submit(episode, arm, "move", pose=target, speed=speed)

    schema = fields(episode=TEXT, arm=ARM)
    schema["properties"].update(sample=INT, point=point, origin=pixels, tip=pixels)
    catalog.add("scene_metrology",
                "Capture top/right-wrist frames and SDK pose with a stationary arm. Read images via frame. "
                "Call again with sample, point, matching origin pixels and optional positive-axis tip pixels "
                "(required for objects). Returns right-base estimates, fit diagnostics and width/effort.", schema, measure)
    catalog.add("cartesian_waypoint",
                "Move physical PiPER using a visual measurement from this episode. For pads give right-base "
                "XYZ metres and XYZ Euler degrees. For a held shuttle or tube give its observed origin target "
                "and desired positive axis. Assumes a rigid grasp since measurement. Returns a move receipt.",
                fields(episode=TEXT, arm=ARM, point=point, position_m=vector, orientation=vector,
                       measurement=INT, speed={"type":"integer","minimum":1,"maximum":100}), waypoint)
