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


def add_tools(catalog, station_config=None):
    runtime = catalog.runtime
    store = runtime.store
    if station_config is None:
        def station_config():
            return json.loads(runtime.backend.config.read_text())
    vector = array(3, {"type": "number"})
    pixels = fields(top=array(2, {"type": "number"}), right_wrist=array(2, {"type": "number"}))
    roles = ("top","left_wrist","right_wrist")
    view = fields(sample=INT, camera={"enum":list(roles)}, pixel=array(2,{"type":"number"}))
    view["properties"].update(use_depth={"type":"boolean"}, pixel_sigma={"type":"number","exclusiveMinimum":0},
                              depth_sigma_m={"type":"number","exclusiveMinimum":0})
    view_list = {"type":"array","minItems":1,"items":view}
    specs = {"oneOf":[pixels, view_list]}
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

    def measure(episode, arm, sample=None, point=None, origin=None, tip=None, history_frame=None):
        import numpy as np
        from .frames import pose
        from .geometry import triangulate_right_base
        from .observations import observation
        from .views import capture_views

        if sample is None:
            if any(x is not None for x in (point, origin, tip)):
                raise ValueError("pixel correspondences require a captured sample")
            frames = capture_views(runtime, episode, roles, channel="rgbd")
            refs = {camera: frame["ref"] for camera, frame in frames.items() if "ref" in frame}
            if not refs:
                raise ValueError("no camera returned a usable frame")
            right = runtime.backend.state("right")
            states = {"right":right}
            if "left_wrist" in refs or arm == "left":
                states["left"] = runtime.backend.state("left")
            selected = states[arm]
            base, flange_to_tcp = station_frames(station_config(), arm)
            tcp = np.linalg.inv(base) @ pose(selected) @ flange_to_tcp
            data = dict(arm=arm, refs=refs, states=states, right_state=right, tcp=tcp.tolist(),
                        width_m=selected.get("width_m"), effort=selected.get("effort"))
            ref = store.record(episode, "metrology_sample", **data)
            return dict(sample=ref, frames=refs, depth_views=[role for role,f in frames.items() if f.get("aligned_depth")],
                        depth_errors={role:f["depth_error"] for role,f in frames.items() if "depth_error" in f},
                        missing_views={role:f.get("error") for role,f in frames.items() if role not in refs},
                        tcp_right_base=tcp.tolist(),
                        width_m=data["width_m"], effort=data["effort"], contacts=None)
        if origin is None or point is None:
            raise ValueError("supply a point and matching origin pixels")
        sample_data = event(episode, sample, "metrology_sample", arm)
        def triangulate(pair):
            if isinstance(pair, list):
                from .multiview import fit, reading
                cfg = station_config()
                entries = []
                seen = set()
                for item in pair:
                    ref, role = item["sample"], item["camera"]
                    if ref > sample or (ref, role) in seen:
                        raise ValueError("duplicate view or observation newer than target sample")
                    if ref != sample and history_frame is None:
                        raise ValueError("specify stationary_world or held_tcp for historical observations")
                    seen.add((ref, role))
                    snapshot = sample_data if ref == sample else event(episode, ref, "metrology_sample", arm)
                    frame = observation(store, episode, snapshot["refs"][role])
                    entries.append(reading(frame, role, item, snapshot, sample_data, cfg, history_frame))
                return fit(entries)
            frames = {k: observation(store, episode, sample_data["refs"][k]) for k in pair}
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
        return dict(measurement=ref, source="multiview_estimate" if isinstance(origin, list) else "stereo_estimate", contacts=None, **observed)

    def waypoint(episode, arm, point, position_m, orientation, measurement, speed):
        import numpy as np
        from scipy.spatial.transform import Rotation
        landmark = event(episode, measurement, "visual_landmark", arm)
        if point != landmark["point"]:
            raise ValueError("measurement identifies a different landmark")
        sample = event(episode, landmark["sample"], "metrology_sample", arm)
        if point != "pads" and "axis" not in landmark:
            raise ValueError("object rotation needs two observed landmarks")
        goal = tcp_target(np.asarray(sample["tcp"]), landmark, np.asarray(position_m),
                          orientation, point == "pads")
        base, _ = station_frames(station_config(), arm)
        local = base @ goal
        target = local[:3, 3].tolist() + Rotation.from_matrix(local[:3, :3]).as_euler("xyz", degrees=True).tolist()
        return runtime.submit(episode, arm, "move", pose=target, speed=speed)

    schema = fields(episode=TEXT, arm=ARM)
    schema["properties"].update(sample=INT, point=point, origin=specs, tip=specs, history_frame={"enum":["stationary_world","held_tcp"]})
    catalog.add("scene_metrology",
                "Capture three RGB views, registered depth where available and both flange poses at rest. Read images via frame. "
                "For origin/tip supply lists of sample, camera, pixel observations (optional use_depth and uncertainties), or a stereo pixel pair. Set history_frame for historical poses "
                "and supply tip to orient an object. Returns right-base estimates and residuals.", schema, measure)
    catalog.add("cartesian_waypoint",
                "Move physical PiPER using a visual measurement from this episode. For pads give right-base "
                "XYZ metres and XYZ Euler degrees. For a held shuttle or tube give its observed origin target "
                "and desired positive axis. Assumes a rigid grasp since measurement. Returns a move receipt.",
                fields(episode=TEXT, arm=ARM, point=point, position_m=vector, orientation=vector,
                       measurement=INT, speed={"type":"integer","minimum":1,"maximum":100}), waypoint)

    def align_pads(episode, arm, measurement, offset_m, orientation, pad_offset_tcp_m, speed):
        import numpy as np
        from scipy.spatial.transform import Rotation
        landmark = event(episode, measurement, "visual_landmark", arm)
        basis, _ = station_frames(station_config(), arm)
        goal = np.eye(4)
        goal[:3,:3] = Rotation.from_euler("xyz", orientation, degrees=True).as_matrix()
        goal[:3,3] = np.asarray(landmark["origin_m"]) + offset_m - goal[:3,:3] @ pad_offset_tcp_m
        local = basis @ goal
        angles = Rotation.from_matrix(local[:3,:3]).as_euler("xyz", degrees=True)
        return runtime.submit(episode, arm, "move", pose=[*local[:3,3].tolist(),*angles.tolist()], speed=speed)

    catalog.add("align_pads",
                "Place the midpoint of the jaws relative to a stationary visual landmark. offset_m "
                "is a right-base displacement from the measured point. Supply the calibrated pad "
                "midpoint offset from TCP in TCP coordinates and the desired right-base XYZ Euler degrees.",
                fields(episode=TEXT,arm=ARM,measurement=INT,offset_m=vector,orientation=vector,
                       pad_offset_tcp_m=vector,speed={"type":"integer","minimum":1,"maximum":100}),align_pads)

    def carry_estimate(episode,arm,measurement,grasp_sample,current_sample):
        import numpy as np
        landmark = event(episode,measurement,"visual_landmark",arm)
        if not landmark["sample"] <= grasp_sample <= current_sample:
            raise ValueError("expected a visual observation followed by closure and current samples")
        grasp = event(episode,grasp_sample,"metrology_sample",arm)
        current = event(episode,current_sample,"metrology_sample",arm)
        change = np.asarray(current["tcp"]) @ np.linalg.inv(grasp["tcp"])
        data = dict(point=landmark["point"], sample=current_sample,
                    origin_m=(change @ [*landmark["origin_m"],1])[:3].tolist(),
                    source="rigid_grasp_estimate", visual_measurement=measurement,
                    grasp_sample=grasp_sample)
        if "axis" in landmark:
            data["axis"] = (change[:3,:3] @ landmark["axis"]).tolist()
        ref = store.record(episode,"visual_landmark",arm=arm,**data)
        return dict(measurement=ref,contacts=None,**data)

    catalog.add("carry_estimate",
                "Predict a visually measured point and axis at a new TCP pose. The point must "
                "have stayed stationary from measurement until the grasp sample, then rigidly "
                "held until the current sample. This prediction is not independent grasp evidence.",
                fields(episode=TEXT,arm=ARM,measurement=INT,grasp_sample=INT,current_sample=INT),carry_estimate)

    def grasp_evidence(episode, arm, before, after):
        import numpy as np
        observations = [event(episode, ref, "visual_landmark", arm) for ref in (before, after)]
        if any(obj.get("source") == "rigid_grasp_estimate" for obj in observations):
            raise ValueError("grasp evidence requires two independently observed landmarks")
        first, last = observations
        if first["point"] != last["point"] or first["sample"] >= last["sample"]:
            raise ValueError("supply the same feature from two time-ordered captures")
        evidence = []
        for obj in observations:
            snap = event(episode, obj["sample"], "metrology_sample", arm)
            tcp = np.asarray(snap["tcp"])
            pos = np.asarray(obj["origin_m"])
            relative = tcp[:3, :3].T @ (pos - tcp[:3, 3])
            evidence.append(dict(object_in_tcp_m=relative.tolist(), tcp_m=tcp[:3, 3].tolist(),
                                 width_m=snap["width_m"], effort=snap["effort"],
                                 sample=obj["sample"], frames=snap["refs"]))
        def change(a, b):
            return float(np.linalg.norm(np.subtract(a, b)))
        return dict(observations=evidence, contacts=None,
                    object_displacement_m=change(first["origin_m"], last["origin_m"]),
                    tcp_displacement_m=change(evidence[0]["tcp_m"], evidence[1]["tcp_m"]),
                    relative_landmark_shift_m=change(evidence[0]["object_in_tcp_m"], evidence[1]["object_in_tcp_m"]))

    catalog.add("grasp_evidence",
                "Compare the same visible landmark over two measured samples. Returns relative motion, "
                "opening and available effort. Named contact pairs and forces are unobserved.",
                fields(episode=TEXT, arm=ARM, before=INT, after=INT), grasp_evidence)
