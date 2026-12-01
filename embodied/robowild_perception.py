"""Read RGB-D pixels and transform measurements in a RoboWild episode."""

import json

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .observations import observation
from .tools import ARM, INT, TEXT, array

FRAME_KEYS = ("run_id", "camera", "frame_id", "stamp", "sequence", "height", "width")
BASES = ("footprint", "fl_base_link", "fr_base_link")


def pose(value):
    return np.asarray(value[:3], dtype=float), Rotation.from_quat(value[3:7])


def pixel_rays(uv, intrinsics):
    uv = np.asarray(uv, dtype=float)
    pixels = np.column_stack((uv, np.ones(len(uv))))
    rays = np.linalg.solve(intrinsics, pixels.T).T
    return rays / rays[:, 2:3]


def from_depth(uv, z, intrinsics, camera_pose):
    camera = pixel_rays(uv, intrinsics) * np.asarray(z)[:, None]
    xyz, rotation = camera_pose
    return camera, rotation.apply(camera) + xyz


def to_pixels(world, intrinsics, camera_pose):
    xyz, rotation = camera_pose
    camera = rotation.inv().apply(np.asarray(world) - xyz)
    homogeneous = camera @ intrinsics.T
    uv = np.full((len(camera), 2), np.nan)
    visible_halfspace = camera[:, 2] > 0
    uv[visible_halfspace] = (
        homogeneous[visible_halfspace, :2] / homogeneous[visible_halfspace, 2:3]
    )
    return uv, camera[:, 2]


class Measurements:
    def __init__(self, catalog, episode):
        self.catalog = catalog
        self.store = catalog.runtime.store
        self.episode = episode

    def rows(self, kind):
        with self.store.connect() as db:
            rows = db.execute(
                "select seq,payload from events where episode=? and kind=? order by seq desc",
                (self.episode, kind),
            )
            for seq, payload in rows:
                yield seq, json.loads(payload)

    def call(self, name, **args):
        reply = self.catalog.call(name, {"episode": self.episode, **args})
        if not reply["ok"]:
            raise ValueError(reply.get("message", "Observation unavailable"))
        return reply["result"]

    def rgb(self, ref):
        frame = observation(self.store, self.episode, ref)
        if (frame.get("source"), frame.get("channel"), frame.get("mime")) != (
            "robowild",
            "rgb",
            "image/png",
        ):
            raise ValueError(
                "rgb_ref must identify a RoboWild RGB PNG from this episode"
            )
        with Image.open(frame["path"]) as image:
            if image.mode != "RGB" or image.size != (frame["width"], frame["height"]):
                raise ValueError("RGB shape does not match frame metadata")
            pixels = np.asarray(image)
        return frame, pixels

    def depth(self, rgb, ref=None):
        key = tuple(rgb[k] for k in FRAME_KEYS)
        if ref is None:
            for seq, row in self.rows("observation"):
                if (
                    row.get("channel") == "depth"
                    and tuple(row.get(k) for k in FRAME_KEYS) == key
                ):
                    ref = seq
                    break
            else:
                ref = self.call("embodied_sim_depth", camera=rgb["camera"])["ref"]
        frame = observation(self.store, self.episode, ref)
        if (frame.get("source"), frame.get("channel"), frame.get("mime")) != (
            "robowild",
            "depth",
            "application/x-npy",
        ):
            raise ValueError("depth_ref must identify a RoboWild depth NPY")
        if tuple(frame.get(k) for k in FRAME_KEYS) != key:
            raise ValueError(
                "RGB and depth are from different cameras, runs or simulation frames"
            )
        for field in ("intrinsics", "position_world_m", "quaternion_world_ros_xyzw"):
            if rgb[field] != frame[field]:
                raise ValueError(f"RGB and depth metadata differ in {field}")
        depth = np.load(frame["path"], allow_pickle=False)
        if depth.shape == (frame["height"], frame["width"], 1):
            depth = depth[..., 0]
        if (
            depth.shape != (frame["height"], frame["width"])
            or depth.dtype != np.float32
        ):
            raise ValueError(
                "Expected float32 optical-axis depth with the frame's dimensions"
            )
        return ref, depth

    def state(self, frame, base, arm=None):
        wanted_arm = arm or ("right" if base == "fr_base_link" else "left")

        def matches(s):
            return (
                s.get("source") == "robowild"
                and s.get("run_id") == frame["run_id"]
                and s.get("sim_time") == frame["stamp"]
                and base in s.get("link_poses_world_m_xyzw", {})
                and (arm is None or s.get("arm") == arm)
            )

        for _, row in self.rows("state"):
            sample = row.get("sample", {})
            if matches(sample):
                return sample
        try:
            sample = self.call("embodied_state", arm=wanted_arm)
        except (ValueError, OSError):
            return None
        return sample if matches(sample) else None

    def camera(self, rgb_ref, depth_ref):
        frame, rgb = self.rgb(rgb_ref)
        depth_ref, depth = self.depth(frame, depth_ref)
        calibration = np.asarray(frame["intrinsics"], dtype=float)
        camera_pose = (
            np.asarray(frame["position_world_m"]),
            Rotation.from_quat(frame["quaternion_world_ros_xyzw"]),
        )
        provenance = {k: frame[k] for k in FRAME_KEYS}
        provenance.update(rgb_ref=rgb_ref, depth_ref=depth_ref)
        return frame, rgb, depth, calibration, camera_pose, provenance

    def base_pose(self, frame, base):
        if base not in BASES:
            raise ValueError(f"Unknown robot base frame {base!r}")
        state = self.state(frame, base)
        if state is None:
            return None
        return pose(state["link_poses_world_m_xyzw"][base])

    def backproject(self, rgb_ref, pixels, depth_ref=None, base_frame="footprint"):
        f, rgb, z, k, camera, meta = self.camera(rgb_ref, depth_ref)
        base = self.base_pose(f, base_frame)
        uv = np.asarray(pixels)
        if (
            uv.ndim != 2
            or uv.shape[1] != 2
            or uv.shape[0] == 0
            or uv.dtype.kind not in "iu"
        ):
            raise ValueError("pixels must be a nonempty list of integer [u,v] pairs")
        if (
            np.any(uv < 0)
            or np.any(uv[:, 0] >= f["width"])
            or np.any(uv[:, 1] >= f["height"])
        ):
            raise ValueError("Pixel outside the original image")
        values = z[uv[:, 1], uv[:, 0]].astype(float)
        valid = np.isfinite(values) & (values > 0)
        samples = [
            {
                "pixel_uv": p.tolist(),
                "rgb": rgb[p[1], p[0]].tolist(),
                "depth_m": None,
                "camera_xyz_m": None,
                "world_xyz_m": None,
                "base_xyz_m": None,
            }
            for p in uv
        ]
        if np.any(valid):
            camera_xyz, world = from_depth(uv[valid], values[valid], k, camera)
            relative = base[1].inv().apply(world - base[0]) if base else None
            for j, i in enumerate(np.flatnonzero(valid)):
                samples[i].update(
                    depth_m=float(values[i]),
                    camera_xyz_m=camera_xyz[j].tolist(),
                    world_xyz_m=world[j].tolist(),
                    base_xyz_m=relative[j].tolist() if base else None,
                )
        return {
            "frame": meta,
            "base_frame": base_frame,
            "base_pose_available": base is not None,
            "samples": samples,
        }

    def region(self, rgb_ref, box, depth_ref=None, base_frame="footprint"):
        f, rgb, z, k, camera, meta = self.camera(rgb_ref, depth_ref)
        x0, y0, x1, y1 = box
        if any(type(x) is not int for x in box) or not (
            0 <= x0 < x1 <= f["width"] and 0 <= y0 < y1 <= f["height"]
        ):
            raise ValueError(
                "box must be a nonempty [left,top,right,bottom) rectangle inside the source image"
            )
        base = self.base_pose(f, base_frame)
        colors = rgb[y0:y1, x0:x1].reshape(-1, 3)
        region = z[y0:y1, x0:x1]
        rows, cols = np.nonzero(np.isfinite(region) & (region > 0))

        def summary(array):
            return {
                label: fn(array, axis=0).tolist()
                for label, fn in (
                    ("min", np.min),
                    ("median", np.median),
                    ("mean", np.mean),
                    ("max", np.max),
                    ("std", np.std),
                )
            }

        result = {
            "frame": meta,
            "base_frame": base_frame,
            "base_pose_available": base is not None,
            "box_ltrb_exclusive": box,
            "pixel_count": len(colors),
            "valid_depth_count": len(rows),
            "rgb_0_255": summary(colors),
            "depth_m": None,
            "world_xyz_m": None,
            "base_xyz_m": None,
        }
        if len(rows):
            values = region[rows, cols].astype(float)
            uv = np.column_stack((cols + x0, rows + y0))
            _, world = from_depth(uv, values, k, camera)
            result.update(depth_m=summary(values), world_xyz_m=summary(world))
            if base:
                result["base_xyz_m"] = summary(base[1].inv().apply(world - base[0]))
        return result

    def project(
        self, rgb_ref, points=None, source_frame="world", tcp_arm=None, depth_ref=None
    ):
        f, _, depth, k, camera, meta = self.camera(rgb_ref, depth_ref)
        labels, world = [], []
        if points:
            xyz = np.asarray(points, dtype=float)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError(
                    "points must be a list of finite XYZ positions in metres"
                )
            if source_frame != "world":
                base = self.base_pose(f, source_frame)
                if base is None:
                    raise ValueError(
                        "No source base pose at this frame's simulation time"
                    )
                xyz = base[1].apply(xyz) + base[0]
            world.extend(xyz)
            labels.extend(["point"] * len(xyz))
        if tcp_arm:
            state = self.state(f, "footprint", arm=tcp_arm)
            if state is None:
                raise ValueError("No TCP measurement at this frame's simulation time")
            origin, rotation = pose(state["link_poses_world_m_xyzw"]["footprint"])
            world.append(
                origin + rotation.apply(state["tcp_in"]["footprint"]["position_m"])
            )
            labels.append(tcp_arm + "_tcp")
        if not world:
            raise ValueError("Supply points and/or tcp_arm")
        uv, depths = to_pixels(world, k, camera)
        out = []
        for label, xyz, p, predicted in zip(labels, world, uv, depths):
            inside = bool(
                np.isfinite(p).all()
                and 0 <= p[0] < f["width"]
                and 0 <= p[1] < f["height"]
            )
            entry = {
                "kind": label,
                "world_xyz_m": np.asarray(xyz).tolist(),
                "camera_z_m": float(predicted),
                "pixel_uv": p.tolist() if np.isfinite(p).all() else None,
                "in_image": inside,
                "sample_pixel_uv": None,
                "surface_depth_m": None,
                "camera_z_minus_surface_m": None,
            }
            if inside:
                u, v = np.floor(p + 0.5).astype(int)
                if u < f["width"] and v < f["height"]:
                    value = float(depth[v, u])
                    entry["sample_pixel_uv"] = [int(u), int(v)]
                    if np.isfinite(value) and value > 0:
                        entry.update(
                            surface_depth_m=value,
                            camera_z_minus_surface_m=float(predicted - value),
                        )
            out.append(entry)
        return {"frame": meta, "source_frame": source_frame, "projections": out}


def add_tools(catalog):
    from .robowild_pixels import render

    base = {"enum": list(BASES)}
    integer = {"type": "integer"}
    number = {"type": "number"}
    uv_list = {"type": "array", "items": array(2, integer)}
    refs = {"rgb_ref": INT, "depth_ref": INT}
    depth_help = " Depth must match the original camera, run and simulation frame."

    def add(name, description, operation, properties, required):
        schema = {
            "type": "object",
            "properties": {"episode": TEXT, **properties},
            "required": ["episode", "rgb_ref", *required],
            "additionalProperties": False,
        }

        def run(episode, **args):
            return operation(Measurements(catalog, episode), **args)

        catalog.add(name, description, schema, run)

    add(
        "sim_backproject",
        "Measure source [u,v] pixels from the top left. Returns RGB, optical depth "
        "and XYZ metres in ROS camera, world and selected robot base coordinates."
        + depth_help,
        Measurements.backproject,
        {**refs, "pixels": {**uv_list, "minItems": 1}, "base_frame": base},
        ["pixels"],
    )
    add(
        "sim_region_stats",
        "Summarize all RGB pixels and finite positive depths in source-image "
        "[left,top,right,bottom), with world and robot-base XYZ in metres."
        + depth_help,
        Measurements.region,
        {**refs, "box": array(4, integer), "base_frame": base},
        ["box"],
    )
    add(
        "sim_project",
        "Project world or robot-base XYZ metres or a measured arm TCP into the source "
        "RGB frame and compare camera Z with the observed depth." + depth_help,
        Measurements.project,
        {
            **refs,
            "points": {"type": "array", "items": array(3, number), "minItems": 1},
            "source_frame": {"enum": ["world", *BASES]},
            "tcp_arm": ARM,
        },
        [],
    )
    add(
        "sim_pixel_view",
        "Show an actual RGB crop [left,top,right,bottom) with optional integer zoom, "
        "numbered source [u,v] marks and a grid labeled in original pixels. Returns a derived PNG and "
        "the mapping to its source.",
        render,
        {
            "rgb_ref": INT,
            "box": array(4, integer),
            "zoom": {"type": "integer", "enum": [1, 2, 3, 4]},
            "grid_px": INT,
            "marks": uv_list,
        },
        [],
    )
