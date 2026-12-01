"""Estimate approach candidates from a SAM2 mask and calibrated depth frames."""

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from .digest import file_digest


ARMS = ("left", "right")
PADDING_M = 0.01


def positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return value


def bundle_file(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("input must be a file inside the depth bundle")
    return path


def rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("expected a proper 4x4 rigid transform in metres")
    return matrix


def transform_points(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def load_array(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() not in (".png", ".tif", ".tiff"):
        raise ValueError("mask and depth arrays must be NPY, PNG or TIFF")
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError(f"cannot decode image {path.name}")
    return array


@dataclass(frozen=True)
class Camera:
    camera_id: str
    serial: str
    stamp: float
    shape: tuple
    matrix: np.ndarray
    coefficients: np.ndarray
    fisheye: bool
    reference_from_optical: np.ndarray

    @classmethod
    def from_frame(cls, row):
        calibration = row["calibration"]
        camera_id, serial = row["camera_id"], row["serial"]
        if (
            not isinstance(camera_id, str)
            or not camera_id
            or not isinstance(serial, str)
            or not serial
            or serial != calibration["serial"]
        ):
            raise ValueError("camera and source serial must match the calibration")
        size = calibration["image_size"]
        if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("image_size must be [width, height]")
        matrix = np.asarray(calibration["camera_matrix"], dtype=float)
        coefficients = np.asarray(calibration["distortion_coefficients"], dtype=float)
        model = calibration["distortion_model"]
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or abs(matrix[0, 1]) > 1e-9
            or abs(matrix[1, 0]) > 1e-9
            or coefficients.ndim != 1
            or not np.isfinite(coefficients).all()
        ):
            raise ValueError("invalid camera intrinsics")
        if model == "none" or (
            model == "inverse_brown_conrady" and not np.any(coefficients)
        ):
            if np.any(coefficients):
                raise ValueError("rectified intrinsics require zero distortion")
            coefficients = np.zeros(5)
        elif model == "equidistant":
            if coefficients.size != 4:
                raise ValueError(
                    "equidistant intrinsics require four distortion coefficients"
                )
        elif model not in (
            "plumb_bob",
            "rational_polynomial",
        ) or coefficients.size not in (4, 5, 8, 12, 14):
            raise ValueError(
                "unsupported distortion model; supply calibrated rectified frames"
            )
        return cls(
            camera_id,
            serial,
            positive(row["stamp"], "source timestamp"),
            tuple(reversed(size)),
            matrix,
            coefficients,
            model == "equidistant",
            rigid_transform(row["T_reference_from_optical"]),
        )

    def deproject(self, u, v, depth, kind):
        pixels = np.column_stack((u, v)).astype(np.float64).reshape(-1, 1, 2)
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        rays = np.column_stack(
            (
                undistort(pixels, self.matrix, self.coefficients).reshape(-1, 2),
                np.ones(depth.size),
            )
        )
        if kind == "range":
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays * depth[:, None]

    def project(self, points):
        project = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
        pixels, _ = project(
            points.reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            self.matrix,
            self.coefficients,
        )
        return pixels.reshape(-1, 2)


def points_in_mask(depth, depth_camera, rgb_camera, mask, scale, kind):
    if depth.shape != depth_camera.shape or depth.dtype.kind not in "uif":
        raise ValueError(
            "depth array must be numeric and match its original optical grid"
        )
    if kind not in ("axis_z", "range"):
        raise ValueError("depth_kind must be axis_z or range")
    depth_m = depth.astype(np.float64) * scale
    v, u = np.nonzero(np.isfinite(depth_m) & (depth_m > 0))
    if not v.size:
        return np.empty((0, 3))
    points = depth_camera.deproject(u, v, depth_m[v, u], kind)
    rgb_from_reference = np.linalg.inv(rgb_camera.reference_from_optical)
    points = transform_points(
        rgb_from_reference @ depth_camera.reference_from_optical, points
    )
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    if not points.size:
        return points
    pixels = np.rint(rgb_camera.project(points))
    height, width = rgb_camera.shape
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    u, v = pixels[inside].astype(int).T
    selected = mask[v, u]
    points, ids = points[inside][selected], (v * width + u)[selected]
    if not ids.size:
        return points
    # Keep only the frontmost depth sample in each mask pixel, even across differing sensor grids.
    order = np.lexsort((points[:, 2], ids))
    _, first = np.unique(ids[order], return_index=True)
    points = points[order[first]]
    z = points[:, 2]
    median = np.median(z)
    radius = max(0.03, 4 * 1.4826 * np.median(np.abs(z - median)))
    return transform_points(
        rgb_camera.reference_from_optical, points[np.abs(z - median) <= radius]
    )


def frame_bounds(clouds, transform):
    intervals = np.array(
        [
            np.quantile(transform_points(transform, cloud), [0.02, 0.98], axis=0)
            for cloud in clouds
        ]
    )
    return np.stack((intervals[:, 0].min(axis=0), intervals[:, 1].max(axis=0)))


def interval_mm(bounds):
    return {
        "min_mm": (bounds[0] * 1000).round(3).tolist(),
        "max_mm": (bounds[1] * 1000).round(3).tolist(),
    }


def approach(bounds, tcp):
    position = np.asarray(tcp["position_m"], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError(
            "TCP position_m must contain three finite numbers in its arm base"
        )
    stamp = positive(tcp["source_time"], "TCP source_time")
    point = np.clip(position, *bounds)
    delta = (point - position) * 1000
    distance = float(np.linalg.norm(delta))
    return {
        "tcp_mm": (position * 1000).round(3).tolist(),
        "tcp_source_time": stamp,
        "nearest_point_mm": (point * 1000).round(3).tolist(),
        "distance_mm": round(distance, 3),
        "controller_reachability": "unverified",
    }


def estimate(manifest, root, *, tcp=None):
    """Fuse visible points in a shared reference and report independent arm-base intervals."""
    root = Path(root).resolve()
    rgb = manifest["rgb"]
    anchor = Camera.from_frame(rgb)
    rgb_path = bundle_file(root, rgb["path"])
    rgb_digest = file_digest(rgb_path)
    source = rgb["mask"]
    mask_path = bundle_file(root, source["path"])
    if source.get("source") != "sam2" or source.get("rgb_sha256") != rgb_digest:
        raise ValueError("SAM2 mask must cite the SHA-256 of this original RGB frame")
    mask_digest = file_digest(mask_path)
    if source.get("mask_sha256") != mask_digest:
        raise ValueError("SAM2 mask hash does not match the bundle")
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    raw_mask = load_array(mask_path)
    if (
        image is None
        or image.shape[:2] != anchor.shape
        or raw_mask.shape != anchor.shape
        or not np.isin(raw_mask, (False, True, 255)).all()
        or not raw_mask.any()
    ):
        raise ValueError(
            "original RGB and nonempty binary SAM2 mask must match the calibrated grid"
        )
    mask = raw_mask.astype(bool)
    transforms = {
        arm: rigid_transform(manifest["T_base_from_reference"][arm]) for arm in ARMS
    }
    tcp = manifest["tcp"] if tcp is None else tcp
    max_offset = manifest.get("max_time_offset_s")
    records, clouds_by_camera, depth_intervals, frame_keys = [], {}, [], set()
    for row in manifest["depth_frames"]:
        camera = Camera.from_frame(row)
        key = (camera.serial, camera.stamp)
        path = bundle_file(root, row["path"])
        frame = {
            "camera_id": camera.camera_id,
            "serial": camera.serial,
            "source_time": camera.stamp,
            "path": row["path"],
            "points": 0,
        }
        records.append(frame)
        if key in frame_keys or (
            max_offset is not None and abs(camera.stamp - anchor.stamp) > max_offset
        ):
            frame["status"] = (
                "duplicate" if key in frame_keys else "outside_capture_window"
            )
            continue
        frame_keys.add(key)
        points = points_in_mask(
            load_array(path),
            camera,
            anchor,
            mask,
            positive(row["depth_scale_m"], "depth_scale_m"),
            row["depth_kind"],
        )
        frame["points"] = len(points)
        if len(points) < 3:
            frame["status"] = "insufficient_mask_depth"
            continue
        frame["status"] = "used"
        clouds_by_camera.setdefault(camera.serial, []).append(points)
        depth = transform_points(np.linalg.inv(anchor.reference_from_optical), points)[
            :, 2
        ]
        depth_intervals.append(np.quantile(depth, [0.02, 0.98]))
    result = {
        "rgb": {
            "camera_id": anchor.camera_id,
            "serial": anchor.serial,
            "source_time": anchor.stamp,
            "sha256": rgb_digest,
            "sam2_mask_sha256": mask_digest,
            "mask_pixels": int(mask.sum()),
        },
        "padding_mm_per_axis": 10,
        "depth_frames": records,
        "max_time_offset_s": max_offset,
        "cameras": {},
        "arms": {},
    }
    if not depth_intervals:
        return {**result, "status": "no_depth_support"}
    conflict = (
        max(lo for lo, _ in depth_intervals) - min(hi for _, hi in depth_intervals)
        > 0.03
    )
    result["status"] = (
        "depth_disagreement"
        if conflict
        else "single_frame"
        if len(depth_intervals) == 1
        else "estimated"
    )
    for serial, clouds in clouds_by_camera.items():
        result["cameras"][serial] = {
            arm: interval_mm(frame_bounds(clouds, transform))
            for arm, transform in transforms.items()
        }
    if conflict:
        return result
    clouds = [cloud for group in clouds_by_camera.values() for cloud in group]
    for arm, transform in transforms.items():
        raw = frame_bounds(clouds, transform)
        expanded = raw + np.array([[-PADDING_M], [PADDING_M]])
        result["arms"][arm] = {
            "frame": f"{arm}_arm_base",
            "visible_interval": interval_mm(raw),
            "expanded_interval": interval_mm(expanded),
            "approach": approach(expanded, tcp[arm]),
        }
    return result
