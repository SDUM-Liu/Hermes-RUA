"""Fit one physical landmark using registered color pixels and optional optical Z."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .depth import rigid_transform
from .frames import pose
from .geometry import base_from_top_optical, calibration_for_frame, optical_ray


def camera_pose(role, cal, sample, config):
    if role == "top":
        return base_from_top_optical(cal["right_base_projection"])
    from .physical_waypoints import station_frames

    arm = role.split("_")[0]
    state = sample.get("states", {}).get(arm) or (
        sample["right_state"] if arm == "right" else None
    )
    hand_eye = cal["historical_hand_eye"]
    if not state or hand_eye["arm"] != arm:
        raise ValueError("missing matching wrist pose or calibration")
    local_from_world, _ = station_frames(config, arm)
    return (
        np.linalg.inv(local_from_world)
        @ pose(state)
        @ rigid_transform(hand_eye["T_sdk_ee_from_optical"])
    )


def registered_z(frame, pixel):
    meta = frame.get("aligned_depth")
    if not meta:
        return None
    digest = meta["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid depth digest")
    path = Path(frame["path"]).parent / digest
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("depth digest mismatch")
    import io

    depth = np.load(io.BytesIO(raw), allow_pickle=False)
    if (
        meta["kind"] != "axis_z_m"
        or meta["stamp"] != frame["stamp"]
        or depth.shape != (frame["height"], frame["width"])
    ):
        raise ValueError(
            "depth and RGB must share the calibrated pixel grid and acquisition time"
        )
    x, y = np.floor(np.asarray(pixel) + 0.5).astype(int)
    z = float(depth[min(y, depth.shape[0] - 1), min(x, depth.shape[1] - 1)])
    return z if np.isfinite(z) and z > 0 else None


def fit(readings):
    # Each input carries a camera-to-reference transform, normalized ray, original
    # pixel and optional optical-axis depth. Initialize by linear ray intersection.
    matrices, targets = [], []
    for obs in readings:
        t, ray = obs["transform"], obs["ray"]
        world_ray = t[:3, :3] @ ray
        perpendicular = np.eye(3) - np.outer(world_ray, world_ray)
        matrices.append(perpendicular)
        targets.append(perpendicular @ t[:3, 3])
        if obs["z"] is not None:
            axis = t[:3, 2]
            matrices.append(axis[None, :])
            targets.append([obs["z"] + axis @ t[:3, 3]])
    if all(obs["z"] is None for obs in readings):
        centers = np.array([obs["transform"][:3, 3] for obs in readings])
        if np.max(np.linalg.norm(centers - centers[0], axis=1)) < 1e-10:
            raise ValueError("a metric depth or a camera translation is required")
    initial, _, rank, singular = np.linalg.lstsq(
        np.vstack(matrices), np.concatenate(targets), rcond=None
    )
    if rank < 3:
        raise ValueError("a metric depth or distinct viewing rays are required")

    def residuals(point, report=False):
        residual, diagnostics = [], []
        for obs in readings:
            t, cal = obs["transform"], obs["calibration"]
            local = t[:3, :3].T @ (point - t[:3, 3])
            pixel = cv2.projectPoints(
                local.reshape(1, 3),
                np.zeros(3),
                np.zeros(3),
                np.asarray(cal["camera_matrix"], float),
                np.asarray(cal["distortion_coefficients"], float),
            )[0].ravel()
            error = pixel - obs["pixel"]
            residual.extend(error / obs["pixel_sigma"])
            dz = None
            if obs["z"] is not None:
                dz = float(local[2] - obs["z"])
                residual.append(dz / obs["depth_sigma"])
            if report:
                if local[2] <= 0:
                    raise ValueError("estimated point behind a contributing camera")
                diagnostics.append(
                    dict(
                        sample=obs["sample"],
                        camera=obs["camera"],
                        stamp=obs["stamp"],
                        clock=obs.get("clock"),
                        wrist_pose_stamp=obs.get("pose_stamp"),
                        reprojection_px=float(np.linalg.norm(error)),
                        depth_m=obs["z"],
                        depth_residual_m=dz,
                    )
                )
        return diagnostics if report else residual

    result = least_squares(residuals, initial, loss="soft_l1")
    if not result.success:
        raise ValueError(result.message)
    return dict(
        point_m=result.x.tolist(),
        frame="right_base",
        status="estimated",
        linear_condition=float(singular[0] / singular[-1]),
        observations=residuals(result.x, True),
    )


def reading(frame, role, item, sample, current, config, history_frame):
    cal = calibration_for_frame({role: frame.get("calibration")}, role, frame)
    if (
        not cal
        or frame.get("camera") != role
        or not frame.get("lossless")
        or frame.get("resized") is not False
    ):
        raise ValueError("measurement requires original calibrated camera pixels")
    uv = item["pixel"]
    ray = optical_ray(cal, uv)
    transform = camera_pose(role, cal, sample, config)
    if history_frame == "held_tcp":
        transform = (
            np.asarray(current["tcp"]) @ np.linalg.inv(sample["tcp"]) @ transform
        )
    z = registered_z(frame, uv) if item.get("use_depth", True) else None
    arm = role.split("_")[0]
    state = sample.get("states", {}).get(arm, {}) if role != "top" else {}
    return dict(
        clock=frame.get("clock"),
        pose_stamp=state.get("feedback_stamps", {}).get("pose"),
        transform=transform,
        ray=ray,
        pixel=np.asarray(uv),
        z=z,
        calibration=cal,
        sample=item["sample"],
        camera=role,
        stamp=frame["stamp"],
        pixel_sigma=item.get("pixel_sigma", 1.0),
        depth_sigma=item.get("depth_sigma_m", 0.005),
    )
