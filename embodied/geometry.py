"""Source adaptation; see licenses/Piper-Craft.txt."""

import cv2
import numpy as np


class RayMismatch(ValueError):
    """Rejected source correspondences with measurable residuals on the original image grids."""

    def __init__(self, diagnostics):
        super().__init__("source pixels disagree with the calibrated epipolar geometry")
        self.diagnostics = diagnostics


def calibration_for_frame(calibrations, camera, frame):
    calibration = calibrations.get(camera)
    if (
        calibration
        and frame["serial"] == calibration["serial"]
        and [frame.get("width"), frame.get("height")] == calibration["image_size"]
    ):
        return calibration
    return None


def optical_ray(calibration, pixel):
    pixel = np.asarray(pixel, dtype=float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise ValueError("expected two finite source pixel coordinates")
    if np.any(pixel < 0) or np.any(pixel >= calibration["image_size"]):
        raise ValueError("pixel is outside the original image")
    matrix = np.array(calibration["camera_matrix"], dtype=float)
    distortion = np.array(calibration["distortion_coefficients"], dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
        or distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("invalid RGB camera intrinsics")
    if calibration["distortion_model"] != "plumb_bob":
        # D435 uses inverse Brown-Conrady. The imported factory profiles have zero coefficients.
        if calibration["distortion_model"] != "inverse_brown_conrady" or np.any(
            distortion
        ):
            raise ValueError("unsupported RGB distortion model")
    normalized = cv2.undistortPoints(
        pixel.reshape(1, 1, 2), matrix, distortion
    ).reshape(2)
    ray = np.r_[normalized, 1.0]
    return ray / np.linalg.norm(ray)


def base_from_top_optical(top):
    """Invert the base-to-optical transform stored by solvePnP."""
    rotation = cv2.Rodrigues(np.asarray(top["rvec"], dtype=float).reshape(3))[0].T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ np.asarray(top["tvec_m"], dtype=float).reshape(3)
    if not np.isfinite(transform).all():
        raise ValueError("invalid top camera extrinsics")
    return transform


def pixel_geometry(calibration, pixel):
    """Return an optical ray and, for the top camera, a right-base table estimate."""
    pixel = np.asarray(pixel, dtype=float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise ValueError("expected two finite source pixel coordinates")
    result = {"pixel": pixel.tolist(), "status": "calibration_unavailable"}
    if calibration is None:
        return result
    ray = optical_ray(calibration, pixel)
    result.update(status="ray_only", ray_optical=ray.tolist())
    hand_eye = calibration.get("historical_hand_eye")
    if hand_eye:
        transform = np.asarray(hand_eye["T_sdk_ee_from_optical"], dtype=float)
        result["historical_sdk_ee_ray"] = {
            "arm": hand_eye["arm"],
            "origin_m": transform[:3, 3].tolist(),
            "direction": (transform[:3, :3] @ ray).tolist(),
        }
    top = calibration.get("right_base_projection")
    if top is None:
        return result
    transform = base_from_top_optical(top)
    origin, direction = transform[:3, 3], transform[:3, :3] @ ray
    if abs(direction[2]) < 1e-9:
        return result
    distance = (top["table_height_m"] - origin[2]) / direction[2]
    if distance > 0:
        result.update(
            status="table_point_estimated",
            point_right_base_m=(origin + distance * direction).tolist(),
        )
    return result


def project_top_pixel(frame, pixel, assumed_z_mm):
    """Intersect the calibrated source ray with explicitly hypothetical height planes."""
    calibration = calibration_for_frame({"top": frame.get("calibration")}, "top", frame)
    top = (calibration or {}).get("right_base_projection")
    if (
        not top
        or not top.get("arm_interface")
        or top.get("frame", "right_base") != "right_base"
        or frame.get("available") is not True
        or frame.get("lossless") is not True
        or frame.get("resized") is not False
    ):
        raise ValueError(
            "top frame needs its original grid and registered right-base calibration"
        )
    if not 1 <= len(assumed_z_mm) <= 4 or any(
        type(z) not in (int, float) or not np.isfinite(z) for z in assumed_z_mm
    ):
        raise ValueError(
            "supply one to four finite right-base Z assumptions in millimetres"
        )
    transform = base_from_top_optical(top)
    origin = transform[:3, 3] * 1000
    direction = transform[:3, :3] @ optical_ray(calibration, pixel)
    if abs(direction[2]) < 1e-9:
        raise ValueError("source ray is parallel to the height planes")
    points = []
    for z in assumed_z_mm:
        depth = (z - origin[2]) / direction[2]
        if depth <= 0:
            raise ValueError("a height plane intersects the ray behind the camera")
        points.append(
            dict(
                assumed_z_mm=z,
                position_mm=(origin + depth * direction).round(3).tolist(),
            )
        )
    return dict(
        status="projected_at_assumed_height",
        frame="right_base",
        projections=points,
        source=dict(
            camera="top",
            pixel=pixel,
            serial=frame["serial"],
            sequence=frame["sequence"],
            source_time=frame["stamp"],
            calibration=top.get("source"),
        ),
        scope="height supplied by the caller; directional planning only, contact and clearance unknown",
    )


def triangulate_right_base(metadata, right_arm, top_pixel, right_wrist_pixel):
    """Intersect rays for one stationary SDK/camera observation in the right arm base."""
    from .frames import pose

    names = ("top", "right_wrist")
    frames = [metadata[name] for name in names]
    cameras = [frame.get("calibration") for frame in frames]
    for frame, camera in zip(frames, cameras):
        if (
            not camera
            or not frame.get("available")
            or frame.get("lossless") is not True
            or frame.get("resized") is not False
            or camera.get("serial") != frame.get("serial")
            or camera.get("image_size") != [frame.get("width"), frame.get("height")]
        ):
            raise ValueError(
                "captured camera calibration must match the original source identity and grid"
            )
    top = cameras[0].get("right_base_projection", {})
    wrist = cameras[1].get("historical_hand_eye", {})
    if not top.get("arm_interface") or wrist.get("arm") != "right":
        raise ValueError(
            "top and right wrist require registered right-base and right-hand-eye calibration"
        )
    controller = right_arm.get("controller", {})
    if (
        right_arm.get("feedback_coherent") is not True
        or controller.get("motion_status") != 0
        or controller.get("err_code") != 0
        or controller.get("arm_status") != 0
    ):
        raise ValueError(
            "this observation needs stationary, coherent, healthy right-arm SDK feedback"
        )
    stamps = right_arm.get("feedback_stamps", {})
    stamp = stamps.get("pose")
    times = [frame.get("stamp") for frame in frames] + [stamp, stamps.get("status")]
    if any(type(t) not in (float, int) or not np.isfinite(t) or t <= 0 for t in times):
        raise ValueError("missing camera or pose source time")
    span = max(times) - min(times)
    if span > 0.15:
        raise ValueError(
            f"camera/SDK sample span {span:.3f}s exceeds 0.15s for triangulation"
        )

    base_from_top = base_from_top_optical(top)
    ee_pose = right_arm.get("ee_pose", {})
    if any(np.shape(ee_pose.get(key)) != (3,) for key in ("position_m", "rpy_deg")):
        raise ValueError(
            "captured right SDK pose must contain position and orientation"
        )
    hand_eye = np.asarray(wrist["T_sdk_ee_from_optical"], dtype=float)
    if hand_eye.shape != (4, 4):
        raise ValueError("right-hand-eye calibration must be a 4x4 transform")
    base_from_wrist = pose(right_arm) @ hand_eye
    transforms = (base_from_top, base_from_wrist)
    pixels = (top_pixel, right_wrist_pixel)
    for transform in transforms:
        rotation = transform[:3, :3]
        if (
            not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
        ):
            raise ValueError("invalid optical-to-base rigid transform")
    rays = [
        t[:3, :3] @ optical_ray(c, p) for t, c, p in zip(transforms, cameras, pixels)
    ]
    origins = [t[:3, 3] for t in transforms]
    angle = float(np.degrees(np.arccos(np.clip(rays[0] @ rays[1], -1.0, 1.0))))
    if min(angle, 180 - angle) < 5:
        raise ValueError(f"degenerate triangulation, ray angle {angle:.2f} degrees")
    depths = np.linalg.lstsq(
        np.column_stack((rays[0], -rays[1])), origins[1] - origins[0], rcond=None
    )[0]
    if min(depths) <= 0:
        raise ValueError("matched rays put the feature behind a camera")
    closest = [o + d * r for o, d, r in zip(origins, depths, rays)]
    point = np.mean(closest, axis=0)
    gap = float(np.linalg.norm(closest[0] - closest[1]))
    reprojection = {}
    for name, t, camera, original in zip(names, transforms, cameras, pixels):
        optical = t[:3, :3].T @ (point - t[:3, 3])
        if optical[2] <= 0:
            raise ValueError("triangulated point has nonpositive image depth")
        projected, _ = cv2.projectPoints(
            optical.reshape(1, 3),
            np.zeros(3),
            np.zeros(3),
            np.asarray(camera["camera_matrix"], dtype=float),
            np.asarray(camera["distortion_coefficients"], dtype=float),
        )
        uv = projected.reshape(2)
        reprojection[name] = dict(
            pixel=uv.tolist(), error_px=float(np.linalg.norm(uv - original))
        )
    gap_limit_m, pixel_limit = 0.025, 10.0
    failed = ["ray_separation_mm"] if gap > gap_limit_m else []
    failed.extend(
        name + ".reprojection_error_px"
        for name in names
        if reprojection[name]["error_px"] > pixel_limit
    )
    if failed:
        raise RayMismatch(
            dict(
                pixel_coordinates="Original RGB grid before undistortion: [u,v] in px, origin top-left, +u right, +v down.",
                views={
                    name: dict(
                        width_px=frame["width"],
                        height_px=frame["height"],
                        source_time=frame["stamp"],
                        reprojection_error_px=reprojection[name]["error_px"],
                    )
                    for name, frame in zip(names, frames)
                },
                ray_separation_mm=gap * 1000,
                limits=dict(
                    ray_separation_mm=gap_limit_m * 1000,
                    reprojection_error_px=pixel_limit,
                ),
                failed_checks=failed,
                usable_3d_point=False,
                usable_for_motion=False,
            )
        )
    return dict(
        status="estimated",
        frame="right_base",
        point_m=point.tolist(),
        ray_separation_m=gap,
        ray_angle_deg=angle,
        reprojection=reprojection,
        source_time_span_s=span,
        pose_source_time=stamp,
        sources={
            name: dict(
                pixel=list(pixel),
                serial=frame["serial"],
                sequence=frame["sequence"],
                source_time=frame["stamp"],
            )
            for name, pixel, frame in zip(names, pixels, frames)
        },
        calibration=dict(
            top_source=top.get("source"),
            top_table_fit_rms_mm=top.get("leave_one_out_rms_mm"),
            wrist_source=wrist.get("source"),
            wrist_translation_spread_mm=wrist.get("translation_spread_mm_mean"),
            wrist_rotation_spread_deg=wrist.get("rotation_spread_deg_mean"),
        ),
        scope="point estimate for corresponding static feature; no contact, clearance, or grip verification",
    )
