"""Calibrated jszx2 tabletop in MuJoCo. World coordinates are right-base metres."""

import argparse
import json
from pathlib import Path
from uuid import uuid4
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


SCENE = Path(__file__).with_name("scenes") / "jszx2_piper" / "scene.xml"


def raster_map(profile):
    w, h = profile["image_size"]
    k = np.array(profile["camera_matrix"])
    distortion = np.array(profile["distortion_coefficients"])
    if profile["distortion_model"] != "plumb_bob" and (
        profile["distortion_model"] != "inverse_brown_conrady" or np.any(distortion)
    ):
        raise ValueError("Unsupported lens model")
    pixels = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(
        "float32"
    )
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, distortion).reshape(h, w, 2)
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    # Fit the entire distorted output in a centered pinhole rendering.
    focal = float(np.min((center - 1) / np.max(np.abs(rays), axis=(0, 1))))
    return focal, (rays * focal + center).astype("float32")


class PiperScene:
    name = "piper_sim"

    def __init__(self, scene=None, *, camera_profile_scene=None):
        self.sensor_only = False
        scene = scene or SCENE
        self.model = mj.MjModel.from_xml_path(str(scene))
        self.data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("ready").id)
        mj.mj_forward(self.model, self.data)
        profile = ET.parse(camera_profile_scene or scene).find(".//text[@name='camera_profiles']")
        self.cameras = json.loads(profile.attrib["data"])
        self.maps = {role: raster_map(camera) for role, camera in self.cameras.items()}
        self.run = uuid4().hex
        self.config = {"robot": "dual PiPER", "scene": scene.parent.name, "site": "jszx2"}

    def station_config(self):
        site = Path(__file__).with_name("scenes") / "jszx2_piper"
        return json.loads((site / "station_frames.json").read_bytes())

    def state(self, arm):
        data = self.data
        base, flange, tcp = (
            data.body(arm + "_base_link"),
            data.body(arm + "_link6"),
            data.site(arm + "_tcp"),
        )
        axes = base.xmat.reshape(3, 3).T

        def relative(frame):
            return dict(
                position_m=(axes @ (frame.xpos - base.xpos)).tolist(),
                rpy_deg=Rotation.from_matrix(axes @ frame.xmat.reshape(3, 3))
                .as_euler("xyz", degrees=True)
                .tolist(),
            )

        joints = np.array([data.joint(f"{arm}_joint{i}").qpos[0] for i in range(1, 9)])
        tcp_pose = relative(tcp)
        return dict(
            source=self.name,
            valid=True,
            sim_time=data.time,
            stamp=data.time,
            feedback_stamps=dict(pose=data.time, status=data.time),
            ee_pose=relative(flange),
            tcp_pose=tcp_pose,
            pose=tcp_pose["position_m"] + tcp_pose["rpy_deg"],
            joints_rad=joints[:6].tolist(),
            width_m=float(joints[6] - joints[7]),
        )

    def submit(self, arm, kind, target):
        m, d = self.model, self.data
        steps = round(1.0 / m.opt.timestep)
        if kind == "grip":
            half_width = target["width_m"] / 2
            for i, value in ((7, half_width), (8, -half_width)):
                actuator = m.actuator(f"{arm}_joint{i}")
                d.ctrl[actuator.id] = np.clip(value, *actuator.ctrlrange)
            mj.mj_step(m, d, nstep=steps)
        elif kind == "move":
            if self.config["scene"] == "shuttle_left":
                from .piper_cartesian import move

                move(m, d, arm, target)
                return
            base, tcp = d.body(arm + "_base_link"), d.site(arm + "_tcp")
            basis = Rotation.from_matrix(base.xmat.reshape(3, 3))
            goal = base.xpos + basis.apply(target["pose"][:3])
            orient = basis * Rotation.from_euler(
                "xyz", target["pose"][3:], degrees=True
            )
            names = [f"{arm}_joint{i}" for i in range(1, 7)]
            dofs = [int(m.joint(n).dofadr[0]) for n in names]
            qpos = [int(m.joint(n).qposadr[0]) for n in names]
            actuators = [m.actuator(n).id for n in names]
            limits = m.jnt_range[[m.joint(n).id for n in names]]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            for _ in range(steps):
                current = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
                error = np.r_[goal - tcp.xpos, (orient * current.inv()).as_rotvec()]
                mj.mj_jacSite(m, d, jp, jr, tcp.id)
                jac = np.vstack((jp[:, dofs], jr[:, dofs]))
                change = jac.T @ np.linalg.solve(
                    jac @ jac.T + 0.0025 * np.eye(6), error
                )
                speed = target["speed"] / 100
                d.ctrl[actuators] = np.clip(
                    d.qpos[qpos] + np.clip(change, -speed, speed),
                    limits[:, 0],
                    limits[:, 1],
                )
                mj.mj_step(m, d)
        else:
            raise ValueError(f"Unknown motion kind {kind}")
        mj.mj_forward(m, d)

    def stop(self, arm, kind):
        for i in range(1, 7) if kind == "move" else (7, 8):
            name = f"{arm}_joint{i}"
            self.data.ctrl[self.model.actuator(name).id] = self.data.joint(name).qpos[0]

    def update_camera_scene(self, renderer, camera):
        renderer.update_scene(self.data,camera=camera)

    def rgb(self, role, depth=False):
        calibrated = role in self.cameras
        w, h = self.cameras[role]["image_size"] if calibrated else (640, 480)
        with mj.Renderer(self.model, height=h, width=w) as renderer:
            self.update_camera_scene(renderer,role)
            if calibrated:
                return self.render_sensor_frame(renderer, role, depth)
            if depth:
                renderer.enable_depth_rendering()
            return renderer.render()

    def render_sensor_frame(self, renderer, role, depth=False):
        """Render the prepared scene with the calibrated sensor optics."""
        focal, pixel_map = self.maps[role]
        height = self.cameras[role]["image_size"][1]
        for eye in renderer.scene.camera:
            half = eye.frustum_near * height / (2 * focal)
            eye.frustum_top, eye.frustum_bottom = half, -half
            eye.frustum_center = eye.frustum_width = 0
        if depth:
            renderer.enable_depth_rendering()
        try:
            image = renderer.render()
        finally:
            if depth:
                renderer.disable_depth_rendering()
        return cv2.remap(image, pixel_map, None, cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR)

    def capture_rgbd(self, camera):
        # The station advertises D435 wrist cameras; its calibrated overhead is RGB.
        if camera == "top":
            return None
        # Simulation is stepped only by action calls in this same execution context.
        return (*self.capture(camera, "rgb"), self.rgb(camera, depth=True))

    def capture(self, camera, channel):
        if channel != "rgb":
            raise ValueError("This scene supplies calibrated RGB")
        profile = self.cameras[camera]
        frame = self.rgb(camera)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Could not encode rendered frame")
        w, h = profile["image_size"]
        extra = {}
        if not self.sensor_only:
            optical = self.data.camera(camera)
            transform = np.eye(4)
            transform[:3, :3] = optical.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
            transform[:3, 3] = optical.xpos
            extra["T_right_base_from_optical"] = transform.tolist()
        stamp = self.data.time
        return (
            encoded.tobytes(),
            "image/png",
            stamp,
            dict(
                available=True,
                width=w,
                height=h,
                serial=profile["serial"],
                calibration=profile,
                clock="MuJoCo simulation",
                sensor_clock_domain="mujoco/" + self.run,
                sensor_time_s=stamp,
                sim_time=stamp,
                capture_id=uuid4().hex,
                lossless=True,
                resized=False,
                **extra,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render",
        type=Path,
        metavar="DIRECTORY",
        help="export overview and three calibrated PNGs",
    )
    args = parser.parse_args()
    scene = PiperScene()
    if args.render:
        args.render.mkdir(parents=True, exist_ok=True)
        for role in ("overview", *scene.cameras):
            ok, png = cv2.imencode(
                ".png", cv2.cvtColor(scene.rgb(role), cv2.COLOR_RGB2BGR)
            )
            if not ok:
                raise RuntimeError(f"Failed to encode {role}")
            (args.render / (role + ".png")).write_bytes(png.tobytes())
    else:
        import mujoco.viewer

        mujoco.viewer.launch(scene.model, scene.data)


if __name__ == "__main__":
    main()
