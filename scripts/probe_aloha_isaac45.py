"""Measure the RoboWild ALOHA articulation and its cameras in Isaac Sim 4.5."""

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path


# Camera offsets from the pinned RoboWild aloha.py, in Isaac Lab 2 WXYZ order.
# The camera looks along its local -Z with local +Y up (OpenGL).
CAMERAS = {
    "mid": ("mid_camera_link", "mid_cam", (.015, 0, 0), (.5, .5, -.5, -.5)),
    "left_wrist": ("fl_camera_link", "wrist_cam", (0, 0, .015), (0, 0, 1, 0)),
    "right_wrist": ("fr_camera_link", "wrist_cam", (0, 0, .015), (0, 0, 1, 0)),
}


def load_robot_cfg(robot_source, asset, sim):
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    spec = importlib.util.spec_from_file_location("robowild_virtual_base", robot_source / "virtual_base.py")
    virtual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(virtual)
    # The rest of this module imports the Isaac Lab 3 action/observation stack.
    # Compile only the original spawn factory and robot configuration for Lab 2.
    path = robot_source / "aloha.py"
    selected = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_spawn_aloha":
            selected.append(node)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ALOHA_CFG" for t in node.targets):
            selected.append(node)
    if len(selected) != 2:
        raise ValueError(f"Expected _spawn_aloha and ALOHA_CFG in {path}")
    namespace = dict(
        sim_utils=sim, ArticulationCfg=ArticulationCfg, ImplicitActuatorCfg=ImplicitActuatorCfg,
        virtual_base_actuators=virtual.virtual_base_actuators, define_virtual_base=virtual.define_virtual_base,
        ROOT_POSE_JOINTS=virtual.ROOT_POSE_JOINTS, ALOHA_USD_PATH=str(asset),
    )
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ALOHA_CFG"].replace(prim_path="/World/Robot")


def camera_to_world(robot, name):
    """Camera-to-world from the current PhysX link frame and the fixed lens mount."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    body, _, offset, mount = CAMERAS[name]
    idx = robot.body_names.index(body)
    state = robot.data.body_link_state_w[0, idx, :7].detach().cpu().numpy()
    link_rotation = Rotation.from_quat(state[[4, 5, 6, 3]])
    mount_rotation = Rotation.from_quat([*mount[1:], mount[0]])
    matrix = np.eye(4)
    matrix[:3, :3] = (link_rotation * mount_rotation).as_matrix()
    matrix[:3, 3] = state[:3] + link_rotation.apply(offset)
    return matrix


def add_calibration_targets(sim, robot):
    """Anchor three colored targets in the cameras' initial fields of view."""
    targets = {}
    offsets = ((.08, .055, -.83), (-.095, .055, -.64), (.095, .055, -.74))
    for channel, (name, offset) in enumerate(zip(CAMERAS, offsets)):
        world = camera_to_world(robot, name)
        center = world[:3, :3] @ offset + world[:3, 3]
        color = tuple(1.0 if i == channel else .005 for i in range(3))
        material = sim.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color, roughness=1.0)
        marker = sim.SphereCfg(radius=.035, visual_material=material)
        marker.func(f"/World/Marker_{name}", marker, translation=tuple(center))
        targets[name] = {"center_world_m": center.tolist(), "channel": channel, "radius_m": .035}
    return targets


def measure_target(image, intrinsics, world, target):
    """Report observed marker centroid and its independent optical projection."""
    import numpy as np

    point = world[:3, :3].T @ (target["center_world_m"] - world[:3, 3])
    depth = -float(point[2])
    result = {"predicted_depth_m": depth}
    if depth <= 0:
        return result
    pixel = intrinsics @ [point[0] / depth, -point[1] / depth, 1.]
    u, v = pixel[:2]
    result["predicted_pixel_uv"] = [float(u), float(v)]
    # The window includes the expected silhouette and a margin for imperfect calibration.
    radius = int(np.ceil(intrinsics[0, 0] * target["radius_m"] / depth)) + 30
    x0, x1 = max(0, int(u) - radius), min(image.shape[1], int(u) + radius + 1)
    y0, y1 = max(0, int(v) - radius), min(image.shape[0], int(v) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return result
    patch = image[y0:y1, x0:x1].astype(np.int16)
    channel = target["channel"]
    others = np.delete(patch, channel, axis=-1).max(axis=-1)
    rows, cols = np.nonzero(patch[..., channel] - others > 55)
    result["matched_color_pixels"] = int(len(rows))
    if len(rows):
        centroid = np.array([x0 + cols.mean(), y0 + rows.mean()])
        result["observed_centroid_uv"] = centroid.tolist()
        result["centroid_residual_px"] = float(np.linalg.norm(centroid - pixel[:2]))
    return result


def run(args, report, save_report):
    import numpy as np
    import torch
    import isaaclab.sim as sim
    from isaaclab.assets import Articulation
    from isaaclab.sensors import Camera, CameraCfg
    from PIL import Image

    robot_source = args.robowild / "source/robowild/robowild/robots"
    asset = args.assets / "robots/aloha/aloha.usd"
    report["robot_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    dt = 1 / 240
    ctx = sim.SimulationContext(sim.SimulationCfg(dt=dt, render_interval=48, device="cuda:0"))
    robot = Articulation(load_robot_cfg(robot_source, asset, sim))
    light = sim.DomeLightCfg(intensity=1800.0, color=(1., .98, .96))
    light.func("/World/Light", light)
    floor_colors = ((.35, .41, .44), (.51, .60, .62), (.72, .58, .40))
    for i in range(-2, 3):
        for j in range(-2, 3):
            tile = sim.CuboidCfg(size=(.748, .748, .04), visual_material=sim.PreviewSurfaceCfg(
                diffuse_color=floor_colors[(i + 2*j) % len(floor_colors)]))
            tile.func(f"/World/Floor_{i+2}_{j+2}", tile, translation=(i*.75, j*.75, -.035))

    def make_camera(path, offset, rotation, outputs):
        optics = sim.PinholeCameraCfg(focal_length=10., focus_distance=400., horizontal_aperture=6400/455,
                                      vertical_aperture=4800/455, clipping_range=(.01, 5.))
        return Camera(CameraCfg(prim_path=path, width=640, height=480, data_types=outputs, spawn=optics,
                                offset=CameraCfg.OffsetCfg(pos=offset, rot=rotation, convention="opengl")))

    cameras = {
        name: make_camera(f"/World/Robot/{body}/{leaf}", offset, rot, ["rgb", "distance_to_image_plane"])
        for name, (body, leaf, offset, rot) in CAMERAS.items()
    }
    overview = make_camera("/World/Overview", (1.7, 1.6, 1.6), (1., 0, 0, 0), ["rgb"])
    ctx.reset()
    overview.set_world_poses_from_view(torch.tensor([[1.9, 1.65, 1.55]], device=ctx.device),
                                       torch.tensor([[0., 0., .55]], device=ctx.device))
    names = list(robot.joint_names)
    report["dof_names"] = names
    targets = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(targets, torch.zeros_like(targets))

    def capture(label, name, camera):
        camera.update(1., force_recompute=True)
        rgb = camera.data.output["rgb"][0].cpu().numpy()
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{name}: unexpected RGB shape or type {rgb.shape}, {rgb.dtype}")
        path = args.output / f"{label}_{name}.png"
        Image.fromarray(rgb).save(path)
        result = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      rgb_std=float(rgb.std()), pixel_min=int(rgb.min()), pixel_max=int(rgb.max()))
        if name in CAMERAS:
            depth = camera.data.output["distance_to_image_plane"][0].cpu().numpy().squeeze()
            valid = depth[np.isfinite(depth) & (depth > 0) & (depth <= 5.)]
            depth_file = args.output / f"{label}_{name}_depth.npy"
            np.save(depth_file, depth, allow_pickle=False)
            world = camera_to_world(robot, name)
            intrinsics = camera.data.intrinsic_matrices[0].cpu().numpy()
            result.update(depth_file=depth_file.name, depth_valid_pixels=int(valid.size),
                          depth_p10_p50_p90_m=np.quantile(valid, [.1, .5, .9]).tolist() if valid.size else [],
                          camera_to_world_opengl_column_matrix=world.tolist(), intrinsic_matrix=intrinsics.tolist(),
                          marker=measure_target(rgb, intrinsics, world, report["markers"][name]))
        return result

    phases = {"rest": {}, "left": {"fl_joint1": .18, "fl_joint7": .012, "fl_joint8": -.012},
              "right": {"fr_joint1": -.16, "fr_joint7": .024, "fr_joint8": -.024}}
    for label, updates in phases.items():
        for name, value in updates.items():
            targets[0, names.index(name)] = value
        robot.set_joint_position_target(targets)
        for _ in range(192):
            robot.write_data_to_sim()
            ctx.step(render=False)
            robot.update(dt)
        if label == "rest":
            report["markers"] = add_calibration_targets(sim, robot)
        for _ in range(22):
            ctx.render()
        views = {name: capture(label, name, camera) for name, camera in cameras.items()}
        views["overview"] = capture(label, "overview", overview)
        sample = robot.data.joint_pos[0].detach().cpu().tolist()
        report["phases"][label] = dict(changed_targets=updates, joint_position=dict(zip(names, sample)),
                                       cameras=views, step=int(ctx.current_time_step_index))
        save_report()
        print(f"Captured {label} phase", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, help_text in (("isaac-lab", "Isaac Lab 2.0.2 checkout"),
                            ("robowild", "pinned RoboWild source checkout"),
                            ("assets", "materialized RoboWild asset root"),
                            ("output", "new directory for report, RGB PNGs and raw depth arrays")):
        parser.add_argument("--" + flag, required=True, type=Path, help=help_text)
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.expanduser().resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"asset": "robots/aloha/aloha.usd", "phases": {}, "finished": False}

    def save_report():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    app = None
    try:
        sys.path.insert(0, str(args.isaac_lab / "source/isaaclab"))
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
        run(args, report, save_report)
        report["finished"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        save_report()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
