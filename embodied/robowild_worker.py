"""Run with the simulator Python. Kit and every physics call stay on the main thread."""

import argparse
import base64
import io
import asyncio
import json
import math
import signal
import sqlite3
from contextlib import closing, contextmanager
import os
import time
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread, current_thread, main_thread
from types import SimpleNamespace
from uuid import uuid4

from .robowild import CAMERAS, SENSORIMOTOR, TERMS, validate_targets


_SHUTDOWN = object()


@contextmanager
def shutdown_signals(queue, enabled):
    """Wake Kit's main thread so normal socket and simulator cleanup runs."""
    if not enabled or current_thread() is not main_thread():
        yield False
        return

    def request_shutdown(signum, frame):
        queue.put(_SHUTDOWN)

    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_shutdown)
        yield True
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def lane(value):
    from robowild.utils.isaaclab_compat import as_torch

    return as_torch(value)[0].detach().cpu().numpy()


def camera_pose_isaac45(link_state, mount):
    """Compose the measured WXYZ link pose and fixed OpenGL mount into a ROS optical pose."""
    from scipy.spatial.transform import Rotation

    if mount.convention != "opengl":
        raise ValueError(
            f"Unsupported ALOHA camera mount convention: {mount.convention}"
        )
    world_link = Rotation.from_quat(link_state[[4, 5, 6, 3]])
    link_camera = Rotation.from_quat([*mount.rot[1:], mount.rot[0]])
    opengl_to_ros = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])
    position = link_state[:3] + world_link.apply(mount.pos)
    rotation = (world_link * link_camera * opengl_to_ros).as_quat()
    return position, rotation


class Simulation:
    def __init__(self, env, task, *, isaac45=False):
        self.env, self.task = env, task
        self.isaac45 = isaac45
        self.features = (SENSORIMOTOR,) if isaac45 else ()
        if isaac45:
            self._anchors = {}
        self.robot = env.scene["robot"]
        self.manager = env.action_manager
        self.order = list(self.manager.active_terms)
        if dict(zip(self.order, self.manager.action_term_dim, strict=True)) != TERMS:
            raise ValueError(f"unexpected ALOHA action layout: {self.order}")
        self.joints = {}
        self.fingers = {}
        for arm in ("left", "right"):
            names = env.cfg.scene.controlled_joint_names[arm]
            self.joints[arm], _ = self.robot.find_joints(
                list(names), preserve_order=True
            )
            self.fingers[arm], _ = self.robot.find_joints(
                list(env.cfg.scene.gripper_joint_names[arm]), preserve_order=True
            )
        self.run_id = None
        self.ended = False
        self.targets = {}

    def stamp(self):
        return dict(
            source="robowild",
            task=self.task,
            robot="Aloha",
            run_id=self.run_id,
            sim_time=float(self.env._sim_step_counter * self.env.physics_dt),
            sampled_at=time.time(),
        )

    def record_cameras(self):
        from .record_events import enabled, event

        if not enabled():
            return
        for camera, name in CAMERAS.items():
            try:
                sensor = self.env.scene[name]
                mono, wall = time.monotonic_ns(), time.time_ns()
                pixels = lane(sensor.data.output["rgb"])[:, :, :3]
                event(
                    "camera.frame",
                    timestamp=(mono, wall),
                    blob=pixels.tobytes(),
                    pixel_format="RGB",
                    height=pixels.shape[0],
                    width=pixels.shape[1],
                    camera=camera,
                    capture_id=uuid4().hex,
                    episode_id=self.record_episode,
                    run_id=self.run_id,
                    sim_step=int(self.env._sim_step_counter),
                    sim_time=float(self.env._sim_step_counter * self.env.physics_dt),
                    sensor_sequence=int(lane(sensor.frame)),
                    sensor_timestamp=float(lane(sensor._timestamp_last_update)),
                    sensor_clock_domain="isaac/" + self.run_id,
                )
            except Exception as exc:
                event("camera.error", camera=camera, error=type(exc).__name__)

    def reset(self, episode):
        self.record_episode = episode
        self.env.reset()
        if self.isaac45:
            # RTX needs render frames after a reset even while physics time is fixed.
            for _ in range(24):
                self.env.sim.render()
            for name in CAMERAS.values():
                self.env.scene[name].update(0.0, force_recompute=True)
        self.run_id = uuid4().hex
        self.ended = False
        self.targets = {
            "base_action": lane(
                self.manager.get_term("base_action").odometry_pose
            ).tolist()
        }
        for arm, indices in self.joints.items():
            self.targets["arm_action_" + arm] = lane(self.robot.data.joint_pos)[
                indices
            ].tolist()
            grip = self.manager.get_term("gripper_action_" + arm)
            self.targets["gripper_action_" + arm] = lane(grip.hold_command()).tolist()
        self.record_cameras()
        return dict(**self.stamp(), episode=episode, step_dt_s=self.env.step_dt)

    def state(self, arm, kinematics=False):
        if kinematics and not self.isaac45:
            raise ValueError(
                "Measured ALOHA TCP kinematics require the Isaac Sim 4.5 worker."
            )
        if self.isaac45 and arm == "both":
            return {side: self.state(side, kinematics) for side in ("left", "right")}
        if kinematics and (not self.run_id or self.ended):
            raise RuntimeError(
                "Open a simulation episode before reading live TCP kinematics."
            )
        from robowild.robots.aloha import AlohaIKActionsCfg

        from .frames import tcp_in_bases

        prefix = {"left": "fl", "right": "fr"}[arm]
        robot = self.robot
        ids = self.joints[arm]
        names = [prefix + "_base_link", "footprint", prefix + "_link6"]
        offset = getattr(AlohaIKActionsCfg(), "arm_action_" + arm).body_offset
        if self.isaac45:
            poses = lane(robot.data.body_link_state_w)[:, [0, 1, 2, 4, 5, 6, 3]]
            offset = SimpleNamespace(
                pos=offset.pos, rot=[*offset.rot[1:], offset.rot[0]]
            )
            joint_limits = robot.data.joint_limits
        else:
            poses = lane(robot.data.body_link_pose_w)
            joint_limits = robot.data.joint_pos_limits
        body = {name: poses[robot.body_names.index(name)] for name in names}
        frames = tcp_in_bases(
            body[names[2]], offset, {name: body[name] for name in names[:2]}
        )
        fingers = self.fingers[arm]
        pos = lane(robot.data.joint_pos)
        contacts = {}
        for sensor_name in self.env.cfg.scene.gripper_sensor_names[arm]:
            if sensor_name in self.env.scene.sensors:
                forces = self.env.scene[sensor_name].data.net_forces_w
                contacts[sensor_name] = (
                    None if forces is None else lane(forces).tolist()
                )
        state = dict(
            **self.stamp(),
            contact_forces_world_n=contacts,
            arm=arm,
            joint_names=[robot.joint_names[i] for i in ids],
            joints_rad=pos[ids].tolist(),
            joint_position_limits_rad=lane(joint_limits)[ids].tolist(),
            joint_position_targets_rad=lane(robot.data.joint_pos_target)[ids].tolist(),
            effort_targets_nm=lane(robot.data.joint_effort_target)[ids].tolist(),
            joint_velocity_rad_s=lane(robot.data.joint_vel)[ids].tolist(),
            finger_joints_m=pos[fingers].tolist(),
            width_m=float(pos[fingers[0]] - pos[fingers[1]]),
            tcp_in=frames,
            link_poses_world_m_xyzw={
                name: value.tolist() for name, value in body.items()
            },
            base_odom_m_rad=lane(
                self.manager.get_term("base_action").odometry_pose
            ).tolist(),
            targets=self.targets,
        )
        if kinematics:
            from .robowild_kinematics45 import measured_state

            return measured_state(self, arm, state, lane)
        return state

    def step(self, terms):
        import torch

        if self.ended or self.run_id is None:
            raise RuntimeError("no open simulation run; sim_reset starts a run")
        validate_targets(terms)
        targets = self.targets | terms
        action = torch.tensor(
            [[v for name in self.order for v in targets[name]]],
            dtype=torch.float32,
            device=self.env.device,
        )
        start = time.monotonic()
        from .record_events import event

        event(
            "physics.step.begin",
            run_id=self.run_id,
            episode_id=getattr(self, "record_episode", None),
        )
        _, _, terminated, truncated, _ = self.env.step(action)
        event(
            "physics.step.return",
            run_id=self.run_id,
            episode_id=getattr(self, "record_episode", None),
            sim_time=float(self.env._sim_step_counter * self.env.physics_dt),
            sim_step=int(self.env._sim_step_counter),
        )
        self.targets = targets
        self.record_cameras()
        return dict(
            **self.stamp(),
            step_elapsed_s=time.monotonic() - start,
            targets=targets,
            terminated=bool(terminated[0]),
            truncated=bool(truncated[0]),
        )

    def stop(self, arm, kind):
        if arm == "base":
            if kind != "move":
                raise ValueError("the base has no gripper")
            current = lane(self.manager.get_term("base_action").odometry_pose).tolist()
            return self.step({"base_action": current})
        measured = lane(self.robot.data.joint_pos)
        if kind == "move":
            terms = {"arm_action_" + arm: measured[self.joints[arm]].tolist()}
        elif kind == "grip":
            left, right = measured[self.fingers[arm]]
            terms = {"gripper_action_" + arm: [float(1 - (left - right) / 0.08)]}
        else:
            raise ValueError("unknown actuator kind")
        return self.step(terms)

    def capture(self, camera, channel):
        import numpy as np
        from PIL import Image

        from isaaclab.sim import find_matching_prims

        sensor = self.env.scene[CAMERAS[camera]]
        frame = sensor.data
        if self.isaac45:
            (prim,) = find_matching_prims(sensor.cfg.prim_path)
            body_index = self.robot.body_names.index(prim.GetParent().GetName())
            link_state = lane(self.robot.data.body_link_state_w)[body_index]
            position, orientation = camera_pose_isaac45(link_state, sensor.cfg.offset)
            sensor_time = float(lane(sensor._timestamp_last_update))
        else:
            (prim,) = find_matching_prims(sensor.cfg.prim_path, sensor.stage)
            position, orientation = lane(frame.pos_w), lane(frame.quat_w_ros)
            sensor_time = float(sensor._timestamp_last_update.numpy()[0])
        stream = io.BytesIO()
        if channel == "rgb":
            pixels = lane(frame.output["rgb"])
            if (
                pixels.dtype != np.uint8
                or pixels.ndim != 3
                or pixels.shape[-1] not in (3, 4)
            ):
                raise ValueError(f"unexpected RGB tensor {pixels.shape} {pixels.dtype}")
            Image.fromarray(pixels[:, :, :3]).save(stream, format="PNG")
            mime = "image/png"
        elif channel == "depth":
            pixels = lane(frame.output["distance_to_image_plane"])
            np.save(stream, pixels.astype(np.float32), allow_pickle=False)
            mime = "application/x-npy"
        else:
            raise ValueError("unknown channel")
        return dict(
            **self.stamp(),
            data=base64.b64encode(stream.getbuffer()).decode("ascii"),
            mime=mime,
            sensor=CAMERAS[camera],
            capture_id=uuid4().hex,
            sensor_time_s=sensor_time,
            sequence=int(lane(sensor.frame)),
            frame_id=str(prim.GetPath()),
            height=pixels.shape[0],
            width=pixels.shape[1],
            channel=channel,
            position_world_m=position.tolist(),
            quaternion_world_ros_xyzw=orientation.tolist(),
            intrinsics=lane(frame.intrinsic_matrices).tolist(),
        )

    def end(self, episode):
        if self.run_id is None:
            raise ValueError("no simulation run")
        self.ended = True
        result = dict(**self.stamp(), episode=episode, ended=True)
        directory = os.environ.get("ROBOWILD_SCORE_DIR")
        if directory:
            import numpy as np

            path = Path(directory) / (self.run_id + ".json")
            try:
                scores = self.env.evaluate()

                def encode(x):
                    return (
                        x.detach().cpu().numpy()
                        if hasattr(x, "detach")
                        else np.asarray(x)
                    ).tolist()

                report = json.dumps(dict(**result, evaluator=scores), default=encode)
            except Exception as exc:
                report = json.dumps(dict(**result, evaluator_error=str(exc)))
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(report)
                from .record_events import event

                event("external.score", score=json.loads(report))
            except OSError as exc:
                import logging

                logging.getLogger(__name__).error(
                    "Could not save evaluator record %s: %s", path, exc
                )
        return result


def json_sample(value):
    """Preserve non-finite sensor readings as explicit labels on the JSON wire."""
    if isinstance(value, dict):
        return {key: json_sample(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sample(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


class Worker:
    def __init__(self, sim):
        self.sim = sim
        self.queue = SimpleQueue()
        self.instance = uuid4().hex

    def receipt(self, key):
        with closing(sqlite3.connect(self.journal)) as db:
            row = db.execute(
                "select issued,executed from actions where id=?", (key,)
            ).fetchone()
        if row is None:
            raise KeyError(key)
        issued = json.loads(row[0])
        if row[1] is not None:
            return issued | json.loads(row[1])
        if issued["worker"] != self.instance:
            issued["status"] = "execution_unknown"
        return issued

    async def handle(self, reader, writer):
        rid = None
        try:
            wire = json.loads(await reader.readline())
            rid, op, args = wire["request_id"], wire["op"], wire["args"]
            if wire["task"] != self.sim.task:
                raise ValueError("worker task differs from configured task")
            if op == "capabilities":
                result = {"features": list(getattr(self.sim, "features", ()))}
            elif op == "submit":
                action_id = args["action_id"]
                validate_targets(args["terms"])
                result = dict(
                    action_id=action_id,
                    request_id=rid,
                    source="robowild",
                    status="queued",
                    worker=self.instance,
                    task=self.sim.task,
                    received_at=time.time(),
                )
                with closing(sqlite3.connect(self.journal, isolation_level=None)) as db:
                    db.execute(
                        "insert into actions(id,issued) values(?,?)",
                        (action_id, json.dumps(result)),
                    )
                self.queue.put(
                    (
                        op,
                        args,
                        None,
                        wire.get("trace", {})
                        | {"worker_request_id": rid, "action_id": action_id},
                    )
                )
            elif op == "feedback":
                result = self.receipt(args["action_id"])
            elif op in {"state", "reset", "end", "stop", "capture"}:
                done = Future()
                self.queue.put(
                    (op, args, done, wire.get("trace", {}) | {"worker_request_id": rid})
                )
                result = await asyncio.wrap_future(done)
            else:
                raise ValueError("unknown simulation operation")
            reply = dict(request_id=rid, result=result)
        except Exception as exc:
            reply = dict(request_id=rid, error=f"{type(exc).__name__}: {exc}")
        try:
            writer.write(
                json.dumps(json_sample(reply), allow_nan=False).encode() + b"\n"
            )
            await writer.drain()
        finally:
            writer.close()

    def execute(self, job):
        from .record_events import scope, event

        op, args, done, *trace = job
        with scope(**(trace[0] if trace else {})):
            event("worker.handle", operation=op)
            self._execute(op, args, done)

    def _execute(self, op, args, done):
        from .record_events import event

        if op == "submit":
            key = args["action_id"]
            try:
                record = self.sim.step(args["terms"])
                update = dict(status="stepped", execution=record)
                event("action.executed", execution=record)
                try:
                    update["measurements"] = {
                        arm: self.sim.state(arm) for arm in ("left", "right")
                    }
                except Exception as exc:
                    update["measurement_error"] = str(exc)
            except Exception as exc:
                update = dict(status="execution_error", error=str(exc))
                event("action.error", error=str(exc))
            with closing(sqlite3.connect(self.journal, isolation_level=None)) as db:
                db.execute(
                    "update actions set executed=? where id=?",
                    (json.dumps(json_sample(update), allow_nan=False), key),
                )
        else:
            try:
                result = getattr(self.sim, op)(**args)
            except Exception as exc:
                done.set_exception(exc)
            else:
                done.set_result(result)

    def serve(self, path, *, poll_signals=False):
        import socket

        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        try:
            self.journal = path.with_suffix(".executions.sqlite")
            with closing(sqlite3.connect(self.journal, isolation_level=None)) as db:
                db.execute("pragma journal_mode=WAL")
                db.execute(
                    "create table if not exists actions(id text primary key, issued text, executed text)"
                )
            listener.listen()

            async def listen():
                async with await asyncio.start_unix_server(
                    self.handle, sock=listener
                ) as server:
                    await server.serve_forever()

            Thread(target=asyncio.run, args=(listen(),), daemon=True).start()
            while True:
                # Kit has native threads. A signal delivered to one of them
                # can await a Python checkpoint while this queue is idle.
                try:
                    job = self.queue.get(timeout=0.5 if poll_signals else None)
                except Empty:
                    continue
                if job is _SHUTDOWN:
                    break
                self.execute(job)
        finally:
            listener.close()
            path.unlink(missing_ok=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=os.environ.get("ROBOWILD_TASK", "01-01"))
    parser.add_argument(
        "--isaac45",
        action="store_true",
        help="use the Isaac Sim 4.5 / Isaac Lab 2.0 RoboWild port on PYTHONPATH",
    )
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True, visualizer=["kit"])
    args = parser.parse_args()
    launcher_args = vars(args).copy()
    del launcher_args["isaac45"]
    if args.isaac45:
        launcher_args.pop("visualizer", None)
    else:
        from robowild.utils.extensions import append_robowild_extension_kit_args

        launcher_args["kit_args"] = append_robowild_extension_kit_args(args.kit_args)
    app = AppLauncher(launcher_args).app
    try:
        if args.isaac45:
            from runtime45 import install_runtime45

            install_runtime45()
        from robowild.tasks import load_task, make_env, make_env_cfg, prepare_task

        task = prepare_task(load_task("robowild", args.task))
        cfg = make_env_cfg(
            task,
            robot_type="Aloha",
            control_mode="joint_position",
            num_envs=1,
            device=args.device,
        )
        cfg.recorders = None
        if args.isaac45:
            cfg.rerender_on_reset = True
        else:
            cfg.num_rerenders_on_reset = max(1, cfg.num_rerenders_on_reset)
            for sensor in CAMERAS.values():
                getattr(cfg.scene, sensor).update_latest_camera_pose = True
        cfg.terminations.time_out = None
        cfg.actions.base_action.stall_time_s = None
        env = make_env(task, cfg)
        try:
            home = Path(os.environ.get("EMBODIED_HOME", ".state")).resolve()
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.umask(0o077)
            worker = Worker(Simulation(env, args.task, isaac45=args.isaac45))
            path = Path(os.environ.get("ROBOWILD_SOCKET", home / "robowild.sock"))
            with shutdown_signals(worker.queue, args.isaac45) as poll_signals:
                worker.serve(path, poll_signals=poll_signals)
        finally:
            env.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()
