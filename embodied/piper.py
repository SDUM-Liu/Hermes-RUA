"""Native SDK commands. Input pose is TCP in the selected arm base, metres and XYZ Euler degrees."""

from contextlib import ExitStack
import fcntl
import math
from pathlib import Path
import time


def number(value):
    return int(getattr(value, "value", value))


class PiperBackend:
    name = "piper"

    def __init__(self, motors, transforms, camera=None):
        self.motors, self.transforms, self.camera = motors, transforms, camera
        self.resources = ExitStack()
        self.collectors = {}

    @classmethod
    def connect(cls, interfaces, transforms, lock_dirs, camera=None, factory=None):
        if factory is None:
            from piper_sdk import C_PiperInterface_V2 as factory
        backend = cls({}, transforms, camera)
        try:
            for folder in sorted(set(map(Path, lock_dirs))):
                for port in sorted(interfaces.values()):
                    file = backend.resources.enter_context(
                        open(folder / (port + ".lock"), "a")
                    )
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for arm, port in interfaces.items():
                motor = factory(port)
                motor.ConnectPort(can_init=False, piper_init=False, start_thread=True)
                backend.resources.callback(motor.DisconnectPort)
                from .coherent import CoherentArmFeedback

                collector = CoherentArmFeedback()
                bus = motor.GetCanBus()
                original = bus.callback_function

                def receive(frame, previous=original, feedback=collector):
                    previous(frame)
                    feedback.feed(frame)

                bus.callback_function = receive
                backend.collectors[arm] = collector
                backend.motors[arm] = motor
        except BaseException:
            backend.resources.close()
            raise
        return backend

    def state(self, arm):
        motor = self.motors[arm]
        pose, status, grip = (
            motor.GetArmEndPoseMsgs(),
            motor.GetArmStatus(),
            motor.GetArmGripperMsgs(),
        )
        p, s, g = pose.end_pose, status.arm_status, grip.gripper_state
        row = dict(
            source="piper",
            pose_stamp=float(pose.time_stamp),
            status_stamp=float(status.time_stamp),
            grip_stamp=float(grip.time_stamp),
            ee_packet=[
                getattr(p, k)
                for k in ("X_axis", "Y_axis", "Z_axis", "RX_axis", "RY_axis", "RZ_axis")
            ],
            error=number(s.err_code),
            arm_status=number(s.arm_status),
            motion=number(s.motion_status),
            move_mode=number(s.mode_feed),
            width_m=g.grippers_angle / 1e6,
            effort=g.grippers_effort / 1000,
        )

        sample = self.collectors[arm].snapshot() if arm in self.collectors else None
        row["feedback_coherent"] = bool(sample)
        row["valid"] = False
        if sample:
            row.update(sample)
            xyz, rpy = sample["ee_pose"]["position_m"], sample["ee_pose"]["rpy_deg"]
            row["ee_packet"] = [round(v * 1e6) for v in xyz] + [
                round(v * 1000) for v in rpy
            ]
            row["feedback_stamps"] = {
                "pose": sample["pose_stamp"],
                "status": row["status_stamp"],
            }
            row["controller"] = dict(
                arm_status=row["arm_status"],
                err_code=row["error"],
                motion_status=row["motion"],
            )
            row["valid"] = all(
                0 <= time.time() - row[k] < 0.3
                for k in ("pose_stamp", "joint_stamp", "status_stamp")
            )
        return row

    def packet(self, arm, pose):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from .frames import pose_sdk

        tcp = np.eye(4)
        tcp[:3, 3] = pose[:3]
        tcp[:3, :3] = Rotation.from_euler("xyz", pose[3:], degrees=True).as_matrix()
        return pose_sdk(tcp @ np.linalg.inv(self.transforms[arm]))

    def submit(self, arm, kind, target):
        m = self.motors[arm]
        if kind == "grip":
            m.GripperCtrl(
                round(target["width_m"] * 1e6), round(target["effort"] * 1000), 1, 0
            )
            return
        packet = self.packet(arm, target["pose"])
        m.MotionCtrl_1(0, 1, 0)
        m.MotionCtrl_1(0, 4, 0)
        m.MotionCtrl_2(1, 0, target["speed"], 0)
        m.EndPoseCtrl(*packet)
        m.MotionCtrl_1(0, 2, 0)

    def feedback(self, action):
        s = self.state(action["arm"])
        if s["error"] or s["arm_status"]:
            raise RuntimeError(f"controller fault {s}")
        if action["kind"] == "grip":
            arrived = (
                s["grip_stamp"] > action["issued"]
                and abs(s["width_m"] - action["target"]["width_m"]) < 0.001
            )
        else:
            packet = self.packet(action["arm"], action["target"]["pose"])
            delta = [abs(a - b) for a, b in zip(packet, s["ee_packet"])]
            from scipy.spatial.transform import Rotation

            rotations = Rotation.from_euler(
                "xyz",
                [[v / 1000 for v in row[3:]] for row in (packet, s["ee_packet"])],
                degrees=True,
            )
            angle_error = math.degrees((rotations[0].inv() * rotations[1]).magnitude())
            arrived = (
                s["valid"]
                and min(s["pose_stamp"], s["status_stamp"]) > action["issued"]
                and s["move_mode"] == 0
                and s["motion"] == 0
                and max(delta[:3]) <= 2000
                and angle_error <= 1
            )
        return s, arrived

    def stop(self, arm, kind):
        motor = self.motors[arm]
        if kind == "grip":
            motor.GripperCtrl(0, 0, 0, 0)
        else:
            motor.MotionCtrl_1(0, 1, 0)
            motor.MotionCtrl_1(0, 4, 0)

    def image(self, camera):
        if self.camera is None:
            raise RuntimeError("camera transport unavailable")
        return self.camera(camera)
