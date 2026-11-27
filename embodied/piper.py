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

    @classmethod
    def connect(cls, interfaces, transforms, lock_dirs, camera=None, factory=None):
        if factory is None:
            from piper_sdk import C_PiperInterface_V2 as factory
        backend = cls({}, transforms, camera)
        try:
            for folder in sorted(set(map(Path, lock_dirs))):
                for port in sorted(interfaces.values()):
                    file = backend.resources.enter_context(open(folder / (port + ".lock"), "a"))
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for arm, port in interfaces.items():
                motor = factory(port)
                motor.ConnectPort(can_init=False, piper_init=False, start_thread=True)
                backend.resources.callback(motor.DisconnectPort)
                backend.motors[arm] = motor
        except BaseException:
            backend.resources.close()
            raise
        return backend

    def state(self, arm):
        motor = self.motors[arm]
        pose, status, grip = motor.GetArmEndPoseMsgs(), motor.GetArmStatus(), motor.GetArmGripperMsgs()
        p, s, g = pose.end_pose, status.arm_status, grip.gripper_state
        return dict(source="piper", pose_stamp=float(pose.time_stamp), status_stamp=float(status.time_stamp),
                    grip_stamp=float(grip.time_stamp), ee_packet=[getattr(p,k) for k in
                    ("X_axis","Y_axis","Z_axis","RX_axis","RY_axis","RZ_axis")],
                    error=number(s.err_code), arm_status=number(s.arm_status), motion=number(s.motion_status),
                    move_mode=number(s.mode_feed), width_m=g.grippers_angle/1e6, effort=g.grippers_effort/1000)

    def packet(self, arm, pose):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from .frames import pose_sdk
        tcp = np.eye(4)
        tcp[:3,3] = pose[:3]
        tcp[:3,:3] = Rotation.from_euler("xyz",pose[3:],degrees=True).as_matrix()
        return pose_sdk(tcp @ np.linalg.inv(self.transforms[arm]))

    def submit(self, arm, kind, target):
        m = self.motors[arm]
        if kind == "grip":
            m.GripperCtrl(round(target["width_m"]*1e6),round(target["effort"]*1000),1,0)
            return
        packet = self.packet(arm, target["pose"])
        m.MotionCtrl_1(0,1,0)
        m.MotionCtrl_1(0,4,0)
        m.MotionCtrl_2(1,0,target["speed"],0)
        m.EndPoseCtrl(*packet)
        m.MotionCtrl_1(0,2,0)

    def feedback(self, action):
        s = self.state(action["arm"])
        if s["error"] or s["arm_status"]:
            raise RuntimeError(f"controller fault {s}")
        if action["kind"] == "grip":
            arrived = s["grip_stamp"] > action["issued"] and abs(s["width_m"]-action["target"]["width_m"]) < .001
        else:
            packet = self.packet(action["arm"], action["target"]["pose"])
            delta = [abs(a-b) for a,b in zip(packet,s["ee_packet"])]
            arrived = (min(s["pose_stamp"],s["status_stamp"]) > action["issued"] and s["move_mode"] == 0
                       and s["motion"] == 0 and max(delta[:3]) <= 2000 and max(delta[3:]) <= 1000)
        return s, arrived

    def stop(self, arm, kind):
        motor = self.motors[arm]
        if kind == "grip":
            motor.GripperCtrl(0,0,0,0)
        else:
            motor.MotionCtrl_1(0,1,0)
            motor.MotionCtrl_1(0,4,0)

    def image(self, camera):
        if self.camera is None:
            raise RuntimeError("camera transport unavailable")
        return self.camera(camera)
