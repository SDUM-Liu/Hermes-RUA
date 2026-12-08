import importlib.util
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples/shuttle_recovery"

@contextmanager
def unavailable_modules(*names):
    # Restore only the exclusions. Other imported modules can contain native
    # extensions which cannot be initialized twice in one Windows process.
    missing = object()
    original = {name: sys.modules.get(name, missing) for name in names}
    sys.modules.update(dict.fromkeys(names))
    try:
        yield
    finally:
        for name, value in original.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class SensorSkills(unittest.TestCase):
    def test_physical_replay_without_simulator(self):
        spec = importlib.util.spec_from_file_location("sensor_validation", CASE/"validate_sensors.py")
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        # No simulator, physics contact channel, device subprocess or camera socket.
        with patch.dict(os.environ, EAF_CAMERA_SOCKET_DIR="", EMBODIED_BACKEND="piper"), unavailable_modules(
            "mujoco", "embodied.shuttle_motion", "embodied.piper_scene"
        ), patch("embodied.device.Device.call", side_effect=AssertionError("hardware access")):
            result = replay.validate(CASE/"sensor_fixture")
        # Open reference coordinates only after computing the observations.
        truth = json.loads((CASE/"sensor_scoring_reference.json").read_bytes())
        for obs, frame in zip(result["observations"], ("30", "60"), strict=True):
            reference = truth[frame]
            error = np.linalg.norm(np.subtract(obs["origin_m"], reference["cork"]))
            self.assertLess(error, .005)
            axis = np.subtract(reference["binding"], reference["cork"])
            angle = np.rad2deg(np.arccos(np.clip(axis @ obs["axis"]/np.linalg.norm(axis), -1, 1)))
            self.assertLess(angle, 15)
        self.assertIsNone(result["grasp_evidence"]["contacts"])
        self.assertEqual(result["offline_command"]["kind"], "move")
        self.assertEqual(len(result["loaded_skills"]), 3)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
    def test_default_shuttle_uses_physical_registry_and_rgb(self):
        from embodied.integration import build
        from embodied.observations import observation
        with TemporaryDirectory() as home, patch.dict(os.environ, EMBODIED_BACKEND="piper_sim",
                EMBODIED_PIPER_SCENE="shuttle"), unavailable_modules("embodied.shuttle_motion"):
            c = build(home)
            ep = c.runtime.store.begin("fixture","capture")
            reply = c.call("embodied_scene_metrology", dict(arm="right", episode=ep))
            self.assertTrue(reply["ok"], reply)
            result = reply["result"]
            self.assertIsNone(result["contacts"])
            self.assertNotIn("cork", result)
            for ref in result["frames"].values():
                frame = observation(c.runtime.store, ep, ref)
                self.assertNotIn("T_right_base_from_optical", frame)
            with self.subTest("same schemas"):
                import tempfile
                with tempfile.TemporaryDirectory() as physical_home, patch.dict(os.environ, EMBODIED_BACKEND="piper"):
                    physical = build(physical_home, CASE/"sensor_fixture/device.json")
                for name in ("scene_metrology","cartesian_waypoint","grasp_evidence"):
                    key = "embodied_"+name
                    self.assertEqual(c.entries[key][0], physical.entries[key][0])
