import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import MagicMock

from embodied.integration import build
from embodied.learning import Learning
from embodied.observations import observation
from embodied.piper import PiperBackend


class Framework(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.catalog = build(self.tmp.name)
        self.rt = self.catalog.runtime
        self.store = self.rt.store
        self.episode = self.store.begin("session-a", "inspect")
        self.learning = Learning(self.store)

    def call(self, tool, **args):
        r = self.catalog.call("embodied_" + tool, args)
        self.assertTrue(r["ok"], r)
        return r["result"]

    def test_complete_fake_task(self):
        e = self.episode
        holder = self.call("acquire", episode=e)
        before = self.call("observe", episode=e, camera="top")
        action = self.call(
            "move", token=holder, arm="left", pose=[0.1, 0, 0, 0, 0, 0], speed=5
        )
        self.assertEqual(
            self.call("progress", action_id=action["id"])["status"],
            "controller_complete",
        )
        grip = self.call("grip", token=holder, arm="right", width_m=0.02, effort=0.1)
        self.assertEqual(
            self.call("progress", action_id=grip["id"])["feedback"]["width_m"], 0.02
        )
        after = self.call("observe", episode=e, camera="top")
        self.assertEqual(
            len(
                self.call(
                    "compare", episode=e, earlier=before["ref"], later=after["ref"]
                )
            ),
            2,
        )
        self.call("release", token=holder)
        self.assertTrue(any(v["kind"] == "receipt" for v in self.store.recent(e, 100)))

    def test_writer_covers_both_arms(self):
        token = self.rt.acquire(self.episode)
        with self.assertRaises(RuntimeError):
            self.rt.acquire(self.episode)
        ids = [
            self.rt.submit(token, a, "grip", width_m=0.01, effort=0.1)["id"]
            for a in ("left", "right")
        ]
        self.rt.release(token)
        self.assertEqual(
            [self.rt.progress(i)["status"] for i in ids], ["cancelled"] * 2
        )
        with self.assertRaises(PermissionError):
            self.rt.submit(token, "left", "move", pose=[0] * 6, speed=5)

    def test_stop_submission_race(self):
        token = self.rt.acquire(self.episode)
        gate = threading.Barrier(2)
        actions = []

        def submit():
            gate.wait()
            try:
                actions.append(
                    self.rt.submit(token, "right", "grip", width_m=0.03, effort=0.1)
                )
            except PermissionError:
                pass

        thread = threading.Thread(target=submit)
        thread.start()
        gate.wait()
        self.rt.stop()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        for a in actions:
            self.assertEqual(self.rt.progress(a["id"])["status"], "cancelled")
        self.assertFalse(self.rt.backend.pending)

    def test_stop_fault_and_retry(self):
        token = self.rt.acquire(self.episode)
        action = self.rt.submit(token, "left", "grip", width_m=0, effort=0)
        stop = self.rt.backend.stop
        self.rt.backend.stop = MagicMock(side_effect=OSError("bus"))
        with self.assertRaises(RuntimeError):
            self.rt.stop()
        self.assertEqual(self.rt.progress(action["id"])["status"], "stop_unconfirmed")
        self.rt.backend.stop = stop
        self.rt.stop()
        self.assertEqual(self.rt.progress(action["id"])["status"], "cancelled")

    def test_invalid_invocations(self):
        for name, (schema, _) in self.catalog.entries.items():
            with self.subTest(name=name):
                self.assertFalse(self.catalog.call(name, {"unexpected": 7})["ok"])
        self.assertFalse(self.catalog.call("missing", {})["ok"])
        with self.assertRaises(ValueError):
            self.catalog.add("state", "x", {}, lambda: None)

    def test_cross_session_and_resume(self):
        self.call(
            "remember", episode=self.episode, kind="failure", body="wrist occluded"
        )
        fresh = build(self.tmp.name)
        self.assertEqual(
            fresh.call("embodied_recall", dict(query="occluded"))["result"][0][
                "episode"
            ],
            self.episode,
        )
        self.assertEqual(
            fresh.call("embodied_resume", dict(session="session-a"))["result"][0]["id"],
            self.episode,
        )

    def test_revisions_cannot_verify_themselves(self):
        self.assertEqual(len(self.call("skills")), 7)
        name = "select-views"
        body = self.call("skill_load", name=name, rev=1)["body"]
        self.store.record(self.episode, "reflection", body="inspect view")
        rev = self.call(
            "skill_revise",
            episode=self.episode,
            name=name,
            body=body + "\nNew observation.",
        )
        self.call("skill_evaluate", name=name, rev=rev)
        self.call("skill_bind", episode=self.episode, name=name, rev=rev)
        frame = self.call("observe", episode=self.episode, camera="left_wrist")
        with self.assertRaises(ValueError):
            self.learning.review(
                self.episode, "success", [frame["ref"]], "observer", "fake"
            )
        self.learning.review(self.episode, "failure", [], "observer", "occluded")
        with self.assertRaises(ValueError):
            self.learning.activate(name, rev)
        self.assertEqual(self.learning.load(name, 1)["body"], body)

    def test_physical_evidence_boundary_and_rollback(self):
        name = "post-action-review"
        self.rt.backend.name = (
            "piper"  # synthetic adapter fixture, never a field evaluation
        )
        import base64
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        signer = Ed25519PrivateKey.generate()
        keys = Path(self.tmp.name) / "test-keys.json"
        keys.write_text(
            json.dumps(
                {
                    "test reviewer": base64.b64encode(
                        signer.public_key().public_bytes_raw()
                    ).decode()
                }
            )
        )
        self.learning.trust_file = keys
        for rev in (1, 2):
            if rev == 2:
                self.learning.revise(
                    name, self.learning.load(name, 1)["body"], "fixture"
                )
            self.learning.evaluate(name, rev)
            rehearsal = self.store.begin("fixture", "rehearsal")
            self.rt.backend.name = "fake"
            self.learning.bind(rehearsal, name, rev)
            captured = self.call("observe", episode=rehearsal, camera="top")
            self.call(
                "skill_replay",
                episode=rehearsal,
                ref=captured["ref"],
                path="camera",
                expected="top",
            )
            self.rt.backend.name = "piper"
            e = self.store.begin("fixture", "test")
            self.learning.bind(e, name, rev)
            frame = self.call("observe", episode=e, camera="top")
            args = e, "success", [frame["ref"]], "test reviewer", "synthetic fixture"
            with self.assertRaises(ValueError):
                self.learning.review(*args)
            signature = base64.b64encode(
                signer.sign(self.learning.review_payload(*args))
            ).decode()
            self.learning.review(*args, signature=signature)
            self.learning.activate(name, rev)
        self.assertEqual(self.learning.activate(name, 1)["rev"], 1)
        path = Path(observation(self.store, e, frame["ref"])["path"])
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            observation(self.store, e, frame["ref"])

    def test_piper_sdk_adapter(self):
        motor = MagicMock()
        backend = PiperBackend(
            {"left": motor},
            {"left": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.145], [0, 0, 0, 1]]},
        )
        backend.submit("left", "move", {"pose": [0.1, 0, 0.245, 0, 0, 0], "speed": 7})
        motor.EndPoseCtrl.assert_called_once_with(100000, 0, 100000, 0, 0, 0)
        motor.MotionCtrl_2.assert_called_once_with(1, 0, 7, 0)
        motor.reset_mock()
        backend.submit("left", "grip", {"width_m": 0.022, "effort": 0.13})
        motor.GripperCtrl.assert_called_once_with(22000, 130, 1, 0)
        motor.EndPoseCtrl.assert_not_called()
        backend.stop("left", "grip")
        motor.GripperCtrl.assert_called_with(0, 0, 0, 0)

    def test_geometry_errors(self):
        for name, args in [
            ("depth", dict(bundle="/missing/bundle")),
            ("project", dict(frame={}, pixel=[0, 0], assumed_z_mm=[100])),
            (
                "triangulate",
                dict(
                    metadata={},
                    right_arm={},
                    top_pixel=[0, 0],
                    right_wrist_pixel=[0, 0],
                ),
            ),
        ]:
            out = self.catalog.call("embodied_" + name, args)
            self.assertFalse(out["ok"])
            self.assertNotIn(out["code"], ["NameError", "ModuleNotFoundError"])
