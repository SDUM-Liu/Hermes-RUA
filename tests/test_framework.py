import json
from pathlib import Path
from tempfile import TemporaryDirectory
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
        before = self.call("observe", episode=e, camera="top")
        action = self.call(
            "move", episode=e, arm="left", pose=[0.1, 0, 0, 0, 0, 0], speed=5
        )
        self.assertEqual(
            self.call("progress", action_id=action["id"])["status"],
            "submitted",
        )
        grip = self.call("grip", episode=e, arm="right", width_m=0.02, effort=0.1)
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
        self.assertTrue(any(v["kind"] == "receipt" for v in self.store.recent(e, 100)))

    def test_multiple_episodes_write_same_arm_and_read_raw_state(self):
        ep2 = self.store.begin("other", "grip")
        first = self.rt.submit(self.episode, "right", "grip", width_m=0.012, effort=0.1)
        self.rt.submit(ep2, "right", "grip", width_m=0.06, effort=0.1)
        for width in (0.06, 0.012):
            self.rt.backend.arms["right"]["width_m"] = width
            result = self.rt.progress(first["id"])
            self.assertEqual(result["feedback"]["width_m"], width)
            self.assertEqual(result["status"], "submitted")
        self.assertFalse(
            {"embodied_acquire", "embodied_release"} & self.catalog.entries.keys()
        )

    def test_fault_is_observable_without_automatic_stop(self):
        a = self.rt.submit(self.episode, "left", "move", pose=[0] * 6, speed=5)
        self.rt.backend.state = MagicMock(return_value={"error": 42, "motion": 3})
        self.rt.backend.stop = MagicMock(return_value=None)
        self.assertEqual(self.rt.progress(a["id"])["feedback"]["error"], 42)
        self.rt.backend.stop.assert_not_called()
        self.rt.stop(self.episode, "left", "move")
        self.rt.backend.stop.assert_called_once_with("left", "move")

    def test_an_unbound_command_needs_no_task_approval(self):
        action = self.call("grip", arm="right", width_m=0.05, effort=0.1)
        self.assertTrue(action["episode"])
        self.assertEqual(
            self.call("stop", arm="right", kind="grip")["status"], "stop_submitted"
        )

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
        skills = Path(__file__).resolve().parents[1] / "embodied" / "skills"
        self.assertCountEqual(
            (entry["name"] for entry in self.call("skills")),
            (doc.parent.name for doc in skills.glob("*/SKILL.md")),
        )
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
        self.assertFalse(self.learning.activate(name, rev)["verified"])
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
