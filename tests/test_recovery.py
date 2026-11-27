from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock
from embodied.integration import build
from embodied.piper import PiperBackend


class Recovery(TestCase):
    def test_persistent_action(self):
        with TemporaryDirectory() as root:
            catalog = build(root)
            r = catalog.runtime
            episode = r.store.begin("s", "g")
            token = r.acquire(episode)
            a = r.submit(token, "right", "grip", width_m=0.02, effort=0.1)
            fresh = build(root).runtime
            self.assertEqual(fresh.progress(a["id"])["status"], "unknown_after_restart")
            r.stop()
            self.assertEqual(fresh.progress(a["id"])["status"], "cancelled")

    def test_cross_process_compatible_port_lock(self):
        with TemporaryDirectory() as root:
            options = dict(
                interfaces={"left": "l", "right": "r"},
                transforms={},
                lock_dirs=[root],
                factory=MagicMock(),
            )
            first = PiperBackend.connect(**options)
            try:
                with self.assertRaises(BlockingIOError):
                    PiperBackend.connect(**options)
            finally:
                first.resources.close()
            PiperBackend.connect(**options).resources.close()
