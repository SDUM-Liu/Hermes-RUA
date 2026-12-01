from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock
from embodied.integration import build
from embodied.piper import PiperBackend


class Recovery(TestCase):
    def test_dispatch_history_survives_runtime_restart(self):
        with TemporaryDirectory() as root:
            runtime = build(root).runtime
            ep = runtime.store.begin("s", "g")
            a = runtime.submit(ep, "right", "grip", width_m=0.02, effort=0.1)
            fresh = build(root).runtime
            self.assertEqual(fresh.progress(a["id"])["status"], "submitted")
            runtime.store.record(ep, "intent", id="lost", arm="left")
            self.assertEqual(fresh.progress("lost")["status"], "dispatch_unknown")

    def test_independent_sdk_connections(self):
        options = dict(interfaces={"left": "l"}, transforms={}, factory=MagicMock())
        first = PiperBackend.connect(**options)
        with first.resources, PiperBackend.connect(**options).resources:
            self.assertEqual(options["factory"].call_count, 2)
