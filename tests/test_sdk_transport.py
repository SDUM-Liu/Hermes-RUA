from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from embodied.device import Device


class Transport(TestCase):
    def test_concurrent_requests_get_their_own_reply(self):
        with TemporaryDirectory() as root:
            cfg = Path(root) / "site.json"
            cfg.write_text('{"sdk_python":"python"}')
            device = Device(cfg)
            device.command = [
                sys.executable,
                "-c",
                "import json,sys; op,args=json.load(sys.stdin); print(json.dumps({'result':args[0]}))",
            ]
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(
                    list(pool.map(device.state, range(10))), list(range(10))
                )
