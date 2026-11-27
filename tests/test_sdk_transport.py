from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from embodied.device import Device


class Transport(TestCase):
    def test_late_response_cannot_acknowledge_a_later_request(self):
        with TemporaryDirectory() as root:
            config = Path(root) / "site.json"
            config.write_text('{"sdk_python":"python"}')
            device = Device(config)
            device.command = [
                sys.executable,
                "-u",
                "-c",
                """
import sys,json,time
for line in sys.stdin:
    rid,method,args=json.loads(line)
    if method=="slow": time.sleep(.15)
    print(json.dumps(dict(request=rid,result=method)))
""",
            ]
            try:
                device.reply_timeout = 0.04
                with self.assertRaises(TimeoutError):
                    device.call("slow")
                device.reply_timeout = 1
                self.assertEqual(device.call("next"), "next")
            finally:
                device.close()
