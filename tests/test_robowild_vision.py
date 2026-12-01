import base64
import hashlib
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from embodied.integration import register, register_raw
from embodied.robowild import RoboWild


class Registry(dict):
    def register_tool(self, *, name, schema, handler, toolset):
        self[name] = (schema, handler)

    def call(self, name, **args):
        return self["embodied_" + name][1](args)


class RoboWildVision(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.enterContext(patch.dict(os.environ, EMBODIED_HOME=str(self.home),
                                     EMBODIED_BACKEND="robowild", EMBODIED_SOCKET=""))
        self.native, self.raw = Registry(), Registry()
        register(self.native)
        register_raw(self.raw)
        self.episode = json.loads(self.native.call("episode", session="vision", goal="read cameras"))["result"]
        self.buffer = io.BytesIO()
        Image.new("RGB", (4, 3), (7, 19, 221)).save(self.buffer, format="PNG")
        self.png = self.buffer.getvalue()

        def capture(camera, channel):
            if camera == "right_wrist":
                raise OSError("missing source")
            data, mime = (self.png, "image/png") if channel == "rgb" else (b"depth", "application/x-npy")
            return data, mime, 1., {"width": 4, "height": 3, "run_id": "test-run", "channel": channel}

        self.enterContext(patch.object(RoboWild, "capture", side_effect=capture))

    def assert_image(self, reply, index=0):
        self.assertTrue(reply["_multimodal"])
        images = [p["image_url"]["url"] for p in reply["content"] if p["type"] == "image_url"]
        prefix, b64 = images[index].split(",", 1)
        self.assertEqual(prefix, "data:image/png;base64")
        self.assertEqual(base64.b64decode(b64), self.png)
        self.assertEqual(reply["meta"]["frames"][index]["digest"], hashlib.sha256(self.png).hexdigest())
        return json.loads(reply["text_summary"])["result"]

    def test_direct_observe_frame_compare_and_json_contract(self):
        self.assertEqual({k: v[0] for k, v in self.native.items()}, {k: v[0] for k, v in self.raw.items()})
        a = self.assert_image(self.native.call("observe", episode=self.episode, camera="top"))["ref"]
        b = json.loads(self.raw.call("observe", episode=self.episode, camera="top"))["result"]["ref"]
        frame = self.native.call("frame", episode=self.episode, ref=a)
        self.assert_image(frame)
        self.assertEqual(frame["meta"]["frames"][0]["ref"], a)
        pair = self.native.call("compare", episode=self.episode, earlier=a, later=b)
        self.assert_image(pair)
        self.assert_image(pair, 1)
        self.assertEqual([(f["label"], f["ref"]) for f in pair["meta"]["frames"]], [("earlier", a), ("later", b)])

    def test_partial_views_and_depth_frame(self):
        reply = self.native.call("observe_views", episode=self.episode, cameras=["top", "right_wrist"])
        value = self.assert_image(reply)
        self.assertFalse(value["right_wrist"]["available"])
        self.assertEqual(len(reply["meta"]["frames"]), 1)
        ref = json.loads(self.native.call("sim_depth", episode=self.episode, camera="top"))["result"]["ref"]
        frame = json.loads(self.native.call("frame", episode=self.episode, ref=ref))
        self.assertEqual(frame["result"]["mime"], "application/x-npy")

    def test_corrupt_file_cannot_be_embedded(self):
        ref = json.loads(self.raw.call("observe", episode=self.episode, camera="top"))["result"]["ref"]
        path = json.loads(self.raw.call("frame", episode=self.episode, ref=ref))["result"]["path"]
        Path(path).write_bytes(b"corrupt")
        error = json.loads(self.native.call("frame", episode=self.episode, ref=ref))
        self.assertFalse(error["ok"])
        self.assertIn("digest", error["message"])

    def test_fake_backend_keeps_json(self):
        with patch.dict(os.environ, EMBODIED_BACKEND="fake"):
            fake = Registry()
            register(fake)
            result = json.loads(fake.call("observe", episode=self.episode, camera="top"))
        self.assertEqual(result["result"]["source"], "fake")


if __name__ == "__main__":
    unittest.main()
