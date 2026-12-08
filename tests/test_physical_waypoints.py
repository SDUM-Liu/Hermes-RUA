import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from embodied.integration import build
from test_geometry import camera_pair


class PhysicalWaypointTests(unittest.TestCase):
    def test_stereo_measurement_to_native_move(self):
        frames, state = camera_pair()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "device.json"
            config.write_text(json.dumps({"sdk_python":"unused","transforms":{"right":np.eye(4).tolist()}}))
            with patch.dict("os.environ", EMBODIED_BACKEND="piper"):
                catalog = build(directory, config)
            episode = catalog.runtime.store.begin("fixture", "measure and move")
            base = {"arm":"right", "episode":episode}
            def call(name, **kwargs):
                reply = catalog.call("embodied_"+name, base | kwargs)
                self.assertTrue(reply["ok"], reply)
                return reply["result"]
            with patch("embodied.views.capture_views",return_value={"top":{"ref":1},"right_wrist":{"ref":2}}), patch.object(catalog.runtime.backend,"state",return_value=state):
                snap = call("scene_metrology")
            with patch("embodied.observations.observation",side_effect=lambda store,ep,ref: frames["top" if ref==1 else "right_wrist"]):
                measure = call("scene_metrology",sample=snap["sample"],point="shuttle",
                               origin={"top":[112,72],"right_wrist":[72,72]},
                               tip={"top":[116,72],"right_wrist":[76,72]})
            np.testing.assert_allclose(measure["origin_m"], [0,0,.5],atol=1e-7)
            np.testing.assert_allclose(measure["axis"], [1,0,0],atol=1e-7)
            self.assertIsNone(measure["contacts"])
            with patch.object(catalog.runtime,"submit",return_value={"status":"submitted"}) as place:
                call("align_pads",measurement=measure["measurement"],offset_m=[.01,0,.02],
                     orientation=[180,0,0],pad_offset_tcp_m=[0,0,-.019],speed=15)
                np.testing.assert_allclose(place.call_args.kwargs["pose"][:3],[.01,0,.501],atol=1e-7)
            carried = call("carry_estimate",measurement=measure["measurement"],
                           grasp_sample=snap["sample"],current_sample=snap["sample"])
            np.testing.assert_allclose(carried["origin_m"],measure["origin_m"])
            evidence = catalog.call("embodied_grasp_evidence",base | dict(
                before=measure["measurement"],after=carried["measurement"]))
            self.assertFalse(evidence["ok"])
            args=dict(point="shuttle", position_m=[.1,.2,.5], orientation=[1,0,0], measurement=measure["measurement"], speed=15)
            with patch.object(catalog.runtime,"submit",return_value={"status":"submitted"}) as submit:
                call("cartesian_waypoint",**args)
                np.testing.assert_allclose(submit.call_args.kwargs["pose"], [.2,.2,0,0,0,0],atol=1e-7)
                other = catalog.runtime.store.begin("other","other")
                reply=catalog.call("embodied_cartesian_waypoint",base | args | {"episode":other})
                self.assertFalse(reply["ok"])
                self.assertEqual(submit.call_count,1)
