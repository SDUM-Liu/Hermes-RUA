"""Read coherent state and timestamped frames without submitting actuator requests."""

import argparse
import json
import tempfile
import time
from embodied.device import Device
from embodied.runtime import Runtime
from embodied.store import Store
from embodied.views import capture_views


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    a = p.parse_args()
    backend = Device(a.config)
    try:
        result = {"arms": {}, "cameras": {}}
        for arm in ("left", "right"):
            row = backend.state(arm)
            if not row["valid"] or len(row.get("joints_rad", [])) != 6:
                raise RuntimeError(f"{arm} missing coherent state")
            result["arms"][arm] = dict(
                coherent=True,
                joints=6,
                error=row["error"],
                age_s=round(time.time() - row["pose_stamp"], 3),
            )
        with tempfile.TemporaryDirectory() as root:
            store = Store(root)
            e = store.begin("read-only-check", "source validation")
            views = capture_views(
                Runtime(backend, store), e, ["top", "left_wrist", "right_wrist"]
            )
            for name, v in views.items():
                if not v["calibration"] or v["width"] <= 0 or v["height"] <= 0:
                    raise RuntimeError(f"{name} uncalibrated frame")
                result["cameras"][name] = {
                    k: v[k] for k in ("width", "height", "stamp", "mime")
                }
        print(json.dumps(result, indent=2))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
