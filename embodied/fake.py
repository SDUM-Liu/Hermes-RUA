import time


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.arms = {
            arm: {"pose": [0.0] * 6, "width_m": 0.0} for arm in ("left", "right")
        }
        self.pending = {}

    def state(self, arm):
        return dict(self.arms[arm], source=self.name, stamp=time.time())

    def submit(self, arm, kind, target):
        self.pending[arm] = (kind, target)

    def feedback(self, action):
        arm = action["arm"]
        kind, target = self.pending.pop(arm)
        key = "pose" if kind == "move" else "width_m"
        self.arms[arm][key] = target[key]
        return self.state(arm), True

    def stop(self, arm, kind):
        self.pending.pop(arm, None)

    def image(self, camera):
        return (
            b"P6\\n1 1\\n255\\n" + bytes([30, 80, 140]),
            "image/x-portable-pixmap",
            time.time(),
        )
