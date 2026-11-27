"""A holder owns both arms. SDK submission and stop share one serialization point."""

import threading
import time
from uuid import uuid4


class Runtime:
    def __init__(self, backend, store):
        self.backend, self.store = backend, store
        self.lock = threading.RLock()
        self.holder = None
        self.actions = {}
        self.stop_failed = False

    def acquire(self, episode):
        with self.lock:
            if self.holder or self.stop_failed:
                raise RuntimeError("device_busy")
            token = uuid4().hex
            self.store.record(episode, "acquire", backend=self.backend.name)
            if hasattr(self.backend, "acquire"):
                self.backend.acquire()
            self.holder = (token, episode)
            return token

    def check(self, token):
        if not self.holder or self.holder[0] != token:
            raise PermissionError("holder_lost")

    def submit(self, token, arm, kind, **target):
        with self.lock:
            self.check(token)
            if self.stop_failed or any(
                a["arm"] == arm and a["status"] == "pending"
                for a in self.actions.values()
            ):
                raise RuntimeError("device_busy")
            action = dict(
                id=uuid4().hex,
                episode=self.holder[1],
                arm=arm,
                kind=kind,
                target=target,
                status="pending",
                issued=time.time(),
            )
            self.store.record(
                action["episode"],
                "intent",
                **{k: v for k, v in action.items() if k != "episode"},
            )
            self.actions[action["id"]] = action
            try:
                self.backend.submit(arm, kind, target)
            except Exception as exc:
                action["error"] = str(exc)
                self.stop()
                raise
            return dict(action)

    def progress(self, action_id):
        with self.lock:
            if action_id not in self.actions:
                import json

                with self.store.connect() as db:
                    row = db.execute(
                        "select kind,payload,episode from events where kind in ('intent','receipt') and json_extract(payload,'$.id')=? order by seq desc limit 1",
                        (action_id,),
                    ).fetchone()
                if not row:
                    raise KeyError(action_id)
                saved = dict(json.loads(row[1]), episode=row[2])
                if row[0] == "intent":
                    saved["status"] = "unknown_after_restart"
                return saved
            a = self.actions[action_id]
            if a["status"] == "pending":
                try:
                    state, arrived = self.backend.feedback(a)
                    a["feedback"] = state
                    if arrived:
                        self.finish(a, "controller_complete")
                except Exception as exc:
                    a["error"] = str(exc)
                    self.stop()
            return dict(a)

    def finish(self, a, status):
        a["status"] = status
        self.store.record(
            a["episode"], "receipt", **{k: v for k, v in a.items() if k != "episode"}
        )

    def stop(self):
        with self.lock:
            errors = []
            for a in self.actions.values():
                if a["status"] not in ("pending", "stop_unconfirmed"):
                    continue
                try:
                    self.backend.stop(a["arm"], a["kind"])
                except Exception as exc:
                    a["stop_error"] = str(exc)
                    errors.append(str(exc))
                    self.finish(a, "stop_unconfirmed")
                else:
                    self.finish(a, "cancelled")
            self.stop_failed = bool(errors)
            if errors:
                raise RuntimeError("stop_unconfirmed: " + ", ".join(errors))
            if self.holder and hasattr(self.backend, "release"):
                self.backend.release()
            self.holder = None
            return {"stopped": True}

    def release(self, token):
        with self.lock:
            self.check(token)
            return self.stop()
