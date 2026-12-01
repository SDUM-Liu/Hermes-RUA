"""Record commands and expose device observations."""

import json
import time
from uuid import uuid4


class Runtime:
    def __init__(self, backend, store):
        self.backend = backend
        self.store = store

    def submit(self, episode, arm, kind, **target):
        if episode is None:
            episode = self.store.begin("device", kind)
        action = dict(
            id=uuid4().hex, arm=arm, kind=kind, target=target, issued=time.time()
        )
        self.store.record(episode, "intent", **action)
        try:
            self.backend.submit(arm, kind, target)
        except Exception as exc:
            self.store.record(
                episode, "receipt", **action, status="dispatch_error", error=str(exc)
            )
            raise
        self.store.record(episode, "receipt", **action, status="submitted")
        return dict(action, episode=episode, status="submitted")

    def progress(self, action_id):
        with self.store.connect() as db:
            row = db.execute(
                "select episode,kind,payload from events where kind in ('intent','receipt') "
                "and json_extract(payload,'$.id')=? order by seq desc limit 1",
                (action_id,),
            ).fetchone()
        if row is None:
            raise KeyError(action_id)
        episode, event, payload = row
        action = json.loads(payload)
        if event == "intent":
            action["status"] = "dispatch_unknown"
        feedback = self.backend.state(action["arm"])
        self.store.record(episode, "feedback", id=action_id, feedback=feedback)
        return dict(action, episode=episode, feedback=feedback)

    def stop(self, episode, arm, kind):
        self.backend.stop(arm, kind)
        if episode is None:
            episode = self.store.begin("device", "stop")
        self.store.record(episode, "stop_submitted", arm=arm, command_kind=kind)
        return dict(status="stop_submitted", episode=episode, arm=arm, kind=kind)
