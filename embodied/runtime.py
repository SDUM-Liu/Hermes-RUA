"""Record commands and expose device observations."""

import json
import time
from subprocess import TimeoutExpired
from uuid import uuid4


class Runtime:
    def __init__(self, backend, store):
        self.backend = backend
        self.store = store

    def submit(self, episode, arm, kind, **target):
        if episode is None:
            episode = self.store.begin("device", kind)
        action = dict(
            environment=self.backend.name,
            id=uuid4().hex,
            arm=arm,
            kind=kind,
            target=target,
            issued=time.time(),
        )
        self.store.record(episode, "intent", **action)
        try:
            if hasattr(self.backend, "submit_action"):
                receipt = self.backend.submit_action(action)
            else:
                from .record_events import scope, event

                with scope(action_id=action["id"], episode_id=episode):
                    event("action.dispatch", arm=arm, command=kind)
                    receipt = self.backend.submit(arm, kind, target)
        except (TimeoutError, TimeoutExpired, ConnectionError) as exc:
            result = dict(
                action, episode=episode, status="dispatch_unknown", error=str(exc)
            )
            self.store.record(
                episode,
                "receipt",
                **{k: v for k, v in result.items() if k != "episode"},
            )
            return result
        except Exception as exc:
            self.store.record(
                episode, "receipt", **action, status="dispatch_error", error=str(exc)
            )
            raise
        self.store.record(
            episode, "receipt", **action, status="submitted", receipt=receipt
        )
        return dict(action, episode=episode, status="submitted", receipt=receipt)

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
        if action.get("environment", self.backend.name) != self.backend.name:
            raise ValueError("action belongs to another backend")
        try:
            if hasattr(self.backend, "feedback"):
                feedback = self.backend.feedback(action_id)
            else:
                feedback = self.backend.state(action["arm"])
                feedback = dict(
                    feedback, association="current arm sample", sampled_at=time.time()
                )
        except Exception as exc:
            feedback = dict(
                status="feedback_unavailable",
                source=self.backend.name,
                sampled_at=time.time(),
                error=f"{type(exc).__name__}: {exc}",
            )
        self.store.record(episode, "feedback", id=action_id, feedback=feedback)
        return dict(action, episode=episode, feedback=feedback)

    def stop(self, episode, arm, kind):
        if episode is None:
            episode = self.store.begin("device", "stop")
        try:
            receipt = self.backend.stop(arm, kind)
        except (TimeoutError, TimeoutExpired, ConnectionError) as exc:
            self.store.record(
                episode, "stop_unknown", arm=arm, command_kind=kind, error=str(exc)
            )
            return dict(
                status="dispatch_unknown",
                episode=episode,
                arm=arm,
                kind=kind,
                error=str(exc),
            )
        except Exception as exc:
            self.store.record(
                episode, "stop_error", arm=arm, command_kind=kind, error=str(exc)
            )
            raise
        self.store.record(
            episode, "stop_submitted", arm=arm, command_kind=kind, receipt=receipt
        )
        return dict(
            status="stop_submitted",
            episode=episode,
            arm=arm,
            kind=kind,
            receipt=receipt,
        )
