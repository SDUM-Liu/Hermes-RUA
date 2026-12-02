import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4


class Store:
    def __init__(self, home):
        self.context = {}
        self.home = Path(home)
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS episodes(id TEXT PRIMARY KEY, session TEXT, goal TEXT);
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, episode TEXT REFERENCES episodes(id), stamp REAL, kind TEXT, payload TEXT);
                CREATE INDEX IF NOT EXISTS event_episode ON events(episode,seq);
            """)

    def connect(self):
        from contextlib import contextmanager

        @contextmanager
        def transaction():
            db = sqlite3.connect(self.home / "episodes.sqlite", timeout=10)
            db.execute("pragma foreign_keys=on")
            try:
                with db:
                    yield db
            finally:
                db.close()

        return transaction()

    def begin(self, session, goal):
        episode = uuid4().hex
        with self.connect() as db:
            db.execute("insert into episodes values(?,?,?)", (episode, session, goal))
        self.record(episode, "episode_start", session=session, goal=goal)
        return episode

    def record(self, episode, event_kind, **payload):
        from .record_events import event

        event(
            event_kind,
            episode_id=episode,
            action_id=payload.get("id"),
            payload=payload,
            configuration=self.context if event_kind == "episode_start" else None,
        )
        with self.connect() as db:
            return db.execute(
                "insert into events(episode,stamp,kind,payload) values(?,?,?,?)",
                (
                    episode,
                    time.time(),
                    event_kind,
                    json.dumps(self.context | payload, allow_nan=False),
                ),
            ).lastrowid

    def recent(self, episode, limit=20):
        with self.connect() as db:
            rows = db.execute(
                "select seq,stamp,kind,payload from events where episode=? order by seq desc limit ?",
                (episode, min(100, max(1, limit))),
            ).fetchall()
        return [
            dict(seq=i, stamp=t, kind=k, payload=json.loads(p))
            for i, t, k, p in reversed(rows)
        ]

    def sessions(self, session):
        with self.connect() as db:
            return [
                dict(id=i, goal=g)
                for i, g in db.execute(
                    "select id,goal from episodes where session=? order by rowid desc limit 50",
                    (session,),
                )
            ]
