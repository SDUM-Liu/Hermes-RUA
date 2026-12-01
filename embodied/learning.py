"""Evidence and immutable skill revisions, independent of Hermes user memory."""

from hashlib import sha256
import json
import re
from .observations import observation
from .tools import TEXT, INT, fields


class Learning:
    def __init__(self, store, trust_file="/etc/embodied-agent/reviewers.json"):
        self.store = store
        self.trust_file = trust_file
        with store.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, episode TEXT REFERENCES episodes, kind TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS memory_provenance(id INTEGER PRIMARY KEY REFERENCES memories, payload TEXT);
            CREATE TABLE IF NOT EXISTS revisions(name TEXT, rev INTEGER, body TEXT, origin TEXT, tested INTEGER DEFAULT 0, verified INTEGER DEFAULT 0, PRIMARY KEY(name,rev));
            CREATE TABLE IF NOT EXISTS trials(episode TEXT PRIMARY KEY REFERENCES episodes, name TEXT, rev INTEGER, start_seq INTEGER, FOREIGN KEY(name,rev) REFERENCES revisions(name,rev));
            CREATE TABLE IF NOT EXISTS evaluations(episode TEXT PRIMARY KEY REFERENCES trials, outcome TEXT, refs TEXT, reviewer TEXT, explanation TEXT);
            CREATE TABLE IF NOT EXISTS rehearsals(episode TEXT, ref INTEGER, path TEXT, expected TEXT, name TEXT, rev INTEGER, PRIMARY KEY(episode,ref,path));
            CREATE TABLE IF NOT EXISTS signed_reviews(episode TEXT PRIMARY KEY, payload BLOB, signature TEXT);
            CREATE TABLE IF NOT EXISTS activations(seq INTEGER PRIMARY KEY,name TEXT,rev INTEGER,stamp TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS active(name TEXT PRIMARY KEY, rev INTEGER, FOREIGN KEY(name,rev) REFERENCES revisions(name,rev));
            """)

        from pathlib import Path

        with self.store.connect() as db:
            for doc in sorted((Path(__file__).parent / "skills").glob("*/SKILL.md")):
                name, body = doc.parent.name, doc.read_text()
                origin = "local-source:" + name
                db.execute(
                    "insert into revisions(name,rev,body,origin) "
                    "select ?,coalesce((select max(rev) from revisions where name=?),0)+1,?,? "
                    "where not exists(select 1 from revisions where name=? and origin=? and body=?)",
                    (name, name, body, origin, name, origin, body),
                )

    def remember(self, episode, kind, body, refs=()):
        sources = []
        for ref in refs:
            frame = observation(self.store, episode, ref)
            sources.append(
                {k: frame[k] for k in ("source", "camera", "stamp", "digest")}
                | {"ref": ref}
            )
        with self.store.connect() as db:
            key = db.execute(
                "insert into memories(episode,kind,body) values(?,?,?)",
                (episode, kind, body),
            ).lastrowid
            db.execute(
                "insert into memory_provenance values(?,?)",
                (key, json.dumps(self.store.context | {"observations": sources})),
            )
            return key

    def recall(self, query):
        with self.store.connect() as db:
            return [
                dict(
                    episode=e,
                    kind=k,
                    body=b,
                    provenance=json.loads(origin) if origin else None,
                )
                for e, k, b, origin in db.execute(
                    "select m.episode,m.kind,m.body,coalesce(p.payload,(select payload from events "
                    "where episode=m.episode and kind='episode_start' order by seq limit 1)) "
                    "from memories m left join memory_provenance p on p.id=m.id "
                    "where instr(lower(m.body),lower(?))>0 order by m.id desc limit 20",
                    (query,),
                )
            ]

    def revise(self, name, body, origin):
        if not re.fullmatch("[a-z0-9][a-z0-9-]{0,63}", name):
            raise ValueError("invalid skill name")
        with self.store.connect() as db:
            row = db.execute(
                "insert into revisions(name,rev,body,origin) select ?,coalesce(max(rev),0)+1,?,? from revisions where name=? returning rev",
                (name, body, origin, name),
            ).fetchone()
            return row[0]

    def load(self, name, rev):
        with self.store.connect() as db:
            row = db.execute(
                "select body,origin,tested,verified from revisions where name=? and rev=?",
                (name, rev),
            ).fetchone()
            if row is None:
                raise ValueError("unknown revision")
            return dict(
                name=name,
                rev=rev,
                body=row[0],
                origin=row[1],
                tested=bool(row[2]),
                verified=bool(row[3]),
            )

    def discover(self):
        with self.store.connect() as db:
            return [
                dict(name=n, latest=r, active=a)
                for n, r, a in db.execute(
                    "select r.name,max(r.rev),a.rev from revisions r left join active a on a.name=r.name group by r.name order by r.name"
                )
            ]

    def evaluate(self, name, rev):
        body = self.load(name, rev)["body"]
        for section in ("## Applicability", "## Method", "## Limitations"):
            if section not in body:
                raise ValueError("missing " + section)
        with self.store.connect() as db:
            db.execute(
                "update revisions set tested=1 where name=? and rev=?", (name, rev)
            )
        return {
            "offline": "format_checked",
            "sha256": sha256(body.encode()).hexdigest(),
        }

    def bind(self, episode, name, rev):
        with self.store.connect() as db:
            db.execute(
                "insert into trials select ?,?,?,coalesce(max(seq),0) from events",
                (episode, name, rev),
            )
        return self.load(name, rev)

    def check_trial(self, episode, ref, path, expected):
        """Replay one observable predicate against an actual FakeBackend event."""
        with self.store.connect() as db:
            row = db.execute(
                "select t.name,t.rev,e.kind,e.payload from trials t join events e on t.episode=e.episode where t.episode=? and e.seq=? and e.seq>t.start_seq",
                (episode, ref),
            ).fetchone()
            if not row:
                raise ValueError("missing event in pinned trial")
            event = json.loads(row[3])
            if row[2] == "observation" and event.get("source") == "fake":
                observation(self.store, episode, ref)
                measured = event
            elif (
                row[2] in ("feedback", "receipt")
                and event.get("feedback", {}).get("source") == "fake"
            ):
                measured = event["feedback"]
            else:
                raise ValueError(
                    "expected simulated observation or controller feedback"
                )
            value = measured
            for field in path.split("."):
                value = value[field]
            if value != expected:
                raise ValueError("offline replay predicate did not match")
            db.execute(
                "insert or replace into rehearsals values(?,?,?,?,?,?)",
                (episode, ref, path, json.dumps(expected), row[0], row[1]),
            )
            return dict(episode=episode, ref=ref, matched=True)

    def review_payload(self, episode, outcome, refs, reviewer, explanation):
        with self.store.connect() as db:
            row = db.execute(
                "select t.name,t.rev,r.body from trials t join revisions r on r.name=t.name and r.rev=t.rev where episode=?",
                (episode,),
            ).fetchone()
        if not row:
            raise ValueError("unknown trial")
        frames = [
            dict(
                ref=i,
                **{
                    k: v
                    for k, v in observation(self.store, episode, i).items()
                    if k in ("stamp", "camera", "digest", "source")
                },
            )
            for i in refs
        ]
        value = dict(
            episode=episode,
            outcome=outcome,
            reviewer=reviewer,
            explanation=explanation,
            skill=row[0],
            rev=row[1],
            skill_sha256=sha256(row[2].encode()).hexdigest(),
            frames=frames,
        )
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()

    def review(self, episode, outcome, refs, reviewer, explanation, signature=None):
        if (
            outcome not in ("success", "failure", "unknown")
            or not reviewer.strip()
            or not explanation.strip()
        ):
            raise ValueError("invalid independent review")
        with self.store.connect() as db:
            trial = db.execute(
                "select name,rev,start_seq from trials where episode=?", (episode,)
            ).fetchone()
            if not trial:
                raise ValueError("episode is not bound to a revision")
            if outcome == "success" and not refs:
                raise ValueError("physical evidence required")
            for ref in refs:
                item = observation(self.store, episode, ref)
                if item["source"] != "piper" or ref <= trial[2]:
                    raise ValueError("need physical evidence from this trial")
            if outcome == "success":
                import base64
                from pathlib import Path
                from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                    Ed25519PublicKey,
                )

                if not db.execute(
                    "select 1 from rehearsals where name=? and rev=? limit 1", trial[:2]
                ).fetchone():
                    raise ValueError("revision requires an offline rehearsal")
                if not signature:
                    raise ValueError("independent Ed25519 review signature required")
                keys = json.loads(Path(self.trust_file).read_text())
                pub = Ed25519PublicKey.from_public_bytes(
                    base64.b64decode(keys[reviewer], validate=True)
                )
                payload = self.review_payload(
                    episode, outcome, refs, reviewer, explanation
                )
                pub.verify(base64.b64decode(signature, validate=True), payload)
                db.execute(
                    "insert into signed_reviews values(?,?,?)",
                    (episode, payload, signature),
                )
            db.execute(
                "insert into evaluations values(?,?,?,?,?)",
                (episode, outcome, json.dumps(refs), reviewer, explanation),
            )
            db.execute(
                "insert into memories(episode,kind,body) values(?,?,?)",
                (episode, outcome, explanation),
            )
            if outcome == "success":
                db.execute(
                    "update revisions set verified=1 where name=? and rev=?", trial[:2]
                )
        return {"outcome": outcome}

    def activate(self, name, rev):
        with self.store.connect() as db:
            db.execute("insert into activations(name,rev) values(?,?)", (name, rev))
            db.execute("insert or replace into active values(?,?)", (name, rev))
        return self.load(name, rev)


def add_tools(catalog):
    learning = Learning(catalog.runtime.store)
    memory_schema = fields(
        episode=TEXT, kind={"enum": ["semantic", "failure", "reflection"]}, body=TEXT
    )
    memory_schema["properties"]["refs"] = {"type": "array", "items": INT}
    catalog.add(
        "remember",
        "Store episode-linked experience with optional observation references.",
        memory_schema,
        learning.remember,
    )
    catalog.add(
        "recall",
        "Search experiences across sessions.",
        fields(query=TEXT),
        learning.recall,
    )
    catalog.add(
        "skills",
        "Discover skill revisions and active versions.",
        fields(),
        learning.discover,
    )
    catalog.add(
        "skill_load",
        "Read a particular immutable skill revision.",
        fields(name=TEXT, rev=INT),
        learning.load,
    )

    def candidate(episode, name, body):
        if not catalog.runtime.store.recent(episode):
            raise ValueError("candidate requires a recorded source episode")
        return learning.revise(name, body, "episode:" + episode)

    catalog.add(
        "skill_revise",
        "Create an evidence-linked candidate revision.",
        fields(episode=TEXT, name=TEXT, body=TEXT),
        candidate,
    )
    catalog.add(
        "skill_evaluate",
        "Check candidate format offline.",
        fields(name=TEXT, rev=INT),
        learning.evaluate,
    )
    catalog.add(
        "skill_bind",
        "Pin a revision to a trial episode.",
        fields(episode=TEXT, name=TEXT, rev=INT),
        learning.bind,
    )
    catalog.add(
        "skill_replay",
        "Verify a named observable predicate against a recorded fake trial.",
        fields(episode=TEXT, ref=INT, path=TEXT, expected={}),
        learning.check_trial,
    )
    catalog.add(
        "skill_activate",
        "Select the active skill revision.",
        fields(name=TEXT, rev=INT),
        learning.activate,
    )
