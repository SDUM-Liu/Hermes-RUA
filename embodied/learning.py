"""Evidence and immutable skill revisions, independent of Hermes user memory."""
from hashlib import sha256
import json
import re
from .observations import observation
from .tools import TEXT, INT, fields


class Learning:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, episode TEXT REFERENCES episodes, kind TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS revisions(name TEXT, rev INTEGER, body TEXT, origin TEXT, tested INTEGER DEFAULT 0, verified INTEGER DEFAULT 0, PRIMARY KEY(name,rev));
            CREATE TABLE IF NOT EXISTS trials(episode TEXT PRIMARY KEY REFERENCES episodes, name TEXT, rev INTEGER, start_seq INTEGER, FOREIGN KEY(name,rev) REFERENCES revisions(name,rev));
            CREATE TABLE IF NOT EXISTS evaluations(episode TEXT PRIMARY KEY REFERENCES trials, outcome TEXT, refs TEXT, reviewer TEXT, explanation TEXT);
            CREATE TABLE IF NOT EXISTS activations(seq INTEGER PRIMARY KEY,name TEXT,rev INTEGER,stamp TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS active(name TEXT PRIMARY KEY, rev INTEGER, FOREIGN KEY(name,rev) REFERENCES revisions(name,rev));
            """)

        from pathlib import Path
        with self.store.connect() as db:
            for doc in sorted((Path(__file__).parent / "skills").glob("*/SKILL.md")):
                db.execute("insert or ignore into revisions(name,rev,body,origin) values(?,1,?,?)",
                           (doc.parent.name,doc.read_text(),"local-source:"+doc.parent.name))

    def remember(self,episode,kind,body):
        with self.store.connect() as db:
            return db.execute("insert into memories(episode,kind,body) values(?,?,?)",(episode,kind,body)).lastrowid

    def recall(self,query):
        with self.store.connect() as db:
            return [dict(episode=e,kind=k,body=b) for e,k,b in db.execute("select episode,kind,body from memories where instr(lower(body),lower(?))>0 order by id desc limit 20",(query,))]

    def revise(self,name,body,origin):
        if not re.fullmatch("[a-z0-9][a-z0-9-]{0,63}",name):
            raise ValueError("invalid skill name")
        with self.store.connect() as db:
            db.execute("begin immediate")
            rev = db.execute("select coalesce(max(rev),0)+1 from revisions where name=?",(name,)).fetchone()[0]
            db.execute("insert into revisions(name,rev,body,origin) values(?,?,?,?)",(name,rev,body,origin))
            return rev

    def load(self,name,rev):
        with self.store.connect() as db:
            row = db.execute("select body,origin,tested,verified from revisions where name=? and rev=?",(name,rev)).fetchone()
            if row is None: raise ValueError("unknown revision")
            return dict(name=name,rev=rev,body=row[0],origin=row[1],tested=bool(row[2]),verified=bool(row[3]))

    def discover(self):
        with self.store.connect() as db:
            return [dict(name=n,latest=r,active=a) for n,r,a in db.execute("select r.name,max(r.rev),a.rev from revisions r left join active a on a.name=r.name group by r.name order by r.name")]

    def evaluate(self,name,rev):
        body = self.load(name,rev)["body"]
        for section in ("## Applicability","## Method","## Limitations"):
            if section not in body:
                raise ValueError("missing "+section)
        with self.store.connect() as db:
            db.execute("update revisions set tested=1 where name=? and rev=?",(name,rev))
        return {"offline":"format_checked","sha256":sha256(body.encode()).hexdigest()}

    def bind(self,episode,name,rev):
        with self.store.connect() as db:
            db.execute("begin immediate")
            if db.execute("select tested from revisions where name=? and rev=?",(name,rev)).fetchone() != (1,):
                raise ValueError("revision must pass offline evaluation")
            seq = db.execute("select coalesce(max(seq),0) from events").fetchone()[0]
            db.execute("insert into trials values(?,?,?,?)",(episode,name,rev,seq))
        return self.load(name,rev)

    def review(self,episode,outcome,refs,reviewer,explanation):
        if outcome not in ("success","failure","unknown") or not reviewer.strip() or not explanation.strip():
            raise ValueError("invalid independent review")
        with self.store.connect() as db:
            db.execute("begin immediate")
            trial = db.execute("select name,rev,start_seq from trials where episode=?",(episode,)).fetchone()
            if not trial: raise ValueError("episode is not bound to a revision")
            if outcome == "success" and not refs: raise ValueError("physical evidence required")
            for ref in refs:
                item = observation(self.store,episode,ref)
                if item["source"] != "piper" or ref <= trial[2]: raise ValueError("need physical evidence from this trial")
            db.execute("insert into evaluations values(?,?,?,?,?)",(episode,outcome,json.dumps(refs),reviewer,explanation))
            db.execute("insert into memories(episode,kind,body) values(?,?,?)",(episode,outcome,explanation))
            if outcome == "success":
                db.execute("update revisions set verified=1 where name=? and rev=?",trial[:2])
        return {"outcome":outcome}

    def activate(self,name,rev):
        with self.store.connect() as db:
            db.execute("begin immediate")
            row = db.execute("select verified from revisions where name=? and rev=?",(name,rev)).fetchone()
            if row != (1,): raise ValueError("revision has no independent physical success")
            db.execute("insert into activations(name,rev) values(?,?)",(name,rev))
            db.execute("insert or replace into active values(?,?)",(name,rev))
        return self.load(name,rev)


def add_tools(catalog):
    learning = Learning(catalog.runtime.store)
    catalog.add("remember","Store episode-linked experience.",fields(episode=TEXT,kind={"enum":["semantic","failure","reflection"]},body=TEXT),learning.remember)
    catalog.add("recall","Search experiences across sessions.",fields(query=TEXT),learning.recall)
    catalog.add("skills","Discover skill revisions and active versions.",fields(),learning.discover)
    catalog.add("skill_load","Read a particular immutable skill revision.",fields(name=TEXT,rev=INT),learning.load)
    def candidate(episode,name,body):
        if not catalog.runtime.store.recent(episode):
            raise ValueError("candidate requires a recorded source episode")
        return learning.revise(name,body,"episode:"+episode)
    catalog.add("skill_revise","Create an evidence-linked candidate revision.",fields(episode=TEXT,name=TEXT,body=TEXT),candidate)
    catalog.add("skill_evaluate","Check candidate format offline.",fields(name=TEXT,rev=INT),learning.evaluate)
    catalog.add("skill_bind","Pin an evaluated revision to a trial episode.",fields(episode=TEXT,name=TEXT,rev=INT),learning.bind)
    catalog.add("skill_activate","Promote or roll back to an independently verified revision.",fields(name=TEXT,rev=INT),learning.activate)
