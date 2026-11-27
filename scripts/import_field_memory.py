"""Verify historical source hashes before importing scoped observations from prior field work."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from embodied.learning import Learning
from embodied.store import Store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("home", type=Path)
    a = p.parse_args()
    store = Store(a.home)
    Learning(store)
    cases = json.loads(
        (
            Path(__file__).resolve().parents[1] / "architecture/field-cases.json"
        ).read_text()
    )
    for case in cases:
        for ref, digest in case["files"].items():
            if sha256((a.source / ref).read_bytes()).hexdigest() != digest:
                raise ValueError("source evidence changed: " + ref)
        with store.connect() as db:
            db.execute("begin immediate")
            key = "archive-" + case["id"]
            if db.execute("select 1 from episodes where id=?", (key,)).fetchone():
                continue
            db.execute(
                "insert into episodes values(?,?,?)",
                (key, "field-history", case["goal"]),
            )
            db.execute(
                "insert into events(episode,stamp,kind,payload) values(?,?,?,?)",
                (
                    key,
                    time.time(),
                    "historical_review",
                    json.dumps(case, ensure_ascii=False),
                ),
            )
            for kind, text in case["memories"].items():
                db.execute(
                    "insert into memories(episode,kind,body) values(?,?,?)",
                    (key, kind, text),
                )
            db.execute(
                "update revisions set origin=? where name=? and rev=1",
                ("episode:" + key, case["skill"]),
            )
        print(key)


if __name__ == "__main__":
    main()
