"""Independent outcome entry from the person who inspected the physical evidence."""

import argparse
import getpass
import os
from .learning import Learning
from .store import Store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode")
    p.add_argument("outcome", choices=["success", "failure", "unknown"])
    p.add_argument("explanation")
    p.add_argument("--ref", type=int, action="append", default=[])
    p.add_argument("--reviewer", default=getpass.getuser())
    p.add_argument("--signature")
    p.add_argument(
        "--export", help="Write canonical bytes for an independent reviewer to sign"
    )
    a = p.parse_args()
    learning = Learning(Store(os.environ.get("EMBODIED_HOME", ".state")))
    args = a.episode, a.outcome, a.ref, a.reviewer, a.explanation
    if a.export:
        from pathlib import Path

        with Path(a.export).open("xb") as out:
            out.write(learning.review_payload(*args))
    else:
        print(learning.review(*args, signature=a.signature))


if __name__ == "__main__":
    main()
