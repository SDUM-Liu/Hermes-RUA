"""Independent outcome entry from the person who inspected the physical evidence."""
import argparse
import getpass
import os
from .learning import Learning
from .store import Store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode")
    p.add_argument("outcome", choices=["success","failure","unknown"])
    p.add_argument("explanation")
    p.add_argument("--ref", type=int, action="append", default=[])
    a = p.parse_args()
    print(Learning(Store(os.environ.get("EMBODIED_HOME",".state"))).review(
        a.episode,a.outcome,a.ref,getpass.getuser(),a.explanation))


if __name__ == "__main__": main()
