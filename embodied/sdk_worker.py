import json
import os
import sys

from .piper import PiperBackend


def main():
    # SDK prints to stdout. Preserve the protocol descriptor before importing it.
    wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    with open(sys.argv[1]) as f:
        config = json.load(f)
    backend = None
    pending = {}
    writable = False
    try:
        for line in sys.stdin:
            request = None
            try:
                request, method, args = json.loads(line)
                if method not in ("open", "state", "submit", "feedback", "stop"):
                    raise ValueError("unknown SDK operation")
                if backend is None:
                    writable = method == "open"
                    backend = PiperBackend.connect(
                        config["interfaces"],
                        config["transforms"],
                        config["lock_dirs"] if method == "open" else [],
                    )
                if method in ("submit", "stop") and not writable:
                    raise PermissionError("passive SDK reader")
                if method == "submit":
                    pending[args[0]] = args[1]
                result = True if method == "open" else getattr(backend, method)(*args)
                if method == "stop":
                    pending.pop(args[0], None)
                if method == "feedback" and result[1]:
                    pending.pop(args[0]["arm"], None)
                reply = {"result": result}
            except Exception as exc:
                reply = {"error": str(exc)}
            print(json.dumps(dict(request=request, **reply)), file=wire)
    finally:
        if backend:
            try:
                for arm, kind in pending.items():
                    try:
                        backend.stop(arm, kind)
                    except Exception as exc:
                        print("stop unconfirmed", arm, exc, file=sys.stderr)
            finally:
                backend.resources.close()


if __name__ == "__main__":
    main()
