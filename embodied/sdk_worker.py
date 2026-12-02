"""Perform one SDK request using a private input/output pipe."""

import json
import os
import sys
import time
from .piper import PiperBackend


def main():
    wire = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    try:
        with open(sys.argv[1]) as f:
            cfg = json.load(f)
        method, args, *trace = json.load(sys.stdin)
        from .record_events import context, event

        context.set(trace[0] if trace else {})
        arm = args[0]
        backend = PiperBackend.connect({arm: cfg["interfaces"][arm]}, cfg["transforms"])
        with backend.resources:
            if method == "state":
                # Collect the first six CAN fragments on this new reader.
                for _ in range(16):
                    result = backend.state(arm)
                    if result["feedback_coherent"]:
                        break
                    time.sleep(0.015)
            elif method == "submit":
                event("sdk.submit.start", arm=arm, args=args)
                result = backend.submit(*args)
                event("sdk.submit.return", arm=arm, physical_completion="unknown")
            elif method == "stop":
                result = backend.stop(*args)
            else:
                raise ValueError("unknown SDK method")
        reply = {"result": result}
    except Exception as exc:
        reply = {"error": str(exc)}
    with wire:
        json.dump(reply, wire)


if __name__ == "__main__":
    main()
