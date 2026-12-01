from hashlib import sha256
import json
from uuid import uuid4


def capture(runtime, episode, camera, channel="rgb"):
    extra = {}
    if hasattr(runtime.backend, "capture"):
        data, mime, stamp, extra = runtime.backend.capture(camera, channel)
    else:
        data, mime, stamp = runtime.backend.image(camera)
    digest = sha256(data).hexdigest()
    directory = runtime.store.home / "frames"
    directory.mkdir(exist_ok=True)
    path = directory / digest
    if not path.exists():
        tmp = directory / uuid4().hex
        tmp.write_bytes(data)
        tmp.replace(path)
    provenance = dict(
        camera=camera,
        stamp=stamp,
        digest=digest,
        mime=mime,
        source=runtime.backend.name,
    )
    if hasattr(runtime.backend, "frame_info"):
        provenance.update(runtime.backend.frame_info(camera, data))
    provenance.update(extra)
    event = runtime.store.record(episode, "observation", **provenance)
    return dict(ref=event, **provenance)


def observation(store, episode, ref):
    with store.connect() as db:
        record = db.execute(
            "select payload from events where seq=? and episode=? and kind='observation'",
            (ref, episode),
        ).fetchone()
    if not record:
        raise ValueError("unknown observation in episode")
    item = json.loads(record[0])
    path = store.home / "frames" / item["digest"]
    if sha256(path.read_bytes()).hexdigest() != item["digest"]:
        raise ValueError("observation digest mismatch")
    return dict(item, path=str(path.resolve()))
