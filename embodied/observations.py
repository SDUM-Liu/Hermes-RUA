from hashlib import sha256
import json
import os
from uuid import uuid4


def capture(runtime, episode, camera, channel="rgb"):
    extra = {}
    paired = None
    if channel == "rgbd":
        if hasattr(runtime.backend, "capture_rgbd"):
            paired = runtime.backend.capture_rgbd(camera)
        channel = "rgb"
    if paired is not None:
        import io
        import numpy as np
        data, mime, stamp, extra, depth = paired
        archive = io.BytesIO()
        np.save(archive, np.asarray(depth, dtype=np.float32), allow_pickle=False)
        payload = archive.getvalue()
        depth_digest = sha256(payload).hexdigest()
        directory = runtime.store.home / "frames"
        directory.mkdir(exist_ok=True)
        tmp = directory / uuid4().hex
        tmp.write_bytes(payload)
        tmp.replace(directory / depth_digest)
        extra = dict(extra, aligned_depth=dict(sha256=depth_digest, kind="axis_z_m",stamp=stamp))
    elif (
        runtime.backend.name == "piper"
        and channel == "rgb"
        and os.environ.get("EAF_CAMERA_SOCKET_DIR")
    ):
        from .camera_source import read

        data, mime, stamp, extra = read(camera)
    elif hasattr(runtime.backend, "capture"):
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
    from .record_events import event as emit, enabled

    if enabled() and channel == "rgb":
        emit(
            "observation.rgb",
            episode_id=episode,
            ref=event,
            camera=camera,
            capture_id=extra.get("capture_id"),
            provenance=provenance,
            blob=data,
        )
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
