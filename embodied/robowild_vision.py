"""Expose verified RoboWild RGB frames as native Hermes image tool results."""

import base64
from hashlib import sha256
import io
import json
from pathlib import Path


VISUAL_TOOLS = {"embodied_observe", "embodied_observe_views", "embodied_frame", "embodied_compare",
                "embodied_sim_pixel_view"}


def _image_part(frame):
    from PIL import Image

    raw = Path(frame["path"]).read_bytes()
    if sha256(raw).hexdigest() != frame["digest"]:
        raise ValueError("observation digest mismatch")
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if image.format != "PNG" or image.mode != "RGB" or image.size != (frame["width"], frame["height"]):
            raise ValueError("RGB image does not match its archived format or dimensions")
    url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def visual_result(name, args, reply, dispatch):
    """Return the ordinary JSON reply or a Hermes envelope containing the same metadata and pixels."""
    value = reply["result"]
    multi = name == "embodied_observe_views"
    if multi:
        value = dict(value)
        entries = list(value.items())
    elif name == "embodied_compare":
        entries = list(zip(("earlier", "later"), value, strict=True))
    else:
        entries = [(value.get("camera", "frame"), value)]

    parts = []
    media = []
    for label, item in entries:
        if item.get("available") is False or item.get("source") not in {"robowild", "piper_sim", "piper"} or item.get("mime") != "image/png":
            continue
        try:
            frame = item
            if name in {"embodied_observe", "embodied_observe_views", "embodied_sim_pixel_view"}:
                resolved = dispatch("embodied_frame", {"episode": args["episode"], "ref": item["ref"]})
                if not resolved["ok"]:
                    raise ValueError(resolved["message"])
                frame = resolved["result"]
                if frame["digest"] != item["digest"]:
                    raise ValueError("capture and resolved frame digests differ")
            part = _image_part(frame)
        except (KeyError, OSError, ValueError) as exc:
            if not multi:
                return json.dumps({"ok": False, "code": type(exc).__name__, "message": str(exc)})
            value[label] = {**item, "available": False, "error": str(exc)}
            continue
        ref = args[label] if name == "embodied_compare" else item.get("ref", args.get("ref"))
        metadata = {"label": label, "camera": frame["camera"], "ref": ref, "digest": frame["digest"]}
        from .record_events import event

        event(
            "tool.media",
            episode_id=args["episode"],
            ordinal=len(media),
            frame=metadata,
            capture_id=frame.get("capture_id"),
            sensor_timestamp=frame.get("sensor_time_s"),
            parent_digest=frame.get("parent_rgb_sha256"),
            parent_ref=frame.get("parent_rgb_ref"),
            crop=frame.get("crop_source_ltrb_exclusive"),
            zoom=frame.get("zoom"),
        )
        media.append(metadata)
        parts.extend(({"type": "text", "text": json.dumps(metadata)}, part))

    text = json.dumps({**reply, "result": value}, allow_nan=False)
    if not parts:
        return text
    return {
        "_multimodal": True,
        "content": [{"type": "text", "text": text}, *parts],
        "text_summary": text,
        "meta": {"native_vision": True, "frames": media},
    }
