"""Prepare a derived RGB crop with optional source-coordinate markings."""

import hashlib
import io
import os
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont


def render(measurements, rgb_ref, box=None, zoom=1, grid_px=None, marks=None):
    original, pixels = measurements.rgb(rgb_ref)
    w, h = original["width"], original["height"]
    box = [0, 0, w, h] if box is None else box
    if len(box) != 4 or any(type(k) is not int for k in box):
        raise ValueError("Expected four integer source coordinates")
    left, top, right, bottom = box
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("Crop must be a nonempty rectangle within the source")
    if type(zoom) is not int or zoom not in (1, 2, 3, 4):
        raise ValueError("zoom must be a supported integer scaling factor")
    if grid_px is not None and (type(grid_px) is not int or grid_px < 1):
        raise ValueError("grid_px must be a positive integer in original-image pixels")
    image = Image.fromarray(pixels).crop(tuple(box))
    if zoom != 1:
        image = image.resize(
            (image.width * zoom, image.height * zoom), Image.Resampling.NEAREST
        )
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    def center(u, v):
        return ((u - left + 0.5) * zoom - 0.5, (v - top + 0.5) * zoom - 0.5)

    if grid_px is not None:
        for u in range(left + ((-left) % grid_px), right, grid_px):
            x, _ = center(u, top)
            draw.line((x, 0, x, image.height - 1), fill=(96, 196, 243))
            draw.text(
                (x + 2, 0),
                str(u),
                font=font,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
        for v in range(top + ((-top) % grid_px), bottom, grid_px):
            _, y = center(left, v)
            draw.line((0, y, image.width - 1, y), fill=(96, 196, 243))
            draw.text(
                (2, y + 1),
                str(v),
                font=font,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
    for index, point in enumerate(marks or []):
        if (
            len(point) != 2
            or any(type(x) is not int for x in point)
            or not (left <= point[0] < right and top <= point[1] < bottom)
        ):
            raise ValueError(
                "Each mark must be an integer source-image [u,v] inside the crop"
            )
        x, y = center(*point)
        draw.line((x - 5, y, x + 5, y), fill=(255, 80, 135), width=2)
        draw.line((x, y - 5, x, y + 5), fill=(255, 80, 135), width=2)
        draw.text(
            (x + 6, y + 1),
            str(index + 1),
            font=font,
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    out = io.BytesIO()
    image.save(out, format="PNG")
    data = out.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    directory = measurements.store.home / "frames"
    path = directory / digest
    if not path.exists():
        tmp = directory / uuid4().hex
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    metadata = {
        k: original[k]
        for k in (
            "source",
            "camera",
            "sensor",
            "run_id",
            "sequence",
            "frame_id",
            "stamp",
        )
        if k in original
    }
    metadata.update(
        mime="image/png",
        channel="derived_rgb",
        digest=digest,
        width=image.width,
        height=image.height,
        parent_rgb_ref=rgb_ref,
        parent_rgb_sha256=original["digest"],
        source_shape_hw=[h, w],
        crop_source_ltrb_exclusive=box,
        zoom=zoom,
        grid_spacing_source_px=grid_px,
        marked_source_uv=marks or [],
        derived_pixel_to_source_uv="u=left+(x+0.5)/zoom-0.5, v=top+(y+0.5)/zoom-0.5",
    )
    # A fresh derived event preserves its own transform; native RGB-D refs remain separate.
    ref = measurements.store.record(measurements.episode, "observation", **metadata)
    return dict(**metadata, ref=ref, path=str(path))
