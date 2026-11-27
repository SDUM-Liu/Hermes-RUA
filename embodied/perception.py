from .tools import fields, array, TEXT


def add_tools(catalog):
    def project(frame, pixel, assumed_z_mm):
        from .geometry import project_top_pixel

        return project_top_pixel(frame, pixel, assumed_z_mm)

    def triangulate(metadata, right_arm, top_pixel, right_wrist_pixel):
        from .geometry import triangulate_right_base

        return triangulate_right_base(metadata, right_arm, top_pixel, right_wrist_pixel)

    def estimate(bundle):
        import json
        from pathlib import Path
        from .depth import estimate

        root = Path(bundle)
        return estimate(json.loads((root / "manifest.json").read_text()), root)

    obj = {"type": "object"}
    pixel = array(2, {"type": "number"})
    catalog.add(
        "project",
        "Intersect a calibrated source pixel with explicit height planes (mm).",
        fields(
            frame=obj,
            pixel=pixel,
            assumed_z_mm={
                "type": "array",
                "items": {"type": "number"},
                "minItems": 1,
                "maxItems": 4,
            },
        ),
        project,
    )
    catalog.add(
        "triangulate",
        "Estimate a right-base point from timestamped calibrated views and SDK metadata.",
        fields(metadata=obj, right_arm=obj, top_pixel=pixel, right_wrist_pixel=pixel),
        triangulate,
    )
    catalog.add(
        "depth",
        "Estimate approach geometry from a local calibrated depth bundle.",
        fields(bundle=TEXT),
        estimate,
    )
