---
name: stereo-object-metrology
description: Reconstruct a visible feature and directed axis from calibrated views, metric depth and past poses.
---

## Applicability

Use any visible subset of the top, left-wrist and right-wrist cameras. One registered metric surface depth can supply range. Multiple viewpoints, including one wrist at different poses, provide parallax.

## Method

Capture scene_metrology samples at rest, inspect the original frames and identify the same feature wherever visible. Supply origin and optionally tip as lists of {sample, camera, pixel, use_depth} observations. Each wrist uses its own captured flange pose, hand-eye calibration and base registration. Depth measures the first visible surface. For inferred geometric centers, choose correspondences and depth use consistent with the shape. Inspect per-view reprojection and depth residuals, timestamps, camera availability and the reported conditioning. Pixel and depth noise scales can be supplied per observation.

History requires an explicit motion assumption. Use stationary_world for an unchanged scene point, or held_tcp to express a rigidly held feature relative to the selected arm's TCP at each capture. After independent motion, slip or a new grasp, start a new set of observations. A missing view or a zero/invalid depth can still leave useful RGB rays.

For a visible top-camera landmark at a measured or assumed height, pass its original
pixel, `frame={"episode": episode, "ref": top_frame_ref}` and the candidate heights
in millimetres to `embodied_project`. This resolves the saved calibration and
returns a separate estimate for each height. Use multiview or registered depth
when the height is unknown.

## Limitations

The historical skill name is retained for existing callers. Position, one directed axis and residuals are estimates. Unknown twist, occluded contacts, lens and hand-eye errors, inconsistent correspondences, clock offsets and unobserved slip limit the result. Residuals alone cannot prove absolute accuracy.
