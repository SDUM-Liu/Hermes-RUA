---
name: estimate-depth-approach
description: Original RGB mask and registered scene-stable depth bundle are available.
---

## Applicability

Original RGB mask and registered scene-stable depth bundle are available.

## Method

Inspect the selected mask. Supply source-specific intrinsics, depth scale and extrinsics. Use the depth estimate to compare the per-arm candidate intervals.

## Limitations

An approach estimate does not verify a grasp; scene motion invalidates registration.
