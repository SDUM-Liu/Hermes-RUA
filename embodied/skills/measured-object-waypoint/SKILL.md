---
name: measured-object-waypoint
description: Convert a measured pad or held-object landmark target into a PiPER TCP command.
---

## Applicability

Convert a measured pad or held-object landmark target into a PiPER TCP command.

## Method

Use a stereo measurement of the selected arm and feature. For pads supply their target center and XYZ Euler orientation in the right base. For a held object supply the target for the same origin and a desired positive axis. Call embodied_cartesian_waypoint with episode, arm, measurement, position_m, orientation and speed. Read the receipt and subsequent arm or visual observations.

When finger centers are occluded but their mechanical offset from TCP is known,
`embodied_align_pads` places the jaws relative to a measured stationary landmark.
Its offset from that landmark is in right-base coordinates; the mechanical pad
offset is in TCP coordinates. A zero landmark offset centers the jaws on the
measured point.

If a previously visible point becomes occluded, `embodied_carry_estimate` can
propagate its last visual measurement with the measured TCP at closure and at
the current sample. This assumes the object stayed still before closure and did
not slip afterwards. The prediction cannot establish retention.

## Limitations

The transform assumes a rigid grasp relative to the captured TCP. A slip changes that transform. Minimum rotation leaves twist unspecified for an axis target. A command receipt does not measure achieved object pose.
