---
name: review-grasp-evidence
description: Compare the visible object relative to the tool before and after motion.
---

## Applicability

Compare the visible object relative to the tool before and after motion.

## Method

Measure the same identifiable object feature in two ordered captures of one episode and arm. Call embodied_grasp_evidence with those measurement references. Interpret object displacement, TCP displacement, shift in the TCP frame, opening, and available effort together with both RGB pairs. The agent can judge retention or leave it unknown.

## Limitations

An unchanged relative point alone is compatible with no motion or rotation about that point. Finite width and gripper effort do not identify the contacted object, the pad, a contact point, or a contact force. Named contacts remain unknown. Occluded objects require further evidence.
