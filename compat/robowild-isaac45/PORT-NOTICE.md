This package contains a compatibility patch modifying the Python source of RoboWild
(xlang-ai/RoboWild) for Isaac Sim 4.5, plus deployment helpers. The manifest
identifies the base and the resulting Python sources. The patch marks the changed
lines; upstream copyright notices are retained. RoboWild is licensed under the
Apache License 2.0. See LICENSE-RoboWild.

The installer extracts the original USD transforms module from the stated Isaac Lab
commit. That file retains its copyright and SPDX header. See LICENSE-IsaacLab
for the BSD 3-Clause license. NVIDIA Isaac Sim, the separate RoboWild dataset and
other dependencies are obtained from their respective publishers.
