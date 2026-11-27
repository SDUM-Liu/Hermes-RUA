# Perception

observe requests a single configured RGB role. observe_views requests several concurrently. jszx2 uses V4L2 serial identity, selects the wrist color interface, skips short startup packets, and preserves source PTS in wall-clock time. PNGs retain the original grid. Metadata attaches calibration only when serial and image dimensions agree. A ROS Noetic Image transport can be configured where the topics are running.

project intersects a registered top-camera pixel ray with explicit height hypotheses. triangulate checks source timing, calibration and stationary right-arm feedback before intersecting rays. depth fuses a precomputed SAM2 mask and registered depth frames with matching digest and scale into per-base intervals and nearest geometric points. Its inputs are a local manifest.json and associated arrays. Producing new SAM2 masks or depth streams is a separate acquisition step. Geometry does not establish grasp success.
