# PiPER shuttlecock recovery

A genuine Hermes model episode on a calibrated dual-PiPER MuJoCo table. The right arm picked up a loose shuttlecock and released it cork first into a free-standing open tube. The model had simulator metrology and made no image requests. This is one successful simulated episode.

[Four-camera replay (MP4)](replay.mp4) · [Final frame](end.jpg) · [Public conversation and tool replies](conversation.json) · [Timestamped request and tool events](agent_tools.jsonl) · [Independent score](score.json)

## Run

Install the project and its PiPER simulation extra. From the repository root on Linux:

```sh
python -m pip install -e '.[piper-sim]'
export EMBODIED_BACKEND=piper_sim EMBODIED_PIPER_SCENE=shuttle
export MUJOCO_GL=egl
python examples/shuttle_recovery/verify.py
embodied run --help
```

In a configured Hermes session using this backend, ask the agent to recover the shuttlecock into the tube. The default shuttle backend registers the same observation and motion skills and tools as physical PiPER. The archived successful episode used privileged simulation measurements; select shuttle-oracle explicitly to reproduce that historical interface. A fresh backend starts with the same asset poses and nine simulated seconds of settling. To re-render the archived joint and object samples without model calls, run `python examples/shuttle_recovery/replay.py examples/shuttle_recovery` with FFmpeg on PATH. This writes the replay and previews in the example directory. The trajectory is sampled at 20 Hz. The original terminal and settled scores in score.json were computed at the actual action boundaries; verify.py checks their nearest recorded samples.

## Observable decision and action timeline

Times are wall seconds since the first provider request. Coordinates are metres in the right arm base. Model: gpt-6.2-astra; 12 provider requests, 13 tool calls.

| Seconds | Tool calls and evidence |
| --- | --- |
| 12.3–12.4 | Read right and left scene metrology and episode events. Cork center (0.22749, −0.05841, 0.00456). Both grippers initially open. |
| 18.0, 25.9 | Position right pads over the cork at Z 0.081, then descend to Z 0.008. Same XY and Euler angles (180°, 0°, 90°). |
| 34.0, 41.0 | Request 4 mm closure. Measured opening 30.3 mm; both right finger pads in contact with the cork. |
| 48.3 | Lift the held shuttle origin to Z 0.230 while preserving its observed axis. The simulated origin reaches Z 0.22989. |
| 61.2 | Move above (0.300, 0.170, 0.271) and point the shuttle axis toward world +Z (cork down). The measured axis Z component reaches 0.99999. |
| 71.1, 80.9 | Open the gripper to 70 mm and read metrology. Both pads have released the cork; the shuttle is still descending. |
| 88.7, 96.2 | Withdraw the right arm and report success. Independent physics checks at termination and one second later both pass. |

The verifier checks the entire shuttle against the tube walls, rim and floor, and checks that the robot is no longer touching it. The contact tolerance is 0.5 mm. Live wall time includes model and tool latency. The 14.9-second video advances on the simulation clock.

## Physical PiPER tool equivalents

Install the geometry extra in the agent/runtime environment. The two tools are registered for the physical backend; a shared broker must run this revision to serve them. Their measurements use any visible subset of the three calibrated cameras, registered depth where available, and SDK feedback. The physical tool arguments explicitly carry the episode, measurement reference and speed. A compatible vision model receives the recorded pixels via the frame tool.

1. Call `embodied_scene_metrology(episode, arm)` with the scene and arms stationary. Use `embodied_frame` on the available frame references. The sample includes TCP, opening and effort; contact labels are unknown.
2. Identify the same landmark in the available original images. Call the tool again with the sample reference, point name, and `origin={"top":[u,v],"right_wrist":[u,v]}`. For a held object, also supply matching `tip` pixels defining its positive axis. Choose the same physical origin when specifying the later target. For pads, identify the physical finger center. The tool returns a measurement reference and triangulation diagnostics. Left-arm use requires the device calibration field `right_base_in_left_base` (included for this station).
3. Call `embodied_cartesian_waypoint` with that reference, episode, arm, point, position_m, orientation and speed. Pad orientation uses XYZ Euler degrees. A held object uses a world positive-axis vector. The command assumes the object remains rigidly held relative to the TCP since the measurement. The existing runtime sends the native move and records a receipt. The grip and progress tools retain their normal behavior.

The physical path was exercised with recorded-schema fixtures and a simulated command receiver. Physical positioning accuracy, grip retention and recovery success remain unmeasured.

## Sensor-only skill validation

The registry loads `stereo-object-metrology`, `measured-object-waypoint` and `review-grasp-evidence` from the packaged skill files. Start a fresh episode store for sensor-only experiments. In `shuttle`, camera pixels, saved station calibration, flange pose and jaw opening feed the same measurement and command handlers as physical PiPER. `grasp_evidence` returns measured displacements and available gripper feedback. Force, named contacts and full axial roll are unobserved.

Run `python examples/shuttle_recovery/validate_sensors.py examples/shuttle_recovery/sensor_fixture sensor-report.json` from the project root. This offline run opens the recorded pixels and proprioception, loads the three skills and records a local move receipt. The two image pairs come from frames 30 and 60 of the historical trajectory. A human-readable pixel annotation identifies the cork and binding centers in each original view. The held-object target in this fixture exercises coordinate conversion only; these captures precede closure. The scoring reference lives outside the sensor input directory. Run `python -m pytest tests/test_sensor_skills.py` for independent geometry scoring, module isolation and registry parity checks. These images are rendered; the results do not measure physical calibration error.

## Three-camera, RGB-D and historical measurements

At each stationary capture, the metrology sample records top/left-wrist/right-wrist RGB references and flange poses. The left camera transform uses the measured left-to-right base registration as well as the left hand-eye. Each fit can use one surface depth, several RGB rays, or a mixture. A repeated camera from a different pose supplies a new view. For example, use the returned sample IDs in:

```json
{"arm":"right","episode":"<episode>","sample":20,"point":"shuttle","history_frame":"stationary_world","origin":[{"sample":10,"camera":"left_wrist","pixel":[320,252],"use_depth":false},{"sample":20,"camera":"top","pixel":[317,248]},{"sample":20,"camera":"right_wrist","pixel":[367,291],"use_depth":false}]}
```

A current sample can use one or more of the three cameras. Use `history_frame=stationary_world` only for a stationary feature, or `held_tcp` for a feature rigidly held by the selected arm. After unsupported motion, omit that history. The fitter minimizes robust pixel reprojection and optical-Z residuals. Defaults of 1 pixel and 5 mm set relative weights; per-observation `pixel_sigma` and `depth_sigma_m` can reflect measured sensor noise. These defaults do not represent site accuracy. Depth describes the visible surface. For virtual centers inferred from silhouettes, RGB-only rays or a fitted shape can be more appropriate.

Simulated D435 wrist views supply registered depth; the overhead RGB view does not. In the physical device JSON, add an `aligned_rgbd_topics` mapping for any role with a calibrated ROS stream, e.g. `{"right_wrist":{"rgb":"<actual RGB topic>","depth":"<actual depth aligned to RGB topic>"}}`. Use the serial and grid of the configured camera. The adapter accepts simultaneous ROS Image messages in the same optical frame, with 16UC1 millimetres or 32FC1 metres. If capture fails, RGB is attempted independently. Captures expose depth availability/errors. Existing UVC RGB works independently. Station camera and arm capture clocks may differ; acquire with the scene and arms at rest at each pose.

Run `python examples/shuttle_recovery/compare_multiview.py output-directory` for the archived two poses and an additional re-aimed left wrist. It saves all three re-aimed RGB views, per-view residuals and center errors. Pixel annotations are supplied manually; the held-TCP history model is separately checked with a moving-point fixture in tests/test_multiview.py.
