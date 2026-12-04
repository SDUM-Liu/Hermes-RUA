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

In a configured Hermes session using this backend, ask the agent to recover the shuttlecock into the tube. The two object tools are available from the ordinary embodied registry. A fresh backend starts with the same asset poses and nine simulated seconds of settling. To re-render the archived joint and object samples without model calls, run `python examples/shuttle_recovery/replay.py examples/shuttle_recovery` with FFmpeg on PATH. This writes the replay and previews in the example directory. The trajectory is sampled at 20 Hz. The original terminal and settled scores in score.json were computed at the actual action boundaries; verify.py checks their nearest recorded samples.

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

Install the geometry extra in the agent/runtime environment. The two tools are registered for the physical backend; a shared broker must run this revision to serve them. Their measurements come from the calibrated top/right-wrist RGB pair and SDK feedback. The physical tool arguments explicitly carry the episode, measurement reference and speed. A compatible vision model receives the recorded pixels via the frame tool.

1. Call `embodied_scene_metrology(episode, arm)` with the scene and arms stationary. Use `embodied_frame` on the two returned frame references. The sample includes TCP, opening and effort; contact labels are unknown.
2. Identify the same landmark in the two original images. Call the tool again with the sample reference, point name, and `origin={"top":[u,v],"right_wrist":[u,v]}`. For a held object, also supply matching `tip` pixels defining its positive axis. Choose the same physical origin when specifying the later target. For pads, identify the physical finger center. The tool returns a measurement reference and triangulation diagnostics. Left-arm use requires the device calibration field `right_base_in_left_base` (included for this station).
3. Call `embodied_cartesian_waypoint` with that reference, episode, arm, point, position_m, orientation and speed. Pad orientation uses XYZ Euler degrees. A held object uses a world positive-axis vector. The command assumes the object remains rigidly held relative to the TCP since the measurement. The existing runtime sends the native move and records a receipt. The grip and progress tools retain their normal behavior.

The physical path was exercised with recorded-schema fixtures and a simulated command receiver. Physical positioning accuracy, grip retention and recovery success remain unmeasured.
