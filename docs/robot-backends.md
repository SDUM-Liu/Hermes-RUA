# Robot backends

`Runtime` (`embodied/runtime.py`) records device commands and observations over a narrow hardware backend interface. `FakeBackend` (`embodied/fake.py`) implements this contract in memory with independent arm state and deterministic images, requiring no hardware or credentials.

## Backend interface contract

A robot backend provides:

- `name` (`str`): backend identifier stored in episode and observation records.
- `state(arm)` -> `dict`: read-only state for `"left"` or `"right"`, including timestamps, joint positions, end-effector/TCP pose, gripper width/effort and controller fault codes.
- `submit(arm, kind, target)` -> `None`: dispatch a non-blocking actuation command:
  - `kind == "move"`: `target` contains `{"pose": [x, y, z, rx, ry, rz], "speed": 1..100}` in the selected arm's base frame (XYZ metres and XYZ Euler degrees).
  - `kind == "grip"`: `target` contains `{"width_m": float, "effort": float}` (metres and newton-metres).
- `stop(arm, kind)` -> `None`: dispatch a stop request to the specified actuator.
- `image(role)` -> `(bytes, mime_type, source_stamp)`: capture `"top"`, `"left_wrist"` or `"right_wrist"` with its hardware/driver timestamp.
- `frame_info(role, data)` *(optional)*: attach resolution, serial number, lossless validation and matched camera calibration for geometry and depth tools (`embodied/perception.py`, `embodied/views.py`).

## Piper reference backend and site config

`Device` (`embodied/device.py`) bridges Hermes (Python 3.14) to `embodied/sdk_worker.py` running in the site's `sdk_python` interpreter over newline-delimited JSON RPC. `PiperBackend` (`embodied/piper.py`) opens CAN ports with `can_init=False` and `piper_init=False`:

- Each SDK invocation uses its own process and transport connection.
- `CoherentArmFeedback` groups matching CAN pose and joint fragments before reporting `valid=True`.

Site configuration JSON (see `config/jszx2.json` and `config/cameras.json`) defines:

- `sdk_python`: path to the Python environment with `piper_sdk`.
- `interfaces`: `{"left": "...", "right": "..."}` CAN interface names.
- `transforms`: 4 × 4 flange-to-TCP transforms per arm.
- `camera_transport`: `"uvc"` (`embodied/uvc_camera.py`, using `rgb_python` and `serials`) or `"ros"` (`embodied/ros_camera.py`, using ROS Noetic `topics`).
- `serials`, `topics`, `calibration`: camera bindings and relative path to calibration JSON.

## Adding a new robot platform

1. **New site with Piper hardware**: create `config/<site>.json` and its calibration file, validate read-only state and frames with `.venv/bin/python scripts/check_hardware.py config/<site>.json`, then launch `.venv/bin/embodied serve` with `EMBODIED_DEVICE="$PWD/config/<site>.json"`.
2. **New robot vendor / SDK**:
   - Implement the backend methods above in a new module (either in-process if compatible with `.venv`, or behind `Device` / a dedicated JSON-RPC worker if the vendor SDK needs ROS or another Python ABI).
   - Select the backend in `embodied/integration.py:build(home, device_config)` (for example from a `"backend"` field in the JSON config, defaulting to `Device` for Piper).
   - Add an offline SDK test double in `tests/` verifying unit scaling, TCP transforms, raw observations and explicit stop dispatch before connecting live actuators.

The RoboWild backend sends native ALOHA actions to an independent Isaac worker. Its action terms, sensor frames, installation and CLI selection are documented in the [RoboWild guide](robowild.md).
