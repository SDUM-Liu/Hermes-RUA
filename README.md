# Hermes-RUA

An agent application for general conversation and embodied experiments. Hermes v0.23.4 runs the conversation and supplies models, context, memory, delegation and clients. A shared device runtime connects that agent to a fake backend or physical robot arms (such as a bimanual Piper station). The default backend is `fake`.


## Piper, calibrated PiPER simulation, RoboWild and fake environments

Set `EMBODIED_BACKEND` to `piper`, `robowild` or `fake`. Hermes and MCP expose tools through the selected backend. On jszx2, the Isaac Sim 4.5 source adaptation runs RoboWild task 01-01 with ALOHA on Ubuntu 20.04. The model-free EAF smoke reads three RGB-D cameras, submits a joint target, reads measured feedback and starts a second episode. See the [installation, environment selection and measurements](docs/robowild.md).

Use `EMBODIED_BACKEND=piper_sim` for the jszx2 dual PiPER tabletop, its calibrated top and wrist cameras, and 145 mm flange-to-TCP offsets. [Launch, render and calibration sources](docs/jszx2-piper-scene.md)

Set `EMBODIED_PIPER_SCENE=shuttle-left` to place the shuttle and a custom 85 × 240 mm tube near the left arm. The open tube has an 80 mm nominal bore, a 3 mm floor and 64 convex wall sectors. The feather vanes participate in collision. This variant uses the camera-based skills and a 0.5 ms physics timestep.

## PiPER shuttlecock recovery

[Run the calibrated scene, watch the successful recovery, inspect the full public tool trace and use the physical PiPER equivalents](examples/shuttle_recovery/README.md).

[Watch the sensor-only left-arm run](examples/shuttle_recovery/left-arm/sensor-recovery.mp4) · [Contact audit](examples/shuttle_recovery/left-arm/contacts.json)

## Egg cooker

Set `EMBODIED_BACKEND=piper_sim` and `EMBODIED_PIPER_SCENE=egg-cooker` to load the two-arm station. The covered cooker starts at the center of the tabletop, with the egg and its stand 15 cm to one side and the measuring cup 15 cm to the other. The default uses the original rack fixed to the housing. In the earlier removable-rack layout, the recorded agent lifts off the lid and removable egg rack, pours into the open pan, reinstalls the rack, loads an egg and replaces the lid. The left arm braces the movable housing while the right presses its spring-loaded switch. The recorded run ends at automatic cutoff. [Video](examples/egg_cooker/tray-off-run/boil-egg.mp4) · [Task, model and verification](examples/egg_cooker/README.md)

## Recording and replay

Record timestamped Hermes, tool and action events alongside three independently sampled cameras. The read-only viewer can replay a past run or follow an active recorder. [Setup, commands and measured overhead](docs/recording.md)

## Quick Verification (Offline Demo & Tests)

```bash
cd /mnt/data/geqingyu/workspace/Hermes-RUA
.venv/bin/embodied demo
.venv/bin/embodied demo fake
.venv/bin/python -m unittest discover -s tests -v
```

Both demos run the actual Hermes agent against a local model fixture without hardware or cloud credentials. `embodied demo fake` executes eight fixture tool calls through Hermes, including observation, simulated movement, gripper feedback and result recording. Desktop and gateway clients share the same tool catalog through the Hermes plugin entry point and Unix runtime socket.

## Model Access: OAuth & API Configuration

`embodied` delegates provider authentication, credential pooling and session history to Hermes. By default, profile configuration and credentials live under `$EMBODIED_HOME/hermes` (or `./.state/hermes` when `EMBODIED_HOME` is unset) and are never committed to Git.

### 1. Interactive Setup & Default Model

Run the setup wizard or interactive model picker to configure a provider and persist `model.default` in the active Hermes profile:

```bash
.venv/bin/embodied setup
# Or switch the default provider and model later:
.venv/bin/embodied model
```

Once a default model is saved in the profile, `embodied run` uses it automatically:

```bash
.venv/bin/embodied run --session my-session "Summarize the available embodied tools"
```

### 2. OAuth Providers

Supported OAuth providers include `openai-codex` (ChatGPT / Codex), `nous`, `qwen-oauth`, `xai-oauth` and `minimax-oauth`. Tokens are stored and refreshed inside the active Hermes profile:

```bash
# Headless / SSH device-code flow (recommended on remote servers such as jszx2)
.venv/bin/embodied auth add openai-codex --type oauth --no-browser

# Local browser PKCE callback flow (http://localhost:1455/auth/callback)
.venv/bin/embodied auth add openai-codex --type oauth --browser

# Inspect or refresh OAuth credentials
.venv/bin/embodied auth status
.venv/bin/embodied auth refresh openai-codex
```

### 3. API Keys & Custom Endpoints

You can authenticate API-key providers either through the Hermes credential pool (supporting multiple keys and priority failover) or standard environment variables:

```bash
# Store an API key in the profile credential pool
# Common provider IDs: openai-api, openrouter, anthropic, gemini, zai, kimi-coding, kimi-coding-cn, minimax
.venv/bin/embodied auth add openai-api --type api-key
.venv/bin/embodied auth list
```

Environment variables are also resolved automatically (`OPENAI_API_KEY` / `OPENAI_BASE_URL`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `ZAI_API_KEY`, `KIMI_API_KEY`, `MINIMAX_API_KEY`).

For OpenAI-compatible gateways, proxies or local inference servers (vLLM, Ollama, LM Studio), pass `--base-url` and select the wire protocol with `--api-mode` (`chat_completions` or `codex_responses`):

```bash
# Authenticated OpenAI-compatible Chat Completions endpoint
export OPENAI_API_KEY="sk-..."
.venv/bin/embodied run   --provider openai-api   --base-url https://your-gateway.example.com/v1   --api-mode chat_completions   --model gpt-4.1   --session my-session   "Check both arm states"

# Keyless local inference server (loopback vLLM / Ollama / llama.cpp)
.venv/bin/embodied run   --provider custom   --base-url http://127.0.0.1:8000/v1   --api-mode chat_completions   --model qwen2.5-72b-instruct   --session local-test   "Plan a safe tabletop inspection"
```

Per-invocation flags (`--model` or `EMBODIED_MODEL`, `--provider`, `--base-url`, `--api-mode`, `--reasoning`, `--tier`) override profile defaults; reusing `--session` restores conversation history.

## Configuring a New Physical Robot Platform

Platform integration separates **site configuration** (adapting ports, interpreters and calibration for an existing driver) from **robot backend implementation** (integrating a new manipulator or camera SDK).

### 1. New Piper Workstation (JSON Site Configuration)

To deploy on another Piper bimanual station without code changes, copy [`config/jszx2.json`](config/jszx2.json) and [`config/cameras.json`](config/cameras.json) to create your site files (for example `config/my_site.json` and `config/my_cameras.json`):

- `sdk_python`: Python interpreter containing the vendor SDK (`piper_sdk`, `numpy`, `scipy`). Runs as an isolated stdio worker so its Python/ABI version can differ from the Hermes Python 3.14 environment.
- `interfaces`: Logical arm mapping (`{"left": "<can_if>", "right": "<can_if>"}`).
- `transforms`: Per-arm $4 	imes 4$ homogeneous flange-to-TCP matrices (metres).
- `camera_transport`: `"uvc"` (on-demand V4L2 capture using `rgb_python` and USB `serials`) or `"ros"` (ROS Noetic `sensor_msgs/Image` capture using `topics`).
- `serials` / `topics` & `calibration`: Camera identifiers for `top`, `left_wrist` and `right_wrist`, paired with the relative path to the camera intrinsics/extrinsics JSON (`image_size`, `camera_matrix`, `distortion_coefficients` and base/hand-eye transforms).

Run the read-only hardware check first (verifies coherent CAN state and calibrated camera frames without sending motion, gripper or stop packets):

```bash
.venv/bin/python scripts/check_hardware.py config/my_site.json
```

Then start the foreground device broker in one shell and run the agent in another with matching paths:

```bash
export EMBODIED_HOME="$PWD/.state"
export EMBODIED_SOCKET="$EMBODIED_HOME/runtime.sock"
export EMBODIED_DEVICE="$PWD/config/my_site.json"
.venv/bin/embodied serve
```

### 2. New Robot Model or Hardware SDK (Custom Backend)

To support a different robot platform (for example UR, Franka, Realman, Unitree or custom grippers/cameras), implement a backend object for [`embodied/runtime.py`](embodied/runtime.py) and wire it in [`embodied/integration.py`](embodied/integration.py):

| Attribute / Method | Required | Contract |
|---|---|---|
| `name: str` | Yes | Backend identifier recorded in episode and observation events. |
| `state(arm) -> dict` | Yes | Read-only state for `"left"` or `"right"` (joint angles, TCP pose, gripper width/effort, controller faults and source timestamps). |
| `submit(arm, kind, target) -> None` | Yes | Non-blocking command dispatch. `kind == "move"` passes `{"pose": [x, y, z, rx, ry, rz], "speed": 1..100}` (arm-base XYZ metres and XYZ Euler degrees); `kind == "grip"` passes `{"width_m": float, "effort": float}`. |
| `stop(arm, kind) -> None` | Yes | Dispatch a stop request to the specified actuator and surface SDK errors. |
| `image(camera) -> (bytes, str, float)` | Yes | Capture `"top"`, `"left_wrist"` or `"right_wrist"` and return `(image_bytes, mime_type, source_timestamp)`. |
| `frame_info(camera, data) -> dict` | Optional | Return frame provenance and matched calibration metadata (`serial`, `width`, `height`, `lossless`, `calibration`) for geometry and depth tools. |

Integration workflow for a new platform:

1. **Choose the process boundary**: If the vendor SDK installs cleanly into `.venv`, instantiate the backend directly in `embodied.integration.build(home, device_config)` (for example dispatching on a `"backend"` key in your device JSON). If the SDK requires ROS or a separate Python ABI, reuse the newline-delimited JSON subprocess bridge in [`embodied/device.py`](embodied/device.py) and implement a worker module alongside [`embodied/sdk_worker.py`](embodied/sdk_worker.py).
2. **Add an offline SDK double**: Cover unit conversions, TCP transforms, raw feedback and explicit stop dispatch in `tests/` (see [`embodied/fake.py`](embodied/fake.py) and `tests/test_sdk_transport.py`) without requiring physical hardware.
3. **Verify read-only before actuation**: Validate `state()` and `image()` against the live station with `scripts/check_hardware.py`, then test short-stroke motion, empty gripper travel and mid-motion `stop` cancellation through `embodied serve`.

## Documentation

[Getting started](docs/getting-started.md) · [Model providers](docs/model-providers.md) · [Robot backends](docs/robot-backends.md) · [Architecture](ARCHITECTURE.md) · [Device contract](docs/embodied-runtime.md) · [Tools](docs/tools.md) · [Validation and remaining work](docs/evaluation.md) · [Phase ledger](architecture/phases.md).

## License

Released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for Hermes and Piper-Craft attribution.
