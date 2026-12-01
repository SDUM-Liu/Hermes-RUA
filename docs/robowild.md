# Running Hermes with RoboWild ALOHA

Hermes uses the existing EAF catalog, episode store and memory. The RoboWild backend sends local Unix socket requests to a persistent Isaac process. Kit and physics run on its main thread. A separate socket event loop accepts commands while physics is running. Each native action advances one control step. Between requests the scene stays at the last simulation time. Camera reads sample that scene.

## Reproduce the simulator installation

Use Linux x86_64, Python 3.12, an NVIDIA RTX GPU and a supported driver. The Linux Isaac Sim wheel needs glibc 2.35 or newer. NVIDIA lists Ubuntu 22.04/24.04 and Linux driver 595.58.03 in the Isaac Sim 6.0.1 requirements. The pinned installer also requires the CUDA **12.8 toolkit**, including nvcc, Git LFS, uv, CMake, make and a C++ compiler. The CUDA version printed by nvidia-smi describes driver support. [NVIDIA requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html)

| Component | Revision |
| --- | --- |
| RoboWild | c947884b3b449db225cb0afc76ffa8876c41cdda |
| RoboWild-Harness submodule | 1d899e3638b7da35004d804b424b66201b69ca43 |
| Isaac Lab | 354168560f6fd25a3983126fab05f632d858c5d1 plus the RoboWild patch |
| Isaac Sim | 6.0.1.0 |
| Torch | 2.11.0 cu128 |
| cuRobo submodule used by upstream installation | 78fd485fa82d9b9a063fb4985e371814587e666a plus the Harness patch |
| xlangai/RoboWild assets | 40a24c8f22fe567da47de49a8cddba7c51ae5560 |

From the EAF project directory, in a shell with uv and git-lfs on PATH:

```bash
export RW_WORK="$PWD/.upstream/rw"
export CUDA_HOME=/usr/local/cuda-12.8
export ASSETS_DIR="$RW_WORK/assets"
bash scripts/install_robowild.sh "$RW_WORK"
source "$RW_WORK/activate_robowild.sh"
```

The wrapper checks the pinned source, Harness gitlink and asset checkout, downloads missing LFS content and verifies the objects. The upstream installer builds its supporting packages and writes an activation file under the workspace. EAF's Agent environment remains in the project’s separate .venv. On another host use the same script with an absolute workspace directory. [Upstream installer](https://github.com/xlang-ai/RoboWild/blob/c947884b3b449db225cb0afc76ffa8876c41cdda/scripts/install_simulator.sh) · [Asset revision](https://huggingface.co/datasets/xlangai/RoboWild/tree/40a24c8f22fe567da47de49a8cddba7c51ae5560)

## Select an environment

Run commands from the EAF repository. Start the worker on a compatible host with the simulator Python. Select an official task with an ALOHA profile through ROBOWILD_TASK. Each running worker hosts one task and one scene.

```bash
export RW_WORK="$PWD/.upstream/rw"
source "$RW_WORK/activate_robowild.sh"
export EMBODIED_HOME="$PWD/.state/robowild" EMBODIED_BACKEND=robowild ROBOWILD_TASK=01-01
unset EMBODIED_SOCKET
"$RW_WORK/.venv/bin/python" -m embodied.robowild_worker --headless --enable_cameras --device cuda:0
```

In another terminal, the EAF Python and the same home/task select that worker. ROBOWILD_SOCKET overrides its default socket at `$EMBODIED_HOME/robowild.sock`. EMBODIED_SOCKET, when used, refers to the *EAF broker*. The broker checks the client's selected backend before dispatch. A missing simulator socket returns a connection error.

```bash
export EMBODIED_HOME="$PWD/.state/robowild" EMBODIED_BACKEND=robowild ROBOWILD_TASK=01-01
unset EMBODIED_SOCKET
.venv/bin/python scripts/smoke_robowild.py
# Run a configured Hermes provider with the same tools
.venv/bin/embodied run --session sim-01 "Describe the current simulation"
```

For a fake session, choose a separate home. Use the existing configured Hermes profile through HERMES_HOME if needed.

```bash
unset EMBODIED_SOCKET
export EMBODIED_BACKEND=fake EMBODIED_HOME="$PWD/.state/fake"
.venv/bin/embodied run --session fake-inspect "Read the left arm state"
# Local model fixture
.venv/bin/embodied demo
```

For Piper, configure the same variables in both the broker shell and the Agent shell. On a shared installation use the operator's existing socket for an existing broker. The serve command below is for starting an instance.

```bash
export EMBODIED_BACKEND=piper EMBODIED_DEVICE="$PWD/config/jszx2.json"
export EMBODIED_HOME="$PWD/.state/piper"
export EMBODIED_SOCKET="$EMBODIED_HOME/runtime.sock"
.venv/bin/embodied serve
# In the Agent shell with the same settings and configured model
.venv/bin/embodied run --session piper-inspect "Describe the configured camera roles"
```

With no explicit selection the original site config still selects Piper and absence of a site config selects fake. Explicit selection takes precedence. Running without hardware still uses the network for initial downloads and for any cloud-backed provider. Fully disconnected operation requires local assets, cached Isaac extensions and a local inference endpoint or the model-free smoke. Cloud inference is billed according to the provider.

## Tools and observations

| Tool | Input and effect |
| --- | --- |
| embodied_episode | session and goal. Returns an episode ID for logs and memory. |
| embodied_sim_reset | episode. Calls env.reset(), establishes a new run ID and initializes absolute targets from the articulation and native gripper/base state. |
| embodied_sim_action | terms and optional episode. Submits named native targets for one control step. Returns an action ID and worker request ID. |
| embodied_progress | action_id. The simulator returns the associated queued, stepped or execution_error record. Executed records include measured states or a sampling error. Piper returns its current arm sample with its own source timestamps. |
| embodied_state | arm and optional episode. Returns joint positions, velocities, target data, raw finger positions, base odometry and TCP poses for ALOHA. Available gripper contact sensors contribute net forces in world coordinates. |
| embodied_observe / embodied_observe_views | episode and one camera or selected cameras. Captures lossless RGB. A failed source in a multi-view request has its own error entry. |
| embodied_sim_depth | episode and camera. Optical-axis distance in metres, float32 NPY. Out-of-range sensor values are preserved in the artifact. |
| embodied_frame | episode and ref. Resolves a capture to an integrity-checked path on the host. PNGs can be read by Hermes image tools. |
| embodied_stop | arm and move/grip. For ALOHA, advances one step with the selected actuator targeting its measured joint angles or measured aperture. The simulated base accepts arm=base and kind=move to hold measured odometry. Other targets persist. For Piper, sends the existing actuator-specific SDK stop. |
| embodied_sim_end | episode. Closes the current run to further stepping and preserves its final scene for observation. A subsequent reset creates a new run. |
| embodied_judge / embodied_model_result | Records the model's assessment or outcome. embodied_remember accepts optional observation refs and records source/configuration. |
| embodied_events | episode. Returns recent timestamped events. The complete event stream is in episodes.sqlite, and frame contents are in frames/. |

The simulator exposes **joint_position** control. The native terms are arm_action_left/right (six absolute joint targets in radians), gripper_action_left/right (one scalar from 0 open to 1 closed), and base_action (absolute x and y in metres and yaw in radians in reset-local odometry). Each gripper uses two mirrored prismatic joints with 0.04 m travel per finger. The aperture is joint7 minus joint8. Each omitted term retains its last target. Unknown fields, an unencodable closure, Piper TCP speed and gripper effort supplied to the simulator produce explicit errors. Task timing comes from the loaded configuration and reset reports step_dt_s. The underlying Isaac assets define PD gains, ramps, actuator limits and contacts. [ALOHA configuration](https://github.com/xlang-ai/RoboWild/blob/c947884b3b449db225cb0afc76ffa8876c41cdda/source/robowild/robowild/robots/aloha.py)

State reports both front arms in their named bases (fl_base_link/fr_base_link) and the shared footprint. Positions are metres and quaternions are XYZW. The reported tool pose composes the measured link6 pose with the ALOHA IK tool offset, 0.135 m along local Z. Native joint commands need no TCP or Euler conversion. EAF top maps to mid_cam on the ALOHA camera stand, left_wrist to wrist_cam_fl and right_wrist to wrist_cam_fr. Captures carry their native sensor, prim path, frame counter, intrinsic matrix, optical pose in world, sensor time, simulation time, run ID and wall sampling time. Repeated reads at one frozen simulation time can have identical pixels.

Dispatch, execution, raw observations and model judgments have independent event records. A timeout can leave dispatch unknown. The action ID supports subsequent progress queries. The simulator uses the lower-level make_env and env.step APIs. The high-level Harness planner, call budget and automatic recovery are outside this path. The adapter disables the configurable base stall-stop feature and the environment’s training time limit. The application control path uses no ownership files, holders, leases, explicit application mutexes, pending-action barriers or latched stop failures. Queue order only orders engine calls. Third-party SDKs, storage, libraries and controllers retain their native synchronization and physical behavior.

The optional ROBOWILD_SCORE_DIR variable on the worker writes the official evaluator output or its error at explicit end to a separate run-ID JSON file. The episode/run IDs link it to model_result and raw events for offline comparison. Tool responses do not contain those scores. Worker receipts and execution samples are persisted beside the worker socket in a .executions.sqlite database even when no client polls. A restart reports execution_unknown for a previous worker’s queued record with no execution result. Non-finite scalar sensor readings are represented as strings (nan, inf, -inf) in JSON.

## Inspect a run without a model

The smoke prints an episode ID before attempting reset. Set EAF_EPISODE to that value to inspect every recorded event, including a failed reset. The frame operation verifies the stored bytes against the recorded hash.

```bash
EAF_EPISODE=your_episode_id .venv/bin/python - <<'PYTHON'
import json, os
from pathlib import Path
from embodied.store import Store
store = Store(Path(os.environ["EMBODIED_HOME"]))
with store.connect() as db:
    for seq, stamp, kind, payload in db.execute(
        "select seq,stamp,kind,payload from events where episode=? order by seq",
        (os.environ["EAF_EPISODE"],),
    ):
        print(seq, stamp, kind, json.loads(payload))
PYTHON
```

The official task catalog can also be read without launching Kit.

```bash
"$RW_WORK/.venv/bin/python" -c 'from robowild.tasks import list_tasks; print([t.task_id for t in list_tasks("robowild")])'
```

## Workstation validation

On jszx2 the project and simulator use separate Python environments. The host has Ubuntu 20.04.6 x86_64, glibc 2.31, an RTX 4080 (16376 MiB), driver 570.169, and CUDA toolkit installations 12.1 and 12.4. The official installer reports a missing CUDA 12.8 nvcc. The resolver rejects the Isaac Sim wheel on manylinux_2_31_x86_64 and lists manylinux_2_35_x86_64. Docker’s `docker run --rm --gpus all hello-world` also returned “could not select device driver” for GPU capability. A driver or OS migration on the shared workstation was outside this deployment.

Installed RoboWild 0.1.0 and the matching Harness 0.3.0 from pinned source under Python 3.12.12. Applied the upstream patch to the pinned Isaac Lab source and installed its editable packages (isaaclab 6.1.18, isaaclab-assets 0.3.5 and isaaclab-tasks 1.10.9). The asset checkout materialized all 9,073 LFS paths (6,737 distinct objects). Zero working-tree pointers remained and git lfs fsck returned OK. The official task catalog resolved all 38 distinct scene paths. All 48 object paths referenced by task 01-01 were present, and OpenUSD opened scene01/scene_split.usda at /World. OpenUSD opened the 18,830,204-byte ALOHA asset and confirmed rigid bodies for footprint, both front bases, both link6 bodies and the camera stand. Its SHA-256 matched the LFS OID `20f4e475cadb39670c27f6891217633d0de13db0c85ce519a93cbee48f40742e`.

`python -m embodied.robowild_worker --headless` reached Isaac Lab’s Kit experience resolution and stopped with `KeyError: 'EXP_PATH'` in the incomplete Isaac Sim environment. The real smoke reached sim_reset and returned a missing worker socket. There is no live physics, RGB, depth, model task success or robot motion result from this host. The upstream test.py explicitly sets observations.rgb_camera to None before stepping. Its output cannot establish RGB rendering. The EAF smoke checks pre/post PNGs, sensor counters, simulation times and a new run ID after reset. [Upstream test.py](https://github.com/xlang-ai/RoboWild/blob/c947884b3b449db225cb0afc76ffa8876c41cdda/test.py)


The offline suite passed 26 tests with `.venv/bin/python -m unittest discover -s tests`. It covers the existing Hermes fixture, Unix broker, SDK packet doubles, native simulator layout, TCP transforms, measured actuator holds, delayed and missing feedback, socket concurrency, raw RGB/depth transport fixtures, persistent receipts, explicit backend selection and independent evaluation output. Running the plugin registration and MCP stdio client under EMBODIED_BACKEND=robowild exposed 31 tools on each entry point. Both reported a missing simulator socket for an actual state request on this host.
