# Dependencies and provenance
Hermes reference is the official stable release v0.23.4, commit 8fc0374447313e276f6b9a2764bfc750190c966a, MIT. Its pyproject declares core dependencies for Python 3.14 and handles older Python for upgrading. Pin the release independently of the SDK environment.

```mermaid
flowchart LR
Gateway --> AIAgent --> Provider
AIAgent --> Registry --> EmbodiedTools --> Runtime --> Backend
AIAgent --> Context --> SessionDB
Runtime --> EpisodeStore
```

```mermaid
flowchart LR
OldTools --> OldHarness --> Workers
Workers --> Robot --> PiperSDK
Workers --> ControllerTCP --> PiperSDK
RGB --> V4L2
Perception --> Calibration
```

Device source is the local pika_ros/quickstart/astra_VLA tree. The separate clean Git checkout of SDUM-Liu/piper-craft is 6c880f7fa74928b124a7deb0a93468a95ed42738. The working tree adds workers/controller_tcp.py, workers/control_session.py, depth_approach.py and task-archive and depth Skills. Use the Git checkout for license provenance and the working tree for actual interface signatures. Do not import either legacy harness at runtime.
