# Architecture

The application has two production entry points. `embodied run` resolves provider credentials with Hermes, registers the project tools, opens Hermes SessionDB, restores prior messages and calls AIAgent.run_conversation. Other Hermes CLI commands use the upstream CLI directly. A plugin entry point exposes the same tool contracts to other Hermes clients. The deterministic model is confined to the demo and tests.

```mermaid
flowchart TD
Client --> Hermes
Hermes --> Provider
Hermes --> ToolRegistry --> Catalog
Catalog --> UnixBroker --> Runtime --> SDKWorker --> Piper
Runtime --> Fake
Runtime --> SimulationClient --> IsaacWorker --> RoboWild
Catalog --> Observations --> Frames
Runtime --> EpisodeDB
Catalog --> Learning --> EpisodeDB
Reviewer --> Learning
```

SDK and camera workers run in the interpreters matching the device libraries. The broker spans client lifetimes. Each command has its own request and dispatch record. SQLite stores episode events and immutable skill revisions. Content-addressed files store images. The physical reviewer signs the evidence and exact skill revision outside the agent.

The RoboWild worker accepts named joint, gripper and base terms over its own socket and ticks a persistent ALOHA simulation. An action ID links its queue receipt to the executed step and measurements. Simulator dependencies live in a separate Python installation. See the [RoboWild guide](docs/robowild.md).

Read [module mappings](architecture/module_mapping.md), [dependency analysis](architecture/dependency_analysis.md) and [migration inventory](architecture/migration_plan.md) for source-level decisions.
