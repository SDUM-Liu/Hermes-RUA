# Architecture

The application has two production entry points. `embodied run` resolves provider credentials with Hermes, registers the project tools, opens Hermes SessionDB, restores prior messages and calls AIAgent.run_conversation. Other Hermes CLI commands use the upstream CLI directly. A plugin entry point exposes the same tool contracts to other Hermes clients. The deterministic model is confined to the demo and tests.

```mermaid
flowchart TD
Client --> Hermes
Hermes --> Provider
Hermes --> ToolRegistry --> Catalog
Catalog --> UnixBroker --> Runtime --> SDKWorker --> Piper
Runtime --> Fake
Catalog --> Observations --> Frames
Runtime --> EpisodeDB
Catalog --> Learning --> EpisodeDB
Reviewer --> Learning
```

SDK and camera workers run in the interpreters matching the device libraries. The broker spans client lifetimes. The execution manager serializes command packets and stop. SQLite stores episode events and immutable skill revisions. Content-addressed files store images. The physical reviewer signs the evidence and exact skill revision outside the agent.

Read [module mappings](architecture/module_mapping.md), [dependency analysis](architecture/dependency_analysis.md) and [migration inventory](architecture/migration_plan.md) for source-level decisions.
