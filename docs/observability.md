# Observability

Hermes records model and session activity in the selected profile. Embodied events contain session-linked episode IDs, timestamps, tool durations and errors, target intents, observations and execution receipts. To inspect a completed experiment, first list session episodes, then retrieve events and resolve cited frames. Independently evaluated outcomes and signed reviews are stored separately from model judgments.

The store runs SQLite in WAL mode and bounds per-query event history. Source images are hash-addressed under frames/. Local profile logs and episode records stay in the state directory. Execution statistics can be derived by grouping tool events by name and outcome and aggregating their elapsed seconds.
