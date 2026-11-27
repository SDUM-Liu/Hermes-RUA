# Agent runtime

embodied.agent.run resolves a provider, registers tools, obtains prior messages from Hermes SessionDB, and enters AIAgent. Native turn callbacks, tool selection, context compression and delegation remain available in the underlying runtime. Tool discovery defers schemas until needed. Use session IDs for conversation history and episode IDs for device tasks. A session may own multiple episodes.

The episodic store records intent before a device write and terminal receipts separately. After process loss a receipt can be recovered by action ID. An orphan intent returns unknown_after_restart; inspect current state and frames before deciding what to do next. There is no automatic replay of physical commands.
