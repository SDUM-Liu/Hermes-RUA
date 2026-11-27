# Embodied runtime

acquire returns one holder for both arms. submit requires that holder and serializes SDK dispatch with progress, release and stop. Each arm has at most one pending action. Different arms may have pending actions concurrently. A second writer receives device_busy. A stale holder receives holder_lost.

A stop or release sends cancellation for each pending arm and records its own terminal receipt. If a stop transmission fails, the action becomes stop_unconfirmed and the runtime retains ownership for retry. Cancelled means the backend returned from its stop command. It does not independently measure zero velocity. Controller_complete requires backend feedback. Object-level outcomes use a separate review.

The Unix broker lets separate clients address one manager. Piper uses nonblocking fcntl locks on both CAN names in the configured directories. They coordinate programs that participate in those locks; a separate arbitrary CAN writer is outside this contract. A hard process or power loss can leave physical state unknown.
