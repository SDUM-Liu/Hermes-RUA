# Embodied runtime

Move and grip take an arm and target. An optional episode ID groups records. Each request creates an action ID and records the SDK submission or error. Concurrent requests run independently and can target the same arm.

Query progress by action ID to retrieve the submitted target, dispatch status and the latest device sample. A sample describes the arm at its timestamp, even if another client issued a later command. The agent interprets motion and task outcomes. Stop takes an arm and actuator kind and returns a command dispatch receipt.
