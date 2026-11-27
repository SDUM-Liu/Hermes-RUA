# Tools

Hermes discovers the installed entry point hermes_agent.plugins/embodied. The run command also registers tools through the Hermes registry. Tools.add accepts a provider-facing name, a description, JSON Schema and a callable. Both local and socket callers use Tools.call. Its result is either an ok/result envelope or an error code and message. The result contracts live in embodied/results.py. Schema errors, unavailable observations, SDK faults, lost ownership and unconfirmed stops return explicit errors.

The catalog covers episode lifecycle, plan, memory, active and candidate skills, views, frame comparison, model judgments, raw device commands, controller progress, geometry and cancellation. Read an image on demand by resolving a frame reference and using a Hermes image-capable client/tool on the returned path. Frame bytes stay outside the routine transcript. Detailed definitions are generated in [the tool catalog](tool-catalog.json).

For an external integration, send one UTF-8 JSON line of the form [tool_name, arguments] over the Unix socket, then read one response line. Clients on different machines should go through the configured Hermes gateway.
