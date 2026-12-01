# Tools

Hermes discovers the installed entry point hermes_agent.plugins/embodied. The run command also registers tools through the Hermes registry. Tools.add accepts a provider-facing name, a description, JSON Schema and a callable. Both local and socket callers use Tools.call. Its result is either an ok/result envelope or an error code and message. The result contracts live in embodied/results.py. Schema errors, unavailable observations, SDK faults and dispatch failures return explicit errors.

The catalog covers episode lifecycle, plan, memory, active and candidate skills, views, frame comparison, model judgments, raw device commands, controller progress, geometry and cancellation. Read an image on demand by resolving a frame reference and using a Hermes image-capable client/tool on the returned path. Frame bytes stay outside the routine transcript. Detailed definitions are generated in [the tool catalog](tool-catalog.json).

For an external integration, send one UTF-8 JSON line of the form [tool_name, arguments] over the Unix socket, then read one response line. Clients on different machines should go through the configured Hermes gateway.

## Desktop MCP

Configure a stdio server with the project's absolute .venv/bin/embodied executable, argument mcp, and an absolute EMBODIED_HOME. The desktop client discovers input and output schemas and receives structured tool results. On jszx2 the executable is /mnt/data/geqingyu/workspace/embodied-agent-framework/.venv/bin/embodied. For physical tools set EMBODIED_SOCKET to the running broker socket. A desktop on another machine can launch the stdio server through its existing SSH alias. No new TCP listener is necessary.

The catalog includes the four RoboWild-specific tools. On RoboWild the stop tool also accepts the base actuator. Piper and fake use the existing two-arm stop schema. See [simulator tool inputs and units](robowild.md#tools-and-observations).
