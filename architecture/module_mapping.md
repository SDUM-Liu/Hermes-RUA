# Upstream interfaces
|Hermes v0.23.4 source|Responsibility in this project|
|---|---|
|run_agent.AIAgent and agent/conversation_loop.py|Normal model/tool iteration and callbacks|
|agent/codex_responses_adapter.py, agent/context_compressor.py|Responses transport and bounded model context|
|tools/registry.py, hermes_cli/plugins_context.py|Schema dispatch and entry-point plugin registration|
|hermes_state.py, tools/session_search_tool.py|Session history and cross-session retrieval|
|tools/memory_tool.py, tools/skill_manager_tool.py, tools/skill_ledger.py|General memory and editable procedural knowledge|
|tools/delegate_tool.py, tools/mcp_tool.py|Delegated tasks and external tools|
|gateway/, hermes_cli/|Client interfaces, credential/config resolution and CLI|
|evals/, website/docs/developer-guide/|Upstream evaluation and developer guide organization|

Robot-specific feedback, stop, paired ownership, provenance and physical verification need new implementation. These interfaces are independent of the conversation provider.
