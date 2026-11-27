# Model providers

Pick the model at invocation or with EMBODIED_MODEL. The run command accepts --provider, --base-url, --api-mode, --reasoning and --tier. Hermes resolves the chosen provider, its endpoint and credential. Use chat_completions for a compatible chat endpoint or codex_responses for the native Responses transport. Provider support for reasoning and service tier varies.

ChatGPT OAuth follows the upstream openai-codex credential flow in the selected Hermes profile. Tokens stay in that profile. The regression suite switches transport and endpoint using one persisted conversation. It uses a local protocol fixture. Paid inference and an interactive OAuth login are outside the measured test results.
