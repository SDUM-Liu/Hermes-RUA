# Model providers

`embodied` uses Hermes to resolve providers, endpoints, OAuth tokens and pooled API keys. Profile state defaults to `$EMBODIED_HOME/hermes` (or `./.state/hermes` when `EMBODIED_HOME` is unset), keeping credentials and `SessionDB` isolated per workspace.

## Selecting defaults and overrides

Configure a profile default interactively with `.venv/bin/embodied setup` or `.venv/bin/embodied model`. Once `model.default` is stored in `$HERMES_HOME/config.yaml`, `.venv/bin/embodied run --session SESSION "prompt"` uses the configured model and provider automatically.

Override any setting per invocation with `EMBODIED_MODEL` or CLI flags:

- `--model`: target model identifier.
- `--provider`: provider ID (`openai-codex`, `openai-api`, `openrouter`, `anthropic`, `gemini`, `zai`, `kimi-coding`, `kimi-coding-cn`, `minimax`, `nous`, `qwen-oauth`, `xai-oauth`, `custom`, etc.).
- `--base-url`: explicit API base URL.
- `--api-mode`: `chat_completions` for OpenAI-compatible Chat Completions endpoints or `codex_responses` for native Responses endpoints.
- `--reasoning` / `--tier`: provider-specific reasoning effort and service tier.

## OAuth login

OAuth credentials live in the selected Hermes profile pool and can be added, inspected or refreshed via `embodied auth`:

```bash
# Device-code OAuth login (suited to headless SSH hosts)
.venv/bin/embodied auth add openai-codex --type oauth --no-browser

# Browser PKCE callback login on http://localhost:1455/auth/callback
.venv/bin/embodied auth add openai-codex --type oauth --browser

# Other OAuth providers: nous, qwen-oauth, xai-oauth, minimax-oauth
.venv/bin/embodied auth status
.venv/bin/embodied auth refresh openai-codex
```

## API keys and custom endpoints

Add pooled API keys with `.venv/bin/embodied auth add <provider> --type api-key` or export standard environment variables (`OPENAI_API_KEY` / `OPENAI_BASE_URL`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `GLM_API_KEY` / `ZAI_API_KEY`, `KIMI_API_KEY`, `MINIMAX_API_KEY`).

For OpenAI-compatible gateways with `OPENAI_API_KEY`, combine `--provider openai-api --base-url <url> --api-mode chat_completions` (or `codex_responses`). Keyless local servers on loopback (`vLLM`, `Ollama`, `LM Studio`, `llama.cpp`) can use `--provider custom --base-url http://127.0.0.1:8000/v1 --api-mode chat_completions`, or be registered as named entries under `custom_providers` via `embodied setup`.

## Verification scope

The automated regression suite switches both transport (`chat_completions` to `codex_responses`) and endpoint across turns on a single persisted conversation using a local protocol fixture. Paid cloud inference and interactive browser OAuth logins remain outside offline automated tests.
