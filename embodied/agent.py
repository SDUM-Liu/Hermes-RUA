"""Programmatic production entry point using the same engine and registry as Hermes CLI."""

import argparse
import os
from uuid import uuid4


def run(
    prompt,
    model,
    session,
    provider=None,
    base_url=None,
    api_mode=None,
    api_key=None,
    reasoning=None,
    tier=None,
):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_state import SessionDB
    from run_agent import AIAgent
    from tools.registry import registry
    from .integration import register

    class AgentRegistry:
        @staticmethod
        def register_tool(**tool):
            backend = os.environ.get("EMBODIED_BACKEND", "piper" if os.environ.get("EMBODIED_DEVICE") else "fake")
            if backend in {"robowild", "piper_sim", "piper"}:
                # Profile tools take precedence over the process-global registry.
                tool["scope"] = registry.current_scope_key()
            registry.register(**tool)

    register(AgentRegistry())
    resolved = resolve_runtime_provider(
        requested=provider,
        target_model=model,
        explicit_base_url=base_url,
        explicit_api_key=api_key,
    )
    db = SessionDB()
    try:
        history = db.get_messages_as_conversation(session) or []
        settings = {
            k: resolved[k]
            for k in ("provider", "base_url", "api_key", "api_mode", "credential_pool")
            if resolved.get(k)
        }
        if api_mode:
            settings["api_mode"] = api_mode
        if reasoning:
            settings["reasoning_config"] = {"effort": reasoning}
        if tier:
            settings["service_tier"] = tier
        agent = AIAgent(
            model=model, session_id=session, session_db=db, quiet_mode=True, **settings
        )
        try:
            from .record_model import observing

            with observing(agent, session):
                return agent.run_conversation(prompt, conversation_history=history)
        finally:
            agent.close()
    finally:
        db.close()


def main():
    from hermes_cli.config import load_config, split_model_config_default

    config = load_config()
    model_config = config.get("model") or {}
    model_config = (
        {"default": model_config} if isinstance(model_config, str) else model_config
    )
    configured_model, configured_provider = split_model_config_default(
        model_config.get("default") or model_config.get("model")
    )

    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument(
        "--model",
        default=os.getenv("EMBODIED_MODEL") or configured_model,
        help="Override the model configured in the Hermes profile.",
    )
    p.add_argument("--provider")
    p.add_argument("--base-url")
    p.add_argument("--api-mode", choices=["chat_completions", "codex_responses"])
    p.add_argument("--session", default=uuid4().hex)
    p.add_argument(
        "--reasoning", default=(config.get("agent") or {}).get("reasoning_effort")
    )
    p.add_argument("--tier")
    args = p.parse_args()
    if not args.model:
        p.error("configure model.default in the Hermes profile or pass --model")
    reply = run(
        args.prompt,
        args.model,
        args.session,
        args.provider or configured_provider or None,
        args.base_url,
        args.api_mode,
        reasoning=args.reasoning,
        tier=args.tier,
    )
    print(reply.get("final_response"))
    print("session", args.session)
