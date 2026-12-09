"""One place that talks to Claude, shared by the translator and Teach me.

Model: Claude Fable 5.2. Its thinking is always on (so there is no `thinking`
parameter to send) and depth is set with `output_config.effort`. Requests opt in
to server-side refusal fallbacks: if a safety classifier declines, the API
re-runs the same request on a fallback model inside the same call.

Every failure (no key, no package, network, refusal, truncation) returns None so
callers can drop to their offline path. The live demo never crashes over Claude.
"""
from __future__ import annotations

import os

from . import config as C

_client = None


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY")) and _get_client() is not None


def _get_client():
    global _client
    if _client is None:
        try:
            import anthropic

            _client = anthropic.Anthropic()
        except Exception:
            _client = None
    return _client


def build_request(user: str, system: str | None = None, max_tokens: int = 4096) -> dict:
    """The exact kwargs sent to `client.beta.messages.create` (unit-tested)."""
    req = {
        "model": C.LLM_MODEL,
        # Thinking counts toward max_tokens, so leave room past the short answer.
        "max_tokens": max_tokens,
        "output_config": {"effort": C.LLM_EFFORT},
        "betas": [C.LLM_FALLBACK_BETA],
        "fallbacks": "default",
        "messages": [{"role": "user", "content": user}],
    }
    if system:
        req["system"] = system
    return req


def ask(user: str, system: str | None = None, max_tokens: int = 4096) -> str | None:
    """Send one message; return the reply text, or None on any failure."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    client = _get_client()
    if client is None:
        return None
    try:
        resp = client.beta.messages.create(**build_request(user, system, max_tokens))
    except Exception:
        return None
    # "refusal" here means the whole fallback chain declined; "max_tokens" is a
    # cut-off answer. Neither is worth showing.
    if resp.stop_reason != "end_turn":
        return None
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return text or None
