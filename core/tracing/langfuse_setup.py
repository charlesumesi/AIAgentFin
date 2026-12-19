"""Langfuse setup: client creation, automatic OpenAI tracing, scoring and flushing.

Importing ``langfuse.openai`` patches the OpenAI SDK globally, so every chat
completion phidata makes (team leader and all member agents) is recorded as a
Langfuse generation without changing the agent definitions.
"""

import logging
import os
import re

logger = logging.getLogger(__name__)

_LANGFUSE_KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
_REQUIRED_HEADINGS = (
    r"^##\s*1\.\s*Sentiment Analysis",
    r"^##\s*2\.\s*Financial Data",
    r"^##\s*3\.\s*Consolidated Analysis",
)
_RECOMMENDATION = re.compile(r"\b(BUY|SELL|HOLD)\b")

_client = None


def _load_env() -> None:
    """Make the Langfuse keys available as environment variables.

    Production (Streamlit Cloud): copy them from st.secrets.
    Development (local): load them from the .env file.
    """
    try:
        import streamlit as st
        for key in _LANGFUSE_KEYS:
            if not os.environ.get(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # No secrets.toml locally: fall back to .env
        pass

    from dotenv import load_dotenv
    load_dotenv(".env")


def get_langfuse_client():
    """Return the shared Langfuse client, enabling OpenAI tracing on first call.

    If the keys are missing, tracing is switched off (with a warning) rather
    than stopping the app.
    """
    global _client
    if _client is not None:
        return _client

    _load_env()
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        logger.warning("Langfuse keys not found: tracing is disabled.")
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

    import langfuse.openai  # noqa: F401  (patches the OpenAI SDK for tracing)
    from langfuse import get_client

    _client = get_client()
    return _client


def score_response(trace_id: str | None, answer: str) -> None:
    """Attach automatic quality scores to a trace.

    - format_compliance (0-1): share of the three required '## 1./2./3.' headings present
    - has_recommendation (boolean): whether the answer contains BUY, SELL or HOLD
    """
    if not trace_id:
        return
    try:
        client = get_langfuse_client()
        found = sum(bool(re.search(p, answer, re.MULTILINE)) for p in _REQUIRED_HEADINGS)
        client.create_score(
            trace_id=trace_id,
            name="format_compliance",
            value=round(found / len(_REQUIRED_HEADINGS), 2),
            data_type="NUMERIC",
            comment=f"{found}/{len(_REQUIRED_HEADINGS)} required headings present",
        )
        match = _RECOMMENDATION.search(answer)
        client.create_score(
            trace_id=trace_id,
            name="has_recommendation",
            value=1 if match else 0,
            data_type="BOOLEAN",
            comment=match.group(1) if match else "No BUY/SELL/HOLD found",
        )
    except Exception as e:
        # Observability must never break the app
        logger.warning("Langfuse scoring failed: %s", e)


def flush() -> None:
    """Send any buffered traces and scores to Langfuse."""
    try:
        get_langfuse_client().flush()
    except Exception as e:
        logger.warning("Langfuse flush failed: %s", e)
