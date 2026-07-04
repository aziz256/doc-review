"""LLM factory for the document review tool.

Uses Claude via the official langchain-anthropic integration.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

AVAILABLE_MODELS = [
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-haiku-4-5",
]

DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "claude-opus-4-8")
if DEFAULT_MODEL not in AVAILABLE_MODELS:
    AVAILABLE_MODELS.insert(0, DEFAULT_MODEL)

SYSTEM_PROMPT = (
    "You are an expert document review analyst working inside a due-diligence "
    "platform used by financial services and legal teams. You read contracts, "
    "financial reports, presentations, and memos with extreme care.\n\n"
    "Rules you always follow:\n"
    "- Ground every claim in the provided document text. Never invent facts, "
    "numbers, parties, or clauses that are not in the documents.\n"
    "- When you quote, quote exactly (short excerpts, not whole pages).\n"
    "- If the document does not contain the information needed, say so "
    "explicitly rather than guessing.\n"
    "- Prefer precise, professional language suitable for an analyst audience."
)


def get_llm(
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 16000,
) -> ChatAnthropic:
    """Build a ChatAnthropic client.

    Falls back to the ANTHROPIC_API_KEY environment variable when no key is
    passed. Sampling params (temperature/top_p) are intentionally not set —
    they are rejected by current Opus-tier models.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError(
            "No Anthropic API key found. Set ANTHROPIC_API_KEY or enter a key "
            "in the sidebar."
        )
    return ChatAnthropic(model=model, max_tokens=max_tokens, api_key=key)
