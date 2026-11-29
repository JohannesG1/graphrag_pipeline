from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache

from llm import (
    ChatCompletionClient,
    ChatMessage,
    OpenAICompatibleChatClient,
    create_llm_provider,
    get_llm_provider,
)


def create_light_rag_chat_client() -> ChatCompletionClient:
    return get_llm_provider().create_chat_client()


@lru_cache(maxsize=1)
def create_light_rag_reranker_client() -> ChatCompletionClient:
    """Create a dedicated role client while reusing the configured provider."""
    base_settings = get_llm_provider().settings
    settings = replace(
        base_settings,
        model=os.getenv("LIGHTRAG_RERANKER_MODEL", base_settings.model),
        temperature=0.0,
        max_completion_tokens=int(
            os.getenv("LIGHTRAG_RERANKER_MAX_OUTPUT_TOKENS", "1024")
        ),
    )
    return create_llm_provider(settings).create_chat_client()


def final_answer_text(output: str) -> str:
    """Return the final section while tolerating common CoT headings."""
    normalized = (output or "").strip()
    lowered = normalized.casefold()
    markers = ("final answer:", "final output:", "final:")
    best_index = -1
    best_marker = ""
    for marker in markers:
        index = lowered.rfind(marker)
        if index > best_index:
            best_index = index
            best_marker = marker
    if best_index >= 0:
        return normalized[best_index + len(best_marker):].strip()
    return normalized
