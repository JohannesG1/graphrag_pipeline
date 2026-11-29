"""LLM-Zugang und robustes JSON-Handling.

Der Client ist hier eigenstaendig implementiert statt aus dem Core importiert:
`core/application/llm` haengt an den Modulnamen `utils` und `objects`, die auf
dem Suchpfad dieser App mit eigenen Modulen kollidieren wuerden. Die
Umgebungsvariablen sind bewusst dieselben wie im Core, es kommen keine neuen dazu.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import requests

ChatMessage = dict[str, str]

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class ChatClient(Protocol):
    """Naht fuer Tests: die Pipeline kennt nur `complete`."""

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...


@dataclass
class OpenAICompatibleChatClient:
    """Minimaler Client gegen einen OpenAI-kompatiblen Endpunkt."""

    api_base: str
    model: str
    api_key: str | None = None
    timeout_seconds: float = 300.0
    max_retries: int = 3
    default_max_tokens: int = 4096

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens or self.default_max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                if content:
                    return content
                last_error = RuntimeError("Antwort ohne Inhalt")
            except Exception as error:
                last_error = error
            # Backoff waechst linear, damit ein langer Lauf einen Ausfall aussitzt.
            if attempt < self.max_retries:
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Chat-Completion fehlgeschlagen: {last_error}")


def get_chat_client() -> ChatClient:
    """Client aus denselben LLM_*-Variablen wie der Core."""
    api_base = os.getenv("LLM_API_BASE", "https://your-llm-server.example/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY") or None
    model = os.getenv("LLM_MODEL", "gemma4-31b")
    return OpenAICompatibleChatClient(
        api_base=api_base,
        model=model,
        api_key=api_key,
        timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "300")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
    )


def active_model_name() -> str:
    return os.getenv("LLM_MODEL", "gemma4-31b")


def extract_json(text: str) -> Any:
    """JSON aus einer Modellantwort loesen, auch wenn Prosa drumherum steht."""
    candidate = text.strip()
    block = _JSON_BLOCK.search(candidate)
    if block:
        candidate = block.group(1).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (candidate.find("{"), candidate.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("Antwort enthaelt kein JSON")
    end = max(candidate.rfind("}"), candidate.rfind("]"))
    if end <= start:
        raise ValueError("Antwort enthaelt kein vollstaendiges JSON")
    return json.loads(candidate[start : end + 1])


def complete_json(
    client: ChatClient,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> Any:
    """Ein Aufruf, bei ungueltigem JSON genau ein Reparaturversuch."""
    messages: list[ChatMessage] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = client.complete(messages, temperature=temperature, max_tokens=max_tokens)
    try:
        return extract_json(raw)
    except (ValueError, json.JSONDecodeError) as error:
        repair = list(messages) + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": (
                    f"Die Antwort war kein gueltiges JSON ({error}). "
                    "Gib ausschliesslich das korrigierte JSON aus, ohne Erklaerung "
                    "und ohne Codeblock-Markierung."
                ),
            },
        ]
        repaired = client.complete(repair, temperature=0.0, max_tokens=max_tokens)
        return extract_json(repaired)
