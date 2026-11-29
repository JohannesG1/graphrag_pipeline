from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, TypedDict

import requests

from utils.http_pool import with_connection_pool
from utils.retrieval_budget import RetrievalTimeout, bounded_timeout, check_budget, current_budget, measured, retry_sleep

from .config import LlmSettings
from .token_usage import append_token_usage


class ChatMessage(TypedDict):
    role: str
    content: str


class ChatCompletionClient(Protocol):
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...


@dataclass
class CerebrasChatClient:
    """Synchronous chat client backed by the official Cerebras SDK."""

    settings: LlmSettings
    client: Any | None = field(default=None, repr=False)

    @measured("chat")
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        normalized_messages = _validate_request(messages, temperature, max_tokens)
        completion_limit = max_tokens or self.settings.max_completion_tokens
        request: dict[str, Any] = {
            "messages": normalized_messages,
            "model": self.settings.model,
            "max_completion_tokens": completion_limit,
            "temperature": temperature,
            "top_p": self.settings.top_p,
            "stream": False,
        }
        if self.settings.reasoning_effort is not None:
            request["reasoning_effort"] = self.settings.reasoning_effort

        try:
            client = self._get_client()
            if current_budget() is not None:
                client = client.with_options(timeout=bounded_timeout(self.settings.timeout_seconds), max_retries=0)
            completion = client.chat.completions.create(**request)
            check_budget()
            log_token_usage(self.settings.model, completion)
            content = completion_content(completion)
        except RetrievalTimeout:
            raise
        except Exception as error:
            raise RuntimeError(f"Cerebras chat completion failed: {error}") from error
        if not content:
            raise RuntimeError("Cerebras chat completion returned empty content")
        return content

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        if not self.settings.api_key:
            raise RuntimeError(
                "CEREBRAS_API_KEY is not set; add it to the Core environment"
            )
        try:
            from cerebras.cloud.sdk import Cerebras
        except ImportError as error:
            raise RuntimeError(
                "cerebras-cloud-sdk is not installed; install the Core requirements"
            ) from error

        options: dict[str, Any] = {
            "api_key": self.settings.api_key,
            "timeout": self.settings.timeout_seconds,
            "max_retries": self.settings.max_retries,
        }
        if self.settings.api_base:
            options["base_url"] = self.settings.api_base
        self.client = Cerebras(**options)
        return self.client


@dataclass
class OpenAICompatibleChatClient:
    """Minimal synchronous client for OpenAI-compatible chat endpoints."""

    api_base: str = "https://your-llm-server.example/v1"
    model: str = "gemma4-31b"
    api_key: str | None = "ignored"
    timeout_seconds: float = 300.0
    max_retries: int = 3
    top_p: float = 1.0
    default_max_tokens: int | None = None
    session: requests.Session = field(default_factory=requests.Session)

    def __post_init__(self) -> None:
        with_connection_pool(self.session)
        self.api_base = self.api_base.rstrip("/")
        if not self.api_base:
            raise ValueError("api_base must be non-empty")
        if not self.model.strip():
            raise ValueError("model must be non-empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if self.default_max_tokens is not None and self.default_max_tokens < 1:
            raise ValueError("default_max_tokens must be positive")

    @measured("chat")
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        normalized_messages = _validate_request(messages, temperature, max_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": normalized_messages,
            "temperature": temperature,
            "top_p": self.top_p,
        }
        completion_limit = max_tokens or self.default_max_tokens
        if completion_limit is not None:
            payload["max_tokens"] = completion_limit

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=bounded_timeout(self.timeout_seconds),
                )
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < self.max_retries:
                        retry_after = response.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after
                            and retry_after.replace(".", "", 1).isdigit()
                            else min(8.0, 2.0**attempt)
                        )
                        retry_sleep(max(0.0, min(60.0, delay)))
                        continue
                response.raise_for_status()
                check_budget()
                body = response.json()
                log_token_usage(self.model, body)
                content = completion_content(body)
                if not content:
                    raise ValueError("chat completion returned empty content")
                return content
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                last_error = error
                if attempt < self.max_retries:
                    check_budget()
                    retry_sleep(min(8.0, 2.0**attempt))
                    continue
                break
        raise RuntimeError(
            f"OpenAI-compatible chat completion failed after "
            f"{self.max_retries + 1} attempts: {last_error}"
        ) from last_error


def log_token_usage(model: str, completion: Any) -> None:
    """Verbrauch eines einzelnen Aufrufs auf die Konsole und ins Protokoll.

    Der Endpunkt muss `usage` nicht mitschicken; fehlt der Block, bleibt die
    Konsole still und einzelne fehlende Felder erscheinen als `?`. Gemeldet
    wird der Aufruf trotzdem, damit eine ausgebliebene Meldung im Protokoll
    von einem ausgebliebenen Aufruf unterscheidbar bleibt."""
    usage = _member(completion, "usage")
    prompt_tokens = _usage_count(usage, "prompt_tokens")
    completion_tokens = _usage_count(usage, "completion_tokens")
    total_tokens = _usage_count(usage, "total_tokens")
    if total_tokens is None and None not in (prompt_tokens, completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    if usage is not None:
        print(
            f"[llm] {model} input={_shown(prompt_tokens)} "
            f"output={_shown(completion_tokens)} total={_shown(total_tokens)}",
            flush=True,
        )
    append_token_usage(
        model,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
        usage_reported=usage is not None,
    )


def _usage_count(usage: Any, name: str) -> int | None:
    if usage is None:
        return None
    value = _member(usage, name)
    return value if isinstance(value, int) else None


def _shown(value: int | None) -> str:
    return "?" if value is None else str(value)


def completion_content(completion: Any) -> str:
    choices = _member(completion, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        raise ValueError("chat completion response has no choices")
    message = _member(choices[0], "message")
    if message is None:
        raise ValueError("chat completion choice has no message")
    content = _member(message, "content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, (list, tuple)):
        text_parts = []
        for part in content:
            part_type = _member(part, "type")
            part_text = _member(part, "text")
            if part_type in {None, "text"} and isinstance(part_text, str):
                text_parts.append(part_text)
        return "".join(text_parts).strip()
    raise ValueError("chat completion message content is not text")


def _member(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _validate_request(
    messages: Sequence[ChatMessage],
    temperature: float,
    max_tokens: int | None,
) -> list[dict[str, str]]:
    normalized_messages = [dict(message) for message in messages]
    if not normalized_messages:
        raise ValueError("messages must be non-empty")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    return normalized_messages
