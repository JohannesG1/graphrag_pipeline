from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Protocol

from .clients import (
    CerebrasChatClient,
    ChatCompletionClient,
    OpenAICompatibleChatClient,
)
from .config import (
    CEREBRAS_PROVIDER,
    OPENAI_COMPATIBLE_PROVIDER,
    LlmSettings,
    normalize_provider_name,
)


class LlmProvider(Protocol):
    settings: LlmSettings

    def create_chat_client(self) -> ChatCompletionClient: ...

    def create_dspy_lm(self) -> Any: ...


@dataclass
class CerebrasProvider:
    settings: LlmSettings
    _chat_client: CerebrasChatClient | None = field(
        default=None, init=False, repr=False
    )

    def create_chat_client(self) -> CerebrasChatClient:
        if self._chat_client is None:
            self._chat_client = CerebrasChatClient(self.settings)
        return self._chat_client

    def create_dspy_lm(self) -> Any:
        import dspy

        return dspy.LM(
            f"cerebras/{self.settings.model}",
            **_dspy_options(self.settings),
        )


@dataclass
class OpenAICompatibleProvider:
    settings: LlmSettings
    _chat_client: OpenAICompatibleChatClient | None = field(
        default=None, init=False, repr=False
    )

    def create_chat_client(self) -> OpenAICompatibleChatClient:
        if self._chat_client is None:
            self._chat_client = OpenAICompatibleChatClient(
                api_base=self.settings.api_base
                or "https://your-llm-server.example/v1",
                model=self.settings.model,
                api_key=self.settings.api_key,
                timeout_seconds=self.settings.timeout_seconds,
                max_retries=self.settings.max_retries,
                top_p=self.settings.top_p,
                default_max_tokens=self.settings.max_completion_tokens,
            )
        return self._chat_client

    def create_dspy_lm(self) -> Any:
        import dspy

        options = _dspy_options(self.settings)
        # The former TH endpoint does not implement Cerebras reasoning options.
        options.pop("reasoning_effort", None)
        options["api_base"] = (
            self.settings.api_base
            or "https://your-llm-server.example/v1"
        )
        return dspy.LM(f"openai/{self.settings.model}", **options)


ProviderFactory = Callable[[LlmSettings], LlmProvider]
_PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    CEREBRAS_PROVIDER: CerebrasProvider,
    OPENAI_COMPATIBLE_PROVIDER: OpenAICompatibleProvider,
}


def register_llm_provider(
    name: str, factory: ProviderFactory, *, replace: bool = False
) -> None:
    """Register an additional provider without changing Core call sites."""
    normalized_name = normalize_provider_name(name)
    if not normalized_name:
        raise ValueError("LLM provider name must be non-empty")
    if normalized_name in _PROVIDER_FACTORIES and not replace:
        raise ValueError(f"LLM provider '{normalized_name}' is already registered")
    _PROVIDER_FACTORIES[normalized_name] = factory


def create_llm_provider(settings: LlmSettings | None = None) -> LlmProvider:
    resolved = settings or LlmSettings.from_environment()
    try:
        factory = _PROVIDER_FACTORIES[resolved.provider]
    except KeyError as error:
        available = ", ".join(sorted(_PROVIDER_FACTORIES))
        raise ValueError(
            f"Unknown LLM provider '{resolved.provider}'. Available: {available}"
        ) from error
    return factory(resolved)


@lru_cache(maxsize=1)
def get_llm_provider() -> LlmProvider:
    """Return the process-wide provider so SDK connections can be reused."""
    return create_llm_provider()


def clear_llm_provider() -> None:
    """Clear the cached provider, primarily for tests and configuration reloads."""
    get_llm_provider.cache_clear()


def _dspy_options(settings: LlmSettings) -> dict[str, Any]:
    options: dict[str, Any] = {
        "model_type": "chat",
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_completion_tokens,
        "cache": False,
    }
    if settings.api_key:
        options["api_key"] = settings.api_key
    if settings.reasoning_effort:
        options["reasoning_effort"] = settings.reasoning_effort
    options["timeout"] = settings.timeout_seconds
    options["num_retries"] = settings.max_retries
    return options
