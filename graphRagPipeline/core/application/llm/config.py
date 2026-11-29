from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping


CEREBRAS_PROVIDER = "cerebras"
OPENAI_COMPATIBLE_PROVIDER = "openai_compatible"


@dataclass(frozen=True)
class LlmSettings:
    """Provider-neutral LLM runtime settings."""

    provider: str = OPENAI_COMPATIBLE_PROVIDER
    model: str = "gemma4-31b"
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    temperature: float = 0.2
    top_p: float = 1.0
    max_completion_tokens: int = 1_024
    reasoning_effort: str | None = "medium"
    timeout_seconds: float = 300.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        provider = normalize_provider_name(self.provider)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", self.model.strip())
        if self.api_base is not None:
            object.__setattr__(self, "api_base", self.api_base.rstrip("/"))

        if not provider:
            raise ValueError("LLM provider must be non-empty")
        if not self.model:
            raise ValueError("LLM model must be non-empty")
        if self.api_base == "":
            raise ValueError("LLM API base must be non-empty when configured")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("LLM temperature must be between 0 and 2")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("LLM top_p must be between 0 and 1")
        if self.max_completion_tokens < 1:
            raise ValueError("LLM max completion tokens must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("LLM timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("LLM max retries must be non-negative")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "LlmSettings":
        env = os.environ if environment is None else environment
        provider = normalize_provider_name(
            env.get("LLM_PROVIDER", OPENAI_COMPATIBLE_PROVIDER)
        )

        if provider == CEREBRAS_PROVIDER:
            default_model = "gemma-4-31b"
            api_key = _optional(env.get("CEREBRAS_API_KEY"))
            api_base = _optional(env.get("CEREBRAS_BASE_URL"))
        else:
            default_model = "gemma4-31b"
            api_key = _optional(env.get("LLM_API_KEY", "ignored"))
            api_base = _optional(
                env.get(
                    "LLM_API_BASE",
                    "https://your-llm-server.example/v1",
                )
            )

        return cls(
            provider=provider,
            model=env.get("LLM_MODEL", default_model),
            api_key=api_key,
            api_base=api_base,
            temperature=float(env.get("LLM_TEMPERATURE", "0.2")),
            top_p=float(env.get("LLM_TOP_P", "1")),
            max_completion_tokens=int(
                env.get("LLM_MAX_COMPLETION_TOKENS", "1024")
            ),
            reasoning_effort=_optional(
                env.get("LLM_REASONING_EFFORT", "medium")
            ),
            timeout_seconds=float(env.get("LLM_TIMEOUT_SECONDS", "300")),
            max_retries=int(env.get("LLM_MAX_RETRIES", "3")),
        )


def normalize_provider_name(value: str) -> str:
    return value.strip().casefold().replace("-", "_")


def _optional(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None
