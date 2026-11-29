import requests
import time

LLM_API_BASE = "https://your-llm-server.example/v1"
LLM_TIMEOUT_SECONDS = 300


class BaseLlmAdapter:

    def __init__(self, model: str, retries: int = 3):
        self.model = model
        self.retries = retries

    def complete(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": 0.0, }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        headers = {"Authorization": "Bearer ignored", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = requests.post(f"{LLM_API_BASE}/chat/completions", headers=headers, json=payload,
                                         timeout=LLM_TIMEOUT_SECONDS)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                return content.strip()
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"chat completion failed after {self.retries + 1} attempts: {last_error}") from last_error
