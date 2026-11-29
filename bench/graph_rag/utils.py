import re
import string
import requests
import time
from config import LLM_API_BASE
from pydantic import BaseModel
from typing import Tuple

from graphRagObjects import Usage

LLM_CONNECT_TIMEOUT_SECONDS = 10
LLM_READ_TIMEOUT_SECONDS = 300
LLM_MAX_RETRIES = 3


def normalize_answer(s):
    """Normalization of the answer (removing articles, punctuation, and whitespace)."""
    if s is None:
        return ""
    s = str(s)
    
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def call_llm(prompt, model, temperature=0.01) -> Tuple[str, Usage]:
    """Ruft das LLM über eine OpenAI-kompatible API auf."""
    url = f"{LLM_API_BASE}/chat/completions"
    headers = {
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that provides concise factual answers."},
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature
    }
    last_error = None
    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(LLM_CONNECT_TIMEOUT_SECONDS, LLM_READ_TIMEOUT_SECONDS),
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < LLM_MAX_RETRIES:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = (
                            float(retry_after)
                            if retry_after
                            else min(8.0, 2.0**attempt)
                        )
                    except ValueError:
                        delay = min(8.0, 2.0**attempt)
                    delay = max(0.0, min(60.0, delay))
                    print(
                        f"LLM API HTTP {response.status_code}; erneuter Versuch "
                        f"{attempt + 2}/{LLM_MAX_RETRIES + 1} in {delay:g}s",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
            response.raise_for_status()
            data = response.json()
            answer = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            usage = Usage(
                completion_tokens=usage.get("completion_tokens"),
                prompt_tokens=usage.get("prompt_tokens"),
                total_tokens=usage.get("total_tokens")
            )
            return answer, usage
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as error:
            last_error = error
            if attempt < LLM_MAX_RETRIES:
                delay = min(8.0, 2.0**attempt)
                print(
                    f"LLM API Fehler: {error}; erneuter Versuch "
                    f"{attempt + 2}/{LLM_MAX_RETRIES + 1} in {delay:g}s",
                    flush=True,
                )
                time.sleep(delay)
                continue
    raise RuntimeError(
        f"LLM API Aufruf nach {LLM_MAX_RETRIES + 1} Versuchen fehlgeschlagen: {last_error}"
    ) from last_error

