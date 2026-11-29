import re
import string
from encodings.quopri_codec import quopri_encode

import requests
import time
from config import LLM_API_BASE
from pydantic import BaseModel
from typing import Tuple

class Usage(BaseModel):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int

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




def call_llm(prompt, model, temperature=0.7) -> Tuple[str, Usage] | None:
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
    while True:
        try:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code == 429:
                print("⚠️ 429 Too Many Requests: Warte 1 Minute und versuche es erneut...")
                time.sleep(60)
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
        except Exception as e:
            print(f"LLM API Fehler: {e}")
            return None, None
