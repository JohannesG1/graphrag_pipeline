import os


LLM_API_BASE = os.getenv(
    "LLM_API_BASE",
    "https://your-llm-server.example/v1",
).rstrip("/")
