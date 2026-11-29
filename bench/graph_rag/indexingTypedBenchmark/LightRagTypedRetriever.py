from __future__ import annotations

from typing import Any

from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever


class LightRagTypedRetriever(LightRagRetriever):
    """Benchmark adapter for typed LightRAG on the indexingTyped index."""

    endpoint_path = "/indexingTyped/lightRag/retrieve"

    def __init__(
        self,
        *args: Any,
        enable_typed_query: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_typed_query = enable_typed_query

    def get_backend_name(self) -> str:
        return "lightTyped"

    def getConfigInfo(self) -> str:
        parts = [super().getConfigInfo()]
        if not self.enable_typed_query:
            parts.append("off")
        return "_".join(parts)

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["enable_typed_query"] = self.enable_typed_query
        return payload
