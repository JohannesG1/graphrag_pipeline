from __future__ import annotations

from typing import Any

from graphRagObjects import HybridKgRetrieval
from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever

from .AnswerTypeConfig import (
    AnswerTypeConfig,
    attach_answer_type_diagnostics,
)
from .LightRagTypedRetriever import LightRagTypedRetriever


class LightRagAnswerTypeRetriever(LightRagTypedRetriever):
    """Benchmark adapter for answer-type-guided typed LightRAG."""

    endpoint_path = "/indexingTyped/answerType/lightRag/retrieve"

    def __init__(
        self,
        *args: Any,
        answer_type_config: AnswerTypeConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.answer_type_config = answer_type_config or AnswerTypeConfig()

    def get_backend_name(self) -> str:
        return "lightAtfa"

    def getConfigInfo(self) -> str:
        return "_".join(
            [super().getConfigInfo(), *self.answer_type_config.config_slugs()]
        )

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["answer_type"] = self.answer_type_config.as_payload()
        return payload

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        result = LightRagRetriever._to_benchmark_retrieval(question, payload)
        return attach_answer_type_diagnostics(result, payload)
