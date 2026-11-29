from __future__ import annotations

from typing import Any

from graphRagObjects import HybridKgRetrieval
from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever


DEFAULT_PRIOR_RESTART_WEIGHT = 0.1


class HippoRag2PriorRetriever(HippoRag2Retriever):
    """Benchmarkadapter fuer HippoRAG 2 mit Ontologie-Prior."""

    endpoint_path = "/indexingTyped/prior/hipporag2/retrieve"

    def __init__(
        self,
        *args: Any,
        prior_restart_weight: float = DEFAULT_PRIOR_RESTART_WEIGHT,
        **kwargs: Any,
    ) -> None:
        if not 0.0 <= prior_restart_weight <= 1.0:
            raise ValueError("prior_restart_weight must be between 0 and 1")
        super().__init__(*args, **kwargs)
        self.prior_restart_weight = prior_restart_weight

    def get_backend_name(self) -> str:
        return "hippo2Prior"

    def getConfigInfo(self) -> str:
        return (
            f"{super().getConfigInfo()}_"
            f"restart{_slug_number(self.prior_restart_weight)}"
        )

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["prior_restart_weight"] = self.prior_restart_weight
        return payload

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        result = HippoRag2Retriever._to_benchmark_retrieval(question, payload)
        prior = payload.get("prior")
        if prior is not None and not isinstance(prior, dict):
            raise ValueError("HippoRAG2 response contains invalid prior diagnostics")
        return result.model_copy(update={"prior": prior})


def _slug_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
