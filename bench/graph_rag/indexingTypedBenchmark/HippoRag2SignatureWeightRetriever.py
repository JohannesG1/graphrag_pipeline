from __future__ import annotations

from typing import Any

from graphRagObjects import HybridKgRetrieval
from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever

from .SignatureWeightConfig import (
    SignatureWeightConfig,
    attach_signature_weight_diagnostics,
)


class HippoRag2SignatureWeightRetriever(HippoRag2Retriever):
    """Benchmarkadapter fuer HippoRAG 2 mit ontologiegefuehrten Kantengewichten.

    `question_type` und `answer_type` sind Uebersteuerungen fuer eine
    Obergrenzenzelle: mit HotpotQAs Goldlabel misst der Lauf den Effekt der
    Gewichtung ohne den Fehler der beiden Praediktoren. Nicht gesetzt heisst,
    der Core sagt beides selbst vorher.
    """

    endpoint_path = "/indexingTyped/signatureWeights/hippoRag2/retrieve"

    def __init__(
        self,
        *args: Any,
        enable_typed_query: bool = True,
        signature_weight_config: SignatureWeightConfig | None = None,
        question_type: str | None = None,
        answer_type: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_typed_query = enable_typed_query
        self.signature_weight_config = (
            signature_weight_config or SignatureWeightConfig()
        )
        self.question_type = question_type
        self.answer_type = answer_type

    def get_backend_name(self) -> str:
        return "hippo2SigW"

    def getConfigInfo(self) -> str:
        parts = [super().getConfigInfo()]
        if not self.enable_typed_query:
            parts.append("off")
        parts.extend(self.signature_weight_config.config_slugs())
        if self.question_type is not None:
            parts.append(f"qt{self.question_type}")
        if self.answer_type is not None:
            parts.append(f"at{self.answer_type}")
        return "_".join(parts)

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["enable_typed_query"] = self.enable_typed_query
        payload["signature_weights"] = self.signature_weight_config.as_payload()
        if self.question_type is not None:
            payload["question_type"] = self.question_type
        if self.answer_type is not None:
            payload["answer_type"] = self.answer_type
        return payload

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        result = HippoRag2Retriever._to_benchmark_retrieval(question, payload)
        return attach_signature_weight_diagnostics(result, payload)
