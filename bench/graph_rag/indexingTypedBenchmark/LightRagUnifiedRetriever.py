from __future__ import annotations

from typing import Any

from graphRagObjects import HybridKgRetrieval
from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever

from .AnswerTypeConfig import AnswerTypeConfig, attach_answer_type_diagnostics
from .ontology import OntologyKey, validate_ontology


class LightRagUnifiedRetriever(LightRagRetriever):
    """Benchmark adapter for typed search, prior, OGR fusion and ATFA."""

    endpoint_path = "/indexingTyped/unified/lightRag/retrieve"

    def __init__(
        self,
        *args: Any,
        ontology: OntologyKey = "refined",
        enable_typed_query: bool = True,
        enable_prior: bool = True,
        enable_ontology_channel: bool = True,
        answer_type_config: AnswerTypeConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self.ontology = validate_ontology(ontology)
        super().__init__(*args, **kwargs)
        if self.mode != "mix":
            raise ValueError("Unified LightRAG requires mode='mix'")
        self.enable_typed_query = enable_typed_query
        self.enable_prior = enable_prior
        self.enable_ontology_channel = enable_ontology_channel
        self.answer_type_config = answer_type_config or AnswerTypeConfig()

    def get_backend_name(self) -> str:
        return "lightUnified"

    def getConfigInfo(self) -> str:
        return "_".join([
            super().getConfigInfo(),
            f"ontology-{self.ontology}",
            f"typed{int(self.enable_typed_query)}",
            f"prior{int(self.enable_prior)}",
            "ogrstrict" if self.enable_ontology_channel else "ogroff",
            "atfa",
            *(self.answer_type_config.config_slugs() or ["full"]),
        ])

    def _request_payload(self, question: str, top_k_documents: int) -> dict[str, Any]:
        payload = super()._request_payload(question, top_k_documents)
        payload["ontology"] = self.ontology
        payload.update(
            enable_typed_query=self.enable_typed_query,
            enable_prior=self.enable_prior,
            enable_ontology_channel=self.enable_ontology_channel,
            answer_type=self.answer_type_config.as_payload(),
            timeout_seconds=min(self.timeout_seconds, 600.0),
        )
        return payload

    @staticmethod
    def _to_benchmark_retrieval(question: str, payload: dict[str, Any]) -> HybridKgRetrieval:
        result = LightRagRetriever._to_benchmark_retrieval(question, payload)
        result = attach_answer_type_diagnostics(result, payload)
        diagnostics = payload.get("ontology")
        if not isinstance(diagnostics, dict):
            raise ValueError("Unified LightRAG response contains invalid ontology diagnostics")
        return result.model_copy(update={"ontology": diagnostics})
