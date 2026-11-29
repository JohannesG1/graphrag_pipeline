from __future__ import annotations

import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval
from hippoRag2Benchmark.HippoRag2Retriever import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOP_K_ENTITIES,
    HippoRag2Retriever,
    _slug_number,
)


class HippoRag2Ogr3Retriever(HippoRag2Retriever):
    """Benchmark adapter for the typed fact-seed rescue endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = DEFAULT_TOP_K_ENTITIES,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        enable_ontology_channel: bool = True,
        max_typed_queries: int = 4,
        ontology_linking_top_k: int = 8,
        max_ontology_seed_entities: int = 4,
        max_ontology_seed_fraction: float = 0.1,
        linking_top_k: int | None = None,
        top_k_seed_passages: int | None = None,
        passage_node_weight: float | None = None,
        passage_score_normalization: str | None = None,
        relation_edge_weight_mode: str | None = None,
        specificity_exponent: float | None = None,
        passage_instruction: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = time.sleep,
        verbose: bool = True,
    ) -> None:
        if max_typed_queries < 1:
            raise ValueError("max_typed_queries must be at least 1")
        if ontology_linking_top_k < 1:
            raise ValueError("ontology_linking_top_k must be at least 1")
        if max_ontology_seed_entities < 1:
            raise ValueError("max_ontology_seed_entities must be at least 1")
        if not 0.0 <= max_ontology_seed_fraction < 1.0:
            raise ValueError("max_ontology_seed_fraction must be in [0, 1)")
        super().__init__(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            top_k_entities=top_k_entities,
            enable_rerank=enable_rerank,
            enable_triple_filter=enable_triple_filter,
            linking_top_k=linking_top_k,
            top_k_seed_passages=top_k_seed_passages,
            passage_node_weight=passage_node_weight,
            passage_score_normalization=passage_score_normalization,
            relation_edge_weight_mode=relation_edge_weight_mode,
            specificity_exponent=specificity_exponent,
            passage_instruction=passage_instruction,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            sleep_fn=sleep_fn,
        )
        self.enable_ontology_channel = enable_ontology_channel
        self.max_typed_queries = max_typed_queries
        self.ontology_linking_top_k = ontology_linking_top_k
        self.max_ontology_seed_entities = max_ontology_seed_entities
        self.max_ontology_seed_fraction = max_ontology_seed_fraction
        self.verbose = verbose

    def get_backend_name(self) -> str:
        return "hippo2Ogr3"

    def getConfigInfo(self) -> str:
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        if not self.enable_triple_filter:
            parts.append("nofilter")
        if not self.enable_ontology_channel:
            parts.append("off")
        else:
            parts.extend(
                [
                    "typedseed",
                    f"tq{self.max_typed_queries}",
                    f"tk{self.ontology_linking_top_k}",
                    f"sn{self.max_ontology_seed_entities}",
                    f"sf{_slug_number(self.max_ontology_seed_fraction)}",
                ]
            )
        parts.extend(self._seeding_slugs())
        return "_".join(parts)

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if topKDocuments < 1:
            raise ValueError("topKDocuments must be at least 1")
        payload = {
            "question": question,
            "top_k_entities": self.top_k_entities,
            "top_k_chunks": topKDocuments,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
            "enable_triple_filter": self.enable_triple_filter,
            "enable_ontology_channel": self.enable_ontology_channel,
            "max_typed_queries": self.max_typed_queries,
            "ontology_linking_top_k": self.ontology_linking_top_k,
            "max_ontology_seed_entities": self.max_ontology_seed_entities,
            "max_ontology_seed_fraction": self.max_ontology_seed_fraction,
            **self._seeding_payload(),
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}/hippoRag2Ogr3/retrieve",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                return self._to_ogr_3_retrieval(question, response.json())
            except requests.exceptions.RequestException as error:
                status = getattr(error.response, "status_code", None)
                if status is not None and status < 500:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    self.sleep_fn(self.retry_backoff_seconds * attempt)
        raise last_error  # type: ignore[misc]

    def _to_ogr_3_retrieval(
        self,
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        base = self._to_benchmark_retrieval(question, payload)
        diagnostics = payload.get("ontology")
        if isinstance(diagnostics, dict):
            base = base.model_copy(update={"ontology": diagnostics})
            self._report_diagnostics(diagnostics)
        return base

    def _report_diagnostics(self, diagnostics: dict[str, Any]) -> None:
        if not self.verbose or not diagnostics.get("enabled"):
            return
        print(
            "ontology3: queries={queries} typed={typed} novel={novel} "
            "seeds={seeds} mass={mass:.3f} reason={reason}".format(
                queries=diagnostics.get("typed_queries", 0),
                typed=diagnostics.get("typed_relation_hits", 0),
                novel=diagnostics.get("typed_relation_novel", 0),
                seeds=diagnostics.get("ontology_seed_nodes", 0),
                mass=float(
                    diagnostics.get("ontology_seed_mass_fraction", 0.0) or 0.0
                ),
                reason=diagnostics.get("fallback_reason") or "-",
            )
        )
