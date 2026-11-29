from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval
from lightRagOgrBenchmark.LightRagOgrRetriever import (
    gate_slug,
    parse_chunks,
    post_with_retry,
    report_diagnostics,
)


DEFAULT_CORE_URL = "http://127.0.0.1:8000"
# Wie beim HippoRAG-2-Adapter: Der Core cached den Graphen, ein Cache-Miss
# unter Last bedeutet aber weiterhin Neo4j-Fetch, PPR und LLM-Schritte.
DEFAULT_TIMEOUT_SECONDS = 240.0
DEFAULT_TOP_K_ENTITIES = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class HippoRag2OgrRetriever:
    """Adapter für `/hippoRag2Ogr/retrieve` (HippoRAG2-OGR-H1).

    PPR, Seeding und Recognition Memory bleiben unverändert; die vom Filter
    behaltenen Tripel liefern Relation-IDs, deren belegte Assertions eine zweite
    Chunk-Rangliste bilden. Beide Listen gehen per Reciprocal Rank Fusion
    zusammen. H1 kostet keinen zusätzlichen Modellaufruf.

    `enable_ontology_channel=False` ist die Kontrollbedingung und muss die
    Zahlen des `hippo2`-Adapters reproduzieren.

    `normalize_candidate_budget` kappt zusätzlich auf die Zahl der vom Reranker
    tatsächlich bewerteten Kandidaten. Das ist eine echte Verhaltensänderung
    gegenüber der Basis und deshalb eine eigene Zelle, kein Default.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = DEFAULT_TOP_K_ENTITIES,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        enable_ontology_channel: bool = True,
        normalize_candidate_budget: bool = False,
        require_grounded: bool = True,
        allow_fallback_predicate: bool = False,
        allow_domain_range_violation: bool = False,
        context_relations: str = "expanded",
        context_relation_limit: int = 40,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = time.sleep,
        verbose: bool = True,
    ) -> None:
        configured_url = base_url or os.getenv(
            "GRAPHRAG_CORE_URL", DEFAULT_CORE_URL
        )
        self.base_url = configured_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.http_client = http_client
        self.top_k_entities = top_k_entities
        self.enable_rerank = enable_rerank
        self.enable_triple_filter = enable_triple_filter
        self.enable_ontology_channel = enable_ontology_channel
        self.normalize_candidate_budget = normalize_candidate_budget
        self.require_grounded = require_grounded
        self.allow_fallback_predicate = allow_fallback_predicate
        self.allow_domain_range_violation = allow_domain_range_violation
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn
        self.verbose = verbose
        # Diese Klasse erbt - anders als die Ogr2-/Ogr3-Adapter - nicht von
        # HippoRag2Retriever, der Faktenblock muss hier also eigens
        # durchgereicht und benannt werden. Ohne das bekaeme ein OGR-Lauf
        # stillschweigend den neuen Kontext unter altem Dateinamen.
        if context_relations not in ("none", "matched", "expanded"):
            raise ValueError(
                "context_relations must be none, matched or expanded"
            )
        if context_relation_limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        self.context_relations = context_relations
        self.context_relation_limit = context_relation_limit

    def get_backend_name(self) -> str:
        return "hippo2Ogr"

    def getConfigInfo(self) -> str:
        return "_".join(
            [
                self.get_backend_name(),
                *(["reranking"] if self.enable_rerank else []),
                *([] if self.enable_triple_filter else ["nofilter"]),
                gate_slug(
                    self.enable_ontology_channel,
                    self.require_grounded,
                    self.allow_fallback_predicate,
                    self.allow_domain_range_violation,
                ),
                *(["budget"] if self.normalize_candidate_budget else []),
                self._context_slug(),
            ]
        )

    def _context_slug(self) -> str:
        if self.context_relations == "none":
            return "relnone"
        return f"rel{self.context_relations}{self.context_relation_limit}"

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
            "normalize_candidate_budget": self.normalize_candidate_budget,
            "require_grounded": self.require_grounded,
            "allow_fallback_predicate": self.allow_fallback_predicate,
            "allow_domain_range_violation": (
                self.allow_domain_range_violation
            ),
            "context_relations": self.context_relations,
            "context_relation_limit": self.context_relation_limit,
        }
        response_payload = post_with_retry(
            self,
            f"{self.base_url}/hippoRag2Ogr/retrieve",
            payload,
            "HippoRAG2-OGR",
        )
        return self._to_benchmark_retrieval(question, response_payload)

    def _to_benchmark_retrieval(
        self,
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        chunks = parse_chunks(payload, "HippoRAG2-OGR")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError(
                "HippoRAG2-OGR response contains an invalid context"
            )
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError(
                "HippoRAG2-OGR response contains an invalid message"
            )
        seed_nodes = payload.get("seed_nodes")
        entities = payload.get("entities")
        relations = payload.get("relations")
        diagnostics = payload.get("ontology")
        report_diagnostics(self, diagnostics)
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=(
                len(seed_nodes) if isinstance(seed_nodes, list) else 0
            ),
            entity_count=len(entities) if isinstance(entities, list) else 0,
            # Gezaehlt wird der gerenderte Faktenblock - dieselbe Bedeutung
            # wie in jedem anderen HippoRAG-Adapter. Vorher standen hier die
            # vom Recognition-Memory behaltenen Tripel; die beschrieben den
            # Ontologiekanal, nicht den Kontext, und machten die Zeile
            # "seedEntities/entities/relations" zwischen den Adaptern
            # unvergleichbar. Die Kanalzahlen stehen unveraendert in
            # `ontology`.
            relation_count=len(relations) if isinstance(relations, list) else 0,
            ontology=diagnostics if isinstance(diagnostics, dict) else None,
        )
