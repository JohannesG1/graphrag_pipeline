from __future__ import annotations

from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk
from hippoRag2Benchmark.HippoRag2Retriever import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOP_K_ENTITIES,
    HippoRag2Retriever,
)
from lightRagOgrBenchmark.LightRagOgrRetriever import gate_slug


class HippoRag2Ogr2Retriever(HippoRag2Retriever):
    """Benchmarkadapter für die gerichtete `/hippoRag2Ogr2`-Expansion."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = DEFAULT_TOP_K_ENTITIES,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        enable_ontology_channel: bool = True,
        require_grounded: bool = True,
        allow_fallback_predicate: bool = False,
        allow_domain_range_violation: bool = False,
        allow_validation_fallback: bool = True,
        max_ontology_candidates: int = 8,
        min_ontology_score: float = 0.03,
        max_final_ontology_fraction: float = 1.0 / 3.0,
        linking_top_k: int | None = None,
        top_k_seed_passages: int | None = None,
        passage_node_weight: float | None = None,
        passage_score_normalization: str | None = None,
        relation_edge_weight_mode: str | None = None,
        specificity_exponent: float | None = None,
        passage_instruction: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = None,
        verbose: bool = True,
    ) -> None:
        import time

        if max_ontology_candidates < 0:
            raise ValueError("max_ontology_candidates must not be negative")
        if not 0.0 <= min_ontology_score <= 1.0:
            raise ValueError("min_ontology_score must be in [0, 1]")
        if not 0.0 <= max_final_ontology_fraction <= 1.0:
            raise ValueError("max_final_ontology_fraction must be in [0, 1]")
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
            sleep_fn=sleep_fn or time.sleep,
        )
        self.enable_ontology_channel = enable_ontology_channel
        self.require_grounded = require_grounded
        self.allow_fallback_predicate = allow_fallback_predicate
        self.allow_domain_range_violation = allow_domain_range_violation
        self.allow_validation_fallback = allow_validation_fallback
        self.max_ontology_candidates = max_ontology_candidates
        self.min_ontology_score = min_ontology_score
        self.max_final_ontology_fraction = max_final_ontology_fraction
        self.verbose = verbose

    def get_backend_name(self) -> str:
        return "hippo2Ogr2"

    def getConfigInfo(self) -> str:
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        if not self.enable_triple_filter:
            parts.append("nofilter")
        parts.append(
            gate_slug(
                self.enable_ontology_channel,
                self.require_grounded,
                self.allow_fallback_predicate,
                self.allow_domain_range_violation,
            )
        )
        if self.enable_ontology_channel:
            parts.extend(
                [
                    f"oc{self.max_ontology_candidates}",
                    f"os{_number_slug(self.min_ontology_score)}",
                    f"fq{_number_slug(self.max_final_ontology_fraction)}",
                ]
            )
            if not self.allow_validation_fallback:
                parts.append("validonly")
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
            "require_grounded": self.require_grounded,
            "allow_fallback_predicate": self.allow_fallback_predicate,
            "allow_domain_range_violation": self.allow_domain_range_violation,
            "allow_validation_fallback": self.allow_validation_fallback,
            "max_ontology_candidates": self.max_ontology_candidates,
            "min_ontology_score": self.min_ontology_score,
            "max_final_ontology_fraction": self.max_final_ontology_fraction,
            **self._seeding_payload(),
        }
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}/hippoRag2Ogr2/retrieve",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                return self._to_ogr_2_retrieval(question, response.json())
            except requests.exceptions.RequestException as error:
                status = getattr(error.response, "status_code", None)
                if status is not None and status < 500:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    self.sleep_fn(self.retry_backoff_seconds * attempt)
        raise last_error  # type: ignore[misc]

    def _to_ogr_2_retrieval(
        self,
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        chunks = _parse_chunks(payload)
        context = payload.get("context")
        message = payload.get("message")
        if context is not None and not isinstance(context, str):
            raise ValueError("HippoRAG2-OGR2 response has invalid context")
        if message is not None and not isinstance(message, str):
            raise ValueError("HippoRAG2-OGR2 response has invalid message")
        seed_nodes = payload.get("seed_nodes")
        entities = payload.get("entities")
        triples = payload.get("triples")
        diagnostics = payload.get("ontology")
        _report_diagnostics(self, diagnostics)
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=(
                len(seed_nodes) if isinstance(seed_nodes, list) else 0
            ),
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=(
                sum(1 for item in triples if item.get("kept", True))
                if isinstance(triples, list)
                else 0
            ),
            ontology=diagnostics if isinstance(diagnostics, dict) else None,
        )


def _parse_chunks(payload: dict[str, Any]) -> list[TextChunk]:
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise ValueError("HippoRAG2-OGR2 response has no chunks list")
    result: list[TextChunk] = []
    for ranked in raw_chunks:
        chunk = ranked.get("chunk") if isinstance(ranked, dict) else None
        if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
            raise ValueError("HippoRAG2-OGR2 response has an invalid chunk")
        document_id = chunk.get("document_id")
        result.append(
            TextChunk(
                id=chunk.get("id"),
                chunkNr=chunk.get("position"),
                document=chunk.get("document_name") or document_id,
                text=chunk["text"],
                meta={
                    "document_id": document_id,
                    "score": ranked.get("score"),
                    "channels": ranked.get("channels", []),
                    "assertion_ids": ranked.get("assertion_ids", []),
                    "path_ids": ranked.get("path_ids", []),
                    "coverage_keys": ranked.get("coverage_keys", []),
                    "ontology_score": ranked.get("ontology_score"),
                    "hop_count": ranked.get("hop_count"),
                },
            )
        )
    return result


def _report_diagnostics(retriever: Any, diagnostics: Any) -> None:
    if not retriever.verbose or not isinstance(diagnostics, dict):
        return
    if not diagnostics.get("enabled"):
        return
    print(
        "ontology2: paths={paths} anchors={anchors} novel={novel} "
        "appended={appended} selected={selected} reason={reason}".format(
            paths=diagnostics.get("paths_evaluated", 0),
            anchors=len(diagnostics.get("anchor_entity_ids", [])),
            novel=diagnostics.get("ontology_novel_candidates", 0),
            appended=diagnostics.get("ontology_candidates_appended", 0),
            selected=diagnostics.get("final_ontology_selected", 0),
            reason=diagnostics.get("fallback_reason") or "-",
        )
    )


def _number_slug(value: float) -> str:
    return format(value, ".6g").replace("-", "m").replace(".", "p")
