from __future__ import annotations

import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk
from lightRagOgrBenchmark.LightRagOgrRetriever import (
    DEFAULT_LIGHTRAG_MODE,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_USE_SPECIFICITY_WEIGHTING,
    LightRagOgrRetriever,
    count_seed_entities,
    post_with_retry,
)


DEFAULT_MAX_ONTOLOGY_CANDIDATES = 12
DEFAULT_MIN_ONTOLOGY_SCORE = 0.05


class LightRagOgr2Retriever(LightRagOgrRetriever):
    """Adapter für den verdrängungssicheren `/lightRagOgr2`-Endpunkt."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        mode: str = DEFAULT_LIGHTRAG_MODE,
        use_specificity_weighting: bool = DEFAULT_USE_SPECIFICITY_WEIGHTING,
        enable_rerank: bool = True,
        enable_ontology_channel: bool = True,
        require_grounded: bool = True,
        allow_fallback_predicate: bool = False,
        allow_domain_range_violation: bool = False,
        allow_validation_fallback: bool = True,
        max_ontology_candidates: int = DEFAULT_MAX_ONTOLOGY_CANDIDATES,
        min_ontology_score: float = DEFAULT_MIN_ONTOLOGY_SCORE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = time.sleep,
        verbose: bool = True,
    ) -> None:
        if max_ontology_candidates < 0:
            raise ValueError("max_ontology_candidates must not be negative")
        if not 0.0 <= min_ontology_score <= 1.0:
            raise ValueError("min_ontology_score must be in [0, 1]")
        super().__init__(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            mode=mode,
            use_specificity_weighting=use_specificity_weighting,
            enable_rerank=enable_rerank,
            enable_ontology_channel=enable_ontology_channel,
            require_grounded=require_grounded,
            allow_fallback_predicate=allow_fallback_predicate,
            allow_domain_range_violation=allow_domain_range_violation,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            sleep_fn=sleep_fn,
            verbose=verbose,
        )
        self.allow_validation_fallback = allow_validation_fallback
        self.max_ontology_candidates = max_ontology_candidates
        self.min_ontology_score = min_ontology_score

    def get_backend_name(self) -> str:
        return "lightOgr2"

    def getConfigInfo(self) -> str:
        base = super().getConfigInfo()
        if not self.enable_ontology_channel:
            return base
        parts = [
            base,
            f"oc{self.max_ontology_candidates}",
            f"os{_number_slug(self.min_ontology_score)}",
        ]
        if not self.allow_validation_fallback:
            parts.append("validonly")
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
            "mode": self.mode,
            "top_k": 40,
            "top_k_chunks": topKDocuments,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
            "use_specificity_weighting": self.use_specificity_weighting,
            "enable_ontology_channel": self.enable_ontology_channel,
            "require_grounded": self.require_grounded,
            "allow_fallback_predicate": self.allow_fallback_predicate,
            "allow_domain_range_violation": (
                self.allow_domain_range_violation
            ),
            "allow_validation_fallback": self.allow_validation_fallback,
            "max_ontology_candidates": self.max_ontology_candidates,
            "min_ontology_score": self.min_ontology_score,
        }
        response_payload = post_with_retry(
            self,
            f"{self.base_url}/lightRagOgr2/retrieve",
            payload,
            "LightRAG-OGR2",
        )
        return self._to_benchmark_retrieval(question, response_payload)

    def _to_benchmark_retrieval(
        self,
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        chunks = _parse_chunks(payload)
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError(
                "LightRAG-OGR2 response contains an invalid context"
            )
        entities = payload.get("entities")
        relations = payload.get("relations")
        diagnostics = payload.get("ontology")
        _report_diagnostics(self, diagnostics)
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            seed_entity_count=count_seed_entities(entities),
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=len(relations) if isinstance(relations, list) else 0,
            ontology=diagnostics if isinstance(diagnostics, dict) else None,
        )


def _parse_chunks(payload: dict[str, Any]) -> list[TextChunk]:
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise ValueError(
            "LightRAG-OGR2 response does not contain a chunks list"
        )
    chunks: list[TextChunk] = []
    for ranked_chunk in raw_chunks:
        if not isinstance(ranked_chunk, dict):
            raise ValueError("LightRAG-OGR2 response contains an invalid chunk")
        chunk = ranked_chunk.get("chunk")
        if not isinstance(chunk, dict):
            raise ValueError(
                "LightRAG-OGR2 response contains a chunk without chunk data"
            )
        text = chunk.get("text")
        if not isinstance(text, str):
            raise ValueError("LightRAG-OGR2 chunk does not contain text")
        document_name = chunk.get("document_name")
        document_id = chunk.get("document_id")
        chunks.append(
            TextChunk(
                id=chunk.get("id"),
                chunkNr=chunk.get("position"),
                document=document_name or document_id,
                text=text,
                meta={
                    "document_id": document_id,
                    "score": ranked_chunk.get("score"),
                    "supporting_item_ids": ranked_chunk.get(
                        "supporting_item_ids", []
                    ),
                    "source": ranked_chunk.get("source", "graph"),
                    "channels": ranked_chunk.get("channels", []),
                    "assertion_ids": ranked_chunk.get("assertion_ids", []),
                    "ontology_score": ranked_chunk.get("ontology_score"),
                },
            )
        )
    return chunks


def _report_diagnostics(retriever: Any, diagnostics: Any) -> None:
    if not getattr(retriever, "verbose", False):
        return
    if not isinstance(diagnostics, dict) or not diagnostics.get("enabled"):
        return
    print(
        "ontology2: native={native} overlap={overlap} novel={novel} "
        "appended={appended} selected={selected} reason={reason}".format(
            native=diagnostics.get("native_candidates", 0),
            overlap=diagnostics.get("ontology_overlap_candidates", 0),
            novel=diagnostics.get("ontology_novel_candidates", 0),
            appended=diagnostics.get("ontology_candidates_appended", 0),
            selected=diagnostics.get("chunks_injected", 0),
            reason=diagnostics.get("fallback_reason") or "-",
        )
    )


def _number_slug(value: float) -> str:
    return format(value, ".6g").replace("-", "m").replace(".", "p")
