from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_LIGHTRAG_MODE = "mix"
DEFAULT_USE_SPECIFICITY_WEIGHTING = False
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class LightRag2Retriever:
    """Adapt the Core /lightRag2 API to the HotpotQA benchmark contract.

    Same graph, same index and same query analysis as the LightRAG adapter -
    only three retrieval decisions differ, and each is switchable here so its
    contribution can be reported separately. With all three off the endpoint
    is `/lightRag/retrieve`; that configuration is the control and must
    reproduce the LightRAG numbers.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        mode: str = DEFAULT_LIGHTRAG_MODE,
        use_specificity_weighting: bool = DEFAULT_USE_SPECIFICITY_WEIGHTING,
        enable_rerank: bool = True,
        enable_seed_filtering: bool = True,
        enable_relation_seed_filtering: bool = True,
        enable_convergence_bonus: bool = True,
        enable_support_weighting: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = time.sleep,
    ) -> None:
        configured_url = base_url or os.getenv(
            "GRAPHRAG_CORE_URL", DEFAULT_CORE_URL
        )
        self.base_url = configured_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.http_client = http_client
        self.mode = mode
        self.use_specificity_weighting = use_specificity_weighting
        self.enable_rerank = enable_rerank
        self.enable_seed_filtering = enable_seed_filtering
        self.enable_relation_seed_filtering = enable_relation_seed_filtering
        self.enable_convergence_bonus = enable_convergence_bonus
        self.enable_support_weighting = enable_support_weighting
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn

    def get_backend_name(self) -> str:
        return "light2"

    def getConfigInfo(self) -> str:
        """Jede Ablation braucht einen eindeutigen Dateinamen - zwei Zellen
        mit gleichem Namen wuerden still ein Ergebnis ueberschreiben."""
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        # Kurzcode statt Flag-Liste:
        # s = seed (lokal), r = relation-seed (global),
        # c = convergence, w = support-weighting.
        switches = "".join(
            code
            for code, enabled in (
                ("s", self.enable_seed_filtering),
                ("r", self.enable_relation_seed_filtering),
                ("c", self.enable_convergence_bonus),
                ("w", self.enable_support_weighting),
            )
            if enabled
        )
        parts.append(switches or "base")
        if self.use_specificity_weighting:
            parts.append("specificity")
        return "_".join(parts)

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        """Retrieve chunks via the LightRAG 2 retrieval variant."""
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
            "enable_seed_filtering": self.enable_seed_filtering,
            "enable_relation_seed_filtering": self.enable_relation_seed_filtering,
            "enable_convergence_bonus": self.enable_convergence_bonus,
            "enable_support_weighting": self.enable_support_weighting,
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}/lightRag2/retrieve",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                return self._to_benchmark_retrieval(question, response.json())
            except requests.exceptions.RequestException as error:
                # 4xx = permanent client error, don't retry. Everything else
                # (5xx, timeout, connection error) is worth a retry.
                status = getattr(error.response, "status_code", None)
                if status is not None and status < 500:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"LightRAG2-Retrieve fehlgeschlagen (Versuch "
                        f"{attempt}/{self.max_retries}): {error}. Retry..."
                    )
                    self.sleep_fn(self.retry_backoff_seconds * attempt)

        raise last_error

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        raw_chunks = payload.get("chunks")
        if not isinstance(raw_chunks, list):
            raise ValueError("LightRAG2 response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("LightRAG2 response contains an invalid context")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("LightRAG2 response contains an invalid chunk")

            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError(
                    "LightRAG2 response contains a chunk without chunk data"
                )

            text = chunk.get("text")
            if not isinstance(text, str):
                raise ValueError("LightRAG2 chunk does not contain text")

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
                        # Anders als beim Original ist das hier der Score,
                        # nach dem tatsaechlich sortiert wurde.
                        "score": ranked_chunk.get("score"),
                        "supporting_item_ids": ranked_chunk.get(
                            "supporting_item_ids", []
                        ),
                        "source": ranked_chunk.get("source", "graph"),
                    },
                )
            )

        entities = payload.get("entities")
        relations = payload.get("relations")
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            # Die gefilterten Einstiegsentitaeten sind hier ein echter
            # Seeding-Schritt und werden ueber matched_by erkennbar.
            seed_entity_count=_count_seeds(entities),
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=len(relations) if isinstance(relations, list) else 0,
        )


def _count_seeds(entities: Any) -> int:
    if not isinstance(entities, list):
        return 0
    return sum(
        1
        for item in entities
        if isinstance(item, dict)
        and "low-level-vector" in (item.get("matched_by") or [])
    )
