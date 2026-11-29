from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 240.0
DEFAULT_TOP_K_ENTITIES = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class HippoRagRetriever:


    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = DEFAULT_TOP_K_ENTITIES,
        enable_rerank: bool = True,
        rerank_candidates: int | None = None,
        context_relations: str = "expanded",
        context_relation_limit: int = 40,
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
        # Mutable instance attributes, like LightRagRetriever.mode, in case
        # main.py wants to sweep them the same way later.
        self.top_k_entities = top_k_entities
        self.enable_rerank = enable_rerank
        self.rerank_candidates = rerank_candidates
        if context_relations not in ("none", "expanded"):
            raise ValueError("context_relations must be none or expanded")
        if context_relation_limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        self.context_relations = context_relations
        self.context_relation_limit = context_relation_limit
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn

    def get_backend_name(self) -> str:
        return "hippo"

    def getConfigInfo(self):
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
            if self.rerank_candidates is not None:
                parts.append(f"cand{self.rerank_candidates}")
        # Immer im Namen, auch beim Default: seit 2026-09-03 rendert der Core
        # einen Faktenblock, und ein gleichlautender Dateiname wuerde Laeufe
        # davor und danach ununterscheidbar machen.
        parts.append(
            "relnone"
            if self.context_relations == "none"
            else f"rel{self.context_relations}{self.context_relation_limit}"
        )
        return "_".join(parts)

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        """Retrieve chunks via HippoRAG-style seeded PPR retrieval."""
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
            "context_relations": self.context_relations,
            "context_relation_limit": self.context_relation_limit,
        }
        # Omitted rather than sent as null, so an older Core that does not
        # know the field still accepts the request.
        if self.rerank_candidates is not None:
            payload["top_k_rerank_candidates"] = self.rerank_candidates

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}/hippoRag/retrieve",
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
                        f"HippoRAG-Retrieve fehlgeschlagen (Versuch "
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
            raise ValueError("HippoRAG response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("HippoRAG response contains an invalid context")
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError("HippoRAG response contains an invalid message")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("HippoRAG response contains an invalid chunk")

            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError(
                    "HippoRAG response contains a chunk without chunk data"
                )

            text = chunk.get("text")
            if not isinstance(text, str):
                raise ValueError("HippoRAG chunk does not contain text")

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
                        "supporting_entity_ids": ranked_chunk.get(
                            "supporting_entity_ids", []
                        ),
                    },
                )
            )

        seed_entities = payload.get("seed_entities")
        entities = payload.get("entities")
        relations = payload.get("relations")
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=len(seed_entities) if isinstance(seed_entities, list) else 0,
            entity_count=len(entities) if isinstance(entities, list) else 0,
            # Seit 2026-09-03 rendert der Core einen Faktenblock aus den
            # Relationen der Top-PPR-Entitaeten; gezaehlt wird, was davon
            # tatsaechlich im Prompt steht. Ein aelterer Core ohne das Feld
            # liefert weiterhin 0.
            relation_count=len(relations) if isinstance(relations, list) else 0,
        )


