from __future__ import annotations

import os
import math
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8004"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_LIGHTRAG_MODE = "mix"
DEFAULT_USE_SPECIFICITY_WEIGHTING = False
# Gegenstueck zu den HippoRAG-Adaptern: "expanded" ist der gewachsene Kontext.
DEFAULT_CONTEXT_BLOCKS = "expanded"
CONTEXT_BLOCK_MODES = ("expanded", "entities", "none")
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class LightRagRetriever:
    """Adapt the Core LightRAG API to the HotpotQA benchmark contract."""

    endpoint_path = "/lightRag/retrieve"

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        mode: str = DEFAULT_LIGHTRAG_MODE,
        use_specificity_weighting: bool = DEFAULT_USE_SPECIFICITY_WEIGHTING,
        enable_rerank: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Any = time.sleep,
        min_vector_score: float | None = None,
        context_blocks: str = DEFAULT_CONTEXT_BLOCKS,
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
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn
        if min_vector_score is not None and (
            not math.isfinite(min_vector_score) or not 0.0 <= min_vector_score <= 1.0
        ):
            raise ValueError("min_vector_score must be finite and between 0 and 1")
        self.min_vector_score = min_vector_score
        if context_blocks not in CONTEXT_BLOCK_MODES:
            raise ValueError(f"context_blocks must be one of {CONTEXT_BLOCK_MODES}")
        self.context_blocks = context_blocks

    def get_backend_name(self) -> str:
        return "light"

    def getConfigInfo(self):
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        # Nur Abweichungen vom Standard landen im Namen - die Kontrollzelle
        # heisst dadurch weiterhin `light`. Ohne Modus und Specificity trugen
        # zwei Sweep-Zellen, die sich nur darin unterschieden, denselben Namen.
        if self.mode != DEFAULT_LIGHTRAG_MODE:
            parts.append(self.mode)
        if self.use_specificity_weighting:
            parts.append("specificity")
        if self.min_vector_score is not None:
            score_slug = str(float(self.min_vector_score)).replace(".", "p")
            parts.append(f"minscore{score_slug}")
        # Ohne Slug entspraeche eine Datei weiterhin "expanded" - so wie vor dieser Zelle.
        if self.context_blocks != DEFAULT_CONTEXT_BLOCKS:
            parts.append(f"blocks{self.context_blocks}")
        return "_".join(parts)

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "mode": self.mode,
            "top_k": 40,
            "top_k_chunks": top_k_documents,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
            "use_specificity_weighting": self.use_specificity_weighting,
            "context_blocks": self.context_blocks,
        }
        if self.min_vector_score is not None:
            payload["min_vector_score"] = self.min_vector_score
        return payload

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        """Retrieve chunks and preserve the complete LightRAG graph context."""
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if topKDocuments < 1:
            raise ValueError("topKDocuments must be at least 1")

        payload = self._request_payload(question, topKDocuments)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}{self.endpoint_path}",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                self._assert_context_blocks_applied(payload)
                return self._to_benchmark_retrieval(question, payload)
            except requests.exceptions.RequestException as error:
                # A timed-out retrieval can still be running on the Core.
                status = getattr(error.response, "status_code", None)
                if isinstance(error, requests.exceptions.ReadTimeout) or status == 504:
                    raise
                if status is not None and status < 500:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"LightRAG-Retrieve fehlgeschlagen (Versuch "
                        f"{attempt}/{self.max_retries}): {error}. Retry..."
                    )
                    self.sleep_fn(self.retry_backoff_seconds * attempt)

        raise last_error

    def _assert_context_blocks_applied(self, payload: dict[str, Any]) -> None:
        """Fail fast statt still falsch beschrifteter Ergebnisdateien.

        Ein Core ohne `context_blocks` verwirft das unbekannte Feld
        stillschweigend (pydantic-Default `ignore`) und liefert den vollen
        Kontext, waehrend der Dateiname schon `blocksnone` traegt - genau der
        Fehler, der Laeufe vor und nach dem 2026-09-03 unvergleichbar machte.
        """
        if self.context_blocks == DEFAULT_CONTEXT_BLOCKS:
            return
        context = payload.get("context")
        if not isinstance(context, str):
            return
        forbidden = ["-----Relationships-----"]
        if self.context_blocks == "none":
            forbidden.append("-----Entities-----")
        present = [marker for marker in forbidden if marker in context]
        if present:
            raise RuntimeError(
                f"Core ignoriert context_blocks={self.context_blocks!r}: "
                f"{', '.join(present)} steht weiter im Kontext - Core neu starten"
            )

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        raw_chunks = payload.get("chunks")
        if not isinstance(raw_chunks, list):
            raise ValueError("LightRAG response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("LightRAG response contains an invalid context")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("LightRAG response contains an invalid chunk")

            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError(
                    "LightRAG response contains a chunk without chunk data"
                )

            text = chunk.get("text")
            if not isinstance(text, str):
                raise ValueError("LightRAG chunk does not contain text")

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
                    },
                )
            )

        entities = payload.get("entities")
        relations = payload.get("relations")
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            # LightRAG links query entities directly, no separate seeding
            # phase like HippoRAG's PPR seeds - 0 is accurate, not a stub.
            seed_entity_count=0,
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=len(relations) if isinstance(relations, list) else 0,
            prior=(
                payload.get("prior")
                if isinstance(payload.get("prior"), dict)
                else None
            ),
        )
