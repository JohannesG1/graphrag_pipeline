from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class QasaRetriever:
    """Adapt `/qasa/retrieve` to the shared HotpotQA benchmark contract."""

    endpoint_path = "/qasa/retrieve"

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = 30,
        top_k_paths: int = 30,
        enable_gate: bool = True,
        enable_rerank: bool = False,
        max_steps: int = 3,
        decay: float = 0.7,
        threshold: float = 0.01,
        max_neighbours_per_node: int = 80,
        neighbour_cap: int | None = None,
        max_active_nodes: int = 2_000,
        max_frontier_nodes: int | None = None,
        use_search_hints: bool = True,
        context_relations: str = "expanded",
        context_relation_limit: int = 40,
        top_k_rerank_candidates: int | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        retry_on_read_timeout: bool = False,
        sleep_fn: Any = time.sleep,
    ) -> None:
        configured_url = base_url or os.getenv(
            "GRAPHRAG_CORE_URL", DEFAULT_CORE_URL
        )
        self.base_url = configured_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.http_client = http_client
        self.top_k_entities = top_k_entities
        self.top_k_paths = top_k_paths
        self.enable_gate = enable_gate
        self.enable_rerank = enable_rerank
        self.max_steps = max_steps
        self.decay = decay
        self.threshold = threshold
        self.max_neighbours_per_node = max_neighbours_per_node
        self.neighbour_cap = neighbour_cap
        self.max_active_nodes = max_active_nodes
        self.max_frontier_nodes = max_frontier_nodes
        self.use_search_hints = use_search_hints
        if context_relations not in ("none", "expanded"):
            raise ValueError("context_relations must be none or expanded")
        if context_relation_limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        self.context_relations = context_relations
        self.context_relation_limit = context_relation_limit
        self.top_k_rerank_candidates = top_k_rerank_candidates
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.retry_on_read_timeout = retry_on_read_timeout
        self.sleep_fn = sleep_fn

    def get_backend_name(self) -> str:
        return "qasa"

    def getConfigInfo(self) -> str:
        parts = [self.get_backend_name(), "gate" if self.enable_gate else "uniform"]
        if self.enable_rerank:
            parts.append("reranking")
        if self.max_steps != 3:
            parts.append(f"steps{self.max_steps}")
        if self.decay != 0.7:
            parts.append(f"decay{_slug_number(self.decay)}")
        if self.threshold != 0.01:
            parts.append(f"tau{_slug_number(self.threshold)}")
        if self.max_neighbours_per_node != 80:
            parts.append(f"degree{self.max_neighbours_per_node}")
        if self.neighbour_cap:
            parts.append(f"ncap{self.neighbour_cap}")
        if self.max_active_nodes != 2_000:
            parts.append(f"active{self.max_active_nodes}")
        if self.max_frontier_nodes:
            parts.append(f"frontier{self.max_frontier_nodes}")
        if not self.use_search_hints:
            parts.append("nohint")
        # Immer im Namen, auch beim Default: QASA trug Relationen bisher nur
        # innerhalb der Pfade, seit dem Relationsblock steht mehr im Prompt.
        # Laeufe davor und danach muessen sich am Dateinamen unterscheiden.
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
                return self._to_benchmark_retrieval(question, response.json())
            except requests.exceptions.ReadTimeout as error:
                # Ein Read-Timeout heisst nicht "verloren", sondern "der
                # Server rechnet noch": die Verbindung stand, nur die Antwort
                # kam nicht. Ein zweiter Versuch legt dann eine weitere
                # Anfrage auf eine Datenbank, die noch an der ersten arbeitet.
                # Bei n Workern wachsen aus n blockierten Anfragen 2n und 3n,
                # und die Zelle erholt sich nicht mehr, auch wenn die
                # eigentliche Ursache laengst weg ist. Deshalb standardmaessig
                # sofort aufgeben und die Frage ueberspringen.
                if not self.retry_on_read_timeout:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"QASA-Retrieve Timeout (Versuch "
                        f"{attempt}/{self.max_retries}): {error}. Retry..."
                    )
                    self.sleep_fn(self.retry_backoff_seconds * attempt)
            except requests.exceptions.RequestException as error:
                status = getattr(error.response, "status_code", None)
                # 504 setzt der QASA-Endpunkt fuer ein abgelaufenes
                # Transaktionslimit: deterministisch, ein Retry liefe in
                # dasselbe Limit und verdreifachte nur die Last.
                if status is not None and (status < 500 or status == 504):
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"QASA-Retrieve fehlgeschlagen (Versuch "
                        f"{attempt}/{self.max_retries}): {error}. Retry..."
                    )
                    self.sleep_fn(self.retry_backoff_seconds * attempt)
        raise last_error

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question": question,
            "timeout_seconds": min(150.0, self.timeout_seconds * 0.9),
            "top_k_entities": self.top_k_entities,
            "top_k_paths": self.top_k_paths,
            "top_k_chunks": top_k_documents,
            "max_context_characters": 30_000,
            "enable_gate": self.enable_gate,
            "enable_rerank": self.enable_rerank,
            "max_steps": self.max_steps,
            "decay": self.decay,
            "threshold": self.threshold,
            "max_neighbours_per_node": self.max_neighbours_per_node,
            "max_active_nodes": self.max_active_nodes,
            "neighbour_cap": self.neighbour_cap,
            "max_frontier_nodes": self.max_frontier_nodes,
            "use_search_hints": self.use_search_hints,
            "context_relations": self.context_relations,
            "context_relation_limit": self.context_relation_limit,
        }
        if self.top_k_rerank_candidates is not None:
            payload["top_k_rerank_candidates"] = self.top_k_rerank_candidates
        return payload

    @staticmethod
    def _to_benchmark_retrieval(
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        raw_chunks = payload.get("chunks")
        if not isinstance(raw_chunks, list):
            raise ValueError("QASA response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("QASA response contains an invalid context")
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError("QASA response contains an invalid message")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("QASA response contains an invalid chunk")
            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                raise ValueError("QASA chunk does not contain chunk data")
            document_name = chunk.get("document_name")
            document_id = chunk.get("document_id")
            chunks.append(
                TextChunk(
                    id=chunk.get("id"),
                    chunkNr=chunk.get("position"),
                    document=document_name or document_id,
                    text=chunk["text"],
                    meta={
                        "document_id": document_id,
                        "score": ranked_chunk.get("score"),
                        "vector_score": ranked_chunk.get("vector_score"),
                        "supporting_entity_ids": ranked_chunk.get(
                            "supporting_entity_ids", []
                        ),
                        "supporting_relation_ids": ranked_chunk.get(
                            "supporting_relation_ids", []
                        ),
                    },
                )
            )

        seeds = payload.get("seeds")
        entities = payload.get("entities")
        paths = payload.get("paths")
        # Gezaehlt wird, was im Prompt steht. Bei QASA sind das zwei Quellen:
        # die Kanten *innerhalb* der gerenderten Pfade (die gab es immer) und
        # der flache Relationsblock (seit 2026-09-03, im Modus `none` leer).
        # Die Vereinigung degradiert damit sauber auf die alte Zahl, wenn der
        # Block abgeschaltet ist.
        relation_ids = {
            relation_id
            for path in paths or []
            if isinstance(path, dict)
            for relation_id in path.get("relation_ids", [])
        }
        relation_ids.update(
            relation["relation_id"]
            for relation in payload.get("relations") or []
            if isinstance(relation, dict) and relation.get("relation_id")
        )
        return HybridKgRetrieval(
            text=question,
            retrieval_diagnostics={
                "execution": payload.get("execution"),
                "qasa": payload.get("diagnostics"),
            },
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=len(seeds) if isinstance(seeds, list) else 0,
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=len(relation_ids),
        )


def _slug_number(value: float | int) -> str:
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
