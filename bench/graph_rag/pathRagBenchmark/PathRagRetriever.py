from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8000"
# Same safety net as the HippoRAG adapters: the Core caches the adjacency, but
# a cache miss under concurrent load still means a full Neo4j fetch plus the
# keyword-extraction and reranking LLM calls for that one request.
DEFAULT_TIMEOUT_SECONDS = 240.0
# N and K from the PathRAG paper's experiments.
DEFAULT_TOP_K_NODES = 40
DEFAULT_TOP_K_PATHS = 15
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class PathRagRetriever:
    """Adapt the Core /pathRag/retrieve API to the HotpotQA benchmark
    contract, alongside LightRagRetriever and the two HippoRAG adapters.

    The switch worth sweeping here is `top_k_paths`: it is the only knob that
    directly trades evidence breadth against prompt noise, and unlike the
    HippoRAG adapters' top_k_entities it changes *which* relations reach the
    answer generator, not just how many entities are reported.

    `enable_rerank=False` is the configuration faithful to the paper - PathRAG
    has no reranker, it relies on the ascending path ordering in the prompt.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_nodes: int = DEFAULT_TOP_K_NODES,
        top_k_paths: int = DEFAULT_TOP_K_PATHS,
        enable_rerank: bool = True,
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
        self.top_k_nodes = top_k_nodes
        self.top_k_paths = top_k_paths
        self.enable_rerank = enable_rerank
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn

    def get_backend_name(self) -> str:
        return "path"

    def prepare(self, timeout_seconds: float = 660.0, poll_seconds: float = 2.0) -> dict:
        """Build the shared graph before timed questions enter the worker pool."""
        if timeout_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("preparation timeout and poll interval must be positive")
        deadline = time.monotonic() + timeout_seconds
        response = self.http_client.post(f"{self.base_url}/pathRag/prepare", timeout=min(30, timeout_seconds))
        response.raise_for_status()
        body = response.json()
        print("PathRAG: warte vor dem Fragenlauf auf den Graphcache", flush=True)
        while True:
            if body.get("status") == "ready":
                print(f"PathRAG: Graph bereit ({body.get('nodes', '?')} Knoten, Vorbereitung {body.get('elapsed_seconds', '?')} s)", flush=True)
                return body
            if body.get("status") != "loading":
                raise RuntimeError(f"PathRAG-Vorbereitung fehlgeschlagen: {body}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PathRAG-Vorbereitung nicht rechtzeitig fertig; keine Fragen gestartet")
            self.sleep_fn(min(poll_seconds, remaining))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PathRAG-Vorbereitung nicht rechtzeitig fertig; keine Fragen gestartet")
            response = self.http_client.get(f"{self.base_url}/pathRag/ready", timeout=min(30, remaining))
            response.raise_for_status()
            body = response.json()

    def getConfigInfo(self) -> str:
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        # Only when it deviates, so a default run keeps the short filename the
        # other backends produce.
        if self.top_k_paths != DEFAULT_TOP_K_PATHS:
            parts.append(f"paths{self.top_k_paths}")
        if self.top_k_nodes != DEFAULT_TOP_K_NODES:
            parts.append(f"nodes{self.top_k_nodes}")
        return "_".join(parts)

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        """Retrieve chunks via PathRAG retrieval."""
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if topKDocuments < 1:
            raise ValueError("topKDocuments must be at least 1")

        payload = {
            "question": question,
            "timeout_seconds": min(150.0, self.timeout_seconds * 0.9),
            "top_k_nodes": self.top_k_nodes,
            "top_k_paths": self.top_k_paths,
            "top_k_chunks": topKDocuments,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    f"{self.base_url}/pathRag/retrieve",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                return self._to_benchmark_retrieval(question, response.json())
            except requests.exceptions.ReadTimeout:
                raise
            except requests.exceptions.RequestException as error:
                status = getattr(error.response, "status_code", None)
                if status is not None and (status < 500 or status in (503, 504)):
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"PathRAG-Retrieve fehlgeschlagen (Versuch "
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
            raise ValueError("PathRAG response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("PathRAG response contains an invalid context")
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError("PathRAG response contains an invalid message")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("PathRAG response contains an invalid chunk")

            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError(
                    "PathRAG response contains a chunk without chunk data"
                )

            text = chunk.get("text")
            if not isinstance(text, str):
                raise ValueError("PathRAG chunk does not contain text")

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
                        # Summed reliability of every kept path touching it.
                        "score": ranked_chunk.get("score"),
                    },
                )
            )

        nodes = payload.get("nodes")
        paths = payload.get("paths") if isinstance(payload.get("paths"), list) else []
        return HybridKgRetrieval(
            text=question,
            retrieval_diagnostics={"execution": payload.get("execution")},
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=len(nodes) if isinstance(nodes, list) else 0,
            # Entities *on* the kept paths, deduplicated - not the linked
            # nodes, which are only the endpoints. This is the number that
            # says how much of the graph actually carried evidence.
            entity_count=len(_entities_on_paths(paths)),
            # One relation per hop. A path with three entities used two
            # relations, so this counts evidence edges, not paths.
            relation_count=sum(_hops(path) for path in paths),
        )


def _entities_on_paths(paths: list[Any]) -> set[str]:
    entities: set[str] = set()
    for path in paths:
        if not isinstance(path, dict):
            continue
        entity_ids = path.get("entity_ids")
        if isinstance(entity_ids, list):
            entities.update(str(entity_id) for entity_id in entity_ids)
    return entities


def _hops(path: Any) -> int:
    if not isinstance(path, dict):
        return 0
    entity_ids = path.get("entity_ids")
    if not isinstance(entity_ids, list):
        return 0
    return max(0, len(entity_ids) - 1)
