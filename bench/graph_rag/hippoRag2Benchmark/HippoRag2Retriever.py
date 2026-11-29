from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8003"
# Same safety net as the HippoRAG 1 adapter: the Core caches the graph, but a
# cache miss under concurrent load still means a full Neo4j fetch + PPR + LLM
# steps for that one request.
DEFAULT_TIMEOUT_SECONDS = 240.0
DEFAULT_TOP_K_ENTITIES = 60
# Der Core rendert seit 2026-09-03 einen Faktenblock in den Kontext. Der
# Adapter sendet den Modus *immer* mit und schreibt ihn *immer* in den
# Konfigurationsnamen: die Zahlen aus Laeufen davor sind mit denen danach
# nicht vergleichbar, und ein gleichlautender Dateiname wuerde genau das
# verschleiern.
DEFAULT_CONTEXT_RELATIONS = "expanded"
DEFAULT_CONTEXT_RELATION_LIMIT = 40
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class HippoRag2Retriever:
    """Adapt the Core /hippoRag2/retrieve API to the HotpotQA benchmark
    contract, alongside LightRagRetriever and the HippoRAG 1 adapter.

    Same shape as those two, with one extra switch: `enable_triple_filter`
    toggles HippoRAG 2's recognition-memory step, so its contribution can be
    measured separately from the passage-node change. That ablation is the
    interesting one - the passage nodes and the LLM fact filter are two
    independent reasons HippoRAG 2 beats HippoRAG 1.

    Dazu die Seeding-Stellschrauben: `linking_top_k`, `top_k_seed_passages`,
    `passage_node_weight`, `passage_score_normalization`,
    `relation_edge_weight_mode`, `specificity_exponent` und
    `passage_instruction`. Sie gehen nur dann in den Payload, wenn sie gesetzt
    sind - nicht gesetzt heisst, der Core entscheidet, und die Kontrollzelle
    behaelt exakt ihren bisherigen Konfigurationsnamen.
    """

    endpoint_path = "/hippoRag2/retrieve"

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: Any = requests,
        top_k_entities: int = DEFAULT_TOP_K_ENTITIES,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        linking_top_k: int | None = None,
        top_k_seed_passages: int | None = None,
        passage_node_weight: float | None = None,
        passage_score_normalization: str | None = None,
        relation_edge_weight_mode: str | None = None,
        specificity_exponent: float | None = None,
        passage_instruction: str | None = None,
        context_relations: str = DEFAULT_CONTEXT_RELATIONS,
        context_relation_limit: int = DEFAULT_CONTEXT_RELATION_LIMIT,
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
        self.top_k_entities = top_k_entities
        self.enable_rerank = enable_rerank
        self.enable_triple_filter = enable_triple_filter
        self.linking_top_k = linking_top_k
        self.top_k_seed_passages = top_k_seed_passages
        self.passage_node_weight = passage_node_weight
        self.passage_score_normalization = passage_score_normalization
        self.relation_edge_weight_mode = relation_edge_weight_mode
        self.specificity_exponent = specificity_exponent
        self.passage_instruction = passage_instruction
        if context_relations not in ("none", "matched", "expanded"):
            raise ValueError(
                "context_relations must be none, matched or expanded"
            )
        if context_relation_limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        self.context_relations = context_relations
        self.context_relation_limit = context_relation_limit
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn

    def get_backend_name(self) -> str:
        return "hippo2"

    def getConfigInfo(self) -> str:
        parts = [self.get_backend_name()]
        if self.enable_rerank:
            parts.append("reranking")
        if not self.enable_triple_filter:
            parts.append("nofilter")
        parts.append(self._context_slug())
        if self.top_k_entities != DEFAULT_TOP_K_ENTITIES:
            parts.append(f"ent{self.top_k_entities}")
        parts.extend(self._seeding_slugs())
        return "_".join(parts)

    def _context_slug(self) -> str:
        """Immer im Namen, auch beim Default.

        Ohne diesen Teil traegt ein Lauf mit Faktenblock denselben Dateinamen
        wie einer ohne - und die Ordner-zu-Konfiguration-Zuordnung muesste
        wieder aus Logs rekonstruiert werden."""
        if self.context_relations == "none":
            return "relnone"
        return f"rel{self.context_relations}{self.context_relation_limit}"

    def _seeding_slugs(self) -> list[str]:
        """Nur gesetzte Stellschrauben landen im Namen.

        Die Kontrollzelle heisst dadurch weiterhin `hippo2` bzw.
        `hippo2_reranking` und bleibt mit den alten Ergebnisdateien
        vergleichbar."""
        slugs: list[str] = []
        if self.linking_top_k is not None:
            slugs.append(f"lk{_slug_number(self.linking_top_k)}")
        if self.top_k_seed_passages is not None:
            slugs.append(f"sp{_slug_number(self.top_k_seed_passages)}")
        if self.passage_node_weight is not None:
            slugs.append(f"pw{_slug_number(self.passage_node_weight)}")
        if self.passage_score_normalization is not None:
            slugs.append(f"norm{self.passage_score_normalization}")
        if self.relation_edge_weight_mode is not None:
            slugs.append(f"edge{self.relation_edge_weight_mode}")
        if self.specificity_exponent is not None:
            slugs.append(f"spec{_slug_number(self.specificity_exponent)}")
        if self.passage_instruction is not None:
            slugs.append(f"instr{self.passage_instruction}")
        return slugs

    def _seeding_payload(self) -> dict[str, Any]:
        fields = (
            "linking_top_k",
            "top_k_seed_passages",
            "passage_node_weight",
            "passage_score_normalization",
            "relation_edge_weight_mode",
            "specificity_exponent",
            "passage_instruction",
        )
        return {
            name: getattr(self, name)
            for name in fields
            if getattr(self, name) is not None
        }

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        return {
            "question": question,
            "top_k_entities": self.top_k_entities,
            "top_k_chunks": top_k_documents,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
            "enable_triple_filter": self.enable_triple_filter,
            "context_relations": self.context_relations,
            "context_relation_limit": self.context_relation_limit,
            **self._seeding_payload(),
        }

    def retrieve(
        self,
        question: str,
        topKDocuments: int = 5,
    ) -> HybridKgRetrieval:
        """Retrieve chunks via HippoRAG 2 retrieval."""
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
            except requests.exceptions.RequestException as error:
                # 4xx = permanent client error, don't retry. Everything else
                # (5xx, timeout, connection error) is worth a retry.
                status = getattr(error.response, "status_code", None)
                if status is not None and status < 500:
                    raise
                last_error = error
                if attempt < self.max_retries:
                    print(
                        f"HippoRAG2-Retrieve fehlgeschlagen (Versuch "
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
            raise ValueError("HippoRAG2 response does not contain a chunks list")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("HippoRAG2 response contains an invalid context")
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError("HippoRAG2 response contains an invalid message")

        chunks: list[TextChunk] = []
        for ranked_chunk in raw_chunks:
            if not isinstance(ranked_chunk, dict):
                raise ValueError("HippoRAG2 response contains an invalid chunk")

            chunk = ranked_chunk.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError(
                    "HippoRAG2 response contains a chunk without chunk data"
                )

            text = chunk.get("text")
            if not isinstance(text, str):
                raise ValueError("HippoRAG2 chunk does not contain text")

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
                        # PPR mass read at the passage node itself.
                        "score": ranked_chunk.get("score"),
                    },
                )
            )

        seed_nodes = payload.get("seed_nodes")
        entities = payload.get("entities")
        relations = payload.get("relations")
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            message=message,
            seed_entity_count=len(seed_nodes) if isinstance(seed_nodes, list) else 0,
            entity_count=len(entities) if isinstance(entities, list) else 0,
            # Gezaehlt wird, was im Prompt steht - `relations` ist der
            # gerenderte Faktenblock. Vorher stand hier die Zahl der
            # gefilterten Tripel; die beschrieb den Walk, nicht den Kontext,
            # und war in den Logs vor 2026-09-03 deshalb nicht mit LightRAGs
            # Relationszahl vergleichbar.
            relation_count=len(relations) if isinstance(relations, list) else 0,
        )


def _slug_number(value: float | int) -> str:
    """`0.5` -> `0p5`: der Wert steht im Dateinamen, ein Punkt trennt dort
    schon die Endung."""
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")
