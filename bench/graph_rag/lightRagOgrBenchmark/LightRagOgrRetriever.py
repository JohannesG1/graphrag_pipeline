from __future__ import annotations

import os
import time
from typing import Any

import requests

from graphRagObjects import HybridKgRetrieval, TextChunk


DEFAULT_CORE_URL = "http://127.0.0.1:8004"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_LIGHTRAG_MODE = "mix"
DEFAULT_USE_SPECIFICITY_WEIGHTING = False
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class LightRagOgrRetriever:
    """Adapter für `/lightRagOgr/retrieve` (LightRAG-OGR-L1a).

    Derselbe Graph, derselbe Index und dieselbe Query-Analyse wie der
    LightRAG-Adapter. Neu ist eine vierte Chunkliste aus belegten Assertions,
    die in dieselbe Round-Robin-Fusion eingeht, die der Mix-Modus ohnehin
    verwendet.

    `enable_ontology_channel=False` ist die Kontrollbedingung und muss die
    Zahlen des `light`-Adapters reproduzieren. Reproduziert sie das nicht, misst
    die Ablation etwas anderes als sie behauptet - deshalb gehört diese Zelle
    in jeden Sweep.

    Jede Lockerung des Qualitätsgates ist eine eigene Zelle und darf nicht mit
    einer anderen zusammen aktiviert werden; sonst ist nicht trennbar, ob eine
    Wirkung aus der Ontologie oder aus zusätzlicher Graphdichte stammt.
    """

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
        self.mode = mode
        self.use_specificity_weighting = use_specificity_weighting
        self.enable_rerank = enable_rerank
        self.enable_ontology_channel = enable_ontology_channel
        self.require_grounded = require_grounded
        self.allow_fallback_predicate = allow_fallback_predicate
        self.allow_domain_range_violation = allow_domain_range_violation
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep_fn = sleep_fn
        self.verbose = verbose

    def get_backend_name(self) -> str:
        return "lightOgr"

    def getConfigInfo(self) -> str:
        return "_".join(
            [
                self.get_backend_name(),
                *(["reranking"] if self.enable_rerank else []),
                gate_slug(
                    self.enable_ontology_channel,
                    self.require_grounded,
                    self.allow_fallback_predicate,
                    self.allow_domain_range_violation,
                ),
                # Modus und Specificity gehoeren in den Slug: ohne sie sind
                # zwei Laeufe mit verschiedenen Einstellungen nicht
                # unterscheidbar und ueberschreiben sich gegenseitig.
                self.mode,
                *(["specificity"] if self.use_specificity_weighting else []),
            ]
        )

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
        response_payload = post_with_retry(
            self,
            f"{self.base_url}/lightRagOgr/retrieve",
            payload,
            "LightRAG-OGR",
        )
        return self._to_benchmark_retrieval(question, response_payload)

    def _request_payload(
        self,
        question: str,
        top_k_documents: int,
    ) -> dict[str, Any]:
        return {
            "question": question,
            "mode": self.mode,
            "top_k": 40,
            "top_k_chunks": top_k_documents,
            "max_context_characters": 30_000,
            "enable_rerank": self.enable_rerank,
            "use_specificity_weighting": self.use_specificity_weighting,
            "enable_ontology_channel": self.enable_ontology_channel,
            "require_grounded": self.require_grounded,
            "allow_fallback_predicate": self.allow_fallback_predicate,
            "allow_domain_range_violation": (
                self.allow_domain_range_violation
            ),
        }

    def _to_benchmark_retrieval(
        self,
        question: str,
        payload: dict[str, Any],
    ) -> HybridKgRetrieval:
        chunks = parse_chunks(payload, "LightRAG-OGR")
        context = payload.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError("LightRAG-OGR response contains an invalid context")
        entities = payload.get("entities")
        relations = payload.get("relations")
        diagnostics = payload.get("ontology")
        report_diagnostics(self, diagnostics)
        return HybridKgRetrieval(
            text=question,
            textchunks=chunks,
            context=context,
            seed_entity_count=count_seed_entities(entities),
            entity_count=len(entities) if isinstance(entities, list) else 0,
            relation_count=len(relations) if isinstance(relations, list) else 0,
            ontology=diagnostics if isinstance(diagnostics, dict) else None,
        )


def gate_slug(
    enabled: bool,
    require_grounded: bool,
    allow_fallback_predicate: bool,
    allow_domain_range_violation: bool,
) -> str:
    """Kurzcode der Gate-Konfiguration.

    `off` ist die Kontrollbedingung ohne Ontologiekanal, `strict` das Gate ohne
    jede Lockerung. Lockerungen: u = unverified zugelassen, p = Fallbackprädikat
    `related_to` zugelassen, d = Domain-/Range-Verletzung zugelassen."""
    if not enabled:
        return "off"
    relaxations = "".join(
        code
        for code, active in (
            ("u", not require_grounded),
            ("p", allow_fallback_predicate),
            ("d", allow_domain_range_violation),
        )
        if active
    )
    return relaxations or "strict"


def parse_chunks(payload: dict[str, Any], label: str) -> list[TextChunk]:
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise ValueError(f"{label} response does not contain a chunks list")
    chunks: list[TextChunk] = []
    for ranked_chunk in raw_chunks:
        if not isinstance(ranked_chunk, dict):
            raise ValueError(f"{label} response contains an invalid chunk")
        chunk = ranked_chunk.get("chunk")
        if not isinstance(chunk, dict):
            raise ValueError(
                f"{label} response contains a chunk without chunk data"
            )
        text = chunk.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{label} chunk does not contain text")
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
                    # Welche Kanaele den Chunk vorgeschlagen haben.
                    "channels": ranked_chunk.get("channels", []),
                    "assertion_ids": ranked_chunk.get("assertion_ids", []),
                },
            )
        )
    return chunks


def count_seed_entities(entities: Any) -> int:
    if not isinstance(entities, list):
        return 0
    return sum(
        1
        for item in entities
        if isinstance(item, dict)
        and "low-level-vector" in (item.get("matched_by") or [])
    )


def report_diagnostics(retriever: Any, diagnostics: Any) -> None:
    """Eine Zeile pro Anfrage, damit ein Nullergebnis im Log erklärbar ist."""
    if not getattr(retriever, "verbose", False):
        return
    if not isinstance(diagnostics, dict) or not diagnostics.get("enabled"):
        return
    print(
        "ontology: admitted={admitted}/{loaded} candidates={candidates} "
        "injected={injected} reason={reason}".format(
            admitted=diagnostics.get("assertions_admitted", 0),
            loaded=diagnostics.get("assertions_loaded", 0),
            candidates=diagnostics.get("chunk_candidates", 0),
            injected=diagnostics.get("chunks_injected", 0),
            reason=diagnostics.get("fallback_reason") or "-",
        )
    )


def post_with_retry(
    retriever: Any,
    url: str,
    payload: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, retriever.max_retries + 1):
        try:
            response = retriever.http_client.post(
                url,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=retriever.timeout_seconds,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as error:
            # 4xx = permanenter Clientfehler, kein Retry. Alles andere
            # (5xx, Timeout, Verbindungsfehler) ist einen Versuch wert.
            status = getattr(error.response, "status_code", None)
            if status is not None and status < 500:
                raise
            last_error = error
            if attempt < retriever.max_retries:
                print(
                    f"{label}-Retrieve fehlgeschlagen (Versuch "
                    f"{attempt}/{retriever.max_retries}): {error}. Retry..."
                )
                retriever.sleep_fn(retriever.retry_backoff_seconds * attempt)
    raise last_error
