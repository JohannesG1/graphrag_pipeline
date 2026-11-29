from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagMode, LightRagRetrieval
from lightRag.query_analysis import PromptQueryAnalyzer
from lightRag.reranking import get_light_rag_reranker
from lightRag.retrieval import (
    LightRagRetriever,
    _RankedGraph,
    _SelectedContext,
    _build_source_groups,
    round_robin_unique,
)
from lightRag.storage import get_light_rag_storage

from ontologyRetrieval.gate import AssertionGate, admit
from ontologyRetrieval.config import get_retrieval_ontology
from ontologyRetrieval.models import OntologyChannelDiagnostics
from ontologyRetrieval.storage import (
    DEFAULT_ASSERTION_LIMIT,
    OntologyRetrievalStore,
    get_ontology_retrieval_store,
)

from .models import LightRagOgrRetrieval


_DIAGNOSTICS: ContextVar[OntologyChannelDiagnostics | None] = ContextVar(
    "light_rag_ogr_diagnostics", default=None
)


def _default_ontology_version() -> str:
    return get_retrieval_ontology().version


@dataclass
class LightRagOgrRetriever(LightRagRetriever):
    """LightRAG-OGR-L1a: eine vierte Chunkliste aus belegten Assertions.

    Der native Pfad bleibt unverändert. Neu ist ausschliesslich eine zusätzliche
    Kandidatenliste `O`, die in dieselbe Round-Robin-Fusion eingeht, die der
    Mix-Modus ohnehin verwendet. Damit ist die Attribution sauber: Ein
    gemessener Unterschied kann nur aus `O` stammen, nicht aus einem gewechselten
    Fusionsverfahren.

    Invariante: Mit `enable_ontology_channel = False` muss dieser Retriever
    Zeichen für Zeichen dasselbe liefern wie `LightRagRetriever`. Dafür gibt es
    einen Regressionstest; ohne ihn wäre jede Ablation wertlos."""

    ontology_store: OntologyRetrievalStore | None = None
    enable_ontology_channel: bool = True
    ontology_version: str = field(default_factory=_default_ontology_version)
    assertion_limit: int = DEFAULT_ASSERTION_LIMIT
    gate: AssertionGate = field(default_factory=AssertionGate)

    def select_context(
        self,
        question: str,
        graph: _RankedGraph,
        query_embedding: list[float],
        top_k_chunks: int,
        max_context_characters: int,
        enable_rerank: bool,
        mode: LightRagMode,
    ) -> tuple[_SelectedContext, OntologyChannelDiagnostics]:
        """Fuse OGR with an already retrieved graph and rerank the shared pool."""
        diagnostics = OntologyChannelDiagnostics(
            enabled=self.enable_ontology_channel and self.ontology_store is not None,
            candidate_limit=(
                top_k_chunks * self.rerank_candidate_multiplier
                if enable_rerank and self.reranker is not None else top_k_chunks
            ),
        )
        token = _DIAGNOSTICS.set(diagnostics)
        try:
            context = self._select_chunks_and_build_context(
                question, graph, query_embedding, top_k_chunks,
                max_context_characters, enable_rerank, mode,
            )
            proposed = set(diagnostics.selected_chunk_ids)
            diagnostics.chunks_injected = sum(
                item.chunk.id in proposed for item in context.chunks
            )
            return context, diagnostics
        finally:
            _DIAGNOSTICS.reset(token)

    def retrieve(
        self,
        question: str,
        mode: LightRagMode = "hybrid",
        top_k: int = 40,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        use_specificity_weighting: bool | None = None,
    ) -> LightRagOgrRetrieval:
        diagnostics = OntologyChannelDiagnostics(
            enabled=self.enable_ontology_channel
            and self.ontology_store is not None
        )
        token = _DIAGNOSTICS.set(diagnostics)
        try:
            base = super().retrieve(
                question=question,
                mode=mode,
                top_k=top_k,
                top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                use_specificity_weighting=use_specificity_weighting,
            )
            proposed = set(diagnostics.selected_chunk_ids)
            diagnostics.chunks_injected = sum(
                1 for item in base.chunks if item.chunk.id in proposed
            )
        finally:
            _DIAGNOSTICS.reset(token)
        return _with_diagnostics(base, diagnostics)

    def _select_chunk_ids(
        self,
        entity_sources: list[tuple[str, list[str]]],
        relation_sources: list[tuple[str, list[str]]],
        query_embedding: list[float],
        top_k_chunks: int,
        mode: LightRagMode,
    ) -> tuple[list[str], set[str]]:
        entity_groups = _build_source_groups(
            entity_sources, drop_empty_groups=False
        )
        entity_chunk_ids = self._select_related_chunk_ids(
            entity_groups, query_embedding
        )
        relation_groups = _build_source_groups(
            relation_sources,
            excluded_chunk_ids=set(entity_chunk_ids),
            drop_empty_groups=True,
        )
        relation_chunk_ids = self._select_related_chunk_ids(
            relation_groups, query_embedding
        )
        ontology_chunk_ids = self._ontology_chunk_ids(
            [relation_id for relation_id, _ in relation_sources]
        )
        if mode != "mix":
            return (
                round_robin_unique(
                    entity_chunk_ids, relation_chunk_ids, ontology_chunk_ids
                )
                if ontology_chunk_ids
                else round_robin_unique(entity_chunk_ids, relation_chunk_ids),
                set(),
            )
        vector_chunk_ids = self._select_vector_chunk_ids(
            query_embedding, top_k_chunks
        )
        ordered = (
            round_robin_unique(
                vector_chunk_ids,
                entity_chunk_ids,
                relation_chunk_ids,
                ontology_chunk_ids,
            )
            if ontology_chunk_ids
            else round_robin_unique(
                vector_chunk_ids, entity_chunk_ids, relation_chunk_ids
            )
        )
        return ordered, set(vector_chunk_ids)

    def _ontology_chunk_ids(self, relation_ids: list[str]) -> list[str]:
        diagnostics = _DIAGNOSTICS.get()
        if not self.enable_ontology_channel or self.ontology_store is None:
            return []
        unique_relation_ids = list(dict.fromkeys(relation_ids))
        if diagnostics is not None:
            diagnostics.relation_ids_seen = len(unique_relation_ids)
        if not unique_relation_ids:
            _note(diagnostics, "no_relation_candidates")
            return []
        assertions = self.ontology_store.get_assertions_by_relation_ids(
            self.ontology_version, unique_relation_ids, self.assertion_limit
        )
        if diagnostics is not None:
            diagnostics.assertions_loaded = len(assertions)
        if not assertions:
            _note(diagnostics, "no_assertions_for_relations")
            return []
        admitted, rejected = admit(assertions, self.gate, "relation-assertion")
        if diagnostics is not None:
            diagnostics.assertions_admitted = len(admitted)
            diagnostics.rejected_unverified = rejected["unverified"]
            diagnostics.rejected_validation = (
                rejected["domain_range_violation"]
                + rejected["validation_fallback"]
            )
            diagnostics.rejected_predicate = rejected["fallback_predicate"]
        if not admitted:
            _note(diagnostics, "gate_rejected_all")
            return []
        chunk_ids: list[str] = []
        seen: set[str] = set()
        for item in admitted:
            for chunk_id in item.assertion.source_chunk_ids:
                if chunk_id and chunk_id not in seen:
                    seen.add(chunk_id)
                    chunk_ids.append(chunk_id)
        if diagnostics is not None:
            diagnostics.chunk_candidates = len(chunk_ids)
            diagnostics.selected_chunk_ids = list(chunk_ids)
        if not chunk_ids:
            _note(diagnostics, "assertions_without_source_chunks")
        return chunk_ids


def _note(
    diagnostics: OntologyChannelDiagnostics | None, reason: str
) -> None:
    if diagnostics is not None and diagnostics.fallback_reason is None:
        diagnostics.fallback_reason = reason


def _with_diagnostics(
    base: LightRagRetrieval, diagnostics: OntologyChannelDiagnostics
) -> LightRagOgrRetrieval:
    values = {
        name: getattr(base, name) for name in LightRagRetrieval.model_fields
    }
    return LightRagOgrRetrieval(**values, ontology=diagnostics)


def get_light_rag_ogr_retriever() -> LightRagOgrRetriever:
    from utils.embedding import getRemoteEmbedder

    chat_client = create_light_rag_chat_client()
    return LightRagOgrRetriever(
        storage=get_light_rag_storage(),
        query_analyzer=PromptQueryAnalyzer(chat_client),
        embedder=getRemoteEmbedder(),
        reranker=get_light_rag_reranker(),
        min_vector_score=float(os.getenv("LIGHTRAG_MIN_VECTOR_SCORE", "0.2")),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        ontology_store=get_ontology_retrieval_store(),
    )
