from __future__ import annotations

import dataclasses
import math
import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from lightRag.llm import create_light_rag_chat_client
from lightRag.models import (
    LightRagMode,
    LightRagRetrieval,
    RankedChunk,
    RankedEntity,
    RankedRelation,
)
from lightRag.query_analysis import PromptQueryAnalyzer
from lightRag.reranking import (
    PromptChunkReranker,
    get_light_rag_reranker,
)
from lightRag.retrieval import (
    LightRagRetriever,
    _SelectedContext,
    _cosine,
    _render_context,
)
from lightRag.storage import get_light_rag_storage
from ontologyRetrieval.gate import AssertionGate, admit
from ontologyRetrieval.config import get_retrieval_ontology
from ontologyRetrieval.storage import (
    DEFAULT_ASSERTION_LIMIT,
    OntologyRetrievalStore,
    get_ontology_retrieval_store,
)

from .models import (
    LightRagOgr2Diagnostics,
    LightRagOgr2RankedChunk,
    LightRagOgr2Retrieval,
)


_DIAGNOSTICS: ContextVar[LightRagOgr2Diagnostics | None] = ContextVar(
    "light_rag_ogr_2_diagnostics", default=None
)


def _default_ontology_version() -> str:
    return get_retrieval_ontology().version


@dataclass
class _OntologyCandidate:
    chunk: LightRagOgr2RankedChunk
    assertion_ids: list[str] = field(default_factory=list)
    relation_ids: list[str] = field(default_factory=list)


@dataclass
class LightRagOgr2Retriever(LightRagRetriever):
    """Ergänzt neuartige Ontologiechunks erst nach dem nativen Kandidatenpool.

    Der native LightRAG-Pool wird unverändert erzeugt. Ontologieevidenz darf
    nur freie Plätze bis zum kombinierten Reranker-Limit belegen und muss sich
    anschließend im selben queryabhängigen Reranking durchsetzen. Ohne
    Reranker bleibt die native Auswahl unverändert, weil eine sichere
    gemeinsame Vergleichsskala fehlt.

    Ontologiekandidaten werden mit
    `cos(query, chunk) * gate_weight / sqrt(relation_rank)` bewertet. Damit
    bleiben Query-Relevanz, Qualitätsgewicht und LightRAG-Relationsrang
    erhalten; die hashartige Reihenfolge des Assertion-Stores ist irrelevant.
    """

    ontology_store: OntologyRetrievalStore | None = None
    enable_ontology_channel: bool = True
    ontology_version: str = field(default_factory=_default_ontology_version)
    assertion_limit: int = DEFAULT_ASSERTION_LIMIT
    gate: AssertionGate = field(default_factory=AssertionGate)
    max_ontology_candidates: int = 12
    min_ontology_score: float = 0.05

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_ontology_candidates < 0:
            raise ValueError("max_ontology_candidates must not be negative")
        if not 0.0 <= self.min_ontology_score <= 1.0:
            raise ValueError("min_ontology_score must be in [0, 1]")

    def retrieve(
        self,
        question: str,
        mode: LightRagMode = "mix",
        top_k: int = 40,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        use_specificity_weighting: bool | None = None,
    ) -> LightRagOgr2Retrieval:
        diagnostics = LightRagOgr2Diagnostics(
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
            diagnostics.chunks_injected = sum(
                1
                for item in base.chunks
                if "ontology" in getattr(item, "channels", [])
            )
        finally:
            _DIAGNOSTICS.reset(token)
        return _with_diagnostics(base, diagnostics)

    def _select_chunks_and_build_context(
        self,
        question: str,
        graph,
        query_embedding: list[float],
        top_k_chunks: int,
        max_characters: int,
        enable_rerank: bool,
        mode: LightRagMode,
    ) -> _SelectedContext:
        use_reranker = enable_rerank and self.reranker is not None
        native_limit = (
            top_k_chunks * self.rerank_candidate_multiplier
            if use_reranker
            else top_k_chunks
        )
        native = self._rank_chunks(
            graph.entities,
            graph.relations,
            query_embedding,
            native_limit,
            mode,
        )
        native = [_native_chunk(item) for item in native]
        diagnostics = _DIAGNOSTICS.get()
        if diagnostics is not None:
            diagnostics.native_candidates = len(native)

        combined = native
        if diagnostics is not None and diagnostics.enabled:
            if not use_reranker:
                _note(diagnostics, "reranker_required_for_safe_injection")
            else:
                combined = self._append_ontology_candidates(
                    native,
                    graph.relations,
                    query_embedding,
                )

        if diagnostics is not None:
            diagnostics.combined_candidates = len(combined)
        if use_reranker:
            chunks = self.reranker.rerank(question, combined, top_k_chunks)
        else:
            chunks = combined[:top_k_chunks]
        return _SelectedContext(
            chunks=chunks,
            text=_render_context(
                graph.entities,
                graph.relations,
                chunks,
                max_characters,
            ),
        )

    def _append_ontology_candidates(
        self,
        native: list[LightRagOgr2RankedChunk],
        relations: list[RankedRelation],
        query_embedding: list[float],
    ) -> list[LightRagOgr2RankedChunk]:
        diagnostics = _DIAGNOSTICS.get()
        reranker_limit = _reranker_limit(self.reranker, len(native))
        if diagnostics is not None:
            diagnostics.candidate_limit = reranker_limit
            diagnostics.reranker_candidate_limit = reranker_limit
        capacity = max(0, reranker_limit - len(native))
        if capacity == 0 or self.max_ontology_candidates == 0:
            _note(diagnostics, "no_reranker_capacity")
            return native
        ontology = self._rank_ontology_candidates(
            relations,
            query_embedding,
            {item.chunk.id for item in native},
        )
        appended = ontology[: min(capacity, self.max_ontology_candidates)]
        if diagnostics is not None:
            diagnostics.ontology_candidates_appended = len(appended)
            diagnostics.selected_chunk_ids = [
                item.chunk.id for item in appended
            ]
        if not appended:
            _note(diagnostics, "no_novel_ontology_candidates")
        return [*native, *appended]

    def _rank_ontology_candidates(
        self,
        relations: list[RankedRelation],
        query_embedding: list[float],
        excluded_chunk_ids: set[str],
    ) -> list[LightRagOgr2RankedChunk]:
        diagnostics = _DIAGNOSTICS.get()
        if not self.enable_ontology_channel or self.ontology_store is None:
            return []
        relation_ids = list(
            dict.fromkeys(item.relation.id for item in relations)
        )
        relation_rank = {
            relation_id: index + 1
            for index, relation_id in enumerate(relation_ids)
        }
        if diagnostics is not None:
            diagnostics.relation_ids_seen = len(relation_ids)
        if not relation_ids:
            _note(diagnostics, "no_relation_candidates")
            return []
        assertions = self.ontology_store.get_assertions_by_relation_ids(
            self.ontology_version,
            relation_ids,
            self.assertion_limit,
        )
        if diagnostics is not None:
            diagnostics.assertions_loaded = len(assertions)
        if not assertions:
            _note(diagnostics, "no_assertions_for_relations")
            return []
        admitted, rejected = admit(
            assertions,
            self.gate,
            "relation-assertion-query-ranked",
        )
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

        all_chunk_ids = list(
            dict.fromkeys(
                chunk_id
                for item in admitted
                for chunk_id in item.assertion.source_chunk_ids
                if chunk_id
            )
        )
        if diagnostics is not None:
            diagnostics.chunk_candidates = len(all_chunk_ids)
            diagnostics.ontology_overlap_candidates = len(
                excluded_chunk_ids.intersection(all_chunk_ids)
            )
        novel_ids = [
            chunk_id
            for chunk_id in all_chunk_ids
            if chunk_id not in excluded_chunk_ids
        ]
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunks(novel_ids)
        }
        candidates: dict[str, _OntologyCandidate] = {}
        for item in admitted:
            assertion = item.assertion
            rank = relation_rank.get(assertion.relation_id)
            if rank is None:
                continue
            for chunk_id in assertion.source_chunk_ids:
                chunk = chunks_by_id.get(chunk_id)
                if chunk is None:
                    continue
                similarity = _cosine(query_embedding, chunk.embedding) or 0.0
                score = similarity * item.weight / math.sqrt(rank)
                if score < self.min_ontology_score:
                    continue
                candidate = candidates.get(chunk_id)
                if candidate is None:
                    candidate = _OntologyCandidate(
                        chunk=LightRagOgr2RankedChunk(
                            chunk=chunk,
                            score=score,
                            supporting_item_ids=[assertion.relation_id],
                            source="graph",
                            channels=["ontology"],
                            assertion_ids=[assertion.assertion_id],
                            ontology_score=score,
                        ),
                        assertion_ids=[assertion.assertion_id],
                        relation_ids=[assertion.relation_id],
                    )
                    candidates[chunk_id] = candidate
                else:
                    if assertion.relation_id not in candidate.relation_ids:
                        candidate.relation_ids.append(assertion.relation_id)
                        candidate.chunk.supporting_item_ids.append(
                            assertion.relation_id
                        )
                    if assertion.assertion_id not in candidate.assertion_ids:
                        candidate.assertion_ids.append(assertion.assertion_id)
                        candidate.chunk.assertion_ids.append(
                            assertion.assertion_id
                        )
                    if score > candidate.chunk.score:
                        candidate.chunk.score = score
                        candidate.chunk.ontology_score = score
        ranked = sorted(
            (item.chunk for item in candidates.values()),
            key=lambda item: (-item.score, item.chunk.id),
        )
        if diagnostics is not None:
            diagnostics.ontology_novel_candidates = len(ranked)
        if not ranked:
            _note(diagnostics, "no_novel_ontology_candidates")
        return ranked


def _native_chunk(item: RankedChunk) -> LightRagOgr2RankedChunk:
    return LightRagOgr2RankedChunk(
        **item.model_dump(),
        channels=[item.source],
    )


def _reranker_limit(reranker, native_count: int) -> int:
    value = getattr(reranker, "max_candidates", None)
    return value if isinstance(value, int) and value > 0 else native_count


def _note(
    diagnostics: LightRagOgr2Diagnostics | None,
    reason: str,
) -> None:
    if diagnostics is not None and diagnostics.fallback_reason is None:
        diagnostics.fallback_reason = reason


def _with_diagnostics(
    base: LightRagRetrieval,
    diagnostics: LightRagOgr2Diagnostics,
) -> LightRagOgr2Retrieval:
    values = {
        name: getattr(base, name) for name in LightRagRetrieval.model_fields
    }
    values["chunks"] = [
        item
        if isinstance(item, LightRagOgr2RankedChunk)
        else _native_chunk(item)
        for item in base.chunks
    ]
    return LightRagOgr2Retrieval(**values, ontology=diagnostics)


def _ogr_2_reranker():
    reranker = get_light_rag_reranker()
    if not isinstance(reranker, PromptChunkReranker):
        return reranker
    limit = int(os.getenv("LIGHTRAG_OGR2_RERANKER_MAX_CANDIDATES", "32"))
    return dataclasses.replace(reranker, max_candidates=limit)


def get_light_rag_ogr_2_retriever() -> LightRagOgr2Retriever:
    from utils.embedding import getRemoteEmbedder

    chat_client = create_light_rag_chat_client()
    return LightRagOgr2Retriever(
        storage=get_light_rag_storage(),
        query_analyzer=PromptQueryAnalyzer(chat_client),
        embedder=getRemoteEmbedder(),
        reranker=_ogr_2_reranker(),
        min_vector_score=float(os.getenv("LIGHTRAG_MIN_VECTOR_SCORE", "0.2")),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        ontology_store=get_ontology_retrieval_store(),
        max_ontology_candidates=int(
            os.getenv("LIGHTRAG_OGR2_MAX_ONTOLOGY_CANDIDATES", "12")
        ),
        min_ontology_score=float(
            os.getenv("LIGHTRAG_OGR2_MIN_ONTOLOGY_SCORE", "0.05")
        ),
    )
