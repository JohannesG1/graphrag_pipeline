from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from hippoRag2Retrieval.models import (
    HippoRag2Overrides,
    HippoRag2Retrieval,
    HippoRag2Triple,
)
from hippoRag2Retrieval.retrieval import (
    HippoRag2Retriever,
    get_hippo_rag_2_retriever,
)

from ontologyRetrieval.fusion import reciprocal_rank_fusion
from ontologyRetrieval.config import get_retrieval_ontology
from ontologyRetrieval.gate import AssertionGate, admit
from ontologyRetrieval.models import OntologyChannelDiagnostics
from ontologyRetrieval.storage import (
    DEFAULT_ASSERTION_LIMIT,
    OntologyRetrievalStore,
    get_ontology_retrieval_store,
)

from .models import HippoRag2OgrRankedChunk, HippoRag2OgrRetrieval


_KEPT_TRIPLES: ContextVar[list[HippoRag2Triple]] = ContextVar(
    "hippo_rag_2_ogr_kept_triples", default=[]
)
_DIAGNOSTICS: ContextVar[OntologyChannelDiagnostics | None] = ContextVar(
    "hippo_rag_2_ogr_diagnostics", default=None
)


def _default_ontology_version() -> str:
    return get_retrieval_ontology().version


@dataclass
class HippoRag2OgrRetriever(HippoRag2Retriever):
    """HippoRAG2-OGR-H1: Assertion-Quellchunks als zweiter Chunkkanal.

    PPR, Seeding und Recognition Memory bleiben unangetastet. Die vom Filter
    behaltenen Tripel liefern Relation-IDs; darüber werden die zugehörigen
    gerichteten Assertions geladen, durch das Qualitätsgate geschickt und ihre
    Quellchunks als zweite Rangliste geführt. Beide Listen gehen per
    Reciprocal Rank Fusion zusammen, weil PPR-Masse und Gate-Gewicht auf
    unterschiedlichen Skalen liegen und eine Addition willkürliche
    Umrechnungsfaktoren voraussetzen würde.

    H1 kostet keinen zusätzlichen Modellaufruf. Das ist sein stärkstes Argument
    gegenüber den späteren Stufen und der Grund, es zuerst zu messen.

    Invariante: Mit `enable_ontology_channel = False` liefert dieser Retriever
    exakt das Ergebnis von `HippoRag2Retriever`."""

    ontology_store: OntologyRetrievalStore | None = None
    enable_ontology_channel: bool = True
    ontology_version: str = field(default_factory=_default_ontology_version)
    assertion_limit: int = DEFAULT_ASSERTION_LIMIT
    gate: AssertionGate = field(default_factory=AssertionGate)
    ppr_channel_weight: float = 1.0
    ontology_channel_weight: float = 1.0
    # Deckelt zusaetzlich auf die Zahl der vom Reranker tatsaechlich bewerteten
    # Kandidaten; aus als Default, damit die Kontrollvariante identisch bleibt.
    normalize_candidate_budget: bool = False

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
    ) -> HippoRag2OgrRetrieval:
        diagnostics = OntologyChannelDiagnostics(
            enabled=self.enable_ontology_channel
            and self.ontology_store is not None
        )
        triples_token = _KEPT_TRIPLES.set([])
        diagnostics_token = _DIAGNOSTICS.set(diagnostics)
        try:
            base = super().retrieve(
                question=question,
                top_k_entities=top_k_entities,
                top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                enable_triple_filter=enable_triple_filter,
                overrides=overrides,
            )
            proposed = set(diagnostics.selected_chunk_ids)
            diagnostics.chunks_injected = sum(
                1 for item in base.chunks if item.chunk.id in proposed
            )
        finally:
            _DIAGNOSTICS.reset(diagnostics_token)
            _KEPT_TRIPLES.reset(triples_token)
        return _with_diagnostics(base, diagnostics)

    def _match_triples(
        self,
        question: str,
        query_embedding: list[float],
        enable_triple_filter: bool,
        linking_top_k: int | None = None,
    ) -> list[HippoRag2Triple]:
        triples = super()._match_triples(
            question, query_embedding, enable_triple_filter, linking_top_k
        )
        _KEPT_TRIPLES.set([item for item in triples if item.kept])
        return triples

    def _select_chunks(
        self,
        question: str,
        ppr_scores: dict[str, float],
        passage_node_ids: frozenset[str],
        top_k_chunks: int,
        enable_rerank: bool,
    ) -> list[HippoRag2OgrRankedChunk]:
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = self._candidate_limit(top_k_chunks, use_reranker)
        ppr_ranking = sorted(
            (
                node_id
                for node_id, score in ppr_scores.items()
                if score > 0.0 and node_id in passage_node_ids
            ),
            key=lambda node_id: (-ppr_scores[node_id], node_id),
        )
        ontology_ranking, assertion_ids_by_chunk = self._ontology_ranking()
        if not ontology_ranking:
            ordered_ids = ppr_ranking[:candidate_limit]
            channels = {chunk_id: ["ppr"] for chunk_id in ordered_ids}
        else:
            fused = reciprocal_rank_fusion(
                {"ppr": ppr_ranking, "ontology": ontology_ranking},
                {
                    "ppr": self.ppr_channel_weight,
                    "ontology": self.ontology_channel_weight,
                },
            )[:candidate_limit]
            ordered_ids = [item.id for item in fused]
            channels = {item.id: item.channels for item in fused}
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunks(ordered_ids)
        }
        candidates = [
            HippoRag2OgrRankedChunk(
                chunk=chunks_by_id[chunk_id],
                score=ppr_scores.get(chunk_id, 0.0),
                channels=channels.get(chunk_id, []),
                assertion_ids=assertion_ids_by_chunk.get(chunk_id, []),
            )
            for chunk_id in ordered_ids
            if chunk_id in chunks_by_id
        ]
        return self._apply_reranker(
            question, candidates, top_k_chunks, enable_rerank
        )

    def _candidate_limit(self, top_k_chunks: int, use_reranker: bool) -> int:
        """Das Kandidatenbudget darf durch die Ontologie nicht wachsen.

        Ohne `normalize_candidate_budget` gilt weiterhin exakt die Formel des
        Basis-Retrievers. Mit Normalisierung wird zusätzlich auf die Zahl der
        Kandidaten gedeckelt, die der Reranker tatsächlich bewertet - alles
        darüber wird geladen, kostet ein 2560-dimensionales Embedding und wird
        anschliessend ungerankt angehängt."""
        limit = (
            top_k_chunks * self.rerank_candidate_multiplier
            if use_reranker
            else top_k_chunks
        )
        diagnostics = _DIAGNOSTICS.get()
        if use_reranker and self.normalize_candidate_budget:
            reranker_limit = getattr(self.reranker, "max_candidates", None)
            if isinstance(reranker_limit, int) and reranker_limit > 0:
                limit = min(limit, reranker_limit)
        if diagnostics is not None:
            diagnostics.candidate_limit = limit
        return limit

    def _ontology_ranking(
        self,
    ) -> tuple[list[str], dict[str, list[str]]]:
        diagnostics = _DIAGNOSTICS.get()
        if not self.enable_ontology_channel or self.ontology_store is None:
            return [], {}
        relation_ids = list(
            dict.fromkeys(item.relation_id for item in _KEPT_TRIPLES.get())
        )
        if diagnostics is not None:
            diagnostics.relation_ids_seen = len(relation_ids)
        if not relation_ids:
            _note(diagnostics, "no_kept_triples")
            return [], {}
        assertions = self.ontology_store.get_assertions_by_relation_ids(
            self.ontology_version, relation_ids, self.assertion_limit
        )
        if diagnostics is not None:
            diagnostics.assertions_loaded = len(assertions)
        if not assertions:
            _note(diagnostics, "no_assertions_for_relations")
            return [], {}
        admitted, rejected = admit(assertions, self.gate, "triple-assertion")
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
            return [], {}
        ranking: list[str] = []
        assertion_ids: dict[str, list[str]] = {}
        for item in admitted:
            for chunk_id in item.assertion.source_chunk_ids:
                if not chunk_id:
                    continue
                if chunk_id not in assertion_ids:
                    ranking.append(chunk_id)
                    assertion_ids[chunk_id] = []
                assertion_ids[chunk_id].append(item.assertion.assertion_id)
        if diagnostics is not None:
            diagnostics.chunk_candidates = len(ranking)
            diagnostics.selected_chunk_ids = list(ranking)
        if not ranking:
            _note(diagnostics, "assertions_without_source_chunks")
        return ranking, assertion_ids


def _note(
    diagnostics: OntologyChannelDiagnostics | None, reason: str
) -> None:
    if diagnostics is not None and diagnostics.fallback_reason is None:
        diagnostics.fallback_reason = reason


def _with_diagnostics(
    base: HippoRag2Retrieval, diagnostics: OntologyChannelDiagnostics
) -> HippoRag2OgrRetrieval:
    values = {
        name: getattr(base, name) for name in HippoRag2Retrieval.model_fields
    }
    # Der Dense-Only-Pfad der Basis liefert Chunks des Elterntyps; pydantic
    # akzeptiert eine Oberklasseninstanz nicht fuer ein Unterklassenfeld.
    values["chunks"] = [
        item
        if isinstance(item, HippoRag2OgrRankedChunk)
        else HippoRag2OgrRankedChunk(
            chunk=item.chunk, score=item.score, channels=["dense"]
        )
        for item in base.chunks
    ]
    return HippoRag2OgrRetrieval(**values, ontology=diagnostics)


def get_hippo_rag_2_ogr_retriever() -> HippoRag2OgrRetriever:
    base = get_hippo_rag_2_retriever()
    values = {
        name: getattr(base, name)
        for name in base.__dataclass_fields__
    }
    return HippoRag2OgrRetriever(
        **values, ontology_store=get_ontology_retrieval_store()
    )
