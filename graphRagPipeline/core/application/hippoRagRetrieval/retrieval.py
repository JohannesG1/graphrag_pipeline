from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Protocol

import networkx as nx

from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagEntity
from lightRag.query_analysis import PromptQueryAnalyzer, QueryAnalyzer
from lightRag.reranking import ChunkReranker, get_light_rag_reranker
from lightRag.storage import LightRagStorage, get_light_rag_storage

from .models import (
    CONTEXT_RELATION_MODES,
    HippoRagContextRelation,
    HippoRagRankedChunk,
    HippoRagRankedEntity,
    HippoRagRetrieval,
    HippoRagSeedEntity,
)
from .storage import HippoRagGraphReader, get_hippo_rag_graph_reader

logger = logging.getLogger(__name__)


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...


@dataclass
class HippoRagRetriever:
    """Query-entity seeding + Personalized PageRank over the shared LightRAG
    graph, HippoRAG-style (Jimenez Gutierrez et al., NeurIPS 2024 /
    arXiv:2405.14831). Reuses the existing Entity/RELATED/referenced_in
    graph and embeddings LightRAG already indexed - no separate indexing
    pipeline."""

    storage: LightRagStorage
    graph_reader: HippoRagGraphReader
    query_analyzer: QueryAnalyzer
    embedder: QueryEmbeddingService
    reranker: ChunkReranker | None = None
    damping_factor: float = 0.85
    min_seed_score: float = 0.2
    # Was 1 - too narrow. Neo4jLightRagStorage._search_nodes pulls only
    # `top_k * 3` raw nearest neighbours from the vector index before
    # collapsing to `top_k`, so seed_candidates_per_keyword=1 meant only the
    # 3 closest nodes in the *entire* shared graph were ever considered per
    # keyword - real HotpotQA runs showed this regularly locking onto a
    # wrong-but-nearby entity (e.g. a query for "Scott Derrickson" seeding on
    # "Jon Watts") with no other candidate to recover from. LightRAG's own
    # local retrieval considers top_k=40 entities for comparison.
    seed_candidates_per_keyword: int = 15
    # Widening seed_candidates_per_keyword above also widens the *noise* tail:
    # a 3-keyword question now yields up to 45 candidates, of which typically
    # only a handful are the entities the question is actually about. Keeping
    # all of them spreads PPR restart mass over mostly-irrelevant nodes. Cap
    # the personalization vector at the globally most similar candidates.
    max_seed_entities: int = 10
    # Cosine similarities from the sentence embedder are compressed into a
    # narrow band (observed: correct and wrong matches alike score 0.75-0.86),
    # so a linear similarity factor barely separates them. Softmax with a
    # small temperature turns that narrow band into a usable weighting: at
    # tau=0.05 a 0.1 similarity gap becomes a ~7x weight ratio. Larger tau ->
    # flatter (more uniform) seeding, smaller tau -> winner-take-all.
    seed_softmax_temperature: float = 0.05
    # Same reranking step LightRAG's local/global/hybrid/mix modes use
    # (lightRag/reranking.py), applied here too so the final chunk selection
    # is comparable across retrieval methods (PPR/graph/vector) - only the
    # candidate generation differs, not the final ranking step.
    rerank_candidate_multiplier: int = 4
    # Faktenblock im Kontext, analog zu HippoRag2Retriever. Bis 2026-09-03
    # rendete `_render_context` nur Chunks und nackte Entitaetsnamen, waehrend
    # LightRAG denselben Prompt mit beschriebenen Relationen fuellt.
    # `none` stellt das alte Verhalten fuer eine Ablationszelle wieder her.
    context_relations: str = "expanded"
    context_relation_limit: int = 40
    # HippoRAG scores a passage by summing the PPR mass of *every* entity
    # extracted from it. Aggregating only over the top_k_entities returned for
    # display (60) threw away most of that signal, so chunk scoring gets its
    # own, much wider entity budget - decoupled from how many entities the
    # response reports. Cheap: the entity -> source-chunk mapping comes from
    # the graph reader's process-wide cache, not from a per-request fetch, so
    # widening this costs dictionary lookups rather than round trips.
    chunk_scoring_entity_limit: int = 2000

    def __post_init__(self) -> None:
        if not 0.0 < self.damping_factor < 1.0:
            raise ValueError("damping_factor must be between 0 and 1")
        if self.seed_candidates_per_keyword < 1:
            raise ValueError("seed_candidates_per_keyword must be at least 1")
        if self.max_seed_entities < 1:
            raise ValueError("max_seed_entities must be at least 1")
        if self.seed_softmax_temperature <= 0.0:
            raise ValueError("seed_softmax_temperature must be positive")
        if self.rerank_candidate_multiplier < 1:
            raise ValueError("rerank_candidate_multiplier must be at least 1")
        if self.context_relations not in CONTEXT_RELATION_MODES:
            raise ValueError(
                f"context_relations must be one of {CONTEXT_RELATION_MODES}"
            )
        if self.context_relation_limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        if self.chunk_scoring_entity_limit < 1:
            raise ValueError("chunk_scoring_entity_limit must be at least 1")

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        top_k_rerank_candidates: int | None = None,
        context_relations: str | None = None,
        context_relation_limit: int | None = None,
    ) -> HippoRagRetrieval:
        """top_k_rerank_candidates: how many chunks the PPR pass hands to the
        reranker. None keeps the multiplier-derived default
        (top_k_chunks * rerank_candidate_multiplier); an explicit value
        overrides it, so a sweep can vary the candidate pool independently of
        how many chunks are finally returned.

        context_relations / context_relation_limit: Faktenblock im gerenderten
        Kontext. None laesst die Felder des Retrievers gelten - dieselbe
        Konvention wie oben, damit eine Zelle, die den Schalter nicht setzt,
        ihren Aufruf unveraendert behaelt."""
        mode = self.context_relations if context_relations is None else context_relations
        limit = (
            self.context_relation_limit
            if context_relation_limit is None
            else context_relation_limit
        )
        if mode not in CONTEXT_RELATION_MODES:
            raise ValueError(
                f"context_relations must be one of {CONTEXT_RELATION_MODES}"
            )
        if limit < 0:
            raise ValueError("context_relation_limit must not be negative")
        _validate_retrieval_request(
            question, top_k_entities, top_k_chunks, top_k_rerank_candidates
        )
        seeds = self._link_seed_entities(question)
        if not seeds:
            return HippoRagRetrieval(
                question=question,
                message="No seed entities could be linked to the graph",
            )
        ppr_scores = self._run_personalized_page_rank(seeds)
        ranked_entity_ids = _top_entity_ids(ppr_scores, top_k_entities)
        entities = self.storage.get_entities(ranked_entity_ids)
        ranked_entities = _rank_entities(entities, ppr_scores, ranked_entity_ids)
        chunks = self._select_and_rerank_chunks(
            question,
            ppr_scores,
            top_k_chunks,
            enable_rerank,
            top_k_rerank_candidates,
        )
        relations = self._collect_context_relations(ranked_entities, mode, limit)
        return HippoRagRetrieval(
            question=question,
            seed_entities=seeds,
            entities=ranked_entities,
            relations=relations,
            chunks=chunks,
            # `none` ist die Kontrollzelle und muss den Kontext von vor
            # 2026-09-03 exakt reproduzieren - also auch ohne die
            # Entitaetsbeschreibungen.
            context=_render_context(
                ranked_entities,
                relations,
                chunks,
                max_context_characters,
                with_entity_descriptions=mode != "none",
            ),
        )

    def _collect_context_relations(
        self,
        entities: list[HippoRagRankedEntity],
        mode: str | None = None,
        limit: int | None = None,
    ) -> list[HippoRagContextRelation]:
        """Die Relationen der hoechstgerankten PPR-Entitaeten.

        Dieselbe Storage-Methode, mit der LightRAG seinen Relationsblock
        fuellt, damit der Vergleich der beiden Systeme nicht zusaetzlich zwei
        verschiedene Auswahlregeln vergleicht. HippoRAG 1 kennt keinen
        Query-zu-Tripel-Abgleich, es gibt hier also nur diese eine Quelle."""
        mode = self.context_relations if mode is None else mode
        limit = self.context_relation_limit if limit is None else limit
        if mode == "none" or limit <= 0 or not entities:
            return []
        ppr_by_id = {item.entity_id: item.ppr_score for item in entities}
        try:
            found = self.storage.get_relations_for_entities(
                list(ppr_by_id), limit
            )
        except Exception:  # pragma: no cover - Storage meldet den Fehler
            logger.exception("expanding context relations failed")
            return []
        scored = [
            (
                max(
                    ppr_by_id.get(relation.source_entity_id, 0.0),
                    ppr_by_id.get(relation.target_entity_id, 0.0),
                ),
                relation,
            )
            for relation in found
        ]
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [
            HippoRagContextRelation(
                relation_id=relation.id,
                source_name=relation.source_name,
                target_name=relation.target_name,
                description=relation.description,
                keywords=list(relation.keywords),
                score=score,
            )
            for score, relation in scored[:limit]
        ]

    def _link_seed_entities(self, question: str) -> list[HippoRagSeedEntity]:
        """Link query entities to graph nodes by embedding similarity.

        Reuses LightRAG's existing low-level-keyword extraction (concrete
        lookup anchors, see lightRag/query_analysis.py) instead of a
        dedicated NER pass - one fewer LLM prompt to maintain, same signal.
        """
        keywords = self.query_analyzer.analyze(question)
        phrases = keywords.low_level_keywords or [question]

        similarity_by_entity = self._search_seed_candidates(phrases)
        vector_matched_ids = set(similarity_by_entity)
        name_matched_ids = self._match_seed_candidates_by_name(phrases)
        # A keyword that canonically names a graph node is a stronger link
        # than any cosine neighbour of it, so it enters the pool at the
        # maximum similarity instead of whatever the embedding happened to
        # score - "Big Stone Gap" should seed the node called "Big Stone Gap".
        for entity_id in name_matched_ids:
            similarity_by_entity[entity_id] = 1.0
        if not similarity_by_entity:
            return []

        selected = sorted(
            similarity_by_entity.items(),
            key=lambda item: (-item[1], item[0]),
        )[: self.max_seed_entities]
        entities_by_id = {
            entity.id: entity
            for entity in self.storage.get_entities(
                entity_id for entity_id, _ in selected
            )
        }

        # HippoRAG weights each seed by node specificity; the (1/num_seeds)
        # basis of the original formula is a constant and cancels in the
        # normalization below. What does not cancel is the relevance factor:
        # using raw similarity there lets specificity (which spans an order of
        # magnitude) outvote it (which spans ~0.1), so seed weight ends up
        # ranked by how *rare* an entity is rather than how well it matches
        # the query. Softmax over similarity restores relevance as the primary
        # signal while keeping specificity as the IDF-style prior it is meant
        # to be. Shift by the max for numerical stability.
        best_similarity = max(similarity for _, similarity in selected)
        raw_weights: dict[str, float] = {}
        candidates: list[tuple[str, LightRagEntity, float, float]] = []
        for entity_id, similarity in selected:
            entity = entities_by_id.get(entity_id)
            if entity is None:
                continue
            specificity = _entity_specificity(entity)
            relevance = math.exp(
                (similarity - best_similarity) / self.seed_softmax_temperature
            )
            raw_weights[entity_id] = relevance * specificity
            candidates.append((entity_id, entity, similarity, specificity))

        total = sum(raw_weights.values())
        if total <= 0.0:
            return []
        return [
            HippoRagSeedEntity(
                entity_id=entity_id,
                name=entity.name,
                similarity=similarity,
                specificity=specificity,
                seed_weight=raw_weights[entity_id] / total,
                link_source=_link_source(
                    entity_id in vector_matched_ids,
                    entity_id in name_matched_ids,
                ),
            )
            for entity_id, entity, similarity, specificity in candidates
        ]

    def _search_seed_candidates(self, phrases: list[str]) -> dict[str, float]:
        """Best embedding similarity per graph entity across all keywords."""
        embeddings = self.embedder.batch_encode_queries(phrases)
        best_similarity_by_entity: dict[str, float] = {}
        for embedding in embeddings:
            hits = self.storage.search_entities(
                [embedding],
                self.seed_candidates_per_keyword,
                self.min_seed_score,
            )
            for hit in hits:
                best_similarity_by_entity[hit.id] = max(
                    hit.score, best_similarity_by_entity.get(hit.id, 0.0)
                )
        return best_similarity_by_entity

    def _match_seed_candidates_by_name(self, phrases: list[str]) -> set[str]:
        """Exact canonical-name lookups for the extracted keywords.

        Pure vector seeding can miss an entity whose name the question states
        verbatim - the embedder places short proper nouns close to many
        unrelated ones, so the right node need not be in the top-k. This costs
        one indexed lookup per keyword and only ever adds candidates.
        """
        matched: set[str] = set()
        for phrase in phrases:
            if not phrase or not phrase.strip():
                continue
            entity = self.storage.find_entity_by_name(phrase)
            if entity is not None:
                matched.add(entity.id)
        return matched

    def _run_personalized_page_rank(
        self, seeds: list[HippoRagSeedEntity]
    ) -> dict[str, float]:
        graph = nx.Graph()
        graph.add_nodes_from(seed.entity_id for seed in seeds)
        for source_id, target_id, weight in self.graph_reader.get_entity_relation_edges():
            if graph.has_edge(source_id, target_id):
                graph[source_id][target_id]["weight"] += weight
            else:
                graph.add_edge(source_id, target_id, weight=weight)
        personalization = {seed.entity_id: seed.seed_weight for seed in seeds}
        return nx.pagerank(
            graph,
            alpha=self.damping_factor,
            personalization=personalization,
            dangling=personalization,
            weight="weight",
        )

    def _rerank_candidate_limit(
        self, top_k_chunks: int, requested: int | None, use_reranker: bool
    ) -> int:
        """How many chunks to score before the reranker sees them.

        Without a reranker there is nothing to pre-select for, so the limit is
        just what we return. Note the reranker itself caps how many candidates
        it actually scores (PromptChunkReranker.max_candidates, default 20,
        LIGHTRAG_RERANKER_MAX_CANDIDATES) - raising this beyond that cap only
        adds chunks that are appended in PPR order, not LLM-ranked."""
        if not use_reranker:
            return top_k_chunks
        if requested is not None:
            # Never fetch fewer candidates than we return: a small value should
            # narrow the reranker's view, not silently shrink the result set.
            return max(top_k_chunks, requested)
        return top_k_chunks * self.rerank_candidate_multiplier

    def _select_and_rerank_chunks(
        self,
        question: str,
        ppr_scores: dict[str, float],
        top_k_chunks: int,
        enable_rerank: bool,
        top_k_rerank_candidates: int | None = None,
    ) -> list[HippoRagRankedChunk]:
        """Aggregate PPR mass of every ranked entity into the chunks it was
        extracted from - HippoRAG's passage scoring, reusing the
        source_chunk_ids LightRAG already tracks per entity - then rerank
        with the same LLM reranker LightRAG uses, so the final selection
        step is comparable across retrieval methods.

        Deliberately aggregates over far more of the PPR vector than the
        top_k_entities the response reports: the passage score is a sum over
        all of a passage's entities, and truncating it to the display top-k
        threw most of that signal away."""
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = self._rerank_candidate_limit(
            top_k_chunks, top_k_rerank_candidates, use_reranker
        )
        chunk_sources = self.graph_reader.get_entity_chunk_sources()
        chunk_scores: dict[str, float] = {}
        chunk_supporters: dict[str, list[str]] = {}
        for entity_id in _top_entity_ids(
            ppr_scores, self.chunk_scoring_entity_limit
        ):
            score = ppr_scores.get(entity_id, 0.0)
            if score <= 0.0:
                continue
            for chunk_id in chunk_sources.get(entity_id, ()):
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + score
                chunk_supporters.setdefault(chunk_id, []).append(entity_id)

        candidate_ids = sorted(
            chunk_scores, key=lambda chunk_id: (-chunk_scores[chunk_id], chunk_id)
        )[:candidate_limit]
        chunks_by_id = {
            chunk.id: chunk for chunk in self.storage.get_chunks(candidate_ids)
        }
        candidates = [
            HippoRagRankedChunk(
                chunk=chunks_by_id[chunk_id],
                score=chunk_scores[chunk_id],
                supporting_entity_ids=chunk_supporters.get(chunk_id, []),
            )
            for chunk_id in candidate_ids
            if chunk_id in chunks_by_id
        ]
        if use_reranker:
            return self.reranker.rerank(question, candidates, top_k_chunks)
        return candidates[:top_k_chunks]


def _validate_retrieval_request(
    question: str,
    top_k_entities: int,
    top_k_chunks: int,
    top_k_rerank_candidates: int | None = None,
) -> None:
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if top_k_entities < 1 or top_k_chunks < 1:
        raise ValueError("top_k_entities and top_k_chunks must be at least 1")
    if top_k_rerank_candidates is not None and top_k_rerank_candidates < 1:
        raise ValueError("top_k_rerank_candidates must be at least 1")


def _link_source(by_vector: bool, by_name: bool) -> str:
    if by_vector and by_name:
        return "vector+name"
    return "name" if by_name else "vector"


def _entity_specificity(entity: LightRagEntity) -> float:
    """HippoRAG Node Specificity s_i = |P_i|^-1 - same formula LightRAG's
    own specificity-weighting mode uses (lightRag/retrieval.py)."""
    source_count = len(entity.source_chunk_ids)
    return 1.0 / source_count if source_count > 0 else 1.0


def _top_entity_ids(ppr_scores: dict[str, float], top_k: int) -> list[str]:
    return sorted(
        ppr_scores, key=lambda entity_id: (-ppr_scores[entity_id], entity_id)
    )[:top_k]


def _rank_entities(
    entities: list[LightRagEntity],
    ppr_scores: dict[str, float],
    ordered_ids: list[str],
) -> list[HippoRagRankedEntity]:
    entities_by_id = {entity.id: entity for entity in entities}
    ranked: list[HippoRagRankedEntity] = []
    for entity_id in ordered_ids:
        entity = entities_by_id.get(entity_id)
        if entity is None:
            continue
        ranked.append(
            HippoRagRankedEntity(
                entity_id=entity_id,
                name=entity.name,
                ppr_score=ppr_scores.get(entity_id, 0.0),
                description=entity.description,
            )
        )
    return ranked


def _render_context(
    entities: list[HippoRagRankedEntity],
    relations: list[HippoRagContextRelation],
    chunks: list[HippoRagRankedChunk],
    max_characters: int,
    with_entity_descriptions: bool = True,
) -> str:
    """Gleicher Aufbau wie `lightRag.retrieval._render_context` und
    `hippoRag2Retrieval.retrieval._render_context` - derselbe Prompt sieht bei
    allen Systemen dieselbe Struktur. Sources zuerst, damit das Zeichenbudget
    nie die Dokumente abschneidet, bevor es an den Faktenblock geht."""
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    sections.append("-----Entities-----")
    sections.extend(
        f"{item.name} (ppr_score={item.ppr_score:.6f})"
        + (
            f": {item.description}"
            if with_entity_descriptions and item.description
            else ""
        )
        for item in entities
    )
    if relations:
        sections.append("-----Relationships-----")
        sections.extend(
            f"{item.source_name} <-> {item.target_name} "
            f"(score={item.score:.6f}"
            + (
                f"; keywords={', '.join(item.keywords)}"
                if item.keywords
                else ""
            )
            + f"): {item.description}"
            for item in relations
        )
    return "\n".join(sections)[: max(0, max_characters)]


def get_hippo_rag_retriever() -> HippoRagRetriever:
    import os

    from utils.embedding import getRemoteEmbedder

    return HippoRagRetriever(
        storage=get_light_rag_storage(),
        graph_reader=get_hippo_rag_graph_reader(),
        query_analyzer=PromptQueryAnalyzer(create_light_rag_chat_client()),
        embedder=getRemoteEmbedder(),
        # Same cached reranker instance/config LightRAG uses
        # (LIGHTRAG_RERANKER_* env vars) - deliberately shared, not a
        # separate HippoRAG-specific reranker
        reranker=get_light_rag_reranker(),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        seed_candidates_per_keyword=int(
            os.getenv("HIPPORAG_SEED_CANDIDATES_PER_KEYWORD", "15")
        ),
        max_seed_entities=int(os.getenv("HIPPORAG_MAX_SEED_ENTITIES", "10")),
        seed_softmax_temperature=float(
            os.getenv("HIPPORAG_SEED_SOFTMAX_TEMPERATURE", "0.05")
        ),
        chunk_scoring_entity_limit=int(
            os.getenv("HIPPORAG_CHUNK_SCORING_ENTITY_LIMIT", "2000")
        ),
        context_relations=os.getenv("HIPPORAG_CONTEXT_RELATIONS", "expanded"),
        context_relation_limit=int(
            os.getenv("HIPPORAG_CONTEXT_RELATION_LIMIT", "40")
        ),
    )
