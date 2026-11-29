from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, get_args

from .llm import create_light_rag_chat_client
from .models import (
    LightRagEntity,
    LightRagMode,
    LightRagRelation,
    LightRagRetrieval,
    QueryKeywords,
    RankedChunk,
    RankedEntity,
    RankedRelation,
)
from .query_analysis import PromptQueryAnalyzer, QueryAnalyzer
from .reranking import ChunkReranker, get_light_rag_reranker
from .storage import LightRagStorage, clamped_cosine, get_light_rag_storage

_SUPPORTED_MODES: tuple[LightRagMode, ...] = ("local", "global", "hybrid", "mix")
DEFAULT_MIN_VECTOR_SCORE = 0.6
# Gegenstueck zu HippoRAG 2s `context_relations`: was ausser den Chunks in den Prompt geht.
LightRagContextBlocks = Literal["expanded", "entities", "none"]
CONTEXT_BLOCK_MODES: tuple[str, ...] = get_args(LightRagContextBlocks)
DEFAULT_CONTEXT_BLOCKS: LightRagContextBlocks = "expanded"


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        ...


@dataclass(frozen=True)
class _ChunkSourceGroup:
    item_id: str
    sorted_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class _QueryAnalysis:
    keywords: QueryKeywords
    embeddings: dict[str, list[float]]


@dataclass
class _GraphSearchState:
    entity_scores: dict[str, float] = field(default_factory=dict)
    relation_scores: dict[str, float] = field(default_factory=dict)
    entity_matches: dict[str, set[str]] = field(default_factory=dict)
    relation_matches: dict[str, set[str]] = field(default_factory=dict)
    local_relation_ids: list[str] = field(default_factory=list)
    global_relation_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _RankedGraph:
    entities: list[RankedEntity]
    relations: list[RankedRelation]


@dataclass(frozen=True)
class _SelectedContext:
    chunks: list[RankedChunk]
    text: str


@dataclass
class LightRagRetriever:
    """Runs analysis, graph retrieval, and context selection in sequence."""

    storage: LightRagStorage
    query_analyzer: QueryAnalyzer
    embedder: QueryEmbeddingService
    reranker: ChunkReranker | None = None
    min_vector_score: float = DEFAULT_MIN_VECTOR_SCORE
    neighbor_decay: float = 0.85
    related_chunk_number: int = 5
    rerank_candidate_multiplier: int = 4
    use_specificity_weighting: bool = False
    context_blocks: LightRagContextBlocks = DEFAULT_CONTEXT_BLOCKS

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_vector_score) or not 0.0 <= self.min_vector_score <= 1.0:
            raise ValueError("min_vector_score must be finite and between 0 and 1")
        if self.related_chunk_number < 1:
            raise ValueError("related_chunk_number must be at least 1")
        if self.rerank_candidate_multiplier < 1:
            raise ValueError("rerank_candidate_multiplier must be at least 1")
        if self.context_blocks not in CONTEXT_BLOCK_MODES:
            raise ValueError(f"context_blocks must be one of {CONTEXT_BLOCK_MODES}")

    def _retrieve(
            self,
            question: str,
            mode: LightRagMode = "hybrid",
            top_k: int = 40,
            top_k_chunks: int = 5,
            max_context_characters: int = 30_000,
            enable_rerank: bool = True,
            use_specificity_weighting: bool | None = None
    ) -> LightRagRetrieval:
        _validate_retrieval_request(question, mode, top_k, top_k_chunks)

        effective_use_specificity = (
            self.use_specificity_weighting
            if use_specificity_weighting is None
            else use_specificity_weighting
        )
        analysis = self._analyze_query_and_create_embeddings(question, mode)
        graph = self._retrieve_expand_and_rank_graph(
            analysis, mode, top_k, effective_use_specificity
        )
        context = self._select_chunks_and_build_context(
            question,
            graph,
            analysis.embeddings["chunk"],
            top_k_chunks,
            max_context_characters,
            enable_rerank,
            mode,
        )
        return LightRagRetrieval(
            question=question,
            mode=mode,
            keywords=analysis.keywords,
            entities=graph.entities,
            relations=graph.relations,
            chunks=context.chunks,
            context=context.text,
        )



    def retrieve(
            self,
            question: str,
            mode: LightRagMode = "hybrid",
            top_k: int = 40,
            top_k_chunks: int = 5,
            max_context_characters: int = 30_000,
            enable_rerank: bool = True,
            use_specificity_weighting: bool | None = None,
            min_vector_score: float | None = None,
            context_blocks: LightRagContextBlocks | None = None,
    ) -> LightRagRetrieval:
        # Eine lokale Kopie bewahrt Schwelle und Blockmodus paralleler Anfragen und abgeleiteter Retriever.
        overrides = {}
        if min_vector_score is not None:
            overrides["min_vector_score"] = min_vector_score
        if context_blocks is not None:
            overrides["context_blocks"] = context_blocks
        retriever = self if not overrides else replace(self, **overrides)
        return retriever._retrieve(
            question, mode, top_k, top_k_chunks, max_context_characters,
            enable_rerank, use_specificity_weighting,
        )

    def _analyze_query_and_create_embeddings(
            self,
            question: str,
            mode: LightRagMode,
    ) -> _QueryAnalysis:
        """Derive keywords and create embeddings for the requested mode."""
        keywords = _with_query_fallback(
            self.query_analyzer.analyze(question), question
        )
        return _QueryAnalysis(
            keywords=keywords,
            embeddings=self._query_embeddings(question, keywords, mode),
        )

    def _retrieve_expand_and_rank_graph(
            self,
            analysis: _QueryAnalysis,
            mode: LightRagMode,
            top_k: int,
            use_specificity: bool,
    ) -> _RankedGraph:

        state = _GraphSearchState()
        if mode in ("local", "hybrid", "mix"):
            self._retrieve_from_entities(
                state, analysis.embeddings["local"], top_k, use_specificity
            )
        if mode in ("global", "hybrid", "mix"):
            self._retrieve_from_relations(
                state, analysis.embeddings["global"], top_k
            )
        relations = self.storage.get_relations(state.relation_scores.keys())
        self._propagate_relations_to_entities(state, relations)
        entities = self.storage.get_entities(state.entity_scores.keys())
        return _RankedGraph(
            entities=_rank_entities(entities, state, top_k, use_specificity),
            relations=_rank_relations(relations, state, top_k, use_specificity),
        )


    def _select_chunks_and_build_context(
            self,
            question: str,
            graph: _RankedGraph,
            query_embedding: list[float],
            top_k_chunks: int,
            max_characters: int,
            enable_rerank: bool,
            mode: LightRagMode,
    ) -> _SelectedContext:
        """Select supporting chunks and render the final context."""
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = (
            top_k_chunks * self.rerank_candidate_multiplier
            if use_reranker
            else top_k_chunks
        )
        chunks = self._rank_chunks(
            graph.entities,
            graph.relations,
            query_embedding,
            candidate_limit,
            mode,
        )
        if use_reranker:
            chunks = self.reranker.rerank(question, chunks, top_k_chunks)
        else:
            chunks = chunks[:top_k_chunks]
        return _SelectedContext(
            chunks=chunks,
            text=_render_context(
                graph.entities, graph.relations, chunks, max_characters,
                self.context_blocks,
            ),
        )

    def _retrieve_from_entities(
            self,
            state: _GraphSearchState,
            query_embedding: list[float],
            top_k: int,
            use_specificity: bool,
            additional_query_embeddings: list[list[float]] | None = None,
    ) -> None:
        hits = self.storage.search_entities(
            [query_embedding, *(additional_query_embeddings or [])],
            top_k,
            self.min_vector_score,
        )
        for hit in hits:
            state.entity_scores[hit.id] = hit.score
            state.entity_matches.setdefault(hit.id, set()).add("low-level-vector")
        relations = self.storage.get_relations_for_entities(
            state.entity_scores.keys(),
            limit=top_k * 2,
            use_specificity=use_specificity,
        )
        for relation in relations:
            state.local_relation_ids.append(relation.id)
            endpoint_score = max(
                state.entity_scores.get(relation.source_entity_id, 0.0),
                state.entity_scores.get(relation.target_entity_id, 0.0),
            )
            propagated = self.neighbor_decay * endpoint_score
            state.relation_scores[relation.id] = max(
                propagated, state.relation_scores.get(relation.id, 0.0)
            )
            state.relation_matches.setdefault(relation.id, set()).add(
                "entity-neighbor"
            )

    def _retrieve_from_relations(
            self,
            state: _GraphSearchState,
            query_embedding: list[float],
            top_k: int,
            additional_query_embeddings: list[list[float]] | None = None,
    ) -> None:
        hits = self.storage.search_relations(
            [query_embedding, *(additional_query_embeddings or [])],
            top_k,
            self.min_vector_score,
        )
        for hit in hits:
            state.global_relation_ids.append(hit.id)
            state.relation_scores[hit.id] = max(
                hit.score, state.relation_scores.get(hit.id, 0.0)
            )
            state.relation_matches.setdefault(hit.id, set()).add(
                "high-level-vector"
            )

    def _propagate_relations_to_entities(
            self,
            state: _GraphSearchState,
            relations: list[LightRagRelation],
    ) -> None:
        for relation in relations:
            propagated = self.neighbor_decay * state.relation_scores[relation.id]
            endpoint_ids = (
                relation.source_entity_id,
                relation.target_entity_id,
            )
            for entity_id in endpoint_ids:
                state.entity_scores[entity_id] = max(
                    propagated, state.entity_scores.get(entity_id, 0.0)
                )
                state.entity_matches.setdefault(entity_id, set()).add(
                    "relation-endpoint"
                )

    def _query_embeddings(
            self,
            question: str,
            keywords: QueryKeywords,
            mode: LightRagMode,
    ) -> dict[str, list[float]]:
        requests: list[tuple[str, str]] = []
        if mode in ("local", "hybrid", "mix"):
            requests.append(("local", _join_keywords(keywords.low_level_keywords)))
        if mode in ("global", "hybrid", "mix"):
            requests.append(("global", _join_keywords(keywords.high_level_keywords)))
        # The complete question reranks chunks reached through the graph in
        # every retrieval mode, and in mix mode it also drives the
        # independent vector-chunk search (official LightRAG: the same
        # `query_embedding` feeds both `_get_vector_context` and the final
        # chunk ranking).
        requests.append(("chunk", question.strip()))
        embeddings = self.embedder.batch_encode_queries(
            [text for _, text in requests]
        )
        return {
            purpose: embedding
            for (purpose, _), embedding in zip(requests, embeddings)
        }

    def _rank_chunks(
            self,
            entities: list[RankedEntity],
            relations: list[RankedRelation],
            query_embedding: list[float],
            top_k_chunks: int,
            mode: LightRagMode,
    ) -> list[RankedChunk]:
        entity_sources = [
            (item.entity.id, item.entity.source_chunk_ids) for item in entities
        ]
        relation_sources = [
            (item.relation.id, item.relation.source_chunk_ids)
            for item in relations
        ]
        supporting_items = _collect_supporting_items(
            [*entity_sources, *relation_sources]
        )
        selected_ids, vector_chunk_ids = self._select_chunk_ids(
            entity_sources,
            relation_sources,
            query_embedding,
            top_k_chunks,
            mode,
        )
        return self._load_ranked_chunks(
            selected_ids,
            supporting_items,
            vector_chunk_ids,
            query_embedding,
            top_k_chunks,
        )

    def _select_chunk_ids(
            self,
            entity_sources: list[tuple[str, list[str]]],
            relation_sources: list[tuple[str, list[str]]],
            query_embedding: list[float],
            top_k_chunks: int,
            mode: LightRagMode,
    ) -> tuple[list[str], set[str]]:
        entity_groups = _build_source_groups(
            entity_sources,
            drop_empty_groups=False,
        )
        entity_chunk_ids = self._select_related_chunk_ids(
            entity_groups,
            query_embedding,
        )
        relation_groups = _build_source_groups(
            relation_sources,
            excluded_chunk_ids=set(entity_chunk_ids),
            drop_empty_groups=True,
        )
        relation_chunk_ids = self._select_related_chunk_ids(
            relation_groups,
            query_embedding,
        )
        if mode != "mix":
            return (
                round_robin_unique(entity_chunk_ids, relation_chunk_ids),
                set(),
            )
        # Mix mode: an independent, graph-unrestricted vector search over all
        # chunks (official LightRAG's `_get_vector_context`), merged via the
        # same round-robin-with-dedup rule official LightRAG's
        # `_merge_all_chunks` uses, and in the same precedence order: vector
        # chunks first, then entity chunks, then relation chunks.
        vector_chunk_ids = self._select_vector_chunk_ids(
            query_embedding, top_k_chunks
        )
        return (
            round_robin_unique(
                vector_chunk_ids, entity_chunk_ids, relation_chunk_ids
            ),
            set(vector_chunk_ids),
        )

    def _select_vector_chunk_ids(
            self,
            query_embedding: list[float],
            top_k_chunks: int,
    ) -> list[str]:
        """Plain ANN lookup over all chunks, independent of the graph.

        No score threshold is applied, matching official LightRAG's
        `_get_vector_context`, whose docstring explicitly says it retrieves
        chunks "without reranking or truncation" beyond the requested count.
        """
        hits = self.storage.search_chunks_by_vector(query_embedding, top_k_chunks)
        return [hit.id for hit in hits]

    def _load_ranked_chunks(
            self,
            selected_ids: list[str],
            supporting_items: dict[str, list[str]],
            vector_chunk_ids: set[str],
            query_embedding: list[float],
            top_k_chunks: int,
    ) -> list[RankedChunk]:
        chunks = self.storage.get_chunks(selected_ids)
        chunks_by_id = {chunk.id: chunk for chunk in chunks}
        result: list[RankedChunk] = []
        for chunk_id in selected_ids:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                continue
            result.append(
                RankedChunk(
                    chunk=chunk,
                    score=_cosine(query_embedding, chunk.embedding) or 0.0,
                    supporting_item_ids=supporting_items.get(chunk_id, []),
                    source="vector" if chunk_id in vector_chunk_ids else "graph",
                )
            )
            if len(result) == top_k_chunks:
                break
        return result

    def _select_related_chunk_ids(
            self,
            groups: list[_ChunkSourceGroup],
            query_embedding: list[float],
    ) -> list[str]:
        if not groups:
            return []

        number_to_select = int(self.related_chunk_number * len(groups) / 2)
        selected = self._pick_by_vector_similarity(
            groups,
            query_embedding,
            number_to_select,
        )
        if selected:
            return selected
        return _pick_by_weighted_polling(groups, self.related_chunk_number)

    def _pick_by_vector_similarity(
            self,
            groups: list[_ChunkSourceGroup],
            query_embedding: list[float],
            number_to_select: int,
    ) -> list[str]:
        if number_to_select <= 0:
            return []
        chunk_ids = list(
            dict.fromkeys(
                chunk_id
                for group in groups
                for chunk_id in group.sorted_chunk_ids
            )
        )
        if not chunk_ids:
            return []

        # Die Referenz faellt auf Weighted Polling zurueck, wenn ein Chunkvektor fehlt.
        scores = self.storage.score_chunks(chunk_ids, query_embedding)
        similarities: list[tuple[str, float, int]] = []
        for order, chunk_id in enumerate(chunk_ids):
            similarity = scores.get(chunk_id)
            if similarity is None:
                return []
            similarities.append((chunk_id, similarity, order))
        similarities.sort(key=lambda item: (-item[1], item[2]))
        return [chunk_id for chunk_id, _, _ in similarities[:number_to_select]]

def _validate_retrieval_request(
        question: str,
        mode: LightRagMode,
        top_k: int,
        top_k_chunks: int,
) -> None:
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"Unsupported LightRAG mode: {mode}")
    if top_k < 1 or top_k_chunks < 1:
        raise ValueError("top_k and top_k_chunks must be at least 1")


def _rank_entities(
        entities: list[LightRagEntity],
        state: _GraphSearchState,
        top_k: int,
        use_specificity: bool,
) -> list[RankedEntity]:
    ranked = [
        RankedEntity(
            entity=entity,
            score=_weighted_score(
                state.entity_scores[entity.id],
                _entity_specificity(entity),
                use_specificity,
            ),
            matched_by=sorted(state.entity_matches.get(entity.id, set())),
        )
        for entity in entities
    ]
    return sorted(ranked, key=lambda item: (-item.score, item.entity.id))[:top_k]


def _rank_relations(
        relations: list[LightRagRelation],
        state: _GraphSearchState,
        top_k: int,
        use_specificity: bool,
) -> list[RankedRelation]:
    relations_by_id = {relation.id: relation for relation in relations}
    ordered_ids = round_robin_unique(
        state.local_relation_ids,
        state.global_relation_ids,
    )
    ranked: list[RankedRelation] = []
    for relation_id in ordered_ids:
        relation = relations_by_id.get(relation_id)
        if relation is None:
            continue
        ranked.append(
            RankedRelation(
                relation=relation,
                score=_weighted_score(
                    state.relation_scores[relation.id],
                    _relation_specificity(relation),
                    use_specificity,
                ),
                matched_by=sorted(
                    state.relation_matches.get(relation.id, set())
                ),
            )
        )
        if len(ranked) == top_k:
            break
    return ranked


def _specificity(count: int) -> float:
    """Sublinear gedaempfte Spezifitaet statt der reinen Inversion.

    `1/n` spannt ueber eine Kandidatenliste leicht zwei Groessenordnungen
    (n=1 gegen n=100), waehrend der auf [0,1] normalisierte
    Neo4j-Aehnlichkeitsscore der Kandidaten, die es ueberhaupt in die Top-k
    schaffen, in einem schmalen Band liegt. Im Produkt entscheidet dann der
    Faktor mit der groesseren Streuung: die Liste war faktisch nach
    Quellchunkzahl sortiert, und die Aehnlichkeit war nur noch der Tiebreak
    innerhalb einer Anzahlklasse.

    `1/(1+ln n)` ist dieselbe Aussage - seltener ist informativer - in der
    Form, die IR fuer genau dieses Problem verwendet. Der Faktor, um den ein
    Treffer aus n Chunks aehnlicher sein muss als einer aus einem Chunk,
    faellt damit von n auf 1+ln n: bei n=100 von 100 auf 5,6, bei n=5 von 5
    auf 2,6. Aufgehoben ist das Uebergewicht damit nicht - dafuer braeuchte
    es einen Exponenten auf der Spezifitaet oder eine Normalisierung der
    Aehnlichkeit ueber den Kandidatensatz.

    Entitaeten (Quellchunks) und Relationen (mention_count) teilen sich die
    Funktion bewusst, damit die beiden Formen nicht auseinanderlaufen.
    """
    if count <= 1:
        return 1.0
    return 1.0 / (1.0 + math.log(count))


def _entity_specificity(entity: LightRagEntity) -> float:
    return _specificity(len(entity.source_chunk_ids))


def _relation_specificity(relation: LightRagRelation) -> float:
    return _specificity(relation.mention_count)


def _weighted_score(
        base_score: float, specificity: float, use_specificity: bool
) -> float:
    bounded = _bounded_score(base_score)
    return bounded * specificity if use_specificity else bounded

def _with_query_fallback(keywords: QueryKeywords, question: str) -> QueryKeywords:
    return QueryKeywords(
        high_level_keywords=keywords.high_level_keywords or [question],
        low_level_keywords=keywords.low_level_keywords or [question],
    )


def _join_keywords(keywords: list[str]) -> str:
    return ", ".join(keyword.strip() for keyword in keywords if keyword.strip())


def _collect_supporting_items(
        item_sources: list[tuple[str, list[str]]],
) -> dict[str, list[str]]:
    supporting_items: dict[str, list[str]] = {}
    for item_id, chunk_ids in item_sources:
        for chunk_id in dict.fromkeys(chunk_ids):
            if not chunk_id:
                continue
            supporting_items.setdefault(chunk_id, []).append(item_id)
    return supporting_items


def _build_source_groups(
        item_sources: list[tuple[str, list[str]]],
        *,
        excluded_chunk_ids: set[str] | None = None,
        drop_empty_groups: bool,
) -> list[_ChunkSourceGroup]:
    excluded = excluded_chunk_ids or set()
    retained_by_item, occurrence_count = _deduplicate_group_sources(
        item_sources, excluded
    )
    return [
        _create_source_group(item_id, retained, occurrence_count)
        for item_id, retained in retained_by_item
        if retained or not drop_empty_groups
    ]


def _deduplicate_group_sources(
        item_sources: list[tuple[str, list[str]]],
        excluded_chunk_ids: set[str],
) -> tuple[list[tuple[str, list[str]]], dict[str, int]]:
    occurrence_count: dict[str, int] = {}
    seen_chunk_ids: set[str] = set()
    retained_by_item: list[tuple[str, list[str]]] = []
    for item_id, source_chunk_ids in item_sources:
        available_ids = [
            chunk_id
            for chunk_id in source_chunk_ids
            if chunk_id and chunk_id not in excluded_chunk_ids
        ]
        if not available_ids:
            continue
        retained: list[str] = []
        for chunk_id in available_ids:
            occurrence_count[chunk_id] = occurrence_count.get(chunk_id, 0) + 1
            if chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                retained.append(chunk_id)
        retained_by_item.append((item_id, retained))
    return retained_by_item, occurrence_count


def _create_source_group(
        item_id: str,
        chunk_ids: list[str],
        occurrence_count: dict[str, int],
) -> _ChunkSourceGroup:
    original_order = {chunk_id: index for index, chunk_id in enumerate(chunk_ids)}
    sorted_ids = sorted(
        chunk_ids,
        key=lambda chunk_id: (
            -occurrence_count.get(chunk_id, 0),
            original_order[chunk_id],
        ),
    )
    return _ChunkSourceGroup(item_id=item_id, sorted_chunk_ids=tuple(sorted_ids))


def _pick_by_weighted_polling(
        groups: list[_ChunkSourceGroup],
        max_related_chunks: int,
        min_related_chunks: int = 1,
) -> list[str]:
    if not groups:
        return []
    if len(groups) == 1:
        return list(groups[0].sorted_chunk_ids[:max_related_chunks])
    expected = _weighted_polling_counts(
        len(groups), max_related_chunks, min_related_chunks
    )
    selected, used_counts, remaining = _take_expected_group_chunks(
        groups, expected
    )
    _take_remaining_group_chunks(groups, used_counts, remaining, selected)
    return selected


def _weighted_polling_counts(
        group_count: int,
        max_related_chunks: int,
        min_related_chunks: int,
) -> list[int]:
    counts: list[int] = []
    for index in range(group_count):
        ratio = index / (group_count - 1)
        expected = max_related_chunks - ratio * (
                max_related_chunks - min_related_chunks
        )
        counts.append(int(round(expected)))
    return counts


def _take_expected_group_chunks(
        groups: list[_ChunkSourceGroup],
        expected_counts: list[int],
) -> tuple[list[str], list[int], int]:
    selected: list[str] = []
    used_counts: list[int] = []
    remaining = 0
    for group, expected in zip(groups, expected_counts):
        used = min(expected, len(group.sorted_chunk_ids))
        selected.extend(group.sorted_chunk_ids[:used])
        used_counts.append(used)
        remaining += expected - used
    return selected, used_counts, remaining


def _take_remaining_group_chunks(
        groups: list[_ChunkSourceGroup],
        used_counts: list[int],
        remaining: int,
        selected: list[str],
) -> None:
    for _ in range(remaining):
        for index, group in enumerate(groups):
            if used_counts[index] >= len(group.sorted_chunk_ids):
                continue
            selected.append(group.sorted_chunk_ids[used_counts[index]])
            used_counts[index] += 1
            break
        else:
            break





def _bounded_score(score: float) -> float:
    return max(0.0, min(1.0, score))


_cosine = clamped_cosine


def _render_context(
        entities: list[RankedEntity],
        relations: list[RankedRelation],
        chunks: list[RankedChunk],
        max_characters: int,
        blocks: LightRagContextBlocks = DEFAULT_CONTEXT_BLOCKS,
) -> str:
    # Sources are placed first so a character budget can never remove all
    # retrieved documents after a large entity/relation context.
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    if blocks == "none":
        return "\n".join(sections)[:max(0, max_characters)]
    sections.append("-----Entities-----")
    sections.extend(
        f"{item.entity.name} (score={item.score:.4f}): "
        f"{item.entity.description}"
        for item in entities
    )
    # `entities` entspricht HippoRAG 2s `relnone`, das Entitaetsbeschreibungen ebenfalls rendert.
    if blocks == "entities":
        return "\n".join(sections)[:max(0, max_characters)]
    sections.append("-----Relationships-----")
    sections.extend(
        f"{item.relation.source_name} <-> {item.relation.target_name} "
        f"(score={item.score:.4f}; keywords={', '.join(item.relation.keywords)}): "
        f"{item.relation.description}"
        for item in relations
    )
    return "\n".join(sections)[:max(0, max_characters)]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


def round_robin_unique(*chunk_id_groups: list[str]) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    max_length = max((len(group) for group in chunk_id_groups), default=0)
    for index in range(max_length):
        for group in chunk_id_groups:
            if index >= len(group):
                continue
            chunk_id = group[index]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            selected.append(chunk_id)
    return selected


def get_light_rag_retriever() -> LightRagRetriever:
    from utils.embedding import getRemoteEmbedder

    return LightRagRetriever(
        storage=get_light_rag_storage(),
        query_analyzer=PromptQueryAnalyzer(create_light_rag_chat_client()),
        embedder=getRemoteEmbedder(),
        reranker=get_light_rag_reranker(),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        use_specificity_weighting=_env_flag("LIGHTRAG_USE_SPECIFICITY_WEIGHTING"),
    )
