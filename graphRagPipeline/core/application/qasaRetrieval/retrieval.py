from __future__ import annotations

import os
import logging
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from lightRag.llm import create_light_rag_chat_client
from lightRag.models import RankedChunk
from lightRag.reranking import ChunkReranker, get_light_rag_reranker
from lightRag.storage import LightRagStorage
from utils.retrieval_budget import budgeted, check_budget, count_work, current_budget, measured, phase

from .chunk_storage import get_qasa_storage

from .models import (
    CONTEXT_RELATION_MODES,
    QasaContextRelation,
    QasaDiagnostics,
    QasaPath,
    QasaRankedChunk,
    QasaRankedEntity,
    QasaRetrieval,
    QasaSeed,
    QasaStepDiagnostics,
)
from .question_entities import (
    PromptQuestionEntityExtractor,
    QasaQuestionEntity,
    QuestionEntityExtractor,
)
from .storage import QasaGraphEdge, QasaGraphReader, get_qasa_graph_reader


logger = logging.getLogger("uvicorn.error.qasa")


class QueryEmbeddingService(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class _Settings:
    max_steps: int
    decay: float
    threshold: float
    enable_gate: bool
    max_neighbours_per_node: int
    neighbour_cap: int | None
    max_active_nodes: int
    max_frontier_nodes: int | None
    max_active_edges: int
    max_path_hops: int
    max_path_candidates_per_seed: int
    # Faktor auf die Frontier-Sortierung; None = native Reihenfolge nach Aktivierung.
    frontier_boost: Callable[[str], float] | None = None


@dataclass(frozen=True)
class _PathCandidate:
    entity_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    edge_descriptions: tuple[str, ...]
    mean_activation: float


@dataclass
class QasaRetriever:
    """Query-aware spreading activation over the shared LightRAG graph.

    QASA's activation rule is unchanged: same monotonic condition, same
    `decay * max(0, cos) * source` contribution, and the same re-emission of
    every still-active node in each step as the reference
    (kinfi4/qasa-graph-rag, `_PROPAGATION_QA`).

    Three things deliberately differ. The full graph stays in Neo4j and only
    each active frontier is read, so a per-node degree cap and an active-node
    cap exist that the reference does not have; both report truncation.
    Path reconstruction runs over the bounded activated subgraph instead of an
    unbounded `[:RELATED*1..4]` pattern against the full HotpotQA graph. And
    the reference stops at paths and entities, while this module additionally
    maps them onto chunks - the other benchmark backends return chunks, so
    without that step the retrieval recall would not be comparable.
    """

    storage: LightRagStorage
    graph_reader: QasaGraphReader
    entity_extractor: QuestionEntityExtractor
    embedder: QueryEmbeddingService
    reranker: ChunkReranker | None = None
    max_steps: int = 3
    decay: float = 0.7
    threshold: float = 0.01
    enable_gate: bool = True
    top_k_entities: int = 30
    top_k_paths: int = 30
    vector_fallback_budget: int = 5
    use_search_hints: bool = True
    min_seed_score: float = 0.0
    max_neighbours_per_node: int = 80
    # Randomisierter Fan-out-Deckel je Quellknoten gegen die Frontier-Explosion, siehe expansion.expand_frontier; None/0 = kein Cap, muss sonst >= max_neighbours_per_node sein.
    neighbour_cap: int | None = None
    max_active_nodes: int = 2_000
    # Deckel auf die pro Schritt expandierte Frontier; None oder 0 schaltet ihn ab.
    max_frontier_nodes: int | None = None
    max_active_edges: int = 20_000
    max_path_hops: int = 4
    max_path_candidates_per_seed: int = 1_500
    chunks_per_entity: int = 3
    chunks_per_relation: int = 3
    max_chunk_candidates: int = 1_000
    rerank_candidate_multiplier: int = 4
    # Flacher Relationsblock im Kontext, wie ihn LightRAG und (seit
    # 2026-09-03) HippoRAG liefern. QASA trug Relationen bisher nur innerhalb
    # der Pfade; Kanten ausserhalb der top-k Pfade erreichten den Prompt gar
    # nicht. `none` stellt diesen Zustand als Kontrollzelle wieder her.
    context_relations: str = "expanded"
    context_relation_limit: int = 40

    def __post_init__(self) -> None:
        self._validate_settings(self._settings())
        if self.top_k_entities < 1 or self.top_k_paths < 1:
            raise ValueError("top_k_entities and top_k_paths must be at least 1")
        if self.vector_fallback_budget < 1:
            raise ValueError("vector_fallback_budget must be at least 1")
        if not 0.0 <= self.min_seed_score <= 1.0:
            raise ValueError("min_seed_score must be in [0, 1]")
        if self.chunks_per_entity < 1 or self.chunks_per_relation < 1:
            raise ValueError("chunk source limits must be at least 1")
        if self.max_chunk_candidates < 1:
            raise ValueError("max_chunk_candidates must be at least 1")
        if self.rerank_candidate_multiplier < 1:
            raise ValueError("rerank_candidate_multiplier must be at least 1")
        _validate_context_relations(
            self.context_relations, self.context_relation_limit
        )

    @budgeted("qasa")
    def retrieve(
        self,
        question: str,
        top_k_entities: int | None = None,
        top_k_paths: int | None = None,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        top_k_rerank_candidates: int | None = None,
        max_steps: int | None = None,
        decay: float | None = None,
        threshold: float | None = None,
        enable_gate: bool | None = None,
        max_neighbours_per_node: int | None = None,
        neighbour_cap: int | None = None,
        max_active_nodes: int | None = None,
        max_frontier_nodes: int | None = None,
        frontier_boost: Callable[[str], float] | None = None,
        use_search_hints: bool | None = None,
        context_relations: str | None = None,
        context_relation_limit: int | None = None,
    ) -> QasaRetrieval:
        _validate_request(
            question,
            top_k_entities,
            top_k_paths,
            top_k_chunks,
            max_context_characters,
            top_k_rerank_candidates,
        )
        entity_limit = top_k_entities or self.top_k_entities
        path_limit = top_k_paths or self.top_k_paths
        settings = _Settings(
            max_steps=self.max_steps if max_steps is None else max_steps,
            decay=self.decay if decay is None else decay,
            threshold=self.threshold if threshold is None else threshold,
            enable_gate=self.enable_gate if enable_gate is None else enable_gate,
            max_neighbours_per_node=(
                self.max_neighbours_per_node
                if max_neighbours_per_node is None
                else max_neighbours_per_node
            ),
            neighbour_cap=(
                self.neighbour_cap if neighbour_cap is None else neighbour_cap
            ),
            max_active_nodes=(
                self.max_active_nodes
                if max_active_nodes is None
                else max_active_nodes
            ),
            max_frontier_nodes=(
                self.max_frontier_nodes
                if max_frontier_nodes is None
                else max_frontier_nodes
            ),
            max_active_edges=self.max_active_edges,
            max_path_hops=self.max_path_hops,
            max_path_candidates_per_seed=self.max_path_candidates_per_seed,
            frontier_boost=frontier_boost,
        )
        self._validate_settings(settings)
        relation_mode = (
            self.context_relations
            if context_relations is None
            else context_relations
        )
        relation_limit = (
            self.context_relation_limit
            if context_relation_limit is None
            else context_relation_limit
        )
        _validate_context_relations(relation_mode, relation_limit)

        with phase("entity_extraction"):
            question_entities = _normalize_question_entities(
                self.entity_extractor.extract(question)
            )
        with_hints = (
            self.use_search_hints if use_search_hints is None else use_search_hints
        )
        # Nur der Rueckfallvektor nutzt den Hinweis; der Exact-Match laeuft
        # weiter ueber den reinen Namen.
        seed_queries = [
            entity.query_text if with_hints else entity.name
            for entity in question_entities
        ]
        extracted_entities = [entity.name for entity in question_entities]
        with phase("embedding"):
            embeddings = self.embedder.batch_encode_queries([question, *seed_queries])
        if len(embeddings) != len(question_entities) + 1:
            raise ValueError("embedder returned an unexpected number of vectors")
        query_embedding = embeddings[0]
        seeds = self._map_seeds(question_entities, embeddings[1:])
        diagnostics = QasaDiagnostics(
            extracted_entity_count=len(extracted_entities),
            exact_seed_count=sum(seed.match_source == "name" for seed in seeds),
            vector_seed_count=sum(seed.match_source == "vector" for seed in seeds),
        )
        if not seeds:
            return QasaRetrieval(
                question=question,
                extracted_entities=extracted_entities,
                diagnostics=diagnostics,
                message="No question entity could be linked to the graph",
            )

        activations, steps, nodes_truncated = self._spread(
            seeds, query_embedding, settings
        )
        with phase("active_edges"):
            active_edges, edges_truncated = self.graph_reader.get_active_edges(
                activations, settings.max_active_edges
            )
        ranked_entities = self._rank_entities(activations, entity_limit)
        paths, paths_truncated = self._rank_paths(
            seeds,
            activations,
            active_edges,
            path_limit,
            settings,
        )
        chunks = self._select_chunks(
            question,
            query_embedding,
            ranked_entities,
            paths,
            top_k_chunks,
            enable_rerank,
            top_k_rerank_candidates,
        )
        diagnostics = diagnostics.model_copy(
            update={
                "active_node_count": len(activations),
                "active_edge_count": len(active_edges),
                "active_nodes_truncated": nodes_truncated,
                "active_edges_truncated": edges_truncated,
                "path_candidates_truncated": paths_truncated,
                "steps": steps,
            }
        )
        relations = self._collect_context_relations(
            active_edges, activations, ranked_entities,
            relation_mode, relation_limit,
        )
        return QasaRetrieval(
            question=question,
            extracted_entities=extracted_entities,
            seeds=seeds,
            entities=ranked_entities,
            paths=paths,
            relations=relations,
            chunks=chunks,
            context=_render_context(
                paths, ranked_entities, relations, chunks,
                max_context_characters,
            ),
            diagnostics=diagnostics,
            message=(
                None
                if chunks
                else "The activated graph contains no supporting chunks"
            ),
        )

    def _settings(self) -> _Settings:
        return _Settings(
            max_steps=self.max_steps,
            decay=self.decay,
            threshold=self.threshold,
            enable_gate=self.enable_gate,
            max_neighbours_per_node=self.max_neighbours_per_node,
            neighbour_cap=self.neighbour_cap,
            max_active_nodes=self.max_active_nodes,
            max_frontier_nodes=self.max_frontier_nodes,
            max_active_edges=self.max_active_edges,
            max_path_hops=self.max_path_hops,
            max_path_candidates_per_seed=self.max_path_candidates_per_seed,
        )

    @staticmethod
    def _validate_settings(settings: _Settings) -> None:
        if settings.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if not 0.0 < settings.decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if settings.threshold < 0.0:
            raise ValueError("threshold must not be negative")
        if settings.max_neighbours_per_node < 1:
            raise ValueError("max_neighbours_per_node must be at least 1")
        if settings.neighbour_cap is not None:
            if settings.neighbour_cap < 1:
                raise ValueError("neighbour_cap must be at least 1")
            if settings.neighbour_cap < settings.max_neighbours_per_node:
                raise ValueError(
                    "neighbour_cap must be >= max_neighbours_per_node"
                )
        if settings.max_active_nodes < 1 or settings.max_active_edges < 1:
            raise ValueError("active graph limits must be at least 1")
        if settings.max_frontier_nodes is not None and settings.max_frontier_nodes < 0:
            raise ValueError("max_frontier_nodes must not be negative")
        if settings.max_path_hops < 1:
            raise ValueError("max_path_hops must be at least 1")
        if settings.max_path_candidates_per_seed < 1:
            raise ValueError("max_path_candidates_per_seed must be at least 1")

    @measured("seed_linking")
    def _map_seeds(
        self,
        question_entities: list[QasaQuestionEntity],
        entity_embeddings: list[list[float]],
    ) -> list[QasaSeed]:
        if not question_entities:
            return []
        per_entity = max(1, self.vector_fallback_budget // len(question_entities))
        best: dict[str, tuple[float, str, str]] = {}
        for entity, embedding in zip(question_entities, entity_embeddings):
            query_entity = entity.name
            exact = self.storage.find_entity_by_name(query_entity)
            if exact is not None:
                candidate = (1.0, query_entity, "name")
                if candidate[0] > best.get(exact.id, (-1.0, "", ""))[0]:
                    best[exact.id] = candidate
                continue
            for hit in self.storage.search_entities(
                [embedding], per_entity, self.min_seed_score
            ):
                candidate = (float(hit.score), query_entity, "vector")
                if candidate[0] > best.get(hit.id, (-1.0, "", ""))[0]:
                    best[hit.id] = candidate
        if not best:
            return []
        maximum = max(score for score, _, _ in best.values())
        if maximum <= 0.0:
            return []
        entities = {
            entity.id: entity for entity in self.storage.get_entities(best.keys())
        }
        ranked = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))
        return [
            QasaSeed(
                query_entity=query_entity,
                entity_id=entity_id,
                name=entities[entity_id].name,
                match_source=source,
                match_score=score,
                initial_activation=score / maximum,
            )
            for entity_id, (score, query_entity, source) in ranked
            if entity_id in entities
        ]

    @measured("spreading")
    def _spread(
        self,
        seeds: list[QasaSeed],
        query_embedding: list[float],
        settings: _Settings,
    ) -> tuple[dict[str, float], list[QasaStepDiagnostics], bool]:
        activations = {
            seed.entity_id: seed.initial_activation for seed in seeds
        }
        steps: list[QasaStepDiagnostics] = []
        truncated = False
        seed_ids = {seed.entity_id for seed in seeds}
        expansions = {}
        similarity_cache = {}
        for step_number in range(1, settings.max_steps + 1):
            check_budget()
            _boost = settings.frontier_boost
            frontier = sorted(
                (
                    (entity_id, activation)
                    for entity_id, activation in activations.items()
                    if activation > settings.threshold
                ),
                key=(
                    (lambda item: (-item[1], item[0]))
                    if _boost is None
                    else (lambda item: (-item[1] * _boost(item[0]), item[0]))
                ),
            )
            # Deckelt nur, wer expandiert; `activations` bleibt als Ergebnismenge vollstaendig.
            frontier_dropped = 0
            if settings.max_frontier_nodes and len(frontier) > settings.max_frontier_nodes:
                frontier_dropped = len(frontier) - settings.max_frontier_nodes
                frontier = frontier[: settings.max_frontier_nodes]
            missing = [(node_id, value) for node_id, value in frontier if node_id not in expansions]
            started = time.monotonic()
            if missing:
                loaded = self.graph_reader.expand(
                    missing, query_embedding, settings.enable_gate,
                    settings.max_neighbours_per_node,
                    similarity_cache=similarity_cache,
                    include_descriptions=False,
                    neighbour_cap=settings.neighbour_cap,
                )
                for node_id, _ in missing:
                    expansions[node_id] = []
                for edge in loaded:
                    expansions[edge.source_id].append(edge)
            elapsed = time.monotonic() - started
            edges = [edge for node_id, _ in frontier for edge in expansions[node_id]]
            count_work("expansion_sources_loaded", len(missing))
            count_work("expansion_sources_reused", len(frontier) - len(missing))
            incoming: dict[str, float] = {}
            gate_pruned = 0
            monotonic_pruned = 0
            for edge_index, edge in enumerate(edges):
                if edge_index % 256 == 0:
                    check_budget()
                source_activation = activations.get(edge.source_id, 0.0)
                target_activation = activations.get(edge.target_id, 0.0)
                if edge.gate <= 0.0:
                    gate_pruned += 1
                    continue
                if source_activation <= target_activation:
                    monotonic_pruned += 1
                    continue
                incoming[edge.target_id] = incoming.get(edge.target_id, 0.0) + (
                    settings.decay * edge.gate * source_activation
                )
            updates = {
                entity_id: value
                for entity_id, value in incoming.items()
                if value > settings.threshold
            }
            for entity_id, value in updates.items():
                activations[entity_id] = activations.get(entity_id, 0.0) + value
            if len(activations) > settings.max_active_nodes:
                activations = _cap_activations(
                    activations, seed_ids, settings.max_active_nodes
                )
                truncated = True
            steps.append(
                QasaStepDiagnostics(
                    step=step_number,
                    active_before=len(frontier),
                    candidate_edges=len(edges),
                    gate_pruned_edges=gate_pruned,
                    monotonic_pruned_edges=monotonic_pruned,
                    updated_nodes=len(updates),
                    active_after=len(activations),
                    sources_loaded=len(missing),
                    sources_reused=len(frontier) - len(missing),
                    frontier_dropped=frontier_dropped,
                    expansion_seconds=elapsed,
                )
            )
            budget = current_budget()
            logger.info("qasa_step request_id=%s %s", budget.request_id if budget else "", steps[-1].model_dump_json())
            if not updates:
                break
        return activations, steps, truncated

    def _collect_context_relations(
        self,
        active_edges: list[QasaGraphEdge],
        activations: dict[str, float],
        ranked_entities: list[QasaRankedEntity],
        mode: str,
        limit: int,
    ) -> list[QasaContextRelation]:
        """Der flache Relationsblock aus dem aktivierten Teilgraphen.

        Rangkriterium ist die mittlere Aktivierung der beiden Endpunkte -
        dieselbe Groesse, mit der `_rank_paths` die Pfade gewichtet, damit
        Pfad- und Relationsblock nicht nach zwei verschiedenen Massstaeben
        sortiert sind. Die Kanten liegen bereits vor (`get_active_edges` fuer
        die Pfadrekonstruktion), es kommt also keine Graphabfrage dazu; nur
        Endpunktnamen ausserhalb der gerankten Entitaeten werden in *einem*
        Batch nachgeladen."""
        if mode == "none" or limit <= 0 or not active_edges:
            return []
        seen: set[str] = set()
        scored: list[tuple[float, QasaGraphEdge]] = []
        for edge in active_edges:
            if edge.relation_id in seen:
                continue
            seen.add(edge.relation_id)
            source = activations.get(edge.source_id, 0.0)
            target = activations.get(edge.target_id, 0.0)
            scored.append(((source + target) / 2.0, edge))
        scored.sort(key=lambda item: (-item[0], item[1].relation_id))
        selected = scored[:limit]

        names = {
            item.entity.id: item.entity.name for item in ranked_entities
        }
        missing = [
            entity_id
            for _, edge in selected
            for entity_id in (edge.source_id, edge.target_id)
            if entity_id not in names
        ]
        if missing:
            for entity in self.storage.get_entities(dict.fromkeys(missing)):
                names[entity.id] = entity.name
        return [
            QasaContextRelation(
                relation_id=edge.relation_id,
                source_name=names.get(edge.source_id, edge.source_id),
                target_name=names.get(edge.target_id, edge.target_id),
                description=edge.relation_description,
                score=score,
            )
            for score, edge in selected
        ]

    def _rank_entities(
        self, activations: dict[str, float], limit: int
    ) -> list[QasaRankedEntity]:
        entity_ids = sorted(
            activations, key=lambda entity_id: (-activations[entity_id], entity_id)
        )[:limit]
        entities = {
            entity.id: entity for entity in self.storage.get_entities(entity_ids)
        }
        return [
            QasaRankedEntity(
                entity=entities[entity_id], activation=activations[entity_id]
            )
            for entity_id in entity_ids
            if entity_id in entities
        ]

    @measured("path_search")
    def _rank_paths(
        self,
        seeds: list[QasaSeed],
        activations: dict[str, float],
        edges: list[QasaGraphEdge],
        limit: int,
        settings: _Settings,
    ) -> tuple[list[QasaPath], bool]:
        adjacency: dict[str, list[tuple[str, QasaGraphEdge]]] = {}
        for edge in edges:
            adjacency.setdefault(edge.source_id, []).append((edge.target_id, edge))
            adjacency.setdefault(edge.target_id, []).append((edge.source_id, edge))
        for entity_id, neighbours in adjacency.items():
            neighbours.sort(
                key=lambda item: (-activations.get(item[0], 0.0), item[0])
            )

        best: dict[tuple[str, ...], _PathCandidate] = {}
        truncated = False
        for seed in seeds:
            produced = 0
            stack: list[
                tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
            ] = [((seed.entity_id,), (), ())]
            while stack:
                check_budget()
                entity_path, relation_path, description_path = stack.pop()
                if len(entity_path) - 1 >= settings.max_path_hops:
                    continue
                for neighbour, edge in reversed(adjacency.get(entity_path[-1], [])):
                    if neighbour in entity_path:
                        continue
                    next_entities = (*entity_path, neighbour)
                    next_relations = (*relation_path, edge.relation_id)
                    next_descriptions = (
                        *description_path,
                        edge.relation_description,
                    )
                    mean = sum(activations[item] for item in next_entities) / len(
                        next_entities
                    )
                    key = _undirected_key(next_entities)
                    candidate = _PathCandidate(
                        entity_ids=next_entities,
                        relation_ids=next_relations,
                        edge_descriptions=next_descriptions,
                        mean_activation=mean,
                    )
                    if mean > best.get(
                        key, _PathCandidate((), (), (), -1.0)
                    ).mean_activation:
                        best[key] = candidate
                    produced += 1
                    if produced >= settings.max_path_candidates_per_seed:
                        truncated = True
                        stack.clear()
                        break
                    stack.append(
                        (next_entities, next_relations, next_descriptions)
                    )
                if produced >= settings.max_path_candidates_per_seed:
                    break

        candidates = sorted(
            best.values(),
            key=lambda item: (-item.mean_activation, item.entity_ids),
        )[: max(limit * 20, limit)]
        candidates = _drop_absorbed_prefixes(candidates)[:limit]
        entity_ids = list(
            dict.fromkeys(
                entity_id
                for candidate in candidates
                for entity_id in candidate.entity_ids
            )
        )
        names = {
            entity.id: entity.name for entity in self.storage.get_entities(entity_ids)
        }
        return (
            [
                QasaPath(
                    entity_ids=list(candidate.entity_ids),
                    names=[names.get(entity_id, entity_id) for entity_id in candidate.entity_ids],
                    relation_ids=list(candidate.relation_ids),
                    edge_descriptions=list(candidate.edge_descriptions),
                    mean_activation=candidate.mean_activation,
                )
                for candidate in candidates
            ],
            truncated,
        )

    @measured("chunk_selection")
    def _select_chunks(
        self,
        question: str,
        query_embedding: list[float],
        entities: list[QasaRankedEntity],
        paths: list[QasaPath],
        top_k_chunks: int,
        enable_rerank: bool,
        top_k_rerank_candidates: int | None,
    ) -> list[QasaRankedChunk]:
        use_reranker = enable_rerank and self.reranker is not None
        candidate_limit = (
            max(top_k_chunks, top_k_rerank_candidates)
            if use_reranker and top_k_rerank_candidates is not None
            else top_k_chunks * self.rerank_candidate_multiplier
            if use_reranker
            else top_k_chunks
        )
        entity_scores = {
            item.entity.id: item.activation for item in entities
        }
        relation_scores: dict[str, float] = {}
        for path in paths:
            for entity_id in path.entity_ids:
                entity_scores[entity_id] = max(
                    path.mean_activation, entity_scores.get(entity_id, 0.0)
                )
            for relation_id in path.relation_ids:
                relation_scores[relation_id] = max(
                    path.mean_activation, relation_scores.get(relation_id, 0.0)
                )
        potential = (
            len(entity_scores) * self.chunks_per_entity
            + len(relation_scores) * self.chunks_per_relation
        )
        pool_limit = min(
            self.max_chunk_candidates,
            max(candidate_limit, potential),
        )
        graph_candidates = self.storage.get_graph_chunk_candidates(
            entity_scores.keys(),
            relation_scores.keys(),
            query_embedding,
            self.chunks_per_entity,
            self.chunks_per_relation,
            pool_limit,
        )
        scored = []
        for candidate in graph_candidates:
            supporting_entities = [
                item for item in candidate.supporting_item_ids if item in entity_scores
            ]
            supporting_relations = [
                item for item in candidate.supporting_item_ids if item in relation_scores
            ]
            support_scores = [
                entity_scores[item] for item in supporting_entities
            ] + [relation_scores[item] for item in supporting_relations]
            scored.append((candidate, max(support_scores, default=0.0), supporting_entities, supporting_relations))
        scored.sort(key=lambda item: (-item[1], -(item[0].vector_score if item[0].vector_score is not None else -1.0), item[0].chunk_id))
        ranked: list[QasaRankedChunk] = []
        offset = 0
        while len(ranked) < candidate_limit and offset < len(scored):
            check_budget()
            batch = scored[offset:offset + candidate_limit - len(ranked)]
            offset += len(batch)
            chunks = {chunk.id: chunk for chunk in self.storage.get_chunk_texts(item[0].chunk_id for item in batch)}
            count_work("chunk_texts_loaded", len(chunks))
            for candidate, score, supporting_entities, supporting_relations in batch:
                if candidate.chunk_id in chunks:
                    ranked.append(QasaRankedChunk(
                        chunk=chunks[candidate.chunk_id], score=score,
                        vector_score=candidate.vector_score,
                        supporting_entity_ids=supporting_entities,
                        supporting_relation_ids=supporting_relations,
                    ))
        ranked = ranked[:candidate_limit]
        if not use_reranker:
            return ranked[:top_k_chunks]
        with phase("reranking"):
            reranked = self.reranker.rerank(
                question, _as_ranked_chunks(ranked), top_k_chunks
            )
        by_id = {item.chunk.id: item for item in ranked}
        return [by_id[item.chunk.id] for item in reranked if item.chunk.id in by_id]


def _normalize_question_entities(raw) -> list[QasaQuestionEntity]:
    """Nimmt Strings, Dicts und Modelle an - Aufzeichnungen aelterer Laeufe
    und Testdoubles liefern weiterhin blosse Namen."""
    entities: list[QasaQuestionEntity] = []
    for item in raw or []:
        if isinstance(item, QasaQuestionEntity):
            entities.append(item)
        elif isinstance(item, str):
            entities.append(QasaQuestionEntity(name=item, search_hint=""))
        elif isinstance(item, dict):
            entities.append(QasaQuestionEntity.model_validate(item))
        else:
            raise TypeError(
                "question entities must be strings, dicts or QasaQuestionEntity"
            )
    return entities


def _cap_activations(
    activations: dict[str, float], seed_ids: set[str], limit: int
) -> dict[str, float]:
    seed_items = sorted(
        ((item, activations[item]) for item in seed_ids if item in activations),
        key=lambda item: (-item[1], item[0]),
    )[:limit]
    remaining = limit - len(seed_items)
    other_items = sorted(
        (
            (item, activation)
            for item, activation in activations.items()
            if item not in seed_ids
        ),
        key=lambda item: (-item[1], item[0]),
    )[:remaining]
    return dict([*seed_items, *other_items])


def _undirected_key(path: tuple[str, ...]) -> tuple[str, ...]:
    reversed_path = tuple(reversed(path))
    return min(path, reversed_path)


def _drop_absorbed_prefixes(
    candidates: list[_PathCandidate],
) -> list[_PathCandidate]:
    absorbed: set[tuple[str, ...]] = set()
    for candidate in candidates:
        path = candidate.entity_ids
        for size in range(2, len(path)):
            absorbed.add(_undirected_key(path[:size]))
            absorbed.add(_undirected_key(path[-size:]))
    return [
        candidate
        for candidate in candidates
        if _undirected_key(candidate.entity_ids) not in absorbed
    ]


def _as_ranked_chunks(chunks: list[QasaRankedChunk]) -> list[RankedChunk]:
    return [
        RankedChunk(
            chunk=item.chunk,
            score=item.score,
            supporting_item_ids=[
                *item.supporting_entity_ids,
                *item.supporting_relation_ids,
            ],
        )
        for item in chunks
    ]


def _render_path(path: QasaPath) -> str:
    if not path.names:
        return ""
    result = [path.names[0]]
    for description, name in zip(path.edge_descriptions, path.names[1:]):
        relation = description or "related"
        result.append(f" <-[{relation}]-> {name}")
    return "".join(result)


def _validate_context_relations(mode: str, limit: int) -> None:
    if mode not in CONTEXT_RELATION_MODES:
        raise ValueError(
            f"context_relations must be one of {CONTEXT_RELATION_MODES}"
        )
    if limit < 0:
        raise ValueError("context_relation_limit must not be negative")


def _render_context(
    paths: list[QasaPath],
    entities: list[QasaRankedEntity],
    relations: list[QasaContextRelation],
    chunks: list[QasaRankedChunk],
    max_characters: int,
) -> str:
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    sections.append("-----Activated Paths-----")
    sections.extend(
        f"{_render_path(path)} (activation={path.mean_activation:.4f})"
        for path in paths
    )
    sections.append("-----Activated Entities-----")
    sections.extend(
        f"{item.entity.name} (activation={item.activation:.4f}): "
        f"{item.entity.description}"
        for item in entities
    )
    if relations:
        sections.append("-----Relationships-----")
        sections.extend(
            f"{item.source_name} <-> {item.target_name} "
            f"(activation={item.score:.4f}): {item.description}"
            for item in relations
        )
    return "\n".join(sections)[:max(0, max_characters)]


def _validate_request(
    question: str,
    top_k_entities: int | None,
    top_k_paths: int | None,
    top_k_chunks: int,
    max_context_characters: int,
    top_k_rerank_candidates: int | None,
) -> None:
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if top_k_entities is not None and top_k_entities < 1:
        raise ValueError("top_k_entities must be at least 1")
    if top_k_paths is not None and top_k_paths < 1:
        raise ValueError("top_k_paths must be at least 1")
    if top_k_chunks < 1:
        raise ValueError("top_k_chunks must be at least 1")
    if max_context_characters < 1:
        raise ValueError("max_context_characters must be at least 1")
    if top_k_rerank_candidates is not None and top_k_rerank_candidates < 1:
        raise ValueError("top_k_rerank_candidates must be at least 1")


def get_qasa_retriever() -> QasaRetriever:
    from utils.embedding import getRemoteEmbedder

    return QasaRetriever(
        storage=get_qasa_storage(),
        graph_reader=get_qasa_graph_reader(),
        entity_extractor=PromptQuestionEntityExtractor(
            create_light_rag_chat_client()
        ),
        embedder=getRemoteEmbedder(),
        reranker=get_light_rag_reranker(),
        max_steps=int(os.getenv("QASA_MAX_STEPS", "3")),
        decay=float(os.getenv("QASA_DECAY", "0.7")),
        threshold=float(os.getenv("QASA_THRESHOLD", "0.01")),
        enable_gate=_env_flag("QASA_ENABLE_GATE", True),
        top_k_entities=int(os.getenv("QASA_TOP_K_ENTITIES", "30")),
        top_k_paths=int(os.getenv("QASA_TOP_K_PATHS", "30")),
        vector_fallback_budget=int(
            os.getenv("QASA_VECTOR_FALLBACK_BUDGET", "5")
        ),
        use_search_hints=_env_flag("QASA_USE_SEARCH_HINTS", True),
        max_neighbours_per_node=int(
            os.getenv("QASA_MAX_NEIGHBOURS_PER_NODE", "80")
        ),
        max_active_nodes=int(os.getenv("QASA_MAX_ACTIVE_NODES", "2000")),
        max_active_edges=int(os.getenv("QASA_MAX_ACTIVE_EDGES", "20000")),
        max_path_hops=int(os.getenv("QASA_MAX_PATH_HOPS", "4")),
        max_path_candidates_per_seed=int(
            os.getenv("QASA_MAX_PATH_CANDIDATES_PER_SEED", "1500")
        ),
        rerank_candidate_multiplier=int(
            os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
        ),
        context_relations=os.getenv("QASA_CONTEXT_RELATIONS", "expanded"),
        context_relation_limit=int(
            os.getenv("QASA_CONTEXT_RELATION_LIMIT", "40")
        ),
    )


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().casefold() in {"1", "true", "yes", "on"}
