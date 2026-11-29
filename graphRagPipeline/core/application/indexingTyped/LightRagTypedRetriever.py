from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.retrieval import _instructed
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import (
    LightRagEntity,
    LightRagMode,
    LightRagPriorAnchor,
    LightRagPriorDiagnostics,
    LightRagPriorPath,
    LightRagPriorStep,
    LightRagRelation,
    LightRagRetrieval,
    QueryKeywords,
    RankedEntity,
    RankedRelation,
)
from lightRag.retrieval import (
    LightRagRetriever,
    _GraphSearchState,
    _QueryAnalysis,
    _RankedGraph,
    _join_keywords,
    _entity_specificity,
    _rank_entities,
    _rank_relations,
    _relation_specificity,
    _with_query_fallback,
    get_light_rag_retriever, round_robin_unique,
)
from lightragOntPriorRetrieval import INCOMING, OUTGOING, OntologyPathPrior
from .graph_reader import (
    TypedGraphEdge,
    TypedGraphReader,
    get_typed_graph_reader,
)
from .models import TypedQueryTerms
from .query_analysis import PromptTypedQueryAnalyzer, TypedQueryAnalyzer

logger = logging.getLogger(__name__)

QUERY_TO_TYPED_ENTITY_INSTRUCTION = (
    "Given entity lookup keywords, retrieve relevant typed entities stored as "
    "a name, ontology types, and a description."
)
QUERY_TO_TYPED_RELATION_INSTRUCTION = (
    "Given relationship concepts, retrieve relevant typed relationships stored "
    "as predicates, Subject [Type], Object [Type], and a description."
)


# Der Median liegt bei zwei vollstaendigen Pfaden je Frage, p90 bei vier; der
# Deckel schuetzt nur gegen den beobachteten Ausreisser mit 19.
MAX_REPORTED_PRIOR_PATHS = 10

# Herkunftsmarke fuer den Typbonus. Die Pfadexpansion markiert ihre Knoten
# schon als `prior-path`; der Typbonus hat bisher nur den Score veraendert und
# war damit pro Entitaet nicht nachvollziehbar.
PRIOR_TYPE_MATCH = "prior-type"

_PRIOR_EDGE_STATUS_WEIGHTS = {
    "valid": 1.0,
    "fallback": 0.75,
    "domain_range_violation": 0.5,
}


@dataclass(frozen=True)
class _PriorPathCandidate:
    entity_ids: tuple[str, ...]
    edges: tuple[TypedGraphEdge, ...]
    confidence: float


@dataclass(frozen=True)
class _GroundedPriorAnchor:
    requested_name: str
    requested_type: str
    entity: LightRagEntity


@dataclass
class _PriorWalkStats:
    """Warum der typisierte Walk nicht durchkommt.

    Bewusst veraenderlich und ueber alle Anker einer Frage summiert: die Frage
    lautet nicht "welcher Anker war schuld", sondern "welches Gate haelt die
    Kette auf". `reachable_if_flipped` ist der einzige Zaehler, der etwas
    misst, das der Walk gar nicht versucht - Kanten, die vollstaendig passen
    und nur andersherum im Graphen stehen."""

    deepest_step_reached: int = 0
    rejected_predicate: int = 0
    rejected_target_type: int = 0
    rejected_cycle: int = 0
    dropped_by_beam: int = 0
    reachable_if_flipped: int = 0


@dataclass(frozen=True)
class _PriorExpansionResult:
    entity_scores: dict[str, float]
    relation_scores: dict[str, float]
    anchors: tuple[_GroundedPriorAnchor, ...] = ()
    completed_paths: tuple[_PriorPathCandidate, ...] = ()
    proposed_anchor_count: int = 0
    anchors_dropped_unknown_name: int = 0
    anchors_dropped_type_mismatch: int = 0
    expansion_error: str | None = None
    walk: _PriorWalkStats = field(default_factory=_PriorWalkStats)


@dataclass
class LightRagTypedRetriever(LightRagRetriever):
    enable_typed_query: bool = True
    typed_query_analyzer: TypedQueryAnalyzer | None = None
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    typed_graph_reader: TypedGraphReader | None = None
    PRIO_BONI = 1.2
    PRIOR_PATH_BEAM_WIDTH = 20

    def retrieve_with_prior(self,
                            question: str,
                            priorPrediction: OntologyPathPrior,
                            mode: LightRagMode = "hybrid",
                            top_k: int = 40,
                            top_k_chunks: int = 5,
                            max_context_characters: int = 30_000,
                            enable_rerank: bool = True,
                            use_specificity_weighting: bool | None = None,
                            min_vector_score: float | None = None,
                            ):
        if min_vector_score is not None:
            return replace(self, min_vector_score=min_vector_score).retrieve_with_prior(
                question=question, priorPrediction=priorPrediction, mode=mode,
                top_k=top_k, top_k_chunks=top_k_chunks,
                max_context_characters=max_context_characters,
                enable_rerank=enable_rerank,
                use_specificity_weighting=use_specificity_weighting,
            )
        effective_use_specificity = (
            self.use_specificity_weighting
            if use_specificity_weighting is None
            else use_specificity_weighting
        )
        analysis = self._analyze_query_and_create_embeddings(question, mode)
        graph, prior_diagnostics = self._retrieve_with_prior(
            priorPrediction,
            analysis, mode, top_k, effective_use_specificity,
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
            prior=prior_diagnostics,
        )

    def _analyze_query_and_create_embeddings(
            self,
            question: str,
            mode: LightRagMode,
    ) -> _QueryAnalysis:
        if not self.enable_typed_query:
            return super()._analyze_query_and_create_embeddings(question, mode)
        with ThreadPoolExecutor(max_workers=2) as executor:
            keywords_future = executor.submit(
                self.query_analyzer.analyze, question
            )
            typed_future = executor.submit(
                self.typed_query_analyzer.analyze, question
            )
            keywords = keywords_future.result()
            try:
                typed_terms = typed_future.result()
            except Exception as error:
                logger.warning(
                    "Typed query analysis failed; using format-only embeddings: %s",
                    error,
                )
                typed_terms = TypedQueryTerms()
        keywords = _with_query_fallback(keywords, question)
        return _QueryAnalysis(
            keywords=keywords,
            embeddings=self._typed_query_embeddings(
                question, keywords, mode, typed_terms
            ),
        )

    def _typed_query_embeddings(
            self,
            question: str,
            keywords: QueryKeywords,
            mode: LightRagMode,
            typed_terms: TypedQueryTerms,
    ) -> dict[str, list[float]]:
        requests: list[tuple[str, str]] = []
        if mode in ("local", "hybrid", "mix"):
            local_query = _join_keywords(keywords.low_level_keywords)
            requests.extend(
                [
                    ("local", local_query),
                    (
                        "typed_local",
                        _instructed(
                            QUERY_TO_TYPED_ENTITY_INSTRUCTION,
                            _typed_entity_query(
                                local_query, typed_terms, self.ontology
                            ),
                        ),
                    ),
                ]
            )
        if mode in ("global", "hybrid", "mix"):
            global_query = _join_keywords(keywords.high_level_keywords)
            requests.extend(
                [
                    ("global", global_query),
                    (
                        "typed_global",
                        _instructed(
                            QUERY_TO_TYPED_RELATION_INSTRUCTION,
                            _typed_relation_query(
                                global_query, typed_terms, self.ontology
                            ),
                        ),
                    ),
                ]
            )
        requests.append(("chunk", question.strip()))
        embeddings = self.embedder.batch_encode_queries(
            [text for _, text in requests]
        )
        if len(embeddings) != len(requests):
            raise ValueError(
                "Typed LightRAG query embedding returned an unexpected vector count"
            )
        return {
            purpose: embedding
            for (purpose, _), embedding in zip(requests, embeddings)
        }

    def _retrieve_with_prior(
            self,
            priorPrediction: OntologyPathPrior,
            analysis: _QueryAnalysis,
            mode: LightRagMode,
            top_k: int,
            use_specificity: bool,
    ) -> tuple[_RankedGraph, LightRagPriorDiagnostics]:
        state = self._retrieve_graph_candidates(
            analysis, mode, top_k, use_specificity
        )
        expansion = self._expand_candidates_from_prior_with_diagnostics(
            state, priorPrediction
        )
        prior_entity_scores = expansion.entity_scores
        prior_relation_scores = expansion.relation_scores
        prioEntityTypes, prioRelationTypes = priorPrediction.get_PredictedTypes()
        relations = self.storage.get_relations(state.relation_scores.keys())
        self._propagate_relations_to_entities(state, relations)
        entities = self.storage.get_entities(state.entity_scores.keys())
        if not (
            prioEntityTypes
            or prioRelationTypes
            or prior_entity_scores
            or prior_relation_scores
        ):
            graph = _RankedGraph(
                entities=_rank_entities(
                    entities, state, top_k, use_specificity
                ),
                relations=_rank_relations(
                    relations, state, top_k, use_specificity
                ),
            )
        else:
            graph = _RankedGraph(
                entities=self._rank_entities_prior(
                    entities, state, top_k, use_specificity, prioEntityTypes,
                    prior_entity_scores,
                ),
                relations=self._rank_relations_prior(
                    relations, state, top_k, use_specificity, prioRelationTypes,
                    prior_relation_scores,
                ),
            )
        return graph, self._prior_diagnostics(
            priorPrediction, expansion, entities, graph
        )

    def _prior_diagnostics(
            self,
            priorPrediction: OntologyPathPrior,
            expansion: _PriorExpansionResult,
            entities: list[LightRagEntity],
            graph: _RankedGraph,
    ) -> LightRagPriorDiagnostics:
        """Berichtet, was der Prior erreicht hat - nicht nur wie viel.

        Die Namen der Pfadknoten kommen aus den ohnehin geladenen Entitaeten;
        die Pfadexpansion haengt jeden Knoten vorher in `state.entity_scores`
        ein, also ist hier keine zweite Abfrage noetig.
        """
        entity_names = {entity.id: entity.name for entity in entities}
        return LightRagPriorDiagnostics(
            question_type=priorPrediction.question_type,
            anchors=[
                LightRagPriorAnchor(
                    requested_name=anchor.requested_name,
                    requested_type=anchor.requested_type,
                    entity_id=anchor.entity.id,
                    entity_name=anchor.entity.name,
                    entity_type=anchor.entity.entity_type,
                )
                for anchor in expansion.anchors
            ],
            steps=[
                LightRagPriorStep(
                    predicate=step.predicate,
                    direction=step.direction,
                    target_type=step.target_type,
                )
                for step in priorPrediction.steps
            ],
            completed_path_count=len(expansion.completed_paths),
            proposed_anchor_count=expansion.proposed_anchor_count,
            anchors_dropped_unknown_name=expansion.anchors_dropped_unknown_name,
            anchors_dropped_type_mismatch=(
                expansion.anchors_dropped_type_mismatch
            ),
            expansion_error=expansion.expansion_error,
            paths=[
                LightRagPriorPath(
                    entity_ids=list(path.entity_ids),
                    entity_names=[
                        entity_names.get(entity_id, "")
                        for entity_id in path.entity_ids
                    ],
                    relation_ids=[edge.relation_id for edge in path.edges],
                    predicates=[edge.predicate for edge in path.edges],
                    validation_statuses=[
                        edge.validation_status for edge in path.edges
                    ],
                    confidence=path.confidence,
                )
                for path in expansion.completed_paths[:MAX_REPORTED_PRIOR_PATHS]
            ],
            type_boosted_entity_count=sum(
                1 for item in graph.entities
                if PRIOR_TYPE_MATCH in item.matched_by
            ),
            type_boosted_relation_count=sum(
                1 for item in graph.relations
                if PRIOR_TYPE_MATCH in item.matched_by
            ),
            deepest_step_reached=expansion.walk.deepest_step_reached,
            rejected_predicate=expansion.walk.rejected_predicate,
            rejected_target_type=expansion.walk.rejected_target_type,
            rejected_cycle=expansion.walk.rejected_cycle,
            dropped_by_beam=expansion.walk.dropped_by_beam,
            reachable_if_flipped=expansion.walk.reachable_if_flipped,
        )

    def _retrieve_expand_and_rank_graph(
            self,
            analysis: _QueryAnalysis,
            mode: LightRagMode,
            top_k: int,
            use_specificity: bool,
    ) -> _RankedGraph:
        state = self._retrieve_graph_candidates(
            analysis, mode, top_k, use_specificity
        )
        relations = self.storage.get_relations(state.relation_scores.keys())
        self._propagate_relations_to_entities(state, relations)
        entities = self.storage.get_entities(state.entity_scores.keys())
        return _RankedGraph(
            entities=_rank_entities(
                entities, state, top_k, use_specificity
            ),
            relations=_rank_relations(
                relations, state, top_k, use_specificity
            ),
        )

    def _retrieve_graph_candidates(
            self,
            analysis: _QueryAnalysis,
            mode: LightRagMode,
            top_k: int,
            use_specificity: bool,
    ) -> _GraphSearchState:
        state = _GraphSearchState()
        if mode in ("local", "hybrid", "mix"):
            self._retrieve_from_entities(
                state,
                analysis.embeddings["local"],
                top_k,
                use_specificity,
                _optional_embedding(analysis, "typed_local"),
            )
        if mode in ("global", "hybrid", "mix"):
            self._retrieve_from_relations(
                state,
                analysis.embeddings["global"],
                top_k,
                _optional_embedding(analysis, "typed_global"),
            )
        return state

    def _expand_candidates_from_prior(
            self,
            state: _GraphSearchState,
            prior: OntologyPathPrior,
    ) -> tuple[dict[str, float], dict[str, float]]:
        result = self._expand_candidates_from_prior_with_diagnostics(state, prior)
        return result.entity_scores, result.relation_scores

    def _expand_candidates_from_prior_with_diagnostics(
            self,
            state: _GraphSearchState,
            prior: OntologyPathPrior,
    ) -> _PriorExpansionResult:
        proposed = len(prior.anchors)
        if self.typed_graph_reader is None:
            return _PriorExpansionResult(
                {}, {},
                proposed_anchor_count=proposed,
                expansion_error="no typed graph reader",
            )
        if not prior.anchors:
            return _PriorExpansionResult({}, {}, proposed_anchor_count=0)
        try:
            entity_types = self.typed_graph_reader.get_entity_types()
            anchors, dropped_name, dropped_type = self._ground_prior_anchors(
                prior, entity_types
            )
            if not prior.steps:
                return _PriorExpansionResult(
                    {}, {},
                    anchors=tuple(anchors),
                    proposed_anchor_count=proposed,
                    anchors_dropped_unknown_name=dropped_name,
                    anchors_dropped_type_mismatch=dropped_type,
                )
            adjacency = self.typed_graph_reader.get_typed_adjacency()
            walk = _PriorWalkStats()
            completed_paths = self._find_prior_paths(
                prior, adjacency, entity_types, anchors, walk
            )
        except Exception as error:
            logger.warning(
                "Typed prior path expansion failed; keeping ANN candidates: %s",
                error,
            )
            return _PriorExpansionResult(
                {}, {},
                proposed_anchor_count=proposed,
                expansion_error=f"{type(error).__name__}: {error}",
            )

        entity_scores: dict[str, float] = {}
        relation_scores: dict[str, float] = {}
        for path in completed_paths:
            path_score = path.confidence * (
                self.neighbor_decay ** len(path.edges)
            )
            for index, entity_id in enumerate(path.entity_ids):
                state.entity_scores.setdefault(entity_id, 0.0)
                state.entity_matches.setdefault(entity_id, set()).update(
                    {"prior-path", "prior-anchor" if index == 0 else f"prior-step-{index}"}
                )
                entity_scores[entity_id] = max(
                    path_score, entity_scores.get(entity_id, 0.0)
                )
            for index, edge in enumerate(path.edges, start=1):
                state.relation_scores.setdefault(edge.relation_id, 0.0)
                state.relation_matches.setdefault(edge.relation_id, set()).update(
                    {"prior-path", f"prior-step-{index}"}
                )
                if edge.relation_id not in state.local_relation_ids:
                    state.local_relation_ids.append(edge.relation_id)
                relation_scores[edge.relation_id] = max(
                    path_score, relation_scores.get(edge.relation_id, 0.0)
                )
        return _PriorExpansionResult(
            entity_scores=entity_scores,
            relation_scores=relation_scores,
            anchors=tuple(anchors),
            completed_paths=tuple(completed_paths),
            proposed_anchor_count=proposed,
            anchors_dropped_unknown_name=dropped_name,
            anchors_dropped_type_mismatch=dropped_type,
            walk=walk,
        )

    def _ground_prior_anchors(
            self,
            prior: OntologyPathPrior,
            entity_types: dict[str, list[str]],
    ) -> tuple[list[_GroundedPriorAnchor], int, int]:
        """Erdet die Anker und meldet getrennt, woran die uebrigen scheitern.

        Die beiden Zaehler trennen "der Name steht nicht im Graphen" (die
        Erdung laeuft ueber den exakten kanonischen Namen) von "der Name steht
        da, aber das Modell hat die Klasse falsch geraten". Zwei verschiedene
        Fehler mit zwei verschiedenen Gegenmitteln.
        """
        result: list[_GroundedPriorAnchor] = []
        dropped_unknown_name = 0
        dropped_type_mismatch = 0
        for anchor in prior.anchors:
            entity = self.storage.find_entity_by_name(anchor.name)
            if entity is None:
                dropped_unknown_name += 1
                continue
            if not self._matches_entity_type(
                    entity.id, anchor.entity_type, entity_types, entity.entity_type
            ):
                dropped_type_mismatch += 1
                continue
            result.append(
                _GroundedPriorAnchor(
                    requested_name=anchor.name,
                    requested_type=anchor.entity_type,
                    entity=entity,
                )
            )
        return result, dropped_unknown_name, dropped_type_mismatch

    def _find_prior_paths(
            self,
            prior: OntologyPathPrior,
            adjacency: dict[str, list[TypedGraphEdge]],
            entity_types: dict[str, list[str]],
            anchors: list[_GroundedPriorAnchor],
            stats: _PriorWalkStats | None = None,
    ) -> list[_PriorPathCandidate]:
        stats = stats if stats is not None else _PriorWalkStats()
        incoming: dict[str, list[TypedGraphEdge]] = {}
        for edges in adjacency.values():
            for edge in edges:
                incoming.setdefault(edge.target_entity_id, []).append(edge)

        completed: dict[tuple[str, ...], _PriorPathCandidate] = {}
        for anchor in anchors:
            entity = anchor.entity
            frontier = [
                _PriorPathCandidate(
                    entity_ids=(entity.id,), edges=(), confidence=1.0
                )
            ]
            for depth, step in enumerate(prior.steps, start=1):
                next_frontier: list[_PriorPathCandidate] = []
                for candidate in frontier:
                    current_id = candidate.entity_ids[-1]
                    if step.direction == OUTGOING:
                        edges = adjacency.get(current_id, [])
                        opposite = incoming.get(current_id, [])
                    elif step.direction == INCOMING:
                        edges = incoming.get(current_id, [])
                        opposite = adjacency.get(current_id, [])
                    else:
                        edges = []
                        opposite = []
                    stats.reachable_if_flipped += self._count_flipped_matches(
                        opposite, candidate, step, entity_types
                    )
                    for edge in edges:
                        next_id = (
                            edge.target_entity_id
                            if step.direction == OUTGOING
                            else edge.source_entity_id
                        )
                        # Einzeln statt als ein `or`: erst hier laesst sich
                        # sagen, welches Gate die Kette aufhaelt.
                        if edge.predicate.casefold() != step.predicate.casefold():
                            stats.rejected_predicate += 1
                            continue
                        if next_id in candidate.entity_ids:
                            stats.rejected_cycle += 1
                            continue
                        if not self._matches_entity_type(
                                next_id, step.target_type, entity_types
                        ):
                            stats.rejected_target_type += 1
                            continue
                        status_weight = _PRIOR_EDGE_STATUS_WEIGHTS.get(
                            edge.validation_status.casefold(), 0.5
                        )
                        next_frontier.append(
                            _PriorPathCandidate(
                                entity_ids=(*candidate.entity_ids, next_id),
                                edges=(*candidate.edges, edge),
                                confidence=candidate.confidence * status_weight,
                            )
                        )
                ordered = sorted(
                    next_frontier,
                    key=lambda candidate: (
                        -candidate.confidence,
                        candidate.entity_ids,
                        tuple(edge.relation_id for edge in candidate.edges),
                    ),
                )
                stats.dropped_by_beam += max(
                    0, len(ordered) - self.PRIOR_PATH_BEAM_WIDTH
                )
                frontier = ordered[:self.PRIOR_PATH_BEAM_WIDTH]
                if not frontier:
                    break
                stats.deepest_step_reached = max(
                    stats.deepest_step_reached, depth
                )
            if len(frontier) == 0:
                continue
            for candidate in frontier:
                if len(candidate.edges) != len(prior.steps):
                    continue
                key = (
                    *candidate.entity_ids,
                    *(edge.relation_id for edge in candidate.edges),
                )
                previous = completed.get(key)
                if previous is None or candidate.confidence > previous.confidence:
                    completed[key] = candidate
        return sorted(
            completed.values(),
            key=lambda candidate: (
                -candidate.confidence,
                candidate.entity_ids,
                tuple(edge.relation_id for edge in candidate.edges),
            ),
        )

    def _count_flipped_matches(
            self,
            opposite_edges: list[TypedGraphEdge],
            candidate: _PriorPathCandidate,
            step,
            entity_types: dict[str, list[str]],
    ) -> int:
        """Kanten, die alle drei Gates erfuellen und nur andersherum stehen.

        Der Walk nimmt sie nicht - das ist Absicht, Richtung ist das Signal,
        das der Prior gegenueber dem ungerichteten Graphen ueberhaupt
        beitraegt. Gezaehlt werden sie trotzdem, damit die Frage "wuerde eine
        Richtungslockerung etwas bringen" beantwortbar ist, bevor jemand sie
        baut."""
        matches = 0
        for edge in opposite_edges:
            other_id = (
                edge.source_entity_id
                if step.direction == OUTGOING
                else edge.target_entity_id
            )
            if (
                edge.predicate.casefold() == step.predicate.casefold()
                and other_id not in candidate.entity_ids
                and self._matches_entity_type(
                    other_id, step.target_type, entity_types
                )
            ):
                matches += 1
        return matches

    def _matches_entity_type(
            self,
            entity_id: str,
            expected_type: str,
            entity_types: dict[str, list[str]],
            fallback_type: str | None = None,
    ) -> bool:
        actual_types = list(entity_types.get(entity_id, []))
        if fallback_type and fallback_type not in actual_types:
            actual_types.append(fallback_type)
        return expected_type in self.ontology.classes and any(
            actual_type in self.ontology.classes
            and self.ontology.is_a(actual_type, expected_type)
            for actual_type in actual_types
        )

    def _rank_entities_prior(self,
                             entities: list[LightRagEntity],
                             state: _GraphSearchState,
                             top_k: int,
                             use_specificity: bool,
                             prioEntityTypes: list[str],
                             prior_path_scores: dict[str, float] | None = None,
                             ) -> list[RankedEntity]:
        ranked = []
        for entity in entities:
            bounded = _bounded_score(state.entity_scores[entity.id])
            specificity = _entity_specificity(entity)
            if use_specificity:
                score = bounded * specificity
            else:
                score = bounded
            if entity.entity_type and any(
                self.ontology.is_a(entity.entity_type, expected_type)
                for expected_type in prioEntityTypes
            ):
                score = score * self.PRIO_BONI
                state.entity_matches.setdefault(entity.id, set()).add(
                    PRIOR_TYPE_MATCH
                )
            if prior_path_scores:
                score = max(
                    score,
                    prior_path_scores.get(entity.id, 0.0) * self.PRIO_BONI,
                )
            ranked.append(RankedEntity(
                entity=entity,
                score=score,
                matched_by=sorted(state.entity_matches.get(entity.id, set())),
            ))

        return sorted(ranked, key=lambda item: (-item.score, item.entity.id))[:top_k]

    def _rank_relations_prior(self,
                              relations: list[LightRagRelation],
                              state: _GraphSearchState,
                              top_k: int,
                              use_specificity: bool,
                              prioRelationTypes: list[str],
                              prior_path_scores: dict[str, float] | None = None,
                              ) -> list[RankedRelation]:
        predicted_relation_types = {predicate.casefold() for predicate in prioRelationTypes}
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
            bounded = _bounded_score(state.relation_scores[relation.id])
            if use_specificity:
                score = bounded * _relation_specificity(relation)
            else:
                score = bounded

            if relation.native_type.casefold() in predicted_relation_types:
                score = score * self.PRIO_BONI
                state.relation_matches.setdefault(relation.id, set()).add(
                    PRIOR_TYPE_MATCH
                )
            if prior_path_scores:
                score = max(
                    score,
                    prior_path_scores.get(relation.id, 0.0) * self.PRIO_BONI,
                )
            ranked.append(
                RankedRelation(
                    relation=relation,
                    score=score,
                    matched_by=sorted(
                        state.relation_matches.get(relation.id, set())
                    ),
                )
            )
        return sorted(ranked, key=lambda item: -item.score)[:top_k]


def _bounded_score(score: float) -> float:
    return max(0.0, min(1.0, score))


def _optional_embedding(
        analysis: _QueryAnalysis, key: str
) -> list[list[float]]:
    embedding = analysis.embeddings.get(key)
    return [embedding] if embedding is not None else []


def _typed_entity_query(
        query: str,
        terms: TypedQueryTerms,
        ontology: HardcodedOntology,
) -> str:
    labels = [
        ontology.classes[key].label
        for key in terms.entity_types
        if key in ontology.classes
    ]
    parts = [query]
    if labels:
        parts.append(f"Ontology types: {', '.join(labels)}")
    return "\n".join(parts)


def _typed_relation_query(
        query: str,
        terms: TypedQueryTerms,
        ontology: HardcodedOntology,
) -> str:
    labels = [
        ontology.classes[key].label
        for key in terms.entity_types
        if key in ontology.classes
    ]
    predicates = [
        key for key in terms.relation_predicates if key in ontology.relations
    ]
    parts = [query]
    if predicates:
        parts.append(f"Ontology predicates: {', '.join(predicates)}")
    if labels:
        parts.append(f"Ontology endpoint types: {', '.join(labels)}")
    return "\n".join(parts)


_LIGHT_RAG_RETRIEVERS: dict[tuple[bool, HardcodedOntology], LightRagTypedRetriever] = {}
_RETRIEVER_LOCK = threading.Lock()


def get_indexing_typed_light_rag_retriever(
        enable_typed_query: bool = True,
        ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> LightRagTypedRetriever:
    key = (enable_typed_query, ontology)
    cached = _LIGHT_RAG_RETRIEVERS.get(key)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if key not in _LIGHT_RAG_RETRIEVERS:
            base = get_light_rag_retriever()
            _LIGHT_RAG_RETRIEVERS[key] = LightRagTypedRetriever(
                **{
                    name: getattr(base, name)
                    for name in base.__dataclass_fields__
                },
                enable_typed_query=enable_typed_query,
                typed_query_analyzer=PromptTypedQueryAnalyzer(
                    create_light_rag_chat_client(), ontology=ontology
                ),
                ontology=ontology,
                typed_graph_reader=get_typed_graph_reader(ontology),
            )
    return _LIGHT_RAG_RETRIEVERS[key]


def clear_indexing_typed_retriever() -> None:
    with _RETRIEVER_LOCK:
        _LIGHT_RAG_RETRIEVERS.clear()
