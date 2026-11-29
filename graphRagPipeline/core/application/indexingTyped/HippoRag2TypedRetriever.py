from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.graph_cache import get_ppr_graph
from hippoRag2Retrieval.models import (
    HippoRag2Overrides,
    HippoRag2RankedEntity,
    HippoRag2Retrieval,
    HippoRag2SeedNode,
    HippoRag2Triple,
)
from hippoRag2Retrieval.retrieval import (
    HippoRag2Retriever,
    _instructed,
    get_hippo_rag_2_retriever,
)
from lightRag.models import LightRagEntity
from lightragOntPriorRetrieval import (
    COMPARISON,
    INCOMING,
    OUTGOING,
    OntologyPathPrior,
)

from .graph_reader import TypedGraphEdge, TypedGraphReader, get_typed_graph_reader

logger = logging.getLogger(__name__)

QUERY_TO_TYPED_FACT_INSTRUCTION = (
    "Given a question, retrieve relevant typed triplet facts of the form "
    "(Subject [Type], predicate, Object [Type]) that match this question."
)

PRIOR_EDGE_STATUS_WEIGHTS = {
    "valid": 1.0,
    "fallback": 0.75,
    "domain_range_violation": 0.5,
}
MAX_REPORTED_PRIOR_PATHS = 10


class HippoRag2PriorAnchor(BaseModel):
    requested_name: str
    requested_type: str
    entity_id: str
    entity_name: str
    entity_type: str | None = None


class HippoRag2PriorStep(BaseModel):
    predicate: str
    direction: str
    target_type: str


class HippoRag2PriorPath(BaseModel):
    entity_ids: list[str] = Field(default_factory=list)
    entity_names: list[str] = Field(default_factory=list)
    relation_ids: list[str] = Field(default_factory=list)
    predicates: list[str] = Field(default_factory=list)
    validation_statuses: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class HippoRag2PriorDiagnostics(BaseModel):
    question_type: str
    requested_restart_weight: float = 0.0
    effective_restart_mass: float = 0.0
    anchors: list[HippoRag2PriorAnchor] = Field(default_factory=list)
    steps: list[HippoRag2PriorStep] = Field(default_factory=list)
    paths: list[HippoRag2PriorPath] = Field(default_factory=list)
    proposed_anchor_count: int = Field(default=0, ge=0)
    anchors_dropped_unknown_name: int = Field(default=0, ge=0)
    anchors_dropped_type_mismatch: int = Field(default=0, ge=0)
    completed_path_count: int = Field(default=0, ge=0)
    prior_seed_count: int = Field(default=0, ge=0)
    prior_seed_node_ids: list[str] = Field(default_factory=list)
    native_prior_seed_overlap_count: int = Field(default=0, ge=0)
    prior_entities_in_ranked_count: int = Field(default=0, ge=0)
    deepest_step_reached: int = Field(default=0, ge=0)
    rejected_predicate: int = Field(default=0, ge=0)
    rejected_target_type: int = Field(default=0, ge=0)
    rejected_cycle: int = Field(default=0, ge=0)
    dropped_by_beam: int = Field(default=0, ge=0)
    reachable_if_flipped: int = Field(default=0, ge=0)
    expansion_error: str | None = None
    fallback_reason: str | None = None


class HippoRag2PriorRetrieval(HippoRag2Retrieval):
    prior: HippoRag2PriorDiagnostics


@dataclass(frozen=True)
class _GroundedPriorAnchor:
    requested_name: str
    requested_type: str
    entity: LightRagEntity


@dataclass(frozen=True)
class _PriorPathCandidate:
    entity_ids: tuple[str, ...]
    edges: tuple[TypedGraphEdge, ...]
    confidence: float


@dataclass
class _PriorWalkStats:
    deepest_step_reached: int = 0
    rejected_predicate: int = 0
    rejected_target_type: int = 0
    rejected_cycle: int = 0
    dropped_by_beam: int = 0
    reachable_if_flipped: int = 0


@dataclass(frozen=True)
class _PriorExpansionResult:
    anchors: tuple[_GroundedPriorAnchor, ...] = ()
    completed_paths: tuple[_PriorPathCandidate, ...] = ()
    proposed_anchor_count: int = 0
    anchors_dropped_unknown_name: int = 0
    anchors_dropped_type_mismatch: int = 0
    expansion_error: str | None = None
    fallback_reason: str | None = None
    walk: _PriorWalkStats = field(default_factory=_PriorWalkStats)


@dataclass
class HippoRag2TypedRetriever(HippoRag2Retriever):
    """HippoRAG 2 mit einer additiven typisierten Fact-Query.

    Original- und Typquery werden getrennt gesucht und je Relation ueber das
    Maximum fusioniert. Der Recognition-Memory-Filter sieht die Vereinigung
    genau einmal.
    """

    enable_typed_query: bool = True

    def _match_triples(
        self,
        question: str,
        query_embedding: list[float],
        enable_triple_filter: bool,
        linking_top_k: int | None = None,
    ) -> list[HippoRag2Triple]:
        if not self.enable_typed_query:
            return super()._match_triples(
                question, query_embedding, enable_triple_filter, linking_top_k
            )
        typed_embedding = self._encode_typed_fact_query(question)
        plain = super()._match_triples(
            question, query_embedding, False, linking_top_k
        )
        typed = super()._match_triples(
            question, typed_embedding, False, linking_top_k
        )
        merged = _merged_by_max(plain, typed)
        if enable_triple_filter and self.triple_filter is not None:
            return self.triple_filter.filter(question, merged)
        return merged

    def _encode_typed_fact_query(self, question: str) -> list[float]:
        embeddings = self.embedder.batch_encode_queries(
            [_instructed(QUERY_TO_TYPED_FACT_INSTRUCTION, question)]
        )
        if len(embeddings) != 1:
            raise ValueError("Typed fact query embedding returned != 1 vector")
        return embeddings[0]


@dataclass
class HippoRag2PriorRetriever(HippoRag2TypedRetriever):
    """Mischt vollstaendig gelaufene Ontologiepfade in den PPR-Restart.

    Die native HippoRAG-2-Verteilung und die Pfadverteilung werden jeweils
    separat normalisiert. Dadurch bezeichnet `prior_restart_weight` einen
    stabilen Massenanteil und haengt nicht von der Zahl dichter Passage-Seeds
    oder gefundener Pfade ab. Ein leerer Pfad oder Gewicht null delegiert
    semantisch an den nativen Seedpfad.
    """

    typed_graph_reader: TypedGraphReader | None = None
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    prior_restart_weight: float = 0.1
    prior_path_beam_width: int = 20

    def __post_init__(self) -> None:
        if not 0.0 <= self.prior_restart_weight <= 1.0:
            raise ValueError("prior_restart_weight must be between 0 and 1")
        if self.prior_path_beam_width < 1:
            raise ValueError("prior_path_beam_width must be at least 1")

    def retrieve_with_prior(
        self,
        question: str,
        prior_prediction: OntologyPathPrior,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
        prior_restart_weight: float | None = None,
    ) -> HippoRag2PriorRetrieval:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if top_k_entities < 1 or top_k_chunks < 1:
            raise ValueError("top_k_entities and top_k_chunks must be at least 1")
        requested_weight = (
            self.prior_restart_weight
            if prior_restart_weight is None
            else prior_restart_weight
        )
        if not 0.0 <= requested_weight <= 1.0:
            raise ValueError("prior_restart_weight must be between 0 and 1")

        settings = self.settings_for(overrides)
        fact_embedding, passage_embedding = self._encode_query_embeddings(
            question, settings
        )
        triples = self._match_triples(
            question,
            fact_embedding,
            enable_triple_filter,
            settings.linking_top_k,
        )
        passage_hits = self.storage.search_chunks_by_vector(
            passage_embedding, settings.top_k_seed_passages
        )
        expansion = self._expand_prior(prior_prediction)
        prior_weights, fallback_reason = self._prior_distribution(
            prior_prediction, expansion
        )
        if prior_weights and requested_weight == 0.0:
            fallback_reason = "prior_restart_weight_zero"
        prior_is_active = bool(prior_weights) and requested_weight > 0.0
        kept_triples = [triple for triple in triples if triple.kept]
        if not kept_triples and not prior_is_active:
            dense = self._dense_passage_only(
                question,
                triples,
                passage_hits,
                top_k_chunks,
                max_context_characters,
                enable_rerank,
                settings,
            )
            return self._with_prior(
                dense,
                self._diagnostics(
                    prior_prediction,
                    expansion,
                    requested_weight,
                    fallback_reason or "no_native_facts_or_active_prior",
                ),
            )

        base_seeds = self._build_seed_nodes(
            kept_triples, passage_hits, settings
        )
        ppr_graph = get_ppr_graph(self.graph_reader, self.passage_edge_weight)
        valid_node_ids = set(
            ppr_graph.matrix(settings.relation_edge_weight_mode).index_by_node
        )
        entity_names = self._entity_names(prior_weights)
        seeds, effective_mass, overlap, active_prior_ids = _mix_seed_nodes(
            base_seeds,
            prior_weights,
            requested_weight,
            valid_node_ids,
            entity_names,
        )
        if prior_is_active and not active_prior_ids:
            fallback_reason = "prior_nodes_missing_from_ppr_graph"
            if not kept_triples:
                dense = self._dense_passage_only(
                    question,
                    triples,
                    passage_hits,
                    top_k_chunks,
                    max_context_characters,
                    enable_rerank,
                    settings,
                )
                return self._with_prior(
                    dense,
                    self._diagnostics(
                        prior_prediction,
                        expansion,
                        requested_weight,
                        fallback_reason,
                    ),
                )
        if not seeds:
            native = HippoRag2Retrieval(
                question=question,
                triples=triples,
                message="No triples or passages could be linked to the graph",
            )
            return self._with_prior(
                native,
                self._diagnostics(
                    prior_prediction,
                    expansion,
                    requested_weight,
                    fallback_reason or "no_seed_nodes_in_ppr_graph",
                ),
            )

        ppr_scores, passage_node_ids = self._run_personalized_page_rank(
            seeds, settings
        )
        if not ppr_scores:
            dense = self._dense_passage_only(
                question,
                triples,
                passage_hits,
                top_k_chunks,
                max_context_characters,
                enable_rerank,
                settings,
            )
            return self._with_prior(
                dense,
                self._diagnostics(
                    prior_prediction,
                    expansion,
                    requested_weight,
                    fallback_reason or "personalized_page_rank_empty",
                ),
            )

        chunks = self._select_chunks(
            question,
            ppr_scores,
            passage_node_ids,
            top_k_chunks,
            enable_rerank,
        )
        entities = self._rank_entities(ppr_scores, top_k_entities)
        relations, context = self._build_context(
            triples, entities, chunks, max_context_characters, settings
        )
        diagnostics = self._diagnostics(
            prior_prediction,
            expansion,
            requested_weight,
            fallback_reason,
            effective_mass,
            overlap,
            active_prior_ids,
            entities,
        )
        return HippoRag2PriorRetrieval(
            question=question,
            triples=triples,
            seed_nodes=seeds,
            entities=entities,
            relations=relations,
            chunks=chunks,
            context=context,
            prior=diagnostics,
        )

    def _expand_prior(
        self, prior: OntologyPathPrior
    ) -> _PriorExpansionResult:
        proposed = len(prior.anchors)
        if self.typed_graph_reader is None:
            return _PriorExpansionResult(
                proposed_anchor_count=proposed,
                expansion_error="no typed graph reader",
                fallback_reason="prior_expansion_unavailable",
            )
        if not prior.anchors:
            return _PriorExpansionResult(
                proposed_anchor_count=0,
                fallback_reason="no_prior_anchors",
            )
        try:
            entity_types = self.typed_graph_reader.get_entity_types()
            anchors, dropped_name, dropped_type = self._ground_anchors(
                prior, entity_types
            )
            if not prior.steps:
                return _PriorExpansionResult(
                    anchors=tuple(anchors),
                    proposed_anchor_count=proposed,
                    anchors_dropped_unknown_name=dropped_name,
                    anchors_dropped_type_mismatch=dropped_type,
                    fallback_reason="no_prior_steps",
                )
            walk = _PriorWalkStats()
            paths = self._find_paths(
                prior,
                self.typed_graph_reader.get_typed_adjacency(),
                entity_types,
                anchors,
                walk,
            )
            return _PriorExpansionResult(
                anchors=tuple(anchors),
                completed_paths=tuple(paths),
                proposed_anchor_count=proposed,
                anchors_dropped_unknown_name=dropped_name,
                anchors_dropped_type_mismatch=dropped_type,
                fallback_reason=None if paths else "no_complete_prior_paths",
                walk=walk,
            )
        except Exception as error:
            logger.warning(
                "Typed HippoRAG2 prior expansion failed; keeping native seeds: %s",
                error,
            )
            return _PriorExpansionResult(
                proposed_anchor_count=proposed,
                expansion_error=f"{type(error).__name__}: {error}",
                fallback_reason="prior_expansion_failed",
            )

    def _ground_anchors(
        self,
        prior: OntologyPathPrior,
        entity_types: dict[str, list[str]],
    ) -> tuple[list[_GroundedPriorAnchor], int, int]:
        grounded: list[_GroundedPriorAnchor] = []
        seen_ids: set[str] = set()
        dropped_name = 0
        dropped_type = 0
        for anchor in prior.anchors:
            entity = self.storage.find_entity_by_name(anchor.name)
            if entity is None:
                dropped_name += 1
                continue
            if not self._matches_type(
                entity.id,
                anchor.entity_type,
                entity_types,
                entity.entity_type,
            ):
                dropped_type += 1
                continue
            if entity.id in seen_ids:
                continue
            seen_ids.add(entity.id)
            grounded.append(
                _GroundedPriorAnchor(
                    requested_name=anchor.name,
                    requested_type=anchor.entity_type,
                    entity=entity,
                )
            )
        return grounded, dropped_name, dropped_type

    def _find_paths(
        self,
        prior: OntologyPathPrior,
        adjacency: dict[str, list[TypedGraphEdge]],
        entity_types: dict[str, list[str]],
        anchors: list[_GroundedPriorAnchor],
        stats: _PriorWalkStats,
    ) -> list[_PriorPathCandidate]:
        incoming: dict[str, list[TypedGraphEdge]] = {}
        for edges in adjacency.values():
            for edge in edges:
                incoming.setdefault(edge.target_entity_id, []).append(edge)

        completed: dict[tuple[str, ...], _PriorPathCandidate] = {}
        for anchor in anchors:
            frontier = [
                _PriorPathCandidate(
                    entity_ids=(anchor.entity.id,), edges=(), confidence=1.0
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
                        if edge.predicate.casefold() != step.predicate.casefold():
                            stats.rejected_predicate += 1
                            continue
                        if next_id in candidate.entity_ids:
                            stats.rejected_cycle += 1
                            continue
                        if not self._matches_type(
                            next_id, step.target_type, entity_types
                        ):
                            stats.rejected_target_type += 1
                            continue
                        status_weight = PRIOR_EDGE_STATUS_WEIGHTS.get(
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
                    key=lambda item: (
                        -item.confidence,
                        item.entity_ids,
                        tuple(edge.relation_id for edge in item.edges),
                    ),
                )
                stats.dropped_by_beam += max(
                    0, len(ordered) - self.prior_path_beam_width
                )
                frontier = ordered[: self.prior_path_beam_width]
                if not frontier:
                    break
                stats.deepest_step_reached = max(
                    stats.deepest_step_reached, depth
                )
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
            key=lambda item: (
                -item.confidence,
                item.entity_ids,
                tuple(edge.relation_id for edge in item.edges),
            ),
        )

    def _count_flipped_matches(
        self,
        opposite_edges: list[TypedGraphEdge],
        candidate: _PriorPathCandidate,
        step,
        entity_types: dict[str, list[str]],
    ) -> int:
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
                and self._matches_type(
                    other_id, step.target_type, entity_types
                )
            ):
                matches += 1
        return matches

    def _matches_type(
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
            actual in self.ontology.classes
            and self.ontology.is_a(actual, expected_type)
            for actual in actual_types
        )

    def _prior_distribution(
        self,
        prior: OntologyPathPrior,
        expansion: _PriorExpansionResult,
    ) -> tuple[dict[str, float], str | None]:
        paths = list(expansion.completed_paths)
        if not paths:
            return {}, expansion.fallback_reason or "no_complete_prior_paths"
        paths_by_anchor: dict[str, list[_PriorPathCandidate]] = {}
        for path in paths:
            paths_by_anchor.setdefault(path.entity_ids[0], []).append(path)
        grounded_ids = {anchor.entity.id for anchor in expansion.anchors}
        if prior.question_type == COMPARISON and (
            len(prior.anchors) < 2
            or len(grounded_ids) != len(prior.anchors)
            or not grounded_ids.issubset(paths_by_anchor)
        ):
            return {}, "incomplete_comparison_paths"

        anchor_distributions: list[dict[str, float]] = []
        for anchor_id in sorted(paths_by_anchor):
            anchor_paths = paths_by_anchor[anchor_id]
            total_confidence = sum(path.confidence for path in anchor_paths)
            if total_confidence <= 0.0:
                continue
            distribution: dict[str, float] = {}
            for path in anchor_paths:
                reached = path.entity_ids[1:]
                if not reached:
                    continue
                path_share = path.confidence / total_confidence
                node_share = path_share / len(reached)
                for entity_id in reached:
                    distribution[entity_id] = (
                        distribution.get(entity_id, 0.0) + node_share
                    )
            if distribution:
                anchor_distributions.append(_normalized(distribution))
        if not anchor_distributions:
            return {}, "no_prior_target_entities"

        combined: dict[str, float] = {}
        anchor_share = 1.0 / len(anchor_distributions)
        for distribution in anchor_distributions:
            for entity_id, weight in distribution.items():
                combined[entity_id] = (
                    combined.get(entity_id, 0.0) + anchor_share * weight
                )
        return _normalized(combined), None

    def _entity_names(self, weights: dict[str, float]) -> dict[str, str]:
        if not weights:
            return {}
        try:
            return {
                entity.id: entity.name
                for entity in self.storage.get_entities(weights.keys())
            }
        except Exception as error:
            logger.warning("Could not load prior entity names: %s", error)
            return {}

    def _diagnostics(
        self,
        prior: OntologyPathPrior,
        expansion: _PriorExpansionResult,
        requested_weight: float,
        fallback_reason: str | None,
        effective_mass: float = 0.0,
        overlap: int = 0,
        active_prior_ids: set[str] | None = None,
        ranked_entities: list[HippoRag2RankedEntity] | None = None,
    ) -> HippoRag2PriorDiagnostics:
        active_ids = active_prior_ids or set()
        ranked_ids = {
            entity.entity_id for entity in (ranked_entities or [])
        }
        path_entity_ids = {
            entity_id
            for path in expansion.completed_paths
            for entity_id in path.entity_ids
        }
        names = self._entity_names(
            {entity_id: 1.0 for entity_id in path_entity_ids}
        )
        return HippoRag2PriorDiagnostics(
            question_type=prior.question_type,
            requested_restart_weight=requested_weight,
            effective_restart_mass=effective_mass,
            anchors=[
                HippoRag2PriorAnchor(
                    requested_name=anchor.requested_name,
                    requested_type=anchor.requested_type,
                    entity_id=anchor.entity.id,
                    entity_name=anchor.entity.name,
                    entity_type=anchor.entity.entity_type,
                )
                for anchor in expansion.anchors
            ],
            steps=[
                HippoRag2PriorStep(
                    predicate=step.predicate,
                    direction=step.direction,
                    target_type=step.target_type,
                )
                for step in prior.steps
            ],
            paths=[
                HippoRag2PriorPath(
                    entity_ids=list(path.entity_ids),
                    entity_names=[
                        names.get(entity_id, entity_id)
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
            proposed_anchor_count=expansion.proposed_anchor_count,
            anchors_dropped_unknown_name=(
                expansion.anchors_dropped_unknown_name
            ),
            anchors_dropped_type_mismatch=(
                expansion.anchors_dropped_type_mismatch
            ),
            completed_path_count=len(expansion.completed_paths),
            prior_seed_count=len(active_ids),
            prior_seed_node_ids=sorted(active_ids),
            native_prior_seed_overlap_count=overlap,
            prior_entities_in_ranked_count=len(active_ids & ranked_ids),
            deepest_step_reached=expansion.walk.deepest_step_reached,
            rejected_predicate=expansion.walk.rejected_predicate,
            rejected_target_type=expansion.walk.rejected_target_type,
            rejected_cycle=expansion.walk.rejected_cycle,
            dropped_by_beam=expansion.walk.dropped_by_beam,
            reachable_if_flipped=expansion.walk.reachable_if_flipped,
            expansion_error=expansion.expansion_error,
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _with_prior(
        result: HippoRag2Retrieval,
        diagnostics: HippoRag2PriorDiagnostics,
    ) -> HippoRag2PriorRetrieval:
        return HippoRag2PriorRetrieval(
            **result.model_dump(), prior=diagnostics
        )


def _merged_by_max(
    plain: list[HippoRag2Triple], typed: list[HippoRag2Triple]
) -> list[HippoRag2Triple]:
    best: dict[str, HippoRag2Triple] = {}
    for triple in [*plain, *typed]:
        previous = best.get(triple.relation_id)
        if previous is None or triple.similarity > previous.similarity:
            best[triple.relation_id] = triple
    result = list(best.values())
    result.sort(key=lambda item: (-item.similarity, item.relation_id))
    return result


def _normalized(weights: dict[str, float]) -> dict[str, float]:
    positive = {key: value for key, value in weights.items() if value > 0.0}
    total = sum(positive.values())
    if total <= 0.0:
        return {}
    return {key: value / total for key, value in positive.items()}


def _mix_seed_nodes(
    base_seeds: list[HippoRag2SeedNode],
    prior_weights: dict[str, float],
    prior_restart_weight: float,
    valid_node_ids: set[str],
    entity_names: dict[str, str],
) -> tuple[list[HippoRag2SeedNode], float, int, set[str]]:
    """Mischt zwei Verteilungen erst nach dem Graph-Membership-Filter."""
    if prior_restart_weight <= 0.0 or not prior_weights:
        return list(base_seeds), 0.0, 0, set()

    base_by_id: dict[str, HippoRag2SeedNode] = {}
    base_weights: dict[str, float] = {}
    base_order: list[str] = []
    for seed in base_seeds:
        if seed.node_id not in valid_node_ids or seed.reset_probability <= 0.0:
            continue
        if seed.node_id not in base_by_id:
            base_by_id[seed.node_id] = seed
            base_order.append(seed.node_id)
        base_weights[seed.node_id] = (
            base_weights.get(seed.node_id, 0.0) + seed.reset_probability
        )
    prior = _normalized(
        {
            node_id: weight
            for node_id, weight in prior_weights.items()
            if node_id in valid_node_ids
        }
    )
    if not prior:
        return list(base_seeds), 0.0, 0, set()

    base = _normalized(base_weights)
    effective_mass = prior_restart_weight if base else 1.0
    native_mass = 1.0 - effective_mass if base else 0.0
    mixed: dict[str, float] = {}
    for node_id, weight in base.items():
        mixed[node_id] = mixed.get(node_id, 0.0) + native_mass * weight
    for node_id, weight in prior.items():
        mixed[node_id] = mixed.get(node_id, 0.0) + effective_mass * weight

    ordered_ids = [
        node_id for node_id in base_order if mixed.get(node_id, 0.0) > 0.0
    ]
    ordered_ids.extend(sorted(set(prior) - set(ordered_ids)))
    seeds: list[HippoRag2SeedNode] = []
    for node_id in ordered_ids:
        base_seed = base_by_id.get(node_id)
        seeds.append(
            HippoRag2SeedNode(
                node_id=node_id,
                node_type=base_seed.node_type if base_seed else "phrase",
                name=(
                    base_seed.name
                    if base_seed
                    else entity_names.get(node_id, node_id)
                ),
                similarity=(
                    base_seed.similarity if base_seed else prior[node_id]
                ),
                reset_probability=mixed[node_id],
            )
        )
    overlap = len(set(base) & set(prior))
    return seeds, effective_mass, overlap, set(prior)


_TYPED_RETRIEVERS: dict[bool, HippoRag2TypedRetriever] = {}
_PRIOR_RETRIEVERS: dict[bool, HippoRag2PriorRetriever] = {}
_RETRIEVER_LOCK = threading.Lock()


def _base_fields(retriever: HippoRag2Retriever) -> dict[str, object]:
    return {
        name: getattr(retriever, name)
        for name in HippoRag2Retriever.__dataclass_fields__
    }


def get_indexing_typed_retriever(
    enable_typed_query: bool = True,
) -> HippoRag2TypedRetriever:
    cached = _TYPED_RETRIEVERS.get(enable_typed_query)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _TYPED_RETRIEVERS:
            base = get_hippo_rag_2_retriever()
            _TYPED_RETRIEVERS[enable_typed_query] = HippoRag2TypedRetriever(
                **_base_fields(base),
                enable_typed_query=enable_typed_query,
            )
    return _TYPED_RETRIEVERS[enable_typed_query]


def get_indexing_typed_prior_retriever(
    enable_typed_query: bool = True,
) -> HippoRag2PriorRetriever:
    cached = _PRIOR_RETRIEVERS.get(enable_typed_query)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _PRIOR_RETRIEVERS:
            base = get_hippo_rag_2_retriever()
            _PRIOR_RETRIEVERS[enable_typed_query] = HippoRag2PriorRetriever(
                **_base_fields(base),
                enable_typed_query=enable_typed_query,
                typed_graph_reader=get_typed_graph_reader(),
            )
    return _PRIOR_RETRIEVERS[enable_typed_query]


def clear_indexing_typed_hippo_retrievers() -> None:
    with _RETRIEVER_LOCK:
        _TYPED_RETRIEVERS.clear()
        _PRIOR_RETRIEVERS.clear()
