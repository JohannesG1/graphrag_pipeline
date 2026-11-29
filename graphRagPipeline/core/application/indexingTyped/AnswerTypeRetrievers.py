from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.models import HippoRag2Overrides
from lightRag.models import LightRagMode, LightRagRetrieval
from lightRag.retrieval import LightRagContextBlocks
from qasaRetrieval.retrieval import QasaRetriever, get_qasa_retriever
from llm import TokenUsageTotals

from .answer_type import (
    AnswerTypePredictor,
    PredictionRun,
    evaluate_answer_type_gate,
    filter_incompatible,
    get_answer_type_predictor,
    incompatible_entity_ids,
    primary_types,
    promote_compatible,
    run_answer_type_prediction,
)
from .graph_reader import TypedGraphReader, get_typed_graph_reader
from .HippoRag2TypedRetriever import (
    HippoRag2TypedRetriever,
    get_indexing_typed_retriever,
)
from .LightRagTypedRetriever import (
    LightRagTypedRetriever,
    get_indexing_typed_light_rag_retriever,
)
from .models import (
    AnswerTypeDiagnostics,
    AnswerTypeHint,
    AnswerTypeSelectionSettings,
    HippoRag2AnswerTypeRetrieval,
    LightRagAnswerTypeRetrieval,
    QasaAnswerTypeRetrieval,
)


logger = logging.getLogger(__name__)


@dataclass
class LightRagAnswerTypeRetriever:
    base: LightRagTypedRetriever
    predictor: AnswerTypePredictor
    typed_graph_reader: TypedGraphReader
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    def retrieve(
        self,
        question: str,
        mode: LightRagMode = "hybrid",
        top_k: int = 40,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        use_specificity_weighting: bool | None = None,
        answer_type_settings: AnswerTypeSelectionSettings | None = None,
        min_vector_score: float | None = None,
    ) -> LightRagAnswerTypeRetrieval:
        settings = answer_type_settings or AnswerTypeSelectionSettings()
        prediction = _predict(self.predictor, question, settings)
        base = self.base.retrieve(
            question=question,
            mode=mode,
            top_k=top_k,
            top_k_chunks=top_k_chunks,
            max_context_characters=max_context_characters,
            enable_rerank=enable_rerank,
            use_specificity_weighting=use_specificity_weighting,
            min_vector_score=min_vector_score,
        )
        return self.apply_to_retrieval(
            base, prediction, settings, max_context_characters
        )

    def apply_to_retrieval(
        self,
        base: LightRagRetrieval,
        prediction: PredictionRun,
        settings: AnswerTypeSelectionSettings,
        max_context_characters: int,
        context_blocks: LightRagContextBlocks = "expanded",
    ) -> LightRagAnswerTypeRetrieval:
        """Reorder and annotate graph context after the final chunk selection."""
        endpoints = {
            item.relation.id: (
                item.relation.source_entity_id,
                item.relation.target_entity_id,
            )
            for item in base.relations
        }
        candidate_ids = [item.entity.id for item in base.entities]
        candidate_ids.extend(
            entity_id for pair in endpoints.values() for entity_id in pair
        )
        diagnostics, compatible, types_by_id = self._gate(
            prediction.hint, candidate_ids, settings
        )
        diagnostics = _with_prediction(diagnostics, prediction)
        entities = list(base.entities)
        relations = list(base.relations)
        if diagnostics.gate_admitted and settings.enable_filtering:
            invalid_pairs, warnings = _read_invalid_pairs(
                self.typed_graph_reader
            )
            incompatible = incompatible_entity_ids(
                candidate_ids,
                types_by_id,
                prediction.hint.target_type,
                self.ontology,
            )
            anchors = _head_ids(
                entities,
                lambda item: item.entity.id,
                settings.protected_head_fraction,
            )
            corridor_nodes, corridor_pairs = _bridge_corridor(
                endpoints.values(),
                anchors,
                compatible,
                settings.filter_bridge_hops,
            )
            entities, filtered_entities, entity_reasons = filter_incompatible(
                entities,
                lambda item: _entity_filter_reason(
                    item.entity.id, incompatible, corridor_nodes
                ),
                lambda item: item.entity.id,
                settings,
            )
            relations, filtered_relations, relation_reasons = (
                filter_incompatible(
                    relations,
                    lambda item: _relation_filter_reason(
                        endpoints.get(item.relation.id),
                        incompatible,
                        invalid_pairs,
                        corridor_pairs,
                    ),
                    lambda item: item.relation.id,
                    settings,
                )
            )
            diagnostics = _with_filter_diagnostics(
                diagnostics,
                filtered_entities,
                filtered_relations,
                [],
                entity_reasons,
                relation_reasons,
                warnings=warnings,
            )
        if diagnostics.gate_admitted and settings.enable_selection:
            entities, promoted_entities = promote_compatible(
                entities,
                lambda item: item.entity.id in compatible,
                lambda item: item.entity.id,
                settings,
            )
            relations, promoted_relations = promote_compatible(
                relations,
                lambda item: _relation_is_compatible(
                    endpoints.get(item.relation.id), compatible
                ),
                lambda item: item.relation.id,
                settings,
            )
            diagnostics = diagnostics.model_copy(
                update={
                    "selection_applied": bool(
                        promoted_entities or promoted_relations
                    ),
                    "promoted_entity_ids": promoted_entities,
                    "promoted_relation_ids": promoted_relations,
                }
            )
        visible_ids = [item.entity.id for item in entities]
        visible_ids.extend(
            entity_id
            for item in relations
            for entity_id in endpoints.get(item.relation.id, ())
        )
        rendered_types = primary_types(visible_ids, types_by_id, self.ontology)
        render_types = (
            diagnostics.gate_admitted
            and settings.render_types
            and bool(rendered_types)
            and context_blocks != "none"
        )
        context = base.context
        if diagnostics.selection_applied or diagnostics.filter_applied or render_types:
            context = _render_light_rag_context(
                entities,
                relations,
                base.chunks,
                max_context_characters,
                rendered_types if render_types else {},
                context_blocks,
            )
        diagnostics = diagnostics.model_copy(
            update={
                "types_rendered": render_types,
                "rendered_primary_types": (
                    rendered_types if render_types else {}
                ),
                "context_changed": context != base.context,
            }
        )
        values = base.model_dump()
        values.update(
            entities=entities,
            relations=relations,
            context=context,
            answer_type=diagnostics,
        )
        return LightRagAnswerTypeRetrieval(**values)

    def _gate(self, hint, candidate_ids, settings):
        return _read_and_gate(
            self.typed_graph_reader,
            hint,
            candidate_ids,
            settings,
            self.ontology,
        )


@dataclass
class HippoRag2AnswerTypeRetriever:
    base: HippoRag2TypedRetriever
    predictor: AnswerTypePredictor
    typed_graph_reader: TypedGraphReader
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
        answer_type_settings: AnswerTypeSelectionSettings | None = None,
    ) -> HippoRag2AnswerTypeRetrieval:
        settings = answer_type_settings or AnswerTypeSelectionSettings()
        prediction = _predict(self.predictor, question, settings)
        base = self.base.retrieve(
            question=question,
            top_k_entities=top_k_entities,
            top_k_chunks=top_k_chunks,
            max_context_characters=max_context_characters,
            enable_rerank=enable_rerank,
            enable_triple_filter=enable_triple_filter,
            overrides=overrides,
        )
        endpoints = {
            item.relation_id: (item.source_entity_id, item.target_entity_id)
            for item in base.triples
        }
        endpoints.update(
            _load_relation_endpoints(
                self.base.storage,
                [
                    item.relation_id
                    for item in base.relations
                    if item.relation_id not in endpoints
                ],
            )
        )
        candidate_ids = [item.entity_id for item in base.entities]
        candidate_ids.extend(
            entity_id for pair in endpoints.values() for entity_id in pair
        )
        diagnostics, compatible, types_by_id = _read_and_gate(
            self.typed_graph_reader,
            prediction.hint,
            candidate_ids,
            settings,
            self.ontology,
        )
        diagnostics = _with_prediction(diagnostics, prediction)
        entities = list(base.entities)
        relations = list(base.relations)
        if diagnostics.gate_admitted and settings.enable_filtering:
            invalid_pairs, warnings = _read_invalid_pairs(
                self.typed_graph_reader
            )
            incompatible = incompatible_entity_ids(
                candidate_ids,
                types_by_id,
                prediction.hint.target_type,
                self.ontology,
            )
            matched_relation_ids = {
                item.relation_id
                for item in relations
                if item.origin == "matched"
            }
            matched_nodes = {
                entity_id
                for relation_id in matched_relation_ids
                for entity_id in endpoints.get(relation_id, ())
            }
            anchors = {
                item.node_id
                for item in base.seed_nodes
                if item.node_type == "phrase"
            }
            anchors.update(matched_nodes)
            if not anchors:
                anchors.update(
                    _head_ids(
                        entities,
                        lambda item: item.entity_id,
                        settings.protected_head_fraction,
                    )
                )
            corridor_nodes, corridor_pairs = _bridge_corridor(
                endpoints.values(),
                anchors,
                compatible,
                settings.filter_bridge_hops,
            )
            corridor_nodes.update(matched_nodes)
            entities, filtered_entities, entity_reasons = filter_incompatible(
                entities,
                lambda item: _entity_filter_reason(
                    item.entity_id, incompatible, corridor_nodes
                ),
                lambda item: item.entity_id,
                settings,
            )
            relations, filtered_relations, relation_reasons = (
                filter_incompatible(
                    relations,
                    lambda item: (
                        None
                        if item.origin == "matched"
                        else _relation_filter_reason(
                            endpoints.get(item.relation_id),
                            incompatible,
                            invalid_pairs,
                            corridor_pairs,
                        )
                    ),
                    lambda item: item.relation_id,
                    settings,
                    protected_ids=matched_relation_ids,
                )
            )
            diagnostics = _with_filter_diagnostics(
                diagnostics,
                filtered_entities,
                filtered_relations,
                [],
                entity_reasons,
                relation_reasons,
                warnings=warnings,
            )
        if diagnostics.gate_admitted and settings.enable_selection:
            entities, promoted_entities = promote_compatible(
                entities,
                lambda item: item.entity_id in compatible,
                lambda item: item.entity_id,
                settings,
            )
            relations, promoted_relations = _promote_hippo_2_relations(
                relations, endpoints, compatible, settings
            )
            diagnostics = diagnostics.model_copy(
                update={
                    "selection_applied": bool(
                        promoted_entities or promoted_relations
                    ),
                    "promoted_entity_ids": promoted_entities,
                    "promoted_relation_ids": promoted_relations,
                }
            )
        visible_ids = [item.entity_id for item in entities]
        visible_ids.extend(
            entity_id
            for item in relations
            for entity_id in endpoints.get(item.relation_id, ())
        )
        rendered_types = primary_types(visible_ids, types_by_id, self.ontology)
        render_types = (
            diagnostics.gate_admitted
            and settings.render_types
            and bool(rendered_types)
        )
        context = base.context
        if diagnostics.selection_applied or diagnostics.filter_applied or render_types:
            context = _render_hippo_rag_2_context(
                entities,
                relations,
                base.chunks,
                max_context_characters,
                rendered_types if render_types else {},
                endpoints,
                with_entity_descriptions=(
                    self.base.settings_for(overrides).context_relations
                    != "none"
                ),
            )
        diagnostics = diagnostics.model_copy(
            update={
                "types_rendered": render_types,
                "rendered_primary_types": (
                    rendered_types if render_types else {}
                ),
                "context_changed": context != base.context,
            }
        )
        values = base.model_dump()
        values.update(
            entities=entities,
            relations=relations,
            context=context,
            answer_type=diagnostics,
        )
        return HippoRag2AnswerTypeRetrieval(**values)


@dataclass
class QasaAnswerTypeRetriever:
    base: QasaRetriever
    predictor: AnswerTypePredictor
    typed_graph_reader: TypedGraphReader
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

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
        max_active_nodes: int | None = None,
        use_search_hints: bool | None = None,
        context_relations: str | None = None,
        context_relation_limit: int | None = None,
        answer_type_settings: AnswerTypeSelectionSettings | None = None,
    ) -> QasaAnswerTypeRetrieval:
        settings = answer_type_settings or AnswerTypeSelectionSettings()
        prediction = _predict(self.predictor, question, settings)
        base = self.base.retrieve(
            question=question,
            top_k_entities=top_k_entities,
            top_k_paths=top_k_paths,
            top_k_chunks=top_k_chunks,
            max_context_characters=max_context_characters,
            enable_rerank=enable_rerank,
            top_k_rerank_candidates=top_k_rerank_candidates,
            max_steps=max_steps,
            decay=decay,
            threshold=threshold,
            enable_gate=enable_gate,
            max_neighbours_per_node=max_neighbours_per_node,
            max_active_nodes=max_active_nodes,
            use_search_hints=use_search_hints,
            context_relations=context_relations,
            context_relation_limit=context_relation_limit,
        )
        endpoints = _path_relation_endpoints(base.paths)
        endpoints.update(
            _load_relation_endpoints(
                self.base.storage,
                [
                    item.relation_id
                    for item in base.relations
                    if item.relation_id not in endpoints
                ],
            )
        )
        candidate_ids = [item.entity.id for item in base.entities]
        candidate_ids.extend(
            entity_id for path in base.paths for entity_id in path.entity_ids
        )
        candidate_ids.extend(
            entity_id for pair in endpoints.values() for entity_id in pair
        )
        diagnostics, compatible, types_by_id = _read_and_gate(
            self.typed_graph_reader,
            prediction.hint,
            candidate_ids,
            settings,
            self.ontology,
        )
        diagnostics = _with_prediction(diagnostics, prediction)
        entities = list(base.entities)
        paths = list(base.paths)
        relations = list(base.relations)
        if diagnostics.gate_admitted and settings.enable_filtering:
            invalid_pairs, warnings = _read_invalid_pairs(
                self.typed_graph_reader
            )
            incompatible = incompatible_entity_ids(
                candidate_ids,
                types_by_id,
                prediction.hint.target_type,
                self.ontology,
            )
            anchors = {item.entity_id for item in base.seeds}
            if not anchors:
                anchors = {
                    path.entity_ids[0]
                    for path in paths
                    if path.entity_ids
                }
            corridor_nodes, corridor_pairs = _bridge_corridor(
                endpoints.values(),
                anchors,
                compatible,
                settings.filter_bridge_hops,
            )
            paths, filtered_paths, path_reasons = filter_incompatible(
                paths,
                lambda item: _path_filter_reason(
                    item, incompatible, invalid_pairs, corridor_pairs
                ),
                _path_id,
                settings,
            )
            path_nodes = {
                entity_id
                for path in paths
                for entity_id in path.entity_ids
            }
            path_relation_ids = {
                relation_id
                for path in paths
                for relation_id in path.relation_ids
            }
            protected_nodes = {
                *anchors,
                *corridor_nodes,
                *path_nodes,
            }
            entities, filtered_entities, entity_reasons = filter_incompatible(
                entities,
                lambda item: _entity_filter_reason(
                    item.entity.id, incompatible, protected_nodes
                ),
                lambda item: item.entity.id,
                settings,
            )
            relations, filtered_relations, relation_reasons = (
                filter_incompatible(
                    relations,
                    lambda item: _relation_filter_reason(
                        endpoints.get(item.relation_id),
                        incompatible,
                        invalid_pairs,
                        corridor_pairs,
                    ),
                    lambda item: item.relation_id,
                    settings,
                    protected_ids=path_relation_ids,
                )
            )
            diagnostics = _with_filter_diagnostics(
                diagnostics,
                filtered_entities,
                filtered_relations,
                filtered_paths,
                entity_reasons,
                relation_reasons,
                path_reasons,
                warnings=warnings,
            )
        if diagnostics.gate_admitted and settings.enable_selection:
            entities, promoted_entities = promote_compatible(
                entities,
                lambda item: item.entity.id in compatible,
                lambda item: item.entity.id,
                settings,
            )
            paths, promoted_paths = promote_compatible(
                paths,
                lambda item: bool(item.entity_ids)
                and item.entity_ids[-1] in compatible,
                _path_id,
                settings,
            )
            relations, promoted_relations = promote_compatible(
                relations,
                lambda item: _relation_is_compatible(
                    endpoints.get(item.relation_id), compatible
                ),
                lambda item: item.relation_id,
                settings,
            )
            diagnostics = diagnostics.model_copy(
                update={
                    "selection_applied": bool(
                        promoted_entities
                        or promoted_paths
                        or promoted_relations
                    ),
                    "promoted_entity_ids": promoted_entities,
                    "promoted_path_ids": promoted_paths,
                    "promoted_relation_ids": promoted_relations,
                }
            )
        visible_ids = [item.entity.id for item in entities]
        visible_ids.extend(
            entity_id for path in paths for entity_id in path.entity_ids
        )
        visible_ids.extend(
            entity_id
            for item in relations
            for entity_id in endpoints.get(item.relation_id, ())
        )
        rendered_types = primary_types(visible_ids, types_by_id, self.ontology)
        render_types = (
            diagnostics.gate_admitted
            and settings.render_types
            and bool(rendered_types)
        )
        context = base.context
        if diagnostics.selection_applied or diagnostics.filter_applied or render_types:
            context = _render_qasa_context(
                paths,
                entities,
                relations,
                base.chunks,
                max_context_characters,
                rendered_types if render_types else {},
                endpoints,
            )
        diagnostics = diagnostics.model_copy(
            update={
                "types_rendered": render_types,
                "rendered_primary_types": (
                    rendered_types if render_types else {}
                ),
                "context_changed": context != base.context,
            }
        )
        values = base.model_dump()
        values.update(
            entities=entities,
            paths=paths,
            relations=relations,
            context=context,
            answer_type=diagnostics,
        )
        return QasaAnswerTypeRetrieval(**values)


def _predict(predictor, question, settings):
    if not settings.enabled:
        return PredictionRun(
            hint=AnswerTypeHint(), latency_ms=0.0, tokens=TokenUsageTotals()
        )
    return run_answer_type_prediction(predictor, question)


def _read_and_gate(reader, hint, candidate_ids, settings, ontology):
    if not settings.enabled:
        diagnostics, compatible = evaluate_answer_type_gate(
            hint, candidate_ids, {}, settings, ontology
        )
        return diagnostics, compatible, {}
    started_at = time.monotonic()
    try:
        types_by_id = reader.get_entity_types()
    except Exception as error:
        logger.warning("Typed entity lookup failed; using baseline: %s", error)
        diagnostics = AnswerTypeDiagnostics(
            prediction=hint,
            settings=settings,
            fallback_reason="type_lookup_error",
            candidate_count=len(set(candidate_ids)),
            type_lookup_latency_ms=(time.monotonic() - started_at) * 1000.0,
        )
        return diagnostics, set(), {}
    diagnostics, compatible = evaluate_answer_type_gate(
        hint, candidate_ids, types_by_id, settings, ontology
    )
    diagnostics = diagnostics.model_copy(
        update={
            "type_lookup_latency_ms": (
                time.monotonic() - started_at
            ) * 1000.0
        }
    )
    return diagnostics, compatible, types_by_id


def _with_prediction(diagnostics, prediction):
    return diagnostics.model_copy(
        update={
            "prediction": prediction.hint,
            "prediction_latency_ms": prediction.latency_ms,
            "prediction_tokens": prediction.tokens,
        }
    )


def _relation_is_compatible(endpoints, compatible):
    return bool(endpoints and compatible.intersection(endpoints))


def _read_invalid_pairs(reader):
    try:
        adjacency = reader.get_typed_adjacency()
    except Exception as error:
        logger.warning(
            "Typed adjacency lookup failed; using type-only filtering: %s",
            error,
        )
        return set(), ["typed_adjacency_lookup_error"]
    statuses: dict[tuple[str, str], list[str]] = {}
    for edges in adjacency.values():
        for edge in edges:
            pair = _pair_key(
                (edge.source_entity_id, edge.target_entity_id)
            )
            if pair:
                statuses.setdefault(pair, []).append(
                    edge.validation_status.casefold()
                )
    invalid = {
        pair
        for pair, values in statuses.items()
        if values
        and all(value == "domain_range_violation" for value in values)
    }
    return invalid, []


def _head_ids(items, item_id, fraction):
    count = min(len(items), math.ceil(len(items) * fraction))
    return {item_id(item) for item in items[:count]}


def _bridge_corridor(endpoints, anchors, targets, max_hops):
    graph: dict[str, set[str]] = {}
    pairs: set[tuple[str, str]] = set()
    for endpoints_pair in endpoints:
        pair = _pair_key(endpoints_pair)
        if not pair:
            continue
        source, target = pair
        graph.setdefault(source, set()).add(target)
        graph.setdefault(target, set()).add(source)
        pairs.add(pair)
    anchor_set = {item for item in anchors if item}
    target_set = {item for item in targets if item}
    protected_nodes = {*anchor_set, *target_set}
    if max_hops < 1 or not anchor_set or not target_set:
        return protected_nodes, set()
    from_anchors = _graph_distances(graph, anchor_set, max_hops)
    from_targets = _graph_distances(graph, target_set, max_hops)
    corridor_nodes = {
        node
        for node in graph
        if from_anchors.get(node, max_hops + 1)
        + from_targets.get(node, max_hops + 1)
        <= max_hops
    }
    corridor_pairs = {
        pair
        for pair in pairs
        if min(
            from_anchors.get(pair[0], max_hops + 1)
            + 1
            + from_targets.get(pair[1], max_hops + 1),
            from_anchors.get(pair[1], max_hops + 1)
            + 1
            + from_targets.get(pair[0], max_hops + 1),
        )
        <= max_hops
    }
    return protected_nodes | corridor_nodes, corridor_pairs


def _graph_distances(graph, starts, max_hops):
    distances = {item: 0 for item in starts}
    queue = deque(starts)
    while queue:
        current = queue.popleft()
        distance = distances[current]
        if distance >= max_hops:
            continue
        for neighbor in graph.get(current, ()):
            if neighbor in distances:
                continue
            distances[neighbor] = distance + 1
            queue.append(neighbor)
    return distances


def _pair_key(endpoints):
    if not endpoints or len(endpoints) != 2 or not all(endpoints):
        return None
    return tuple(sorted(endpoints))


def _entity_filter_reason(entity_id, incompatible, protected_nodes):
    if entity_id in incompatible and entity_id not in protected_nodes:
        return "answer_type_incompatible"
    return None


def _relation_filter_reason(
    endpoints,
    incompatible,
    invalid_pairs,
    corridor_pairs,
):
    pair = _pair_key(endpoints)
    if not pair or pair in corridor_pairs:
        return None
    if pair in invalid_pairs:
        return "domain_range_violation"
    if all(entity_id in incompatible for entity_id in pair):
        return "answer_type_incompatible_branch"
    return None


def _path_filter_reason(path, incompatible, invalid_pairs, corridor_pairs):
    pairs = [
        _pair_key((path.entity_ids[index], path.entity_ids[index + 1]))
        for index in range(max(0, len(path.entity_ids) - 1))
    ]
    if any(
        pair in invalid_pairs and pair not in corridor_pairs
        for pair in pairs
        if pair
    ):
        return "domain_range_violation"
    if path.entity_ids and path.entity_ids[-1] in incompatible:
        return "answer_type_incompatible_terminal"
    return None


def _with_filter_diagnostics(
    diagnostics,
    entity_ids,
    relation_ids,
    path_ids,
    *reason_groups,
    warnings=None,
):
    reasons: dict[str, int] = {}
    for group in reason_groups:
        for reason, count in group.items():
            reasons[reason] = reasons.get(reason, 0) + count
    return diagnostics.model_copy(
        update={
            "filter_applied": bool(entity_ids or relation_ids or path_ids),
            "filtered_entity_ids": entity_ids,
            "filtered_relation_ids": relation_ids,
            "filtered_path_ids": path_ids,
            "filter_reasons": reasons,
            "filter_warnings": list(warnings or []),
        }
    )


def _promote_hippo_2_relations(
    relations, endpoints, compatible, settings
):
    matched = [item for item in relations if item.origin == "matched"]
    expanded = [item for item in relations if item.origin != "matched"]
    ranked_matched, promoted_matched = promote_compatible(
        matched,
        lambda item: _relation_is_compatible(
            endpoints.get(item.relation_id), compatible
        ),
        lambda item: item.relation_id,
        settings,
    )
    ranked_expanded, promoted_expanded = promote_compatible(
        expanded,
        lambda item: _relation_is_compatible(
            endpoints.get(item.relation_id), compatible
        ),
        lambda item: item.relation_id,
        settings,
    )
    return (
        [*ranked_matched, *ranked_expanded],
        [*promoted_matched, *promoted_expanded],
    )


def _load_relation_endpoints(storage, relation_ids):
    unique_ids = list(dict.fromkeys(item for item in relation_ids if item))
    if not unique_ids:
        return {}
    try:
        relations = storage.get_relations(unique_ids)
    except Exception as error:
        logger.warning("Relation endpoint lookup failed: %s", error)
        return {}
    return {
        item.id: (item.source_entity_id, item.target_entity_id)
        for item in relations
    }


def _path_relation_endpoints(paths):
    endpoints = {}
    for path in paths:
        for index, relation_id in enumerate(path.relation_ids):
            if index + 1 < len(path.entity_ids):
                endpoints[relation_id] = (
                    path.entity_ids[index],
                    path.entity_ids[index + 1],
                )
    return endpoints


def _path_id(path):
    return "|".join([*path.entity_ids, *path.relation_ids])


def _typed_name(name, entity_id, primary):
    entity_type = primary.get(entity_id)
    return f"{name} [{entity_type}]" if entity_type else name


def _render_light_rag_context(
    entities, relations, chunks, max_characters, primary, context_blocks="expanded"
):
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    if context_blocks == "none":
        return "\n".join(sections)[:max(0, max_characters)]
    sections.append("-----Entities-----")
    sections.extend(
        f"{_typed_name(item.entity.name, item.entity.id, primary)} "
        f"(score={item.score:.4f}): {item.entity.description}"
        for item in entities
    )
    if context_blocks == "entities":
        return "\n".join(sections)[:max(0, max_characters)]
    sections.append("-----Relationships-----")
    sections.extend(
        f"{_typed_name(item.relation.source_name, item.relation.source_entity_id, primary)} "
        f"<-> {_typed_name(item.relation.target_name, item.relation.target_entity_id, primary)} "
        f"(score={item.score:.4f}; keywords={', '.join(item.relation.keywords)}): "
        f"{item.relation.description}"
        for item in relations
    )
    return "\n".join(sections)[:max(0, max_characters)]


def _render_hippo_rag_2_context(
    entities,
    relations,
    chunks,
    max_characters,
    primary,
    endpoints,
    with_entity_descriptions,
):
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.6f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    sections.append("-----Entities-----")
    sections.extend(
        f"{_typed_name(item.name, item.entity_id, primary)} "
        f"(ppr_score={item.ppr_score:.6f})"
        + (
            f": {item.description}"
            if with_entity_descriptions and item.description
            else ""
        )
        for item in entities
    )
    if relations:
        sections.append("-----Relationships-----")
        for item in relations:
            source_id, target_id = endpoints.get(item.relation_id, ("", ""))
            sections.append(
                f"{_typed_name(item.source_name, source_id, primary)} <-> "
                f"{_typed_name(item.target_name, target_id, primary)} "
                f"(score={item.score:.6f}; origin={item.origin}"
                + (
                    f"; keywords={', '.join(item.keywords)}"
                    if item.keywords
                    else ""
                )
                + f"): {item.description}"
            )
    return "\n".join(sections)[:max(0, max_characters)]


def _render_qasa_context(
    paths, entities, relations, chunks, max_characters, primary, endpoints
):
    sections = ["-----Sources-----"]
    sections.extend(
        f"[{item.chunk.document_name}#{item.chunk.position}; score={item.score:.4f}]\n"
        f"{item.chunk.text}"
        for item in chunks
    )
    sections.append("-----Activated Paths-----")
    sections.extend(
        f"{_render_qasa_path(item, primary)} "
        f"(activation={item.mean_activation:.4f})"
        for item in paths
    )
    sections.append("-----Activated Entities-----")
    sections.extend(
        f"{_typed_name(item.entity.name, item.entity.id, primary)} "
        f"(activation={item.activation:.4f}): {item.entity.description}"
        for item in entities
    )
    if relations:
        sections.append("-----Relationships-----")
        for item in relations:
            source_id, target_id = endpoints.get(item.relation_id, ("", ""))
            sections.append(
                f"{_typed_name(item.source_name, source_id, primary)} <-> "
                f"{_typed_name(item.target_name, target_id, primary)} "
                f"(activation={item.score:.4f}): {item.description}"
            )
    return "\n".join(sections)[:max(0, max_characters)]


def _render_qasa_path(path, primary):
    if not path.names:
        return ""
    result = [_typed_name(path.names[0], path.entity_ids[0], primary)]
    for index, (description, name) in enumerate(
        zip(path.edge_descriptions, path.names[1:])
    ):
        relation = description or "related"
        entity_id = path.entity_ids[index + 1]
        result.append(
            f" <-[{relation}]-> {_typed_name(name, entity_id, primary)}"
        )
    return "".join(result)


_LIGHT_RETRIEVERS: dict[bool, LightRagAnswerTypeRetriever] = {}
_HIPPO_2_RETRIEVERS: dict[bool, HippoRag2AnswerTypeRetriever] = {}
_QASA_RETRIEVER: QasaAnswerTypeRetriever | None = None
_RETRIEVER_LOCK = threading.Lock()


def get_answer_type_light_rag_retriever(
    enable_typed_query: bool = True,
) -> LightRagAnswerTypeRetriever:
    cached = _LIGHT_RETRIEVERS.get(enable_typed_query)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _LIGHT_RETRIEVERS:
            _LIGHT_RETRIEVERS[enable_typed_query] = LightRagAnswerTypeRetriever(
                base=get_indexing_typed_light_rag_retriever(enable_typed_query),
                predictor=get_answer_type_predictor(),
                typed_graph_reader=get_typed_graph_reader(),
            )
    return _LIGHT_RETRIEVERS[enable_typed_query]


def get_answer_type_hippo_rag_2_retriever(
    enable_typed_query: bool = True,
) -> HippoRag2AnswerTypeRetriever:
    cached = _HIPPO_2_RETRIEVERS.get(enable_typed_query)
    if cached is not None:
        return cached
    with _RETRIEVER_LOCK:
        if enable_typed_query not in _HIPPO_2_RETRIEVERS:
            _HIPPO_2_RETRIEVERS[enable_typed_query] = (
                HippoRag2AnswerTypeRetriever(
                    base=get_indexing_typed_retriever(enable_typed_query),
                    predictor=get_answer_type_predictor(),
                    typed_graph_reader=get_typed_graph_reader(),
                )
            )
    return _HIPPO_2_RETRIEVERS[enable_typed_query]


def get_answer_type_qasa_retriever() -> QasaAnswerTypeRetriever:
    global _QASA_RETRIEVER
    if _QASA_RETRIEVER is not None:
        return _QASA_RETRIEVER
    with _RETRIEVER_LOCK:
        if _QASA_RETRIEVER is None:
            _QASA_RETRIEVER = QasaAnswerTypeRetriever(
                base=get_qasa_retriever(),
                predictor=get_answer_type_predictor(),
                typed_graph_reader=get_typed_graph_reader(),
            )
    return _QASA_RETRIEVER


def clear_answer_type_retrievers() -> None:
    global _QASA_RETRIEVER
    with _RETRIEVER_LOCK:
        _LIGHT_RETRIEVERS.clear()
        _HIPPO_2_RETRIEVERS.clear()
        _QASA_RETRIEVER = None
