from __future__ import annotations

import dataclasses
import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from Indexing_onthologie.ontology import HardcodedOntology
from hippoRag2Ogr2Retrieval.models import OntologyPathPlan, OntologyQueryPlan
from hippoRag2Ogr2Retrieval.planner import (
    OntologyQueryPlanner,
    get_ontology_query_planner,
)
from hippoRag2Retrieval.models import (
    HippoRag2Retrieval,
    HippoRag2SeedNode,
    HippoRag2Triple,
)
from hippoRag2Retrieval.retrieval import (
    QUERY_TO_FACT_INSTRUCTION,
    HippoRag2Retriever,
    get_hippo_rag_2_retriever,
)
from ontologyRetrieval.config import get_retrieval_ontology

from .models import HippoRag2Ogr3Diagnostics, HippoRag2Ogr3Retrieval


@dataclass
class _RequestState:
    diagnostics: HippoRag2Ogr3Diagnostics
    native_triples: list[HippoRag2Triple] = field(default_factory=list)
    ontology_triples: list[HippoRag2Triple] = field(default_factory=list)


@dataclass(frozen=True)
class _TypedQuery:
    text: str
    predicates: frozenset[str]
    target_types: frozenset[str]


_REQUEST_STATE: ContextVar[_RequestState | None] = ContextVar(
    "hippo_rag_2_ogr_3_request_state", default=None
)


@dataclass
class HippoRag2Ogr3Retriever(HippoRag2Retriever):
    """HippoRAG2 with a bounded ontology-aware fact-seed rescue channel.

    The native fact query, dense passage seeds, graph and final PPR ranking are
    preserved. A query plan contributes controlled predicates and expected
    target classes to one or more additional fact queries. Only relations that
    actually carry one of those controlled predicates may add entity seeds,
    and entities already present in the native fact matches are excluded.

    The additional restart mass is normalized as a fixed fraction of the final
    restart vector. Unlike OGR1, the channel never reserves or injects final
    chunk positions; its signal has to survive the same graph walk and passage
    ranking as every native seed. Disabling the channel is therefore exactly
    the normal HippoRAG2 path.
    """

    query_planner: OntologyQueryPlanner | None = None
    ontology: HardcodedOntology = field(default_factory=get_retrieval_ontology)
    enable_ontology_channel: bool = True
    max_typed_queries: int = 4
    ontology_linking_top_k: int = 8
    max_ontology_seed_entities: int = 4
    max_ontology_seed_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.max_typed_queries < 1:
            raise ValueError("max_typed_queries must be at least 1")
        if self.ontology_linking_top_k < 1:
            raise ValueError("ontology_linking_top_k must be at least 1")
        if self.max_ontology_seed_entities < 1:
            raise ValueError("max_ontology_seed_entities must be at least 1")
        if not 0.0 <= self.max_ontology_seed_fraction < 1.0:
            raise ValueError("max_ontology_seed_fraction must be in [0, 1)")

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides=None,
    ) -> HippoRag2Ogr3Retrieval:
        diagnostics = HippoRag2Ogr3Diagnostics(
            enabled=self.enable_ontology_channel
            and self.query_planner is not None
        )
        token = _REQUEST_STATE.set(_RequestState(diagnostics=diagnostics))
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
        finally:
            _REQUEST_STATE.reset(token)
        return _with_diagnostics(base, diagnostics)

    def _match_triples(
        self,
        question: str,
        query_embedding: list[float],
        enable_triple_filter: bool,
        linking_top_k: int | None = None,
    ) -> list[HippoRag2Triple]:
        native = super()._match_triples(
            question,
            query_embedding,
            enable_triple_filter,
            linking_top_k,
        )
        state = _REQUEST_STATE.get()
        if state is None:
            return native
        state.native_triples = native
        diagnostics = state.diagnostics
        diagnostics.relation_ids_seen = len(native)
        diagnostics.native_relation_hits = len(native)
        if not diagnostics.enabled:
            return native
        if not native:
            _note(diagnostics, "no_native_triples")
            return native

        try:
            plan = self.query_planner.plan(question, native)  # type: ignore[union-attr]
            diagnostics.plan = plan
            typed_queries = _typed_queries(
                question,
                native,
                plan,
                self.ontology,
                self.max_typed_queries,
            )
            diagnostics.typed_queries = len(typed_queries)
            diagnostics.paths_evaluated = len(typed_queries)
            diagnostics.planned_predicates = sorted(
                {value for item in typed_queries for value in item.predicates}
            )
            diagnostics.planned_target_types = sorted(
                {value for item in typed_queries for value in item.target_types}
            )
            if not typed_queries:
                _note(diagnostics, "no_schema_plan")
                return native
            embeddings = self.embedder.batch_encode_queries(
                [item.text for item in typed_queries]
            )
            if len(embeddings) != len(typed_queries):
                raise ValueError("typed fact query embedding count mismatch")
            hits = self.storage.search_relation_triples(
                embeddings,
                self.ontology_linking_top_k,
                self.min_triple_score,
            )
            diagnostics.typed_relation_hits = len(hits)
            if not hits:
                _note(diagnostics, "no_typed_relation_hits")
                return native
            typed = self._typed_triples(hits, typed_queries, diagnostics)
        except Exception:
            _note(diagnostics, "typed_fact_query_failed")
            return native

        native_ids = {item.relation_id for item in native}
        diagnostics.typed_relation_overlap = sum(
            item.relation_id in native_ids for item in typed
        )
        novel = [item for item in typed if item.relation_id not in native_ids]
        diagnostics.typed_relation_novel = len(novel)
        diagnostics.ontology_novel_candidates = len(novel)
        if not novel:
            _note(diagnostics, "no_novel_typed_relations")
            return native
        state.ontology_triples = novel
        return [*native, *novel]

    def _typed_triples(
        self,
        hits,
        typed_queries: list[_TypedQuery],
        diagnostics: HippoRag2Ogr3Diagnostics,
    ) -> list[HippoRag2Triple]:
        scores = {item.id: item.score for item in hits}
        allowed_predicates = {
            value for item in typed_queries for value in item.predicates
        }
        triples: list[HippoRag2Triple] = []
        for relation in self.storage.get_relations(scores):
            relation_predicates = {
                resolved
                for keyword in relation.keywords
                if (
                    resolved := self.ontology.resolve_relation(
                        keyword, use_fallback=False
                    )
                )
                is not None
            }
            if not relation_predicates.intersection(allowed_predicates):
                diagnostics.rejected_predicate += 1
                continue
            triples.append(
                HippoRag2Triple(
                    relation_id=relation.id,
                    source_entity_id=relation.source_entity_id,
                    target_entity_id=relation.target_entity_id,
                    source_name=relation.source_name,
                    target_name=relation.target_name,
                    description=relation.description,
                    similarity=scores.get(relation.id, 0.0),
                )
            )
        triples.sort(key=lambda item: (-item.similarity, item.relation_id))
        return triples

    def _build_seed_nodes(
        self,
        triples: list[HippoRag2Triple],
        passage_hits,
        settings=None,
    ) -> list[HippoRag2SeedNode]:
        state = _REQUEST_STATE.get()
        if state is None or not state.diagnostics.enabled:
            return super()._build_seed_nodes(triples, passage_hits, settings)

        resolved_settings = settings or self.settings_for()
        native = super()._build_seed_nodes(
            state.native_triples,
            passage_hits,
            resolved_settings,
        )
        diagnostics = state.diagnostics
        native_mass = sum(item.reset_probability for item in native)
        diagnostics.native_seed_mass = native_mass
        if not state.ontology_triples:
            return native
        if native_mass <= 0.0 or self.max_ontology_seed_fraction <= 0.0:
            _note(diagnostics, "ontology_seed_mass_disabled")
            return native

        native_entity_ids = {
            value
            for item in state.native_triples
            for value in (item.source_entity_id, item.target_entity_id)
            if value
        }
        typed_settings = dataclasses.replace(
            resolved_settings,
            linking_top_k=(
                self.max_ontology_seed_entities + len(native_entity_ids)
            ),
        )
        candidates = super()._build_seed_nodes(
            state.ontology_triples,
            [],
            typed_settings,
        )
        candidates = [
            item
            for item in candidates
            if item.node_type == "phrase"
            and item.node_id not in native_entity_ids
        ]
        candidates.sort(
            key=lambda item: (-item.reset_probability, item.node_id)
        )
        candidates = candidates[: self.max_ontology_seed_entities]
        diagnostics.ontology_seed_candidates = len(candidates)
        raw_mass = sum(item.reset_probability for item in candidates)
        if raw_mass <= 0.0:
            _note(diagnostics, "no_novel_seed_entities")
            return native

        target_mass = (
            native_mass
            * self.max_ontology_seed_fraction
            / (1.0 - self.max_ontology_seed_fraction)
        )
        scale = target_mass / raw_mass
        ontology_seeds = [
            item.model_copy(
                update={"reset_probability": item.reset_probability * scale}
            )
            for item in candidates
        ]
        diagnostics.ontology_seed_nodes = len(ontology_seeds)
        diagnostics.ontology_candidates_appended = len(ontology_seeds)
        diagnostics.ontology_seed_mass = target_mass
        diagnostics.ontology_seed_mass_fraction = target_mass / (
            native_mass + target_mass
        )
        return [*native, *ontology_seeds]


def _typed_queries(
    question: str,
    triples: list[HippoRag2Triple],
    plan: OntologyQueryPlan,
    ontology: HardcodedOntology,
    limit: int,
) -> list[_TypedQuery]:
    names = {
        entity_id: name
        for item in triples
        for entity_id, name in (
            (item.source_entity_id, item.source_name),
            (item.target_entity_id, item.target_name),
        )
        if entity_id and name
    }
    result: list[_TypedQuery] = []
    seen: set[str] = set()
    for path in plan.paths:
        item = _render_typed_query(question, path, names, ontology)
        if item is None or item.text in seen:
            continue
        seen.add(item.text)
        result.append(item)
        if len(result) == limit:
            break
    return result


def _render_typed_query(
    question: str,
    path: OntologyPathPlan,
    names: dict[str, str],
    ontology: HardcodedOntology,
) -> _TypedQuery | None:
    predicates = [
        step.predicate
        for step in path.steps
        if step.predicate in ontology.relations
        and step.predicate != ontology.relation_fallback
    ]
    if not predicates:
        return None
    target_types = [
        value
        for step in path.steps
        for value in step.expected_target_types
        if value in ontology.classes and value != ontology.class_fallback
    ]
    anchors = [
        names[entity_id]
        for entity_id in path.anchor_entity_ids
        if entity_id in names
    ]
    predicate_terms = [
        f"{key} ({ontology.relations[key].label})" for key in predicates
    ]
    type_terms = [
        f"{key} ({ontology.classes[key].label})"
        for key in dict.fromkeys(target_types)
    ]
    query_lines = [
        question.strip(),
        f"Ontology predicates: {', '.join(predicate_terms)}",
    ]
    if anchors:
        query_lines.append(f"Anchor entities: {', '.join(dict.fromkeys(anchors))}")
    if type_terms:
        query_lines.append(f"Expected target types: {', '.join(type_terms)}")
    typed_question = "\n".join(query_lines)
    return _TypedQuery(
        text=f"Instruct: {QUERY_TO_FACT_INSTRUCTION}\nQuery: {typed_question}",
        predicates=frozenset(predicates),
        target_types=frozenset(target_types),
    )


def _note(diagnostics: HippoRag2Ogr3Diagnostics, reason: str) -> None:
    if diagnostics.fallback_reason is None:
        diagnostics.fallback_reason = reason


def _with_diagnostics(
    base: HippoRag2Retrieval,
    diagnostics: HippoRag2Ogr3Diagnostics,
) -> HippoRag2Ogr3Retrieval:
    values = {
        name: getattr(base, name) for name in HippoRag2Retrieval.model_fields
    }
    return HippoRag2Ogr3Retrieval(**values, ontology=diagnostics)


def get_hippo_rag_2_ogr_3_retriever() -> HippoRag2Ogr3Retriever:
    base = get_hippo_rag_2_retriever()
    values = {name: getattr(base, name) for name in base.__dataclass_fields__}
    ontology = get_retrieval_ontology()
    return HippoRag2Ogr3Retriever(
        **values,
        query_planner=get_ontology_query_planner(ontology),
        ontology=ontology,
        max_typed_queries=int(
            os.getenv("HIPPORAG2_OGR3_MAX_TYPED_QUERIES", "4")
        ),
        ontology_linking_top_k=int(
            os.getenv("HIPPORAG2_OGR3_LINKING_TOP_K", "8")
        ),
        max_ontology_seed_entities=int(
            os.getenv("HIPPORAG2_OGR3_MAX_SEED_ENTITIES", "4")
        ),
        max_ontology_seed_fraction=float(
            os.getenv("HIPPORAG2_OGR3_MAX_SEED_FRACTION", "0.1")
        ),
    )
