from __future__ import annotations

import dataclasses
import logging
import math
import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from Indexing_onthologie.ontology import HardcodedOntology
from hippoRag2Retrieval.models import (
    HippoRag2Overrides,
    HippoRag2RankedChunk,
    HippoRag2Retrieval,
    HippoRag2Triple,
)
from hippoRag2Retrieval.retrieval import (
    HippoRag2Retriever,
    _SeedSettings,
    get_hippo_rag_2_retriever,
)
from lightRag.models import RankedChunk
from lightRag.reranking import PromptChunkReranker
from ontologyRetrieval.gate import AssertionGate, admit
from ontologyRetrieval.config import get_retrieval_ontology
from ontologyRetrieval.models import AdmittedAssertion, RetrievalAssertion
from ontologyRetrieval.storage import (
    DEFAULT_ASSERTION_LIMIT,
    DEFAULT_ASSERTIONS_PER_ENTITY,
    OntologyRetrievalStore,
    get_ontology_retrieval_store,
)

from .models import (
    HippoRag2Ogr2Diagnostics,
    HippoRag2Ogr2RankedChunk,
    HippoRag2Ogr2Retrieval,
    OntologyPlanStep,
    OntologyQueryPlan,
)
from .planner import OntologyQueryPlanner, get_ontology_query_planner


logger = logging.getLogger(__name__)

_DIAGNOSTICS: ContextVar[HippoRag2Ogr2Diagnostics | None] = ContextVar(
    "hippo_rag_2_ogr_2_diagnostics", default=None
)
_CHANNEL_ACTIVE: ContextVar[bool] = ContextVar(
    "hippo_rag_2_ogr_2_channel_active", default=False
)
_KEPT_TRIPLES: ContextVar[list[HippoRag2Triple]] = ContextVar(
    "hippo_rag_2_ogr_2_kept_triples", default=[]
)
_QUERY_PLAN: ContextVar[OntologyQueryPlan | None] = ContextVar(
    "hippo_rag_2_ogr_2_query_plan", default=None
)
_PASSAGE_QUERY_EMBEDDING: ContextVar[list[float]] = ContextVar(
    "hippo_rag_2_ogr_2_passage_embedding", default=[]
)


def _default_ontology_version() -> str:
    return get_retrieval_ontology().version


@dataclass(frozen=True)
class _Anchor:
    entity_id: str
    name: str
    weight: float


@dataclass(frozen=True)
class _PathState:
    entity_id: str
    anchor_id: str
    weight: float
    visited: tuple[str, ...]
    assertion_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Evidence:
    assertion: RetrievalAssertion
    chunk_ids: tuple[str, ...]
    path_id: str
    coverage_key: str
    weight: float
    hop_count: int


@dataclass
class _Candidate:
    chunk: object
    score: float
    assertion_ids: list[str] = field(default_factory=list)
    path_ids: list[str] = field(default_factory=list)
    coverage_keys: list[str] = field(default_factory=list)
    hop_count: int = 1


@dataclass
class HippoRag2Ogr2Retriever(HippoRag2Retriever):
    """Gerichtete Ontologieexpansion ohne Verdrängung des nativen PPR-Pools.

    Der Kanal startet an den Entity-Endpunkten der Recognition-Memory-Tripel,
    traversiert nur vom Planner erlaubte Prädikate in der verlangten Richtung
    und prüft Zieltypen gegen die versionierten INSTANCE_OF-Kanten. Nur neue,
    queryrelevante Quellchunks werden hinter den vollständigen PPR-Pool
    gehängt. Ohne gemeinsamen Reranker oder ohne brauchbaren Plan wird exakt
    der geerbte HippoRAG2-Auswahlpfad verwendet.
    """

    ontology_store: OntologyRetrievalStore | None = None
    query_planner: OntologyQueryPlanner | None = None
    ontology: HardcodedOntology = field(default_factory=get_retrieval_ontology)
    ontology_reranker: object | None = None
    enable_ontology_channel: bool = True
    ontology_version: str = field(default_factory=_default_ontology_version)
    gate: AssertionGate = field(default_factory=AssertionGate)
    assertion_limit: int = DEFAULT_ASSERTION_LIMIT
    assertions_per_entity: int = DEFAULT_ASSERTIONS_PER_ENTITY
    max_anchor_entities: int = 6
    max_path_states: int = 24
    max_ontology_candidates: int = 8
    min_ontology_score: float = 0.03
    hop_decay: float = 0.8
    unknown_type_weight: float = 0.7
    max_final_ontology_fraction: float = 1.0 / 3.0

    def __post_init__(self) -> None:
        if self.assertion_limit < 1:
            raise ValueError("assertion_limit must be at least 1")
        if self.assertions_per_entity < 1:
            raise ValueError("assertions_per_entity must be at least 1")
        if self.max_anchor_entities < 1:
            raise ValueError("max_anchor_entities must be at least 1")
        if self.max_path_states < 1:
            raise ValueError("max_path_states must be at least 1")
        if self.max_ontology_candidates < 0:
            raise ValueError("max_ontology_candidates must not be negative")
        if not 0.0 <= self.min_ontology_score <= 1.0:
            raise ValueError("min_ontology_score must be in [0, 1]")
        if not 0.0 < self.hop_decay <= 1.0:
            raise ValueError("hop_decay must be in (0, 1]")
        if not 0.0 <= self.unknown_type_weight <= 1.0:
            raise ValueError("unknown_type_weight must be in [0, 1]")
        if not 0.0 <= self.max_final_ontology_fraction <= 1.0:
            raise ValueError("max_final_ontology_fraction must be in [0, 1]")

    def retrieve(
        self,
        question: str,
        top_k_entities: int = 60,
        top_k_chunks: int = 5,
        max_context_characters: int = 30_000,
        enable_rerank: bool = True,
        enable_triple_filter: bool = True,
        overrides: HippoRag2Overrides | None = None,
    ) -> HippoRag2Ogr2Retrieval:
        configured = self.enable_ontology_channel
        available = self.ontology_store is not None and self.query_planner is not None
        diagnostics = HippoRag2Ogr2Diagnostics(enabled=configured and available)
        channel_active = (
            diagnostics.enabled
            and enable_rerank
            and self.reranker is not None
            and self.max_ontology_candidates > 0
        )
        tokens = (
            (_DIAGNOSTICS, _DIAGNOSTICS.set(diagnostics)),
            (_CHANNEL_ACTIVE, _CHANNEL_ACTIVE.set(channel_active)),
            (_KEPT_TRIPLES, _KEPT_TRIPLES.set([])),
            (_QUERY_PLAN, _QUERY_PLAN.set(None)),
            (_PASSAGE_QUERY_EMBEDDING, _PASSAGE_QUERY_EMBEDDING.set([])),
        )
        if diagnostics.enabled and not (
            enable_rerank and self.reranker is not None
        ):
            _note(diagnostics, "reranker_required_for_safe_injection")
        elif configured and not available:
            _note(diagnostics, "ontology_dependencies_unavailable")
        elif diagnostics.enabled and self.max_ontology_candidates == 0:
            _note(diagnostics, "ontology_candidate_limit_zero")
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
            diagnostics.chunks_injected = sum(
                1
                for item in base.chunks
                if getattr(item, "channels", []) == ["ontology"]
            )
        finally:
            for variable, token in reversed(tokens):
                variable.reset(token)
        return _with_diagnostics(base, diagnostics)

    def _encode_query_embeddings(
        self,
        question: str,
        settings: _SeedSettings,
    ) -> tuple[list[float], list[float]]:
        fact, passage = super()._encode_query_embeddings(question, settings)
        _PASSAGE_QUERY_EMBEDDING.set(passage)
        return fact, passage

    def _match_triples(
        self,
        question: str,
        query_embedding: list[float],
        enable_triple_filter: bool,
        linking_top_k: int | None = None,
    ) -> list[HippoRag2Triple]:
        triples = super()._match_triples(
            question,
            query_embedding,
            enable_triple_filter,
            linking_top_k,
        )
        kept = [item for item in triples if item.kept]
        _KEPT_TRIPLES.set(kept)
        diagnostics = _DIAGNOSTICS.get()
        if not _CHANNEL_ACTIVE.get():
            return triples
        anchors = self._anchors(kept)
        if diagnostics is not None:
            diagnostics.anchor_entity_ids = [item.entity_id for item in anchors]
        if not anchors:
            _note(diagnostics, "no_kept_triples")
            return triples
        try:
            plan = self.query_planner.plan(question, kept)  # type: ignore[union-attr]
        except Exception as error:
            logger.warning("HippoRAG2-OGR2 planner failed: %s", error)
            _note(diagnostics, "planner_failed")
            return triples
        if not plan.paths:
            _note(diagnostics, "planner_returned_no_paths")
            return triples
        _QUERY_PLAN.set(plan)
        if diagnostics is not None:
            diagnostics.plan = plan
            diagnostics.paths_evaluated = len(plan.paths)
        return triples

    def _select_chunks(
        self,
        question: str,
        ppr_scores: dict[str, float],
        passage_node_ids: frozenset[str],
        top_k_chunks: int,
        enable_rerank: bool,
    ) -> list[HippoRag2Ogr2RankedChunk]:
        diagnostics = _DIAGNOSTICS.get()
        if not _CHANNEL_ACTIVE.get() or _QUERY_PLAN.get() is None:
            return _as_ogr_2_chunks(
                super()._select_chunks(
                    question,
                    ppr_scores,
                    passage_node_ids,
                    top_k_chunks,
                    enable_rerank,
                )
            )
        native = self._native_candidates(
            ppr_scores, passage_node_ids, top_k_chunks
        )
        if diagnostics is not None:
            diagnostics.native_candidates = len(native)
        reranker = self.ontology_reranker or self.reranker
        combined_limit = _reranker_limit(reranker, len(native))
        capacity = max(0, combined_limit - len(native))
        if diagnostics is not None:
            diagnostics.candidate_limit = combined_limit
            diagnostics.reranker_candidate_limit = combined_limit
        if capacity == 0:
            _note(diagnostics, "no_reranker_capacity")
            return _as_ogr_2_chunks(
                super()._select_chunks(
                    question,
                    ppr_scores,
                    passage_node_ids,
                    top_k_chunks,
                    enable_rerank,
                )
            )
        try:
            ontology = self._rank_ontology_candidates(
                _QUERY_PLAN.get(),
                _KEPT_TRIPLES.get(),
                _PASSAGE_QUERY_EMBEDDING.get(),
                {item.chunk.id for item in native},
            )
        except Exception as error:
            logger.warning("HippoRAG2-OGR2 expansion failed: %s", error)
            _note(diagnostics, "ontology_expansion_failed")
            return _as_ogr_2_chunks(
                super()._select_chunks(
                    question,
                    ppr_scores,
                    passage_node_ids,
                    top_k_chunks,
                    enable_rerank,
                )
            )
        appended = ontology[: min(capacity, self.max_ontology_candidates)]
        if not appended:
            _note(diagnostics, "no_novel_ontology_candidates")
            return _as_ogr_2_chunks(
                super()._select_chunks(
                    question,
                    ppr_scores,
                    passage_node_ids,
                    top_k_chunks,
                    enable_rerank,
                )
            )
        if diagnostics is not None:
            diagnostics.ontology_candidates_appended = len(appended)
            diagnostics.selected_chunk_ids = [item.chunk.id for item in appended]
            diagnostics.combined_candidates = len(native) + len(appended)
        try:
            return self._rerank_with_constraints(
                question,
                [*native, *appended],
                top_k_chunks,
                reranker,
            )
        except Exception as error:
            logger.warning("HippoRAG2-OGR2 combined reranking failed: %s", error)
            _note(diagnostics, "combined_reranker_failed")
            return _as_ogr_2_chunks(
                super()._select_chunks(
                    question,
                    ppr_scores,
                    passage_node_ids,
                    top_k_chunks,
                    enable_rerank,
                )
            )

    def _native_candidates(
        self,
        ppr_scores: dict[str, float],
        passage_node_ids: frozenset[str],
        top_k_chunks: int,
    ) -> list[HippoRag2Ogr2RankedChunk]:
        limit = top_k_chunks * self.rerank_candidate_multiplier
        ordered_ids = sorted(
            (
                node_id
                for node_id, score in ppr_scores.items()
                if score > 0.0 and node_id in passage_node_ids
            ),
            key=lambda node_id: (-ppr_scores[node_id], node_id),
        )[:limit]
        chunks = {
            chunk.id: chunk for chunk in self.storage.get_chunks(ordered_ids)
        }
        return [
            HippoRag2Ogr2RankedChunk(
                chunk=chunks[node_id],
                score=ppr_scores[node_id],
                channels=["ppr"],
            )
            for node_id in ordered_ids
            if node_id in chunks
        ]

    def _rank_ontology_candidates(
        self,
        plan: OntologyQueryPlan | None,
        triples: list[HippoRag2Triple],
        query_embedding: list[float],
        excluded_chunk_ids: set[str],
    ) -> list[HippoRag2Ogr2RankedChunk]:
        if plan is None or self.ontology_store is None or not query_embedding:
            return []
        diagnostics = _DIAGNOSTICS.get()
        anchors = self._anchors(triples)
        anchors_by_id = {item.entity_id: item for item in anchors}
        evidence: list[_Evidence] = []
        for path_index, path in enumerate(plan.paths):
            path_anchors = [
                anchors_by_id[entity_id]
                for entity_id in path.anchor_entity_ids
                if entity_id in anchors_by_id
            ]
            if not path_anchors:
                continue
            states = [
                _PathState(
                    entity_id=anchor.entity_id,
                    anchor_id=anchor.entity_id,
                    weight=anchor.weight,
                    visited=(anchor.entity_id,),
                )
                for anchor in path_anchors
            ]
            for step_index, step in enumerate(path.steps):
                if diagnostics is not None:
                    diagnostics.hops_evaluated += 1
                step_evidence, states = self._expand_step(
                    states,
                    step,
                    f"path-{path_index}",
                    step_index,
                )
                evidence.extend(step_evidence)
                if not states:
                    break
        candidates = self._score_evidence(evidence, query_embedding)
        all_ranked = sorted(
            candidates.values(), key=lambda item: (-item.score, item.chunk.id)
        )
        overlap = [
            item for item in all_ranked if item.chunk.id in excluded_chunk_ids
        ]
        novel = [
            item for item in all_ranked if item.chunk.id not in excluded_chunk_ids
        ]
        if diagnostics is not None:
            diagnostics.chunk_candidates = len(all_ranked)
            diagnostics.ontology_overlap_candidates = len(overlap)
            diagnostics.ontology_novel_candidates = len(novel)
        return [self._candidate_chunk(item) for item in novel]

    def _expand_step(
        self,
        states: list[_PathState],
        step: OntologyPlanStep,
        path_id: str,
        step_index: int,
    ) -> tuple[list[_Evidence], list[_PathState]]:
        if self.ontology_store is None or not states:
            return [], []
        diagnostics = _DIAGNOSTICS.get()
        entity_ids = list(dict.fromkeys(item.entity_id for item in states))
        assertions = self.ontology_store.get_assertions_by_entity_ids(
            self.ontology_version,
            entity_ids,
            predicates=[step.predicate],
            per_entity_limit=self.assertions_per_entity,
            limit=self.assertion_limit,
        )
        if diagnostics is not None:
            diagnostics.assertions_loaded += len(assertions)
        admitted, rejected = admit(
            assertions,
            self.gate,
            f"{path_id}:step-{step_index}",
        )
        _add_gate_diagnostics(diagnostics, admitted, rejected)
        if not admitted:
            return [], []
        type_ids = list(
            dict.fromkeys(
                value
                for item in assertions
                for value in (
                    item.source_entity_id,
                    item.target_entity_id,
                )
            )
        )
        entity_types = self.ontology_store.get_entity_types(
            self.ontology_version, type_ids
        )
        relation = self.ontology.relations[step.predicate]
        evidence: list[_Evidence] = []
        next_states: list[_PathState] = []
        for state in states:
            for item in admitted:
                oriented = _orient(
                    state.entity_id,
                    item.assertion,
                    step,
                    relation.symmetric,
                )
                if oriented is None:
                    if state.entity_id in (
                        item.assertion.source_entity_id,
                        item.assertion.target_entity_id,
                    ) and diagnostics is not None:
                        diagnostics.rejected_direction += 1
                    continue
                terminal_id = oriented
                if terminal_id in state.visited:
                    continue
                if not self._schema_compatible(item.assertion, entity_types):
                    if diagnostics is not None:
                        diagnostics.rejected_type += 1
                    continue
                type_weight = _target_type_weight(
                    entity_types.get(terminal_id, []),
                    step.expected_target_types,
                    self.ontology,
                    self.unknown_type_weight,
                )
                if type_weight <= 0.0:
                    if diagnostics is not None:
                        diagnostics.rejected_type += 1
                    continue
                quality = (
                    state.weight
                    * item.weight
                    * step.confidence
                    * type_weight
                    * (self.hop_decay**step_index)
                )
                if quality <= 0.0:
                    continue
                coverage = (
                    f"{path_id}:step-{step_index}:anchor-{state.anchor_id}"
                )
                evidence.append(
                    _Evidence(
                        assertion=item.assertion,
                        chunk_ids=tuple(item.assertion.source_chunk_ids),
                        path_id=path_id,
                        coverage_key=coverage,
                        weight=quality,
                        hop_count=step_index + 1,
                    )
                )
                next_states.append(
                    _PathState(
                        entity_id=terminal_id,
                        anchor_id=state.anchor_id,
                        weight=quality,
                        visited=(*state.visited, terminal_id),
                        assertion_ids=(
                            *state.assertion_ids,
                            item.assertion.assertion_id,
                        ),
                    )
                )
        deduplicated = _deduplicate_states(next_states)
        return evidence, deduplicated[: self.max_path_states]

    def _schema_compatible(
        self,
        assertion: RetrievalAssertion,
        entity_types: dict[str, list[str]],
    ) -> bool:
        source_types = entity_types.get(assertion.source_entity_id, [])
        target_types = entity_types.get(assertion.target_entity_id, [])
        if not _has_specific_type(source_types, self.ontology):
            return True
        if not _has_specific_type(target_types, self.ontology):
            return True
        return self.ontology.accepts(
            assertion.predicate, source_types, target_types
        )

    def _score_evidence(
        self,
        evidence: list[_Evidence],
        query_embedding: list[float],
    ) -> dict[str, _Candidate]:
        chunk_ids = list(
            dict.fromkeys(
                chunk_id
                for item in evidence
                for chunk_id in item.chunk_ids
                if chunk_id
            )
        )
        chunks = {chunk.id: chunk for chunk in self.storage.get_chunks(chunk_ids)}
        candidates: dict[str, _Candidate] = {}
        for item in evidence:
            best: tuple[float, object] | None = None
            for chunk_id in item.chunk_ids:
                chunk = chunks.get(chunk_id)
                if chunk is None:
                    continue
                score = max(0.0, _cosine(query_embedding, chunk.embedding))
                score *= item.weight
                if score < self.min_ontology_score:
                    continue
                if best is None or score > best[0]:
                    best = score, chunk
            if best is None:
                continue
            score, chunk = best
            candidate = candidates.get(chunk.id)
            if candidate is None:
                candidate = _Candidate(
                    chunk=chunk,
                    score=score,
                    hop_count=item.hop_count,
                )
                candidates[chunk.id] = candidate
            else:
                candidate.score = max(candidate.score, score)
                candidate.hop_count = min(candidate.hop_count, item.hop_count)
            _append_unique(candidate.assertion_ids, item.assertion.assertion_id)
            _append_unique(candidate.path_ids, item.path_id)
            _append_unique(candidate.coverage_keys, item.coverage_key)
        return candidates

    @staticmethod
    def _candidate_chunk(item: _Candidate) -> HippoRag2Ogr2RankedChunk:
        return HippoRag2Ogr2RankedChunk(
            chunk=item.chunk,
            score=item.score,
            channels=["ontology"],
            assertion_ids=item.assertion_ids,
            path_ids=item.path_ids,
            coverage_keys=item.coverage_keys,
            ontology_score=item.score,
            hop_count=item.hop_count,
        )

    def _rerank_with_constraints(
        self,
        question: str,
        combined: list[HippoRag2Ogr2RankedChunk],
        top_k_chunks: int,
        reranker,
    ) -> list[HippoRag2Ogr2RankedChunk]:
        plain = [
            RankedChunk(chunk=item.chunk, score=item.score) for item in combined
        ]
        reranked = reranker.rerank(question, plain, len(plain))
        by_id = {item.chunk.id: item for item in combined}
        ordered: list[HippoRag2Ogr2RankedChunk] = []
        seen: set[str] = set()
        for ranked in reranked:
            candidate = by_id.get(ranked.chunk.id)
            if candidate is None or ranked.chunk.id in seen:
                continue
            seen.add(ranked.chunk.id)
            ordered.append(candidate.model_copy(update={"score": ranked.score}))
        ordered.extend(
            item for item in combined if item.chunk.id not in seen
        )
        return self._constrained_selection(ordered, top_k_chunks)

    def _constrained_selection(
        self,
        ordered: list[HippoRag2Ogr2RankedChunk],
        top_k_chunks: int,
    ) -> list[HippoRag2Ogr2RankedChunk]:
        diagnostics = _DIAGNOSTICS.get()
        quota = math.ceil(top_k_chunks * self.max_final_ontology_fraction)
        if diagnostics is not None:
            diagnostics.final_ontology_quota = quota
        result: list[HippoRag2Ogr2RankedChunk] = []
        ontology_count = 0
        coverage: set[str] = set()
        assertion_ids: set[str] = set()
        documents: set[str] = set()
        for item in ordered:
            if item.channels == ["ontology"]:
                if ontology_count >= quota:
                    if diagnostics is not None:
                        diagnostics.blocked_by_quota += 1
                    continue
                document_id = item.chunk.document_id or item.chunk.document_name
                adds_coverage = any(
                    value not in coverage for value in item.coverage_keys
                )
                repeats_assertion = bool(
                    assertion_ids.intersection(item.assertion_ids)
                )
                repeats_document = bool(document_id and document_id in documents)
                if not adds_coverage or repeats_assertion or repeats_document:
                    if diagnostics is not None:
                        diagnostics.blocked_by_diversity += 1
                    continue
                ontology_count += 1
                coverage.update(item.coverage_keys)
                assertion_ids.update(item.assertion_ids)
                if document_id:
                    documents.add(document_id)
            result.append(item)
            if len(result) == top_k_chunks:
                break
        if len(result) < top_k_chunks:
            selected_ids = {item.chunk.id for item in result}
            result.extend(
                item
                for item in ordered
                if item.chunk.id not in selected_ids and item.channels != ["ontology"]
            )
            result = result[:top_k_chunks]
        if diagnostics is not None:
            diagnostics.final_ontology_selected = ontology_count
        return result

    def _anchors(self, triples: list[HippoRag2Triple]) -> list[_Anchor]:
        anchors: dict[str, _Anchor] = {}
        for rank, triple in enumerate(triples, start=1):
            weight = max(0.0, triple.similarity) / math.sqrt(rank)
            for entity_id, name in (
                (triple.source_entity_id, triple.source_name),
                (triple.target_entity_id, triple.target_name),
            ):
                if not entity_id:
                    continue
                previous = anchors.get(entity_id)
                if previous is None or weight > previous.weight:
                    anchors[entity_id] = _Anchor(entity_id, name, weight)
        return sorted(
            anchors.values(), key=lambda item: (-item.weight, item.entity_id)
        )[: self.max_anchor_entities]


def _orient(
    entity_id: str,
    assertion: RetrievalAssertion,
    step: OntologyPlanStep,
    symmetric: bool,
) -> str | None:
    if entity_id == assertion.source_entity_id and (
        step.direction in {"outgoing", "either"} or symmetric
    ):
        return assertion.target_entity_id
    if entity_id == assertion.target_entity_id and (
        step.direction in {"incoming", "either"} or symmetric
    ):
        return assertion.source_entity_id
    return None


def _target_type_weight(
    actual: list[str],
    expected: list[str],
    ontology: HardcodedOntology,
    unknown_weight: float,
) -> float:
    if not expected:
        return 1.0
    specific = [
        value
        for value in actual
        if ontology.resolve_class(value, use_fallback=False)
        not in {None, ontology.class_fallback}
    ]
    if not specific:
        return unknown_weight
    return 1.0 if any(
        ontology.is_a(value, target)
        for value in specific
        for target in expected
    ) else 0.0


def _has_specific_type(
    values: list[str], ontology: HardcodedOntology
) -> bool:
    return any(
        ontology.resolve_class(value, use_fallback=False)
        not in {None, ontology.class_fallback}
        for value in values
    )


def _add_gate_diagnostics(
    diagnostics: HippoRag2Ogr2Diagnostics | None,
    admitted: list[AdmittedAssertion],
    rejected: dict[str, int],
) -> None:
    if diagnostics is None:
        return
    diagnostics.assertions_admitted += len(admitted)
    diagnostics.rejected_unverified += rejected["unverified"]
    diagnostics.rejected_validation += (
        rejected["domain_range_violation"] + rejected["validation_fallback"]
    )
    diagnostics.rejected_predicate += rejected["fallback_predicate"]


def _deduplicate_states(states: list[_PathState]) -> list[_PathState]:
    unique: dict[tuple[str, str, tuple[str, ...]], _PathState] = {}
    for item in states:
        key = item.entity_id, item.anchor_id, item.assertion_ids
        previous = unique.get(key)
        if previous is None or item.weight > previous.weight:
            unique[key] = item
    return sorted(
        unique.values(),
        key=lambda item: (-item.weight, item.anchor_id, item.entity_id),
    )


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _append_unique(values: list[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


def _reranker_limit(reranker, native_count: int) -> int:
    value = getattr(reranker, "max_candidates", None)
    return value if isinstance(value, int) and value > 0 else native_count


def _note(
    diagnostics: HippoRag2Ogr2Diagnostics | None,
    reason: str,
) -> None:
    if diagnostics is not None and diagnostics.fallback_reason is None:
        diagnostics.fallback_reason = reason


def _as_ogr_2_chunks(
    chunks: list[HippoRag2RankedChunk],
) -> list[HippoRag2Ogr2RankedChunk]:
    return [
        item
        if isinstance(item, HippoRag2Ogr2RankedChunk)
        else HippoRag2Ogr2RankedChunk(
            chunk=item.chunk,
            score=item.score,
            channels=["ppr"],
        )
        for item in chunks
    ]


def _with_diagnostics(
    base: HippoRag2Retrieval,
    diagnostics: HippoRag2Ogr2Diagnostics,
) -> HippoRag2Ogr2Retrieval:
    values = {
        name: getattr(base, name) for name in HippoRag2Retrieval.model_fields
    }
    values["chunks"] = _as_ogr_2_chunks(base.chunks)
    if base.message and "dense passage retrieval" in base.message:
        values["chunks"] = [
            item.model_copy(update={"channels": ["dense"]})
            for item in values["chunks"]
        ]
    return HippoRag2Ogr2Retrieval(**values, ontology=diagnostics)


def _expanded_reranker(base):
    if not isinstance(base, PromptChunkReranker):
        return base
    limit = int(os.getenv("HIPPORAG2_OGR2_RERANKER_MAX_CANDIDATES", "32"))
    return dataclasses.replace(base, max_candidates=limit)


def get_hippo_rag_2_ogr_2_retriever() -> HippoRag2Ogr2Retriever:
    base = get_hippo_rag_2_retriever()
    values = {name: getattr(base, name) for name in base.__dataclass_fields__}
    ontology = get_retrieval_ontology()
    return HippoRag2Ogr2Retriever(
        **values,
        ontology_store=get_ontology_retrieval_store(),
        query_planner=get_ontology_query_planner(ontology),
        ontology=ontology,
        ontology_reranker=_expanded_reranker(base.reranker),
        max_ontology_candidates=int(
            os.getenv("HIPPORAG2_OGR2_MAX_ONTOLOGY_CANDIDATES", "8")
        ),
        min_ontology_score=float(
            os.getenv("HIPPORAG2_OGR2_MIN_ONTOLOGY_SCORE", "0.03")
        ),
        max_final_ontology_fraction=float(
            os.getenv("HIPPORAG2_OGR2_MAX_FINAL_FRACTION", str(1.0 / 3.0))
        ),
    )
