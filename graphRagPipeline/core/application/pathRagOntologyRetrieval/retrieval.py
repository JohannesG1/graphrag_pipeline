from __future__ import annotations

import logging
from dataclasses import dataclass

from neo4j.exceptions import Neo4jError

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from pathRagRetrieval.graph_cache import get_path_graph
from pathRagRetrieval.models import PathRagRetrieval
from pathRagRetrieval.retrieval import PathRagRetriever, _render_context, _validate_retrieval_request
from utils.retrieval_budget import RetrievalTimeout, budgeted, check_budget, phase

from .evidence import record_evidence_coverage, render_evidence_context, select_evidence
from .models import OntologyChunk, OntologyPath, PathOntologyDiagnostics, PathOntologySettings, PathRagOntologyRetrieval
from .planner import PathOntologyPlanner, validate_plan
from .search import OntologySearch, select_paths
from .storage import PathOntologyStore


logger = logging.getLogger(__name__)


@dataclass
class PathRagOntologyRetriever:
    native: PathRagRetriever
    store: PathOntologyStore
    planner: PathOntologyPlanner
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    @budgeted("pathrag_ontology")
    def retrieve(
        self, question, top_k_nodes=None, top_k_paths=None, top_k_chunks=5,
        max_context_characters=30_000, enable_rerank=True, top_k_rerank_candidates=None,
        settings=None, plan=None,
    ):
        _validate_retrieval_request(question, top_k_chunks, top_k_nodes, top_k_paths)
        settings = settings or PathOntologySettings()
        limits = dict(question=question, top_k_nodes=top_k_nodes, top_k_paths=top_k_paths,
                      top_k_chunks=top_k_chunks, max_context_characters=max_context_characters,
                      enable_rerank=enable_rerank, top_k_rerank_candidates=top_k_rerank_candidates)
        diagnostics = PathOntologyDiagnostics(
            settings=settings, ontology_version=self.ontology.version,
            effective_parameters={
                **{key: value for key, value in limits.items() if key != "question"},
                "top_k_nodes": top_k_nodes or self.native.top_k_nodes,
                "top_k_paths": top_k_paths or self.native.top_k_paths,
                "max_hops": self.native.max_hops,
                "max_neighbours_per_node": self.native.max_neighbours_per_node,
                "max_paths_per_pair": self.native.max_paths_per_pair,
                "decay_rate": self.native.decay_rate,
                "pruning_threshold": self.native.pruning_threshold,
                "reranker_available": self.native.reranker is not None,
            },
        )
        if settings.mode == "off":
            diagnostics.fallback_reason = "disabled"
            return _wrap(self.native.retrieve(**limits), diagnostics)
        if settings.strength == 0 and not any((settings.expand_targets, settings.evidence_selection, settings.render_ontology)):
            diagnostics.fallback_reason = "zero_strength"
            return _wrap(self.native.retrieve(**limits), diagnostics)
        if settings.mode == "rerank" and settings.expand_targets:
            raise ValueError("expand_targets requires guided or permuted mode")
        nodes = self.native._link_nodes(question, top_k_nodes or self.native.top_k_nodes)
        if not nodes:
            diagnostics.fallback_reason = "no_linked_nodes"
            return _wrap(PathRagRetrieval(question=question, message="No query keywords could be linked to the graph"), diagnostics)
        if plan is not None:
            plan = validate_plan(plan, {node.entity_id for node in nodes}, self.ontology)
        graph = self.native.prepared_graph or get_path_graph(self.native.graph_reader)
        search = OntologySearch(self.native, graph, self.store, self.ontology, settings, diagnostics)
        try:
            with phase("ontology_planning"):
                types = search.load_types([node.entity_id for node in nodes])
                if plan is None:
                    plan = validate_plan(self.planner.plan(question, nodes, types), {node.entity_id for node in nodes}, self.ontology)
                diagnostics.plan = plan
            with phase("ontology_path_search"):
                if not plan.paths or settings.mode == "rerank" or settings.strength == 0 and not settings.expand_targets:
                    diagnostics.fallback_reason = "no_query_plan" if not plan.paths else None
                    candidates = search.rerank(self.native._collect_paths([node.entity_id for node in nodes]), plan)
                else:
                    candidates = search.collect([node.entity_id for node in nodes], plan)
        except RetrievalTimeout:
            raise
        except Neo4jError as error:
            if "TransactionTimedOut" in str(getattr(error, "code", "")):
                raise
            logger.warning("Path ontology unavailable: %s", error)
            diagnostics.fallback_reason = "ontology_store_error"
            return self._native_from_nodes(nodes, limits, diagnostics)
        except Exception as error:
            check_budget()
            logger.warning("Path ontology failed: %s", error)
            diagnostics.fallback_reason = f"ontology_error:{type(error).__name__}"
            return self._native_from_nodes(nodes, limits, diagnostics)
        if diagnostics.assertions_usable == 0:
            diagnostics.fallback_reason = "no_usable_annotations"
            return self._native_from_nodes(nodes, limits, diagnostics)
        comparison = plan.question_type == "comparison" and settings.expand_targets
        anchors = list(dict.fromkeys(anchor for pattern in plan.paths for anchor in pattern.anchor_entity_ids)) if comparison else []
        diagnostics.comparison_anchors = anchors
        selected, diagnostics.candidate_paths = select_paths(candidates, top_k_paths or self.native.top_k_paths, anchors)
        diagnostics.expanded_paths = sum(path.expanded for path in candidates)
        paths = self._describe(selected)
        diagnostics.selected_paths = len(paths)
        diagnostics.selected_anchors = sorted({path.anchor_entity_id for path in paths if path.anchor_entity_id})
        with phase("chunk_selection"):
            if settings.evidence_selection:
                chunks = select_evidence(self.native, question, paths, nodes, top_k_chunks, enable_rerank, top_k_rerank_candidates, comparison)
            else:
                chunks = [OntologyChunk(**item.model_dump()) for item in self.native._select_chunks(
                    question, paths, nodes, top_k_chunks, enable_rerank, top_k_rerank_candidates,
                )]
        record_evidence_coverage(paths, chunks, diagnostics)
        if settings.render_ontology:
            context = render_evidence_context(paths, chunks, max_context_characters, diagnostics)
        else:
            context = _render_context(paths, chunks, max_context_characters)
        return PathRagOntologyRetrieval(
            question=question, nodes=nodes, paths=paths, chunks=chunks, context=context,
            ontology=diagnostics, message=None if paths else "No relational path found",
        )

    def _native_from_nodes(self, nodes, limits, diagnostics):
        scored = self.native._collect_paths([node.entity_id for node in nodes])
        paths = self.native._describe_paths(scored[:limits["top_k_paths"] or self.native.top_k_paths])
        chunks = self.native._select_chunks(limits["question"], paths, nodes, limits["top_k_chunks"], limits["enable_rerank"], limits["top_k_rerank_candidates"])
        return _wrap(PathRagRetrieval(
            question=limits["question"], nodes=nodes, paths=paths, chunks=chunks,
            context=_render_context(paths, chunks, limits["max_context_characters"]),
            message=None if paths else "No relational path between the linked nodes",
        ), diagnostics)

    def _describe(self, selected):
        ids = {entity_id for path in selected for entity_id in path.ids}
        names = {entity.id: entity.name for entity in self.native.storage.get_entities(sorted(ids))}
        descriptions = self.native.storage.get_relation_descriptions([
            edge for path in selected for edge in zip(path.ids, path.ids[1:])
        ]) if selected else {}
        return [OntologyPath(
            path_id=path.path_id, entity_ids=list(path.ids), names=[names.get(value, value) for value in path.ids],
            edge_descriptions=[descriptions.get(frozenset(edge), "") for edge in zip(path.ids, path.ids[1:])],
            reliability=path.score, flow_reliability=path.flow, ontology_multiplier=path.multiplier,
            ontology_hops=path.hops, expanded_target=path.expanded, anchor_entity_id=path.anchor,
        ) for path in selected]


def _wrap(result, diagnostics):
    diagnostics.selected_paths = len(result.paths)
    return PathRagOntologyRetrieval(
        **result.model_dump(exclude={"paths", "chunks"}),
        paths=[OntologyPath(**path.model_dump(), flow_reliability=path.reliability) for path in result.paths],
        chunks=[OntologyChunk(**chunk.model_dump()) for chunk in result.chunks], ontology=diagnostics,
    )


def get_path_rag_ontology_retriever():
    from db.DbConnection import getDbConnection
    from lightRag.llm import create_light_rag_chat_client
    from pathRagRetrieval.retrieval import get_path_rag_retriever
    from .planner import PromptPathOntologyPlanner
    from .storage import Neo4jPathOntologyStore

    return PathRagOntologyRetriever(
        native=get_path_rag_retriever(), store=Neo4jPathOntologyStore(getDbConnection()),
        planner=PromptPathOntologyPlanner(create_light_rag_chat_client(), HEAVY_REFINED_ONTOLOGY),
    )
