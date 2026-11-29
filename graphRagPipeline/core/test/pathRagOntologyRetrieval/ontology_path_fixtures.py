from __future__ import annotations

from unittest.mock import Mock

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Ogr2Retrieval.models import OntologyQueryPlan
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation, QueryKeywords
from ontologyRetrieval.models import RetrievalAssertion
from pathRagOntologyRetrieval.retrieval import PathRagOntologyRetriever
from pathRagRetrieval.graph_cache import PathGraph
from pathRagRetrieval.retrieval import PathRagRetriever
from test_support import InMemoryLightRagStorage


VERSION = HEAVY_REFINED_ONTOLOGY.version


class Store:
    def __init__(self, assertions=(), types=None):
        self.assertions = list(assertions)
        self.types = types or {}
        self.incident_calls = []

    def incident_assertions(self, version, ids):
        self.incident_calls.append(tuple(ids))
        return [item for item in self.assertions if item.ontology_version == version and set(ids).intersection((item.source_entity_id, item.target_entity_id))]

    def entity_types(self, version, ids):
        return {key: self.types.get(key, []) for key in ids}


def assertion(source, predicate, target, chunks=None, **kwargs):
    return RetrievalAssertion(
        assertion_id=f"{source}:{predicate}:{target}", relation_id=f"{source}:{target}",
        source_entity_id=source, target_entity_id=target,
        source_name=source.title(), target_name=target.title(), predicate=predicate,
        source_chunk_ids=chunks if chunks is not None else [f"fact-{predicate}"],
        evidence_status=kwargs.get("evidence_status", "grounded"),
        validation_status=kwargs.get("validation_status", "valid"),
        ontology_version=kwargs.get("ontology_version", VERSION),
    )


def plan(anchors=("film",), steps=None, question_type="bridge"):
    return OntologyQueryPlan.model_validate({
        "question_type": question_type,
        "paths": [{"anchor_entity_ids": list(anchors), "steps": steps or [
            {"predicate": "directed_by", "direction": "outgoing", "expected_target_types": ["person"]},
            {"predicate": "born_in", "direction": "outgoing", "expected_target_types": ["place"]},
        ]}],
    })


def build(seeds=("film", "place"), cap=40, noise=False):
    storage = InMemoryLightRagStorage()
    edges = [("film", "director", 1.0), ("director", "place", 1.0)]
    facts = [assertion("film", "directed_by", "director"), assertion("director", "born_in", "place")]
    types = {"film": ["film"], "director": ["director"], "place": ["city"]}
    if noise:
        edges.extend([("film", "noise", 100.0), ("noise", "place", 100.0)])
        facts.extend([assertion("film", "produced_by", "noise"), assertion("noise", "located_in", "place")])
        types["noise"] = ["company"]
    adjacency, sources = {}, {}
    for source, target, weight in edges:
        adjacency.setdefault(source, []).append((target, weight))
        adjacency.setdefault(target, []).append((source, weight))
        storage.upsert_relation(LightRagRelation(
            id=f"{source}:{target}", source_entity_id=source, target_entity_id=target,
            source_name=source.title(), target_name=target.title(), description="native relation", weight=weight,
        ))
    for key in types:
        sources[key] = [f"mention-{key}"]
        storage.upsert_entity(LightRagEntity(id=key, name=key.title(), description="", embedding=[0, 1]))
    for chunk_id in [item for values in sources.values() for item in values] + [item for fact in facts for item in fact.source_chunk_ids]:
        storage.chunks[chunk_id] = LightRagChunk(
            id=chunk_id, document_id=f"doc-{chunk_id}", document_name=chunk_id,
            position=0, text=f"Evidence for {chunk_id}", embedding=[0, 1],
        )
    for values in adjacency.values():
        values.sort(key=lambda item: (-item[1], item[0]))
    reader = Mock()
    reader.get_entity_chunk_sources_for.side_effect = lambda ids: {key: sources.get(key, []) for key in ids}
    analyzer = Mock()
    analyzer.analyze.return_value = QueryKeywords(low_level_keywords=[seed.title() for seed in seeds])
    embedder = Mock()
    embedder.batch_encode_queries.side_effect = lambda queries: [[1, 0] for _ in queries]
    native = PathRagRetriever(
        storage=storage, graph_reader=reader, query_analyzer=analyzer, embedder=embedder,
        max_neighbours_per_node=cap, prepared_graph=PathGraph(adjacency),
    )
    planner = Mock()
    planner.plan.return_value = plan()
    return PathRagOntologyRetriever(native=native, store=Store(facts, types), planner=planner)
