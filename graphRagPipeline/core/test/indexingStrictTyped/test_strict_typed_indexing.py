from __future__ import annotations

import unittest

from Indexing_onthologie.models import (
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from indexingStrictTyped.indexing import StrictTypedIndexer
from indexingStrictTyped.models import StrictTypedIndexingResult
from indexingStrictTyped.schema_filter import enforce_schema
from indexingStrictTyped.storage import (
    InMemoryStrictTypedGraphStore,
    _read_statement,
    _write_statement,
    edge_types,
)
from indexingTyped.storage import InMemoryTypedGraphStore
from lightRag.LightRagDocumentProcessor import make_entity_id
from lightRag.chunking import LightRagChunker
from lightRag.summarization import DescriptionAccumulator

ONTOLOGY = HEAVY_REFINED_ONTOLOGY


def _entity(name: str, *types: str) -> OntologyExtractedEntity:
    lineage = [value for key in types for value in ONTOLOGY.lineage(key)]
    return OntologyExtractedEntity(
        name=name,
        description=f"{name} description",
        ontology_types=list(dict.fromkeys(lineage)) or ["entity"],
    )


def _relation(
    source: str,
    target: str,
    predicate: str = "born_in",
    status: str = "valid",
    evidence_status: str = "grounded",
) -> OntologyExtractedRelation:
    return OntologyExtractedRelation(
        source=source,
        target=target,
        description=f"{source} {predicate} {target}",
        keywords=[predicate],
        predicate=predicate if status == "valid" else "related_to",
        proposed_predicate=predicate,
        raw_predicate=predicate,
        validation_status=status,
        evidence=f"{source} ... {target}",
        evidence_status=evidence_status,
    )


class SchemaFilterTests(unittest.TestCase):
    def _filter(self, entities, relations):
        return enforce_schema(
            OntologyExtractedGraph(entities=entities, relationships=relations),
            ONTOLOGY,
        )

    def test_valid_typed_relation_survives_with_both_endpoints(self) -> None:
        graph, counts = self._filter(
            [_entity("Freddie Mercury", "person"), _entity("Zanzibar", "place")],
            [_relation("Freddie Mercury", "Zanzibar")],
        )

        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(len(graph.entities), 2)
        self.assertEqual(counts.model_dump(), {k: 0 for k in counts.model_dump()})

    def test_fallback_relation_is_dropped_and_isolates_its_endpoints(self) -> None:
        graph, counts = self._filter(
            [_entity("Freddie Mercury", "person"), _entity("Queen", "organization")],
            [_relation("Freddie Mercury", "Queen", "related_to")],
        )

        self.assertEqual(graph.relationships, [])
        self.assertEqual(graph.entities, [])
        self.assertEqual(counts.fallback_relations, 1)
        self.assertEqual(counts.isolated_entities, 2)

    def test_domain_range_violation_is_dropped(self) -> None:
        graph, counts = self._filter(
            [_entity("Zanzibar", "place"), _entity("Freddie Mercury", "person")],
            [_relation("Zanzibar", "Freddie Mercury", status="domain_range_violation")],
        )

        self.assertEqual(graph.relationships, [])
        self.assertEqual(counts.domain_range_violations, 1)

    def test_unverified_evidence_is_dropped(self) -> None:
        graph, counts = self._filter(
            [_entity("Freddie Mercury", "person"), _entity("Zanzibar", "place")],
            [_relation("Freddie Mercury", "Zanzibar", evidence_status="unverified")],
        )

        self.assertEqual(graph.relationships, [])
        self.assertEqual(counts.unverified_relations, 1)

    def test_relation_to_untyped_entity_is_dropped_even_if_domain_allows_it(self) -> None:
        graph, counts = self._filter(
            [_entity("Engine", "entity"), _entity("Car", "entity")],
            [_relation("Engine", "Car", "part_of")],
        )

        self.assertEqual(graph.relationships, [])
        self.assertEqual(graph.entities, [])
        self.assertEqual(counts.untyped_endpoint_relations, 1)
        self.assertEqual(counts.untyped_entities, 2)
        self.assertEqual(counts.isolated_entities, 0)

    def test_typed_entity_without_surviving_relation_is_dropped(self) -> None:
        graph, counts = self._filter(
            [
                _entity("Freddie Mercury", "person"),
                _entity("Zanzibar", "place"),
                _entity("London", "place"),
            ],
            [_relation("Freddie Mercury", "Zanzibar")],
        )

        self.assertEqual([item.name for item in graph.entities], ["Freddie Mercury", "Zanzibar"])
        self.assertEqual(counts.isolated_entities, 1)


class StatementTests(unittest.TestCase):
    def test_fallback_predicate_has_no_edge_type(self) -> None:
        types = edge_types(ONTOLOGY)

        self.assertNotIn(ONTOLOGY.relation_fallback, types)
        self.assertEqual(types["born_in"], "BORN_IN")

    def test_statements_never_touch_related(self) -> None:
        for statement in (_read_statement("BORN_IN"), _write_statement("BORN_IN")):
            self.assertIn(":BORN_IN", statement)
            self.assertNotIn("RELATED", statement)


class _Chunks:
    """Minimaler LightRAG-Speicher; `upsert_relation` darf nie aufgerufen werden."""

    def __init__(self) -> None:
        self.documents: set[str] = set()
        self.chunks: dict[str, object] = {}
        self.entities: dict[str, object] = {}

    def has_document(self, document_id):
        return document_id in self.documents

    def mark_document_pending(self, document):
        return None

    def mark_document_failed(self, document, error):
        return None

    def mark_document_complete(self, document):
        self.documents.add(document.id)

    def upsert_chunks(self, document, chunks):
        self.chunks.update({chunk.id: chunk for chunk in chunks})

    def find_entity_by_name(self, name):
        return self.entities.get(make_entity_id(name))

    def upsert_entity(self, entity):
        self.entities[entity.id] = entity

    def upsert_relation(self, relation):
        raise AssertionError("strict indexing must not write RELATED")


class _Embedder:
    def encode_document(self, document: str) -> list[float]:
        return [1.0, 0.0]

    def batch_encode_documents(self, documents: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in documents]


class _Creator:
    def __init__(self, graph: OntologyExtractedGraph) -> None:
        self.graph = graph

    def create(self, text: str, title: str = "") -> OntologyExtractedGraph:
        return self.graph


class _NoSummaries:
    def summarize(self, *args, **kwargs):
        raise AssertionError("no summary expected")


def _indexer(graph: OntologyExtractedGraph):
    storage = _Chunks()
    typed = InMemoryTypedGraphStore()
    strict = InMemoryStrictTypedGraphStore(ONTOLOGY)
    indexer = StrictTypedIndexer(
        storage=storage,
        graph_creator=_Creator(graph),
        embedder=_Embedder(),
        chunker=LightRagChunker(chunk_size=1000, overlap=100),
        description_accumulator=DescriptionAccumulator(summarizer=_NoSummaries()),
        typed_store=typed,
        strict_store=strict,
        ontology=ONTOLOGY,
    )
    return indexer, storage, typed, strict


class StrictIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = OntologyExtractedGraph(
            entities=[
                _entity("Freddie Mercury", "person"),
                _entity("Zanzibar", "place"),
                _entity("Queen", "organization"),
                _entity("Something", "entity"),
            ],
            relationships=[
                _relation("Freddie Mercury", "Zanzibar"),
                _relation("Freddie Mercury", "Queen", "related_to"),
                _relation("Freddie Mercury", "Something", "part_of"),
            ],
        )

    def test_only_the_typed_edge_and_its_endpoints_are_written(self) -> None:
        indexer, storage, typed, strict = _indexer(self.graph)

        result = indexer.index_document("Freddie", "Freddie Mercury was born in Zanzibar.")

        self.assertIsInstance(result, StrictTypedIndexingResult)
        self.assertEqual(result.relations_upserted, 1)
        self.assertEqual(result.entities_upserted, 2)
        self.assertEqual(result.typed_entities, 2)
        self.assertEqual(result.dropped.fallback_relations, 1)
        self.assertEqual(result.dropped.untyped_endpoint_relations, 1)
        self.assertEqual(result.dropped.untyped_entities, 1)
        self.assertEqual(result.dropped.isolated_entities, 1)
        self.assertEqual(
            set(storage.entities),
            {make_entity_id("Freddie Mercury"), make_entity_id("Zanzibar")},
        )
        (edge,) = strict.edges.values()
        self.assertEqual(edge.native_type, "BORN_IN")
        self.assertEqual(edge.predicate, "born_in")
        self.assertEqual(edge.keywords[0], "born_in")
        self.assertEqual(edge.embedding, [1.0, 0.0])
        self.assertEqual(edge.triple_embedding, [1.0, 0.0])
        self.assertTrue(edge.id.startswith("its-rel"))
        self.assertIn("Person", typed.labels[make_entity_id("Freddie Mercury")])

    def test_document_prefix_differs_from_the_typed_indexes(self) -> None:
        indexer, *_ = _indexer(self.graph)

        result = indexer.index_document("Freddie", "Freddie Mercury was born in Zanzibar.")

        self.assertTrue(result.document_id.startswith("its-doc"))

    def test_same_fact_in_two_documents_merges_into_one_edge(self) -> None:
        indexer, _, _, strict = _indexer(self.graph)

        indexer.index_document("A", "Freddie Mercury was born in Zanzibar.")
        indexer.index_document("B", "Mercury, born in Zanzibar, sang.")

        (edge,) = strict.edges.values()
        self.assertEqual(edge.mention_count, 2)
        self.assertEqual(len(edge.source_chunk_ids), 2)

    def test_symmetric_predicate_in_both_directions_is_one_edge(self) -> None:
        self.assertTrue(ONTOLOGY.relations["spouse_of"].symmetric)
        graph = OntologyExtractedGraph(
            entities=[_entity("A", "person"), _entity("B", "person")],
            relationships=[
                _relation("A", "B", "spouse_of"),
                _relation("B", "A", "spouse_of"),
            ],
        )
        indexer, _, _, strict = _indexer(graph)

        indexer.index_document("AB", "A and B.")

        self.assertEqual(len(strict.edges), 1)


if __name__ == "__main__":
    unittest.main()
