from __future__ import annotations

import unittest
from unittest.mock import patch

from Indexing_onthologie.models import (
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from indexingTyped.typedIndexing import TypedDocumentProcessor
from indexingTyped.storage import (
    InMemoryTypedGraphStore,
    _edge_statement,
    _lineage_statement,
    clear_typed_graph_store,
    get_typed_graph_store,
)
from indexingTyped.twoStepTypedIndexing import TwoStepOntologyGraphCreator
from indexingTyped.typedIndexing import _ACTIVE_ENTITY_TYPES
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.LightRagDocumentProcessor import make_entity_id
from lightRag.models import LightRagRelation
from llm import OpenAICompatibleChatClient, collect_token_usage


def _processor(store: InMemoryTypedGraphStore) -> TypedDocumentProcessor:
    return TypedDocumentProcessor(
        storage=None,
        graph_creator=None,
        embedder=None,
        chunker=None,
        description_accumulator=None,
        typed_store=store,
        ontology=HEAVY_ONTOLOGY,
    )


def _relation(
    source: str,
    target: str,
    predicate: str,
    proposed: str,
    status: str,
) -> OntologyExtractedRelation:
    return OntologyExtractedRelation(
        source=source,
        target=target,
        description="beschreibung",
        keywords=[],
        predicate=predicate,
        proposed_predicate=proposed,
        raw_predicate=proposed,
        validation_status=status,
    )


class StatementBakingTests(unittest.TestCase):
    """Cypher kann Labels und Kantentypen nicht parametrisieren; der Store setzt
    sie aus den vom Aufrufer gelieferten, gegen `_IDENTIFIER` geprueften Schluesseln."""

    def test_lineage_statement_sets_the_whole_class_line(self) -> None:
        statement = _lineage_statement(HEAVY_ONTOLOGY.lineage("singer"))

        for label in ("Singer", "Musician", "Artist", "Person", "Agent", "Entity"):
            self.assertIn(f":{label}", statement)

    def test_multi_word_class_becomes_one_label(self) -> None:
        statement = _lineage_statement(["educational_institution"])

        self.assertIn(":EducationalInstitution", statement)

    def test_unsafe_identifier_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _edge_statement("born_in]->(x) DETACH DELETE x //")
        with self.assertRaises(ValueError):
            _lineage_statement(["Person:Admin"])

    def test_empty_lineage_needs_no_statement(self) -> None:
        self.assertIsNone(_lineage_statement([]))

    def test_edge_statement_uses_the_uppercased_predicate(self) -> None:
        statement = _edge_statement("born_in")

        self.assertIn("MERGE (s)-[r:BORN_IN]->(t)", statement)


class TypedGraphStoreFactoryTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_typed_graph_store()

    def tearDown(self) -> None:
        clear_typed_graph_store()

    @patch("indexingTyped.storage.getDbConnection")
    def test_store_is_one_ontology_independent_singleton(self, get_connection) -> None:
        store = get_typed_graph_store()

        self.assertIs(store, get_typed_graph_store())
        self.assertFalse(hasattr(store, "ontology"))
        self.assertEqual(get_connection.call_count, 1)


class PredicateSelectionTests(unittest.TestCase):
    """Verletzungen werden nicht verworfen, sondern unter ihrem vorgeschlagenen
    Praedikat gefuehrt; der Fallback bekommt keine eigene Kante."""

    def setUp(self) -> None:
        self.processor = _processor(InMemoryTypedGraphStore())

    def test_valid_specific_predicate_is_kept(self) -> None:
        relation = _relation("A", "B", "born_in", "born_in", "valid")

        self.assertEqual(self.processor._typed_predicate(relation), "born_in")

    def test_fallback_yields_no_typed_edge(self) -> None:
        relation = _relation("A", "B", "related_to", "related_to", "fallback")

        self.assertIsNone(self.processor._typed_predicate(relation))

    def test_valid_related_to_yields_no_typed_edge(self) -> None:
        relation = _relation("A", "B", "related_to", "related_to", "valid")

        self.assertIsNone(self.processor._typed_predicate(relation))

    def test_violation_is_written_under_the_proposed_predicate(self) -> None:
        relation = _relation(
            "A", "B", "related_to", "capital_of", "domain_range_violation"
        )

        self.assertEqual(self.processor._typed_predicate(relation), "capital_of")


class TypedLayerPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryTypedGraphStore()
        self.processor = _processor(self.store)

    def _graph(self, *relations: OntologyExtractedRelation) -> OntologyExtractedGraph:
        return OntologyExtractedGraph(
            entities=[
                OntologyExtractedEntity(
                    name="Freddie Mercury",
                    description="Saenger",
                    ontology_types=["singer"],
                    raw_types=["vocalist"],
                ),
                OntologyExtractedEntity(
                    name="Zanzibar",
                    description="Ort",
                    ontology_types=["city"],
                ),
            ],
            relationships=list(relations),
        )

    def test_entity_receives_its_whole_class_line_as_labels(self) -> None:
        self.processor._persist_typed_layer(self._graph(), "chunk-1")

        labels = self.store.labels[make_entity_id("Freddie Mercury")]
        self.assertEqual(
            labels,
            {"Singer", "Musician", "Artist", "Person", "Agent", "Entity"},
        )

    def test_same_fact_from_two_chunks_merges_its_chunk_ids(self) -> None:
        relation = _relation(
            "Freddie Mercury", "Zanzibar", "born_in", "born_in", "valid"
        )

        self.processor._persist_typed_layer(self._graph(relation), "chunk-1")
        self.processor._persist_typed_layer(self._graph(relation), "chunk-2")

        key = (
            make_entity_id("Freddie Mercury"),
            "born_in",
            make_entity_id("Zanzibar"),
        )
        self.assertEqual(
            self.store.edges[key].source_chunk_ids, ["chunk-1", "chunk-2"]
        )

    def test_reversed_direction_is_a_separate_edge(self) -> None:
        forward = _relation(
            "Freddie Mercury", "Zanzibar", "born_in", "born_in", "valid"
        )
        backward = _relation(
            "Zanzibar", "Freddie Mercury", "born_in", "born_in", "valid"
        )

        self.processor._persist_typed_layer(
            self._graph(forward, backward), "chunk-1"
        )

        self.assertEqual(len(self.store.edges), 2)

    def test_fallback_relation_counts_as_untyped(self) -> None:
        relation = _relation(
            "Freddie Mercury", "Zanzibar", "related_to", "related_to", "fallback"
        )

        counts = self.processor._persist_typed_layer(
            self._graph(relation), "chunk-1"
        )

        self.assertEqual(counts.untyped_relations, 1)
        self.assertEqual(counts.typed_edges, 0)
        self.assertEqual(self.store.edges, {})

    def test_violation_is_counted_and_still_written(self) -> None:
        relation = _relation(
            "Freddie Mercury",
            "Zanzibar",
            "related_to",
            "capital_of",
            "domain_range_violation",
        )

        counts = self.processor._persist_typed_layer(
            self._graph(relation), "chunk-1"
        )

        self.assertEqual(counts.domain_range_violations, 1)
        self.assertEqual(counts.typed_edges, 1)
        key = (
            make_entity_id("Freddie Mercury"),
            "capital_of",
            make_entity_id("Zanzibar"),
        )
        self.assertEqual(
            self.store.edges[key].validation_status, "domain_range_violation"
        )

    def test_missing_endpoint_is_counted_not_raised(self) -> None:
        store = InMemoryTypedGraphStore(
            known_entity_ids={make_entity_id("Freddie Mercury")}
        )
        processor = _processor(store)
        relation = _relation(
            "Freddie Mercury", "Zanzibar", "born_in", "born_in", "valid"
        )

        counts = processor._persist_typed_layer(self._graph(relation), "chunk-1")

        self.assertEqual(counts.skipped_edges, 1)
        self.assertEqual(counts.typed_edges, 0)


class TripleVectorTests(unittest.TestCase):
    """HippoRAG 2 sucht `tripleEmbedding`; die Endpunkttypen muessen dort
    stehen, nicht nur im Entitaetsvektor."""

    def setUp(self) -> None:
        self.processor = _processor(InMemoryTypedGraphStore())
        self.relation = LightRagRelation(
            id="lr-rel-1",
            source_entity_id=make_entity_id("Freddie Mercury"),
            target_entity_id=make_entity_id("Zanzibar"),
            source_name="Freddie Mercury",
            target_name="Zanzibar",
            description="geboren in Zanzibar",
            keywords=["born_in"],
        )

    def test_endpoint_types_are_part_of_the_triple(self) -> None:
        token = _ACTIVE_ENTITY_TYPES.set(
            {"freddie mercury": ("singer",), "zanzibar": ("city",)}
        )
        try:
            text = self.processor._triple_vector_text(self.relation)
        finally:
            _ACTIVE_ENTITY_TYPES.reset(token)

        self.assertIn("Freddie Mercury [Singer]", text)
        self.assertIn("Zanzibar [City]", text)
        self.assertIn("born_in", text)

    def test_without_a_resolved_type_the_name_stays_bare(self) -> None:
        token = _ACTIVE_ENTITY_TYPES.set({"freddie mercury": ("entity",)})
        try:
            text = self.processor._triple_vector_text(self.relation)
        finally:
            _ACTIVE_ENTITY_TYPES.reset(token)

        self.assertIn("Freddie Mercury,", text)
        self.assertNotIn("[Entity]", text)


class _UsageResponse:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, content: str) -> None:
        self._payload = {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
            },
        }

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _QueuedSession:
    def __init__(self, contents: list[str]) -> None:
        self._responses = [_UsageResponse(content) for content in contents]

    def mount(self, prefix: str, adapter: object) -> None:
        return None

    def post(self, url: str, **kwargs):
        return self._responses.pop(0)


_ENTITIES_JSON = (
    '{"entities": ['
    '{"name": "Freddie Mercury", "types": ["singer"], "aliases": [],'
    ' "description": "A vocal performer.", "evidence": "Freddie Mercury"},'
    '{"name": "Zanzibar", "types": ["city"], "aliases": [],'
    ' "description": "A city.", "evidence": "Zanzibar"}]}'
)
_RELATIONS_JSON = (
    '{"relations": [{"source": "Freddie Mercury", "predicate": "born_in",'
    ' "target": "Zanzibar", "keywords": ["born in"],'
    ' "description": "He was born in Zanzibar.", "evidence": "born in Zanzibar"}]}'
)
_GLEANING_JSON = '{"entities": [], "relations": []}'


class TwoStepTokenLabelTests(unittest.TestCase):
    """Jeder Extraktionsschritt muss in der Tokenabrechnung erkennbar sein."""

    def test_every_step_is_recorded_under_its_own_label(self) -> None:
        client = OpenAICompatibleChatClient(
            api_base="https://example.test/v1",
            model="test-model",
            max_retries=0,
            session=_QueuedSession(
                [_ENTITIES_JSON, _RELATIONS_JSON, _GLEANING_JSON]
            ),
        )
        creator = TwoStepOntologyGraphCreator(
            client,
            HEAVY_REFINED_ONTOLOGY,
            max_gleaning=1,
            use_chain_of_thought=False,
        )

        with collect_token_usage() as records:
            creator.create("Freddie Mercury was born in Zanzibar.", "Freddie Mercury")

        self.assertEqual(
            [record.label for record in records],
            ["entity_extraction", "relation_extraction", "gleaning_1"],
        )


if __name__ == "__main__":
    unittest.main()
