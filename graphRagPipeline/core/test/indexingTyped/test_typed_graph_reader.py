from __future__ import annotations

import unittest
from unittest.mock import patch

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from indexingTyped.graph_reader import (
    InMemoryTypedGraphReader,
    Neo4jTypedGraphReader,
    TypedGraphEdge,
    _edge_pattern,
)


class _RecordingConnection:
    """Gibt je Abfrage feste Zeilen zurueck und merkt sich das Cypher."""

    def __init__(self, rows_by_marker: dict[str, list[dict]]) -> None:
        self.rows_by_marker = rows_by_marker
        self.queries: list[str] = []

    def execute_query(self, query: str, parameters: dict | None = None):
        self.queries.append(query)
        for marker, rows in self.rows_by_marker.items():
            if marker in query:
                return rows
        return []


class EdgePatternTests(unittest.TestCase):
    def test_pattern_covers_every_predicate_but_the_fallback(self) -> None:
        pattern = _edge_pattern(HEAVY_ONTOLOGY)
        types = pattern.split("|")

        self.assertEqual(len(types), len(HEAVY_ONTOLOGY.relations) - 1)
        self.assertIn("BORN_IN", types)
        self.assertNotIn("RELATED_TO", types)


class AdjacencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = _RecordingConnection(
            {
                "-[r:": [
                    {
                        "relation_id": "rel-birth",
                        "source": "node-a",
                        "target": "node-b",
                        "predicate": "born_in",
                        "status": "valid",
                    },
                    {
                        "relation_id": "rel-capital",
                        "source": "node-a",
                        "target": "node-c",
                        "predicate": "capital_of",
                        "status": "domain_range_violation",
                    },
                    {
                        "relation_id": "rel-missing-target",
                        "source": "node-a",
                        "target": "",
                        "predicate": "born_in",
                        "status": "valid",
                    },
                ],
                "typedPrimaryType": [
                    {"node_id": "node-a", "labels": ["Singer", "Person", "Entity"]}
                ],
                "e.lightRagId IS NOT NULL": [
                    {"node_id": "node-a", "entity_id": "lr-ent-a"},
                    {"node_id": "node-b", "entity_id": "lr-ent-b"},
                    {"node_id": "node-c", "entity_id": "lr-ent-c"},
                ],
            }
        )
        self.reader = Neo4jTypedGraphReader(self.connection, HEAVY_ONTOLOGY)

    def test_adjacency_is_directed_and_keyed_by_source(self) -> None:
        adjacency = self.reader.get_typed_adjacency()

        self.assertEqual(
            adjacency["lr-ent-a"],
            [
                TypedGraphEdge(
                    relation_id="rel-birth",
                    source_entity_id="lr-ent-a",
                    target_entity_id="lr-ent-b",
                    predicate="born_in",
                    validation_status="valid",
                ),
                TypedGraphEdge(
                    relation_id="rel-capital",
                    source_entity_id="lr-ent-a",
                    target_entity_id="lr-ent-c",
                    predicate="capital_of",
                    validation_status="domain_range_violation",
                ),
            ],
        )
        self.assertNotIn("lr-ent-b", adjacency)

    def test_query_scans_edge_types_not_a_property(self) -> None:
        self.reader.get_typed_adjacency()
        query = self.connection.queries[1]

        self.assertIn("-[r:", query)
        self.assertIn("|BORN_IN|", query)
        self.assertNotIn("WHERE r.typedPredicate IS NOT NULL", query)
        self.assertIn("elementId(r)", query)
        self.assertNotIn("s.lightRagId", query)
        self.assertNotIn("t.lightRagId", query)

    def test_second_call_is_served_from_the_cache(self) -> None:
        self.reader.get_typed_adjacency()
        self.reader.get_typed_adjacency()

        self.assertEqual(len(self.connection.queries), 2)

    def test_invalidate_forces_a_refetch(self) -> None:
        self.reader.get_typed_adjacency()
        self.reader.invalidate()
        self.reader.get_typed_adjacency()

        self.assertEqual(len(self.connection.queries), 4)

    def test_types_and_adjacency_share_the_same_public_id_mapping(self) -> None:
        for first, second in (
            (self.reader.get_entity_types, self.reader.get_typed_adjacency),
            (self.reader.get_typed_adjacency, self.reader.get_entity_types),
        ):
            with self.subTest(first=first.__name__):
                self.reader.invalidate()
                self.connection.queries.clear()
                first()
                second()
                self.assertEqual(len(self.connection.queries), 3)
                self.assertEqual(sum("e.lightRagId IS NOT NULL" in q for q in self.connection.queries), 1)

    def test_entity_types_join_indexed_ids_with_class_labels(self) -> None:
        self.assertEqual(
            self.reader.get_entity_types(), {"lr-ent-a": ["entity", "person", "singer"]}
        )
        self.assertEqual(len(self.connection.queries), 2)
        for query in self.connection.queries:
            self.assertNotIn("typedTypes", query)
            self.assertIn("elementId(e)", query)
        self.assertNotIn("e.lightRagId", self.connection.queries[1])

    def test_only_annotated_nodes_receive_types_including_explicit_fallbacks(self) -> None:
        self.connection.rows_by_marker = {
            "e.lightRagId IS NOT NULL": [
                {"node_id": "typed", "entity_id": "e-typed"},
                {"node_id": "fallback", "entity_id": "e-fallback"},
                {"node_id": "untyped", "entity_id": "e-untyped"},
                {"node_id": "missing-id", "entity_id": None},
            ],
            "typedPrimaryType": [
                {"node_id": "typed", "labels": ["Entity", "Person", "Singer", "Writer", "Other", "Singer"]},
                {"node_id": "fallback", "labels": ["Entity"]},
                {"node_id": "missing-id", "labels": ["Entity", "Person"]},
                {"node_id": "missing-node", "labels": ["Entity", "Person"]},
            ],
        }

        self.assertEqual(self.reader.get_entity_types(), {
            "e-typed": ["entity", "person", "singer", "writer"],
            "e-fallback": ["entity"],
        })

    def test_type_cache_reuses_result_and_refetches_after_invalidation(self) -> None:
        first = self.reader.get_entity_types()
        self.assertIs(self.reader.get_entity_types(), first)
        self.assertEqual(len(self.connection.queries), 2)

        self.reader.invalidate()
        self.assertEqual(self.reader.get_entity_types(), first)
        self.assertEqual(len(self.connection.queries), 4)

    def test_failed_type_scan_does_not_publish_or_mark_a_partial_cache_fresh(self) -> None:
        with patch.object(self.connection, "execute_query", side_effect=[
            [{"node_id": "node-a", "entity_id": "lr-ent-a"}],
            RuntimeError("scan failed"),
        ]):
            with self.assertRaisesRegex(RuntimeError, "scan failed"):
                self.reader.get_entity_types()

        self.assertIsNone(self.reader._types_at)
        self.assertEqual(self.reader._types, {})
        self.assertEqual(self.reader.get_entity_types()["lr-ent-a"], ["entity", "person", "singer"])


class InMemoryReaderTests(unittest.TestCase):
    def test_double_returns_what_it_was_given(self) -> None:
        reader = InMemoryTypedGraphReader(
            adjacency={
                "a": [
                    TypedGraphEdge(
                        relation_id="r",
                        source_entity_id="a",
                        target_entity_id="b",
                        predicate="born_in",
                        validation_status="valid",
                    )
                ]
            },
            entity_types={"a": ["singer"]},
        )

        self.assertEqual(
            reader.get_typed_adjacency()["a"][0].predicate, "born_in"
        )
        self.assertEqual(reader.get_entity_types()["a"], ["singer"])


if __name__ == "__main__":
    unittest.main()
