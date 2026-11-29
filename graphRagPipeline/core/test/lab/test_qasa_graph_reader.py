from __future__ import annotations

import unittest

from lab.graph_reader import SnapshotQasaGraphReader
from lab.snapshot import build_snapshot
from lightRag.models import LightRagEntity, LightRagRelation


def _entity(entity_id: str, embedding: list[float]) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id, name=entity_id.upper(), description="",
        embedding=embedding,
    )


def _relation(
    relation_id: str,
    source: str,
    target: str,
    *,
    weight: float = 1.0,
    keywords: list[str] | None = None,
    description: str = "",
    native_type: str = "RELATED",
) -> LightRagRelation:
    return LightRagRelation(
        id=relation_id, source_entity_id=source, target_entity_id=target,
        source_name=source.upper(), target_name=target.upper(),
        description=description, keywords=keywords or [],
        native_type=native_type, weight=weight,
    )


def _reader(entities, relations) -> SnapshotQasaGraphReader:
    snapshot = build_snapshot(
        [], [], entities, relations, embedding_dimensions=2
    )
    return SnapshotQasaGraphReader(snapshot)


class ExpandTest(unittest.TestCase):
    def test_gate_is_the_positive_cosine(self):
        """Neo4j liefert `(1 + cos) / 2`, das Gate rechnet auf `max(0, cos)`."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [0.0, 1.0])],
            [_relation("r-ab", "a", "b"), _relation("r-ac", "a", "c")],
        )
        edges = reader.expand([("a", 1.0)], [1.0, 0.0], True, 10)
        gate_by_target = {edge.target_id: edge.gate for edge in edges}
        self.assertAlmostEqual(gate_by_target["b"], 1.0, places=5)
        self.assertAlmostEqual(gate_by_target["c"], 0.0, places=5)

    def test_neighbours_without_embedding_are_excluded_under_the_gate(self):
        """Die Referenz filtert `dst.description_embedding IS NOT NULL`.

        Stuende der Filter erst im `CASE`, zoege Neo4j diese Nachbarn als
        `null` vor alle bewerteten und sie belegten Plaetze im Grad-Deckel,
        den die Referenz gar nicht kennt.
        """
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [])],
            [_relation("r-ab", "a", "b"), _relation("r-ac", "a", "c")],
        )
        edges = reader.expand([("a", 1.0)], [1.0, 0.0], True, 1)
        self.assertEqual([edge.target_id for edge in edges], ["b"])
        self.assertAlmostEqual(edges[0].gate, 1.0, places=5)

    def test_neighbours_without_embedding_survive_without_the_gate(self):
        """`_PROPAGATION_UNIFORM` kennt den Embedding-Filter nicht."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("c", [])],
            [_relation("r-ac", "a", "c")],
        )
        edges = reader.expand([("a", 1.0)], [1.0, 0.0], False, 10)
        self.assertEqual([edge.target_id for edge in edges], ["c"])
        self.assertEqual(edges[0].gate, 1.0)

    def test_uniform_gate_orders_by_weight(self):
        """Ohne Gate setzt die Abfrage 1.0 und sortiert nach `r.weight`."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [0.0, 1.0])],
            [_relation("r-ab", "a", "b", weight=1.0),
             _relation("r-ac", "a", "c", weight=5.0)],
        )
        edges = reader.expand([("a", 1.0)], [1.0, 0.0], False, 10)
        self.assertEqual([edge.target_id for edge in edges], ["c", "b"])
        self.assertEqual({edge.gate for edge in edges}, {1.0})

    def test_dimension_mismatch_drops_every_neighbour(self):
        """`size(dst.embedding) <> size($query_embedding)` faellt aus dem WHERE."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0])],
            [_relation("r-ab", "a", "b")],
        )
        self.assertEqual(reader.expand([("a", 1.0)], [1.0, 0.0, 0.0], True, 10), [])

    def test_expansion_is_undirected(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0])],
            [_relation("r-ab", "a", "b")],
        )
        edges = reader.expand([("b", 1.0)], [1.0, 0.0], True, 10)
        self.assertEqual([edge.target_id for edge in edges], ["a"])

    def test_self_loop_yields_one_edge(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0])], [_relation("r-aa", "a", "a")]
        )
        edges = reader.expand([("a", 1.0)], [1.0, 0.0], True, 10)
        self.assertEqual(len(edges), 1)

    def test_non_related_types_are_skipped(self):
        """Die Abfrage matcht `-[r:RELATED]-`, der Export jede Entity-Kante."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0])],
            [_relation("r-ab", "a", "b", native_type="referenced_in")],
        )
        self.assertEqual(reader.expand([("a", 1.0)], [1.0, 0.0], True, 10), [])

    def test_unknown_frontier_ids_are_silently_empty(self):
        reader = _reader([_entity("a", [1.0, 0.0])], [])
        self.assertEqual(reader.expand([("x", 1.0)], [1.0, 0.0], True, 10), [])

    def test_keywords_win_over_the_description(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [1.0, 0.0])],
            [_relation("r-ab", "a", "b", keywords=["gruendete"],
                       description="lange Beschreibung"),
             _relation("r-ac", "a", "c", description="lange Beschreibung")],
        )
        edges = {
            edge.target_id: edge.relation_description
            for edge in reader.expand([("a", 1.0)], [1.0, 0.0], True, 10)
        }
        self.assertEqual(edges["b"], "gruendete")
        self.assertEqual(edges["c"], "lange Beschreibung")


class ActiveEdgeTest(unittest.TestCase):
    def test_endpoints_come_back_lexicographically_ordered(self):
        """Die Abfrage dedupliziert per `source_id < target_id`, nicht nach
        der gespeicherten Richtung der Relation."""
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0])],
            [_relation("r-ba", "b", "a")],
        )
        edges, truncated = reader.get_active_edges({"a": 1.0, "b": 0.5}, 10)
        self.assertFalse(truncated)
        self.assertEqual(
            [(edge.source_id, edge.target_id) for edge in edges], [("a", "b")]
        )

    def test_inactive_neighbours_are_excluded(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [1.0, 0.0])],
            [_relation("r-ab", "a", "b"), _relation("r-ac", "a", "c")],
        )
        edges, _ = reader.get_active_edges({"a": 1.0, "b": 0.5}, 10)
        self.assertEqual([edge.relation_id for edge in edges], ["r-ab"])

    def test_self_loops_are_dropped(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0])], [_relation("r-aa", "a", "a")]
        )
        self.assertEqual(reader.get_active_edges({"a": 1.0}, 10), ([], False))

    def test_ranking_follows_mean_activation_then_weight(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [1.0, 0.0]), _entity("d", [1.0, 0.0])],
            [_relation("r-ab", "a", "b", weight=1.0),
             _relation("r-cd", "c", "d", weight=9.0),
             _relation("r-cd-2", "c", "d", weight=1.0)],
        )
        edges, _ = reader.get_active_edges(
            {"a": 1.0, "b": 1.0, "c": 0.4, "d": 0.4}, 10
        )
        self.assertEqual(
            [edge.relation_id for edge in edges], ["r-ab", "r-cd", "r-cd-2"]
        )

    def test_truncation_is_reported(self):
        reader = _reader(
            [_entity("a", [1.0, 0.0]), _entity("b", [1.0, 0.0]),
             _entity("c", [1.0, 0.0])],
            [_relation("r-ab", "a", "b"), _relation("r-ac", "a", "c")],
        )
        edges, truncated = reader.get_active_edges(
            {"a": 1.0, "b": 0.5, "c": 0.5}, 1
        )
        self.assertEqual(len(edges), 1)
        self.assertTrue(truncated)

    def test_empty_input_is_not_truncated(self):
        reader = _reader([_entity("a", [1.0, 0.0])], [])
        self.assertEqual(reader.get_active_edges({}, 10), ([], False))
        self.assertEqual(reader.get_active_edges({"a": 1.0}, 0), ([], False))


if __name__ == "__main__":
    unittest.main()
