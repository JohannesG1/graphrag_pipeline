from __future__ import annotations

import unittest

from lab.graph_reader import SnapshotGraphReader
from lab.snapshot import build_snapshot
from lab.synthetic import build_synthetic_snapshot
from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)


class SnapshotGraphReaderTest(unittest.TestCase):
    def test_edges_carry_relation_weight(self):
        snapshot, _ = build_synthetic_snapshot(dimensions=8)
        reader = SnapshotGraphReader(snapshot)
        by_pair = {
            (source, target): weight
            for source, target, weight in reader.get_entity_relation_edges()
        }
        for relation in snapshot.relations:
            key = (relation.source_entity_id, relation.target_entity_id)
            self.assertIn(key, by_pair)
            self.assertAlmostEqual(by_pair[key], relation.weight)

    def test_self_loops_are_dropped_like_in_cypher(self):
        """Die Cypher-Abfrage filtert `elementId(source) <> elementId(target)`."""
        document = LightRagDocument(id="d", name="D", content_hash="h")
        chunk = LightRagChunk(
            id="c", document_id="d", document_name="D", position=0,
            text="t", embedding=[1.0, 0.0],
        )
        entity = LightRagEntity(
            id="e", name="E", description="", source_chunk_ids=["c"],
            embedding=[1.0, 0.0],
        )
        loop = LightRagRelation(
            id="r", source_entity_id="e", target_entity_id="e",
            source_name="E", target_name="E", description="self",
            embedding=[1.0, 0.0],
        )
        snapshot = build_snapshot(
            [document], [chunk], [entity], [loop], embedding_dimensions=2
        )
        self.assertEqual(SnapshotGraphReader(snapshot).get_entity_relation_edges(), [])

    def test_entities_without_sources_are_omitted(self):
        """Die Cypher-Abfrage laesst leere `source_chunk_ids` fallen."""
        document = LightRagDocument(id="d", name="D", content_hash="h")
        entities = [
            LightRagEntity(id="with", name="W", description="",
                           source_chunk_ids=["c"], embedding=[1.0, 0.0]),
            LightRagEntity(id="without", name="X", description="",
                           embedding=[0.0, 1.0]),
        ]
        chunk = LightRagChunk(
            id="c", document_id="d", document_name="D", position=0,
            text="t", embedding=[1.0, 0.0],
        )
        snapshot = build_snapshot(
            [document], [chunk], entities, [], embedding_dimensions=2
        )
        sources = SnapshotGraphReader(snapshot).get_entity_chunk_sources()
        self.assertEqual(sorted(sources), ["with"])

    def test_returned_collections_are_copies(self):
        """`graph_cache` baut daraus seinen Graphen - Mutation waere fatal."""
        snapshot, _ = build_synthetic_snapshot(dimensions=8)
        reader = SnapshotGraphReader(snapshot)
        sources = reader.get_entity_chunk_sources()
        first_key = next(iter(sources))
        sources[first_key].append("bogus")
        self.assertNotIn("bogus", reader.get_entity_chunk_sources()[first_key])


if __name__ == "__main__":
    unittest.main()
