from __future__ import annotations

import unittest

import numpy as np

from lab.snapshot import build_snapshot
from lab.synthetic import build_synthetic_snapshot
from lab.transform import (
    cap_entity_sources,
    drop_weak_relations,
    merge_alias_entities,
    transform_snapshot,
)
from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)


def _document() -> LightRagDocument:
    return LightRagDocument(id="d", name="D", content_hash="h")


def _chunk(chunk_id: str, position: int) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id, document_id="d", document_name=f"Doc {chunk_id}",
        position=position, text="t", embedding=[1.0, 0.0],
    )


def _entity(entity_id, name, sources, vector=(0.0, 1.0)) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id, name=name, description="",
        source_chunk_ids=list(sources), embedding=list(vector),
    )


def _relation(relation_id, source, target, mentions=1, sources=()) -> LightRagRelation:
    return LightRagRelation(
        id=relation_id, source_entity_id=source, target_entity_id=target,
        source_name=source, target_name=target, description="r",
        mention_count=mentions, source_chunk_ids=list(sources),
        embedding=[1.0, 0.0], triple_embedding=[0.0, 1.0],
    )


class TransformBasicsTest(unittest.TestCase):
    def test_vectors_survive_the_round_trip(self):
        """Ohne die Vektoren waere der abgeleitete Snapshot nicht vergleichbar."""
        original, _ = build_synthetic_snapshot(dimensions=16)
        derived = transform_snapshot(original)
        for kind in ("chunk", "entity", "relation", "relation_triple"):
            np.testing.assert_allclose(
                derived.vectors[kind].matrix,
                original.vectors[kind].matrix,
                rtol=0, atol=0,
            )

    def test_relations_into_removed_entities_are_dropped(self):
        """Eine Kante auf einen entfernten Knoten waere ein Knoten ohne Daten."""
        snapshot = build_snapshot(
            [_document()], [_chunk("c1", 0)],
            [_entity("e1", "A", ["c1"]), _entity("e2", "B", ["c1"])],
            [_relation("r1", "e1", "e2")],
            embedding_dimensions=2,
        )
        derived = transform_snapshot(
            snapshot, entities=lambda items: [items[0]]
        )
        self.assertEqual([item.id for item in derived.entities], ["e1"])
        self.assertEqual(derived.relations, [])

    def test_manifest_records_the_provenance(self):
        original, _ = build_synthetic_snapshot(dimensions=8)
        derived = transform_snapshot(original, notes="Testableitung")
        self.assertTrue(derived.manifest.source.startswith("transform:"))
        self.assertEqual(derived.manifest.notes, "Testableitung")


class DropWeakRelationsTest(unittest.TestCase):
    def test_relations_below_the_threshold_disappear(self):
        snapshot = build_snapshot(
            [_document()], [_chunk("c1", 0)],
            [_entity("e1", "A", ["c1"]), _entity("e2", "B", ["c1"])],
            [
                _relation("r-weak", "e1", "e2", mentions=1),
                _relation("r-strong", "e1", "e2", mentions=4),
            ],
            embedding_dimensions=2,
        )
        derived = transform_snapshot(snapshot, relations=drop_weak_relations(2))
        self.assertEqual([item.id for item in derived.relations], ["r-strong"])

    def test_threshold_below_one_is_rejected(self):
        with self.assertRaises(ValueError):
            drop_weak_relations(0)


class CapEntitySourcesTest(unittest.TestCase):
    def test_fifo_cap_keeps_the_newest(self):
        snapshot = build_snapshot(
            [_document()], [_chunk(f"c{i}", i) for i in range(4)],
            [_entity("e1", "A", ["c0", "c1", "c2", "c3"])], [],
            embedding_dimensions=2,
        )
        derived = transform_snapshot(snapshot, entities=cap_entity_sources(2))
        self.assertEqual(derived.entities[0].source_chunk_ids, ["c2", "c3"])

    def test_limit_below_one_is_rejected(self):
        with self.assertRaises(ValueError):
            cap_entity_sources(0)


class MergeAliasEntitiesTest(unittest.TestCase):
    def _snapshot(self):
        return build_snapshot(
            [_document()], [_chunk(f"c{i}", i) for i in range(3)],
            [
                _entity("e-titan-big", "Titan", ["c0", "c1"]),
                _entity("e-titan-small", "titan", ["c2"]),
                _entity("e-saturn", "Saturn", ["c0"]),
            ],
            [
                _relation("r1", "e-titan-small", "e-saturn"),
                _relation("r2", "e-titan-big", "e-titan-small"),
            ],
            embedding_dimensions=2,
        )

    def test_aliases_collapse_onto_the_richest_node(self):
        derived = merge_alias_entities(self._snapshot())
        self.assertEqual(
            sorted(item.id for item in derived.entities),
            ["e-saturn", "e-titan-big"],
        )

    def test_source_chunks_are_pooled(self):
        derived = merge_alias_entities(self._snapshot())
        titan = next(item for item in derived.entities if item.id == "e-titan-big")
        self.assertEqual(sorted(titan.source_chunk_ids), ["c0", "c1", "c2"])

    def test_relations_are_rewritten_onto_the_survivor(self):
        derived = merge_alias_entities(self._snapshot())
        relation = next(item for item in derived.relations if item.id == "r1")
        self.assertEqual(relation.source_entity_id, "e-titan-big")

    def test_relations_between_aliases_become_self_loops_and_vanish(self):
        derived = merge_alias_entities(self._snapshot())
        self.assertNotIn("r2", {item.id for item in derived.relations})

    def test_survivors_keep_their_embeddings(self):
        """Ohne Vektor faellt der Knoten aus jeder Suche - stiller Totalausfall."""
        derived = merge_alias_entities(self._snapshot())
        self.assertTrue(bool(derived.vectors["entity"].usable.all()))

    def test_a_snapshot_without_aliases_is_unchanged(self):
        original, _ = build_synthetic_snapshot(dimensions=8)
        derived = merge_alias_entities(original)
        self.assertEqual(len(derived.entities), len(original.entities))
        self.assertEqual(len(derived.relations), len(original.relations))


if __name__ == "__main__":
    unittest.main()
