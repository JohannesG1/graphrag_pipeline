from __future__ import annotations

import unittest

import numpy as np

from lab.snapshot import build_snapshot
from lab.storage import SnapshotLightRagStorage
from lab.synthetic import build_synthetic_snapshot
from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)
from lightRag.storage import LightRagStorage


def _document() -> LightRagDocument:
    return LightRagDocument(id="d", name="D", content_hash="h")


def _chunk(chunk_id: str, position: int, vector, text="t") -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id, document_id="d", document_name=f"Doc {chunk_id}",
        position=position, text=text, embedding=list(vector),
    )


def _entity(entity_id, name, chunk_ids, vector) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id, name=name, description="",
        source_chunk_ids=list(chunk_ids), embedding=list(vector),
    )


def _relation(
    relation_id, source, target, vector, triple=None, weight=1.0,
    mention_count=1, chunk_ids=(),
) -> LightRagRelation:
    return LightRagRelation(
        id=relation_id, source_entity_id=source, target_entity_id=target,
        source_name=source, target_name=target,
        description=f"{source}->{target}", weight=weight,
        mention_count=mention_count, source_chunk_ids=list(chunk_ids),
        embedding=list(vector),
        triple_embedding=list(triple if triple is not None else []),
    )


class ProtocolCoverageTest(unittest.TestCase):
    def test_every_protocol_method_exists(self):
        """Eine fehlende Methode faellt sonst erst mitten im Benchmark auf."""
        snapshot, _ = build_synthetic_snapshot(dimensions=16)
        storage = SnapshotLightRagStorage(snapshot)
        expected = [
            name
            for name, value in vars(LightRagStorage).items()
            if callable(value) and not name.startswith("_")
        ]
        self.assertIn("get_graph_chunk_candidates", expected)
        missing = [name for name in expected if not hasattr(storage, name)]
        self.assertEqual(missing, [])

    def test_write_methods_refuse(self):
        snapshot, _ = build_synthetic_snapshot(dimensions=16)
        storage = SnapshotLightRagStorage(snapshot)
        with self.assertRaises(NotImplementedError):
            storage.upsert_entity(
                LightRagEntity(id="x", name="x", description="")
            )
        with self.assertRaises(NotImplementedError):
            storage.mark_document_complete(_document())


class ScoreConventionTest(unittest.TestCase):
    """Die Skala, auf der `min_score` und die Passage-Normierung arbeiten."""

    def _storage(self, convention):
        chunks = [_chunk("c1", 0, [1.0, 0.0]), _chunk("c2", 1, [0.0, 1.0])]
        snapshot = build_snapshot(
            [_document()], chunks, [], [], embedding_dimensions=2,
            score_convention=convention,
        )
        return SnapshotLightRagStorage(snapshot)

    def test_neo4j_convention_maps_orthogonal_to_one_half(self):
        hits = self._storage("neo4j").search_chunks_by_vector([1.0, 0.0], top_k=2)
        by_id = {hit.id: hit.score for hit in hits}
        self.assertAlmostEqual(by_id["c1"], 1.0, places=5)
        self.assertAlmostEqual(by_id["c2"], 0.5, places=5)

    def test_raw_convention_maps_orthogonal_to_zero(self):
        hits = self._storage("raw").search_chunks_by_vector([1.0, 0.0], top_k=2)
        by_id = {hit.id: hit.score for hit in hits}
        self.assertAlmostEqual(by_id["c1"], 1.0, places=5)
        self.assertAlmostEqual(by_id["c2"], 0.0, places=5)


class EntityNameCollapsingTest(unittest.TestCase):
    """Der Unterschied zum Test-Double: gleichnamige Entitaeten kollabieren."""

    def _storage(self):
        entities = [
            _entity("e-b", "Titan", ["c1"], [1.0, 0.0]),
            _entity("e-a", "titan", ["c2"], [0.99, 0.14]),
            _entity("e-c", "Saturn", ["c3"], [0.0, 1.0]),
        ]
        chunks = [_chunk(f"c{i}", i, [1.0, 0.0]) for i in (1, 2, 3)]
        snapshot = build_snapshot(
            [_document()], chunks, entities, [], embedding_dimensions=2
        )
        return SnapshotLightRagStorage(snapshot)

    def test_aliases_share_one_slot(self):
        hits = self._storage().search_entities([[1.0, 0.0]], top_k=2, min_score=0.0)
        self.assertEqual(len(hits), 2)
        self.assertEqual([hit.id for hit in hits], ["e-b", "e-c"])

    def test_best_scoring_alias_wins(self):
        hits = self._storage().search_entities([[0.99, 0.14]], top_k=1, min_score=0.0)
        self.assertEqual(hits[0].id, "e-a")


class RankingTieBreakTest(unittest.TestCase):
    def test_equal_scores_are_broken_by_id(self):
        """Ohne ID-Tiebreak entscheidet die Zeilenreihenfolge - und damit Zufall."""
        chunks = [
            _chunk("c-zulu", 0, [1.0, 0.0]),
            _chunk("c-alpha", 1, [1.0, 0.0]),
            _chunk("c-mike", 2, [1.0, 0.0]),
        ]
        snapshot = build_snapshot(
            [_document()], chunks, [], [], embedding_dimensions=2
        )
        storage = SnapshotLightRagStorage(snapshot)
        hits = storage.search_chunks_by_vector([1.0, 0.0], top_k=2)
        self.assertEqual([hit.id for hit in hits], ["c-alpha", "c-mike"])


class RelationSearchTest(unittest.TestCase):
    def _snapshot(self, with_triples: bool):
        entities = [
            _entity("e1", "A", ["c1"], [1.0, 0.0]),
            _entity("e2", "B", ["c1"], [0.0, 1.0]),
        ]
        triple = [0.0, 1.0] if with_triples else []
        relations = [
            _relation("r1", "e1", "e2", [1.0, 0.0], triple=triple, chunk_ids=["c1"])
        ]
        return build_snapshot(
            [_document()], [_chunk("c1", 0, [1.0, 0.0])], entities, relations,
            embedding_dimensions=2,
        )

    def test_triple_search_uses_the_triple_vector(self):
        storage = SnapshotLightRagStorage(self._snapshot(with_triples=True))
        hits = storage.search_relation_triples([[0.0, 1.0]], top_k=1, min_score=0.0)
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)

    def test_triple_search_falls_back_to_description_vectors(self):
        """Ein Index von vor `tripleEmbedding` darf nicht leer zurueckkommen."""
        storage = SnapshotLightRagStorage(self._snapshot(with_triples=False))
        hits = storage.search_relation_triples([[1.0, 0.0]], top_k=1, min_score=0.0)
        self.assertEqual([hit.id for hit in hits], ["r1"])


class RelationsForEntitiesTest(unittest.TestCase):
    def _storage(self):
        """Aufgebaut so, dass Grad- und Spezifitaetsordnung sich unterscheiden.

        Waeren beide Reihenfolgen gleich, koennte der Test nicht zeigen, dass
        `use_specificity` ueberhaupt etwas aendert.
        """
        entities = [
            _entity("hub", "Hub", ["c1"], [1.0, 0.0]),
            _entity("leaf", "Leaf", ["c1"], [0.0, 1.0]),
            _entity("other", "Other", ["c1"], [0.7, 0.7]),
            _entity("extra", "Extra", ["c1"], [0.5, 0.5]),
        ]
        relations = [
            _relation("r-a", "hub", "leaf", [1.0, 0.0],
                      weight=1.0, mention_count=9),
            _relation("r-b", "hub", "other", [1.0, 0.0],
                      weight=1.0, mention_count=1),
            _relation("r-c", "leaf", "extra", [1.0, 0.0],
                      weight=1.0, mention_count=5),
        ]
        snapshot = build_snapshot(
            [_document()], [_chunk("c1", 0, [1.0, 0.0])], entities, relations,
            embedding_dimensions=2,
        )
        return SnapshotLightRagStorage(snapshot)

    def test_degree_preference_is_the_default(self):
        # r-a beruehrt leaf (Grad 2), r-b nur other (Grad 1).
        result = self._storage().get_relations_for_entities(["hub"], limit=3)
        self.assertEqual([item.id for item in result], ["r-a", "r-b"])

    def test_specificity_prefers_low_mention_counts(self):
        result = self._storage().get_relations_for_entities(
            ["hub"], limit=3, use_specificity=True
        )
        self.assertEqual([item.id for item in result], ["r-b", "r-a"])

    def test_source_chunks_are_stripped_like_neo4j(self):
        """Neo4j liest hier mit `include_sources=False` - die Liste bleibt leer."""
        result = self._storage().get_relations_for_entities(["hub"], limit=3)
        self.assertTrue(all(not item.source_chunk_ids for item in result))


class GraphChunkCandidateTest(unittest.TestCase):
    def test_entity_source_ids_are_capped_like_neo4j(self):
        """Neo4j liest `lightRagSourceChunkIds`, also die gekappte Liste."""
        chunks = [_chunk(f"c{i}", i, [1.0, 0.0]) for i in range(5)]
        entity = _entity("e1", "A", [f"c{i}" for i in range(5)], [1.0, 0.0])
        snapshot = build_snapshot(
            [_document()], chunks, [entity], [], embedding_dimensions=2,
            max_source_ids_per_entity=2,
        )
        storage = SnapshotLightRagStorage(snapshot)
        candidates = storage.get_graph_chunk_candidates(
            ["e1"], [], [1.0, 0.0],
            chunks_per_entity=5, chunks_per_relation=5, max_candidates=10,
        )
        # FIFO-Kappung behaelt die letzten zwei.
        self.assertEqual(
            sorted(item.chunk_id for item in candidates), ["c3", "c4"]
        )

    def test_relation_without_sources_uses_shared_entity_chunks(self):
        chunks = [_chunk(f"c{i}", i, [1.0, 0.0]) for i in range(3)]
        entities = [
            _entity("e1", "A", ["c0", "c1"], [1.0, 0.0]),
            _entity("e2", "B", ["c1", "c2"], [0.0, 1.0]),
        ]
        relations = [_relation("r1", "e1", "e2", [1.0, 0.0], chunk_ids=[])]
        snapshot = build_snapshot(
            [_document()], chunks, entities, relations, embedding_dimensions=2
        )
        storage = SnapshotLightRagStorage(snapshot)
        candidates = storage.get_graph_chunk_candidates(
            [], ["r1"], [1.0, 0.0],
            chunks_per_entity=5, chunks_per_relation=5, max_candidates=10,
        )
        self.assertEqual([item.chunk_id for item in candidates], ["c1"])


class InMemoryDoubleAgreementTest(unittest.TestCase):
    """Wo Snapshot und vorhandenes Test-Double uebereinstimmen muessen.

    Das Double ist die Referenz fuer die reine Auswahllogik. Mit
    `score_convention="raw"` und ohne gleichnamige Entitaeten duerfen beide
    Implementierungen nicht auseinanderlaufen - jede Abweichung hier waere
    ein Fehler im Snapshot-Storage und keine bewusste Anpassung an Neo4j.
    """

    def setUp(self):
        import sys
        from pathlib import Path

        support = Path(__file__).resolve().parents[1] / "lightRag"
        if str(support) not in sys.path:
            sys.path.insert(0, str(support))
        from test_support import InMemoryLightRagStorage

        self.double = InMemoryLightRagStorage()
        rng = np.random.default_rng(20260824)
        self.chunks = [
            _chunk(f"c{i}", i, rng.normal(size=8).tolist()) for i in range(12)
        ]
        self.entities = [
            _entity(
                f"e{i}", f"Name {i}", [f"c{i}", f"c{(i + 1) % 12}"],
                rng.normal(size=8).tolist(),
            )
            for i in range(10)
        ]
        self.relations = [
            _relation(
                f"r{i}", f"e{i}", f"e{(i + 3) % 10}", rng.normal(size=8).tolist(),
                triple=rng.normal(size=8).tolist(),
                weight=float(1 + i % 4), mention_count=1 + i % 5,
                chunk_ids=[f"c{i}"],
            )
            for i in range(10)
        ]
        for chunk in self.chunks:
            self.double.chunks[chunk.id] = chunk
        for entity in self.entities:
            self.double.entities[entity.id] = entity
        for relation in self.relations:
            self.double.relations[relation.id] = relation

        snapshot = build_snapshot(
            [_document()], self.chunks, self.entities, self.relations,
            embedding_dimensions=8, score_convention="raw",
        )
        self.storage = SnapshotLightRagStorage(snapshot)
        self.query = rng.normal(size=8).tolist()

    def test_relation_search_agrees(self):
        expected = self.double.search_relations([self.query], 5, 0.0)
        actual = self.storage.search_relations([self.query], 5, 0.0)
        self.assertEqual([hit.id for hit in actual], [hit.id for hit in expected])
        for left, right in zip(actual, expected):
            self.assertAlmostEqual(left.score, right.score, places=5)

    def test_chunk_search_agrees(self):
        expected = self.double.search_chunks_by_vector(self.query, 5)
        actual = self.storage.search_chunks_by_vector(self.query, 5)
        self.assertEqual([hit.id for hit in actual], [hit.id for hit in expected])

    def test_entity_search_agrees_when_names_are_unique(self):
        expected = self.double.search_entities([self.query], 5, 0.0)
        actual = self.storage.search_entities([self.query], 5, 0.0)
        self.assertEqual([hit.id for hit in actual], [hit.id for hit in expected])

    def test_relations_for_entities_agree(self):
        for specificity in (False, True):
            with self.subTest(use_specificity=specificity):
                expected = self.double.get_relations_for_entities(
                    ["e0", "e3"], limit=6, use_specificity=specificity
                )
                actual = self.storage.get_relations_for_entities(
                    ["e0", "e3"], limit=6, use_specificity=specificity
                )
                self.assertEqual(
                    [item.id for item in actual], [item.id for item in expected]
                )

    def test_graph_chunk_candidates_agree(self):
        expected = self.double.get_graph_chunk_candidates(
            ["e0", "e1"], ["r0"], self.query, 3, 3, 10
        )
        actual = self.storage.get_graph_chunk_candidates(
            ["e0", "e1"], ["r0"], self.query, 3, 3, 10
        )
        self.assertEqual(
            [item.chunk_id for item in actual], [item.chunk_id for item in expected]
        )
        self.assertEqual(
            [item.supporting_item_ids for item in actual],
            [item.supporting_item_ids for item in expected],
        )


if __name__ == "__main__":
    unittest.main()
