from __future__ import annotations

import tempfile
import unittest

import numpy as np

from lab.export_neo4j import export_snapshot
from lab.snapshot import load_snapshot
from lab.storage import SnapshotLightRagStorage


DIMENSIONS = 4


class FakeConnection:
    """Antwortet auf die Zaehl- und Seitenabfragen des Exporters.

    Prueft die Mechanik - Paginierung, Modellvalidierung, memmap-Befuellung,
    Manifest -, nicht die Cypher-Abfragen selbst. Die sind gegen
    `lightRag/storage.py` abgeglichen, aber gegen keine laufende Datenbank;
    das klaert erst `test_neo4j_conformance.py`.
    """

    def __init__(self, documents, chunks, entities, relations) -> None:
        self.rows = {
            "documents": documents,
            "chunks": chunks,
            "entities": entities,
            "relations": relations,
        }
        self.pages: list[tuple[str, int, int]] = []

    def execute_query(self, query: str, params: dict | None = None):
        kind = self._kind(query)
        if "count(" in query:
            return [{"total": len(self.rows[kind])}]
        params = params or {}
        skip, limit = params["skip"], params["limit"]
        self.pages.append((kind, skip, limit))
        return [dict(row) for row in self.rows[kind][skip:skip + limit]]

    @staticmethod
    def _kind(query: str) -> str:
        if "(d:Document)" in query:
            return "documents"
        if "(c:Chunk)" in query:
            return "chunks"
        if "-[r]->" in query:
            return "relations"
        return "entities"


def _vector(seed: int) -> list[float]:
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=DIMENSIONS)
    return (vector / np.linalg.norm(vector)).tolist()


def _fixture():
    documents = [
        {
            "id": f"doc{i}", "name": f"Titel {i}", "content_hash": f"h{i}",
            "content_summary": "", "content_length": 10,
            "created_at": "2026-08-24T00:00:00+00:00", "index_version": 6,
        }
        for i in range(3)
    ]
    chunks = [
        {
            "id": f"chunk{i}", "document_id": f"doc{i}",
            "document_name": f"Titel {i}", "position": 0,
            "text": f"Text {i}", "embedding": _vector(100 + i),
            "index_version": 6,
        }
        for i in range(3)
    ]
    entities = [
        {
            "id": f"ent{i}", "name": f"Entitaet {i}", "description": "",
            "description_fragments": [], "source_chunk_ids": [f"chunk{i}"],
            "embedding": _vector(200 + i), "index_version": 6,
        }
        for i in range(4)
    ]
    relations = [
        {
            "id": f"rel{i}", "source_entity_id": f"ent{i}",
            "target_entity_id": f"ent{i + 1}", "source_name": f"Entitaet {i}",
            "target_name": f"Entitaet {i + 1}", "description": "verbunden",
            "description_fragments": [], "keywords": ["a"],
            "native_type": "RELATED", "weight": 1.0 + i, "mention_count": 1 + i,
            "source_chunk_ids": [f"chunk{min(i, 2)}"],
            "embedding": _vector(300 + i),
            "triple_embedding": _vector(400 + i), "index_version": 6,
        }
        for i in range(3)
    ]
    return documents, chunks, entities, relations


class ExporterMechanicsTest(unittest.TestCase):
    def setUp(self):
        self.connection = FakeConnection(*_fixture())

    def _export(self, directory, **kwargs):
        return export_snapshot(
            self.connection, directory,
            embedding_dimensions=DIMENSIONS, progress=lambda message: None,
            **kwargs,
        )

    def test_exported_snapshot_loads_and_matches_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory)
            snapshot = load_snapshot(directory)
        counts = snapshot.describe()["counts"]
        self.assertEqual(counts["documents"], 3)
        self.assertEqual(counts["chunks"], 3)
        self.assertEqual(counts["entities"], 4)
        self.assertEqual(counts["relations"], 3)

    def test_entity_types_survive_export_and_memory_loading(self):
        self.connection.rows["entities"][0]["entity_type"] = "singer"
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory)
            snapshot = load_snapshot(directory, mmap=False)
        storage = SnapshotLightRagStorage(snapshot)

        self.assertEqual(storage.get_entity("ent0").entity_type, "singer")
        self.assertIsNone(storage.get_entity("ent1").entity_type)
        self.assertEqual(
            [entity.entity_type for entity in storage.get_entities(["ent0", "ent1"])],
            ["singer", None],
        )

    def test_triple_embeddings_survive_the_export(self):
        """`_RELATION_RETURN_QUERY` liefert sie nicht - der Export muss es tun."""
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory)
            snapshot = load_snapshot(directory)
        self.assertTrue(bool(snapshot.vectors["relation_triple"].usable.all()))
        storage = SnapshotLightRagStorage(snapshot)
        hits = storage.search_relation_triples([_vector(400)], 1, 0.0)
        self.assertEqual(hits[0].id, "rel0")

    def test_paging_covers_every_row(self):
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory, page_size=2)
            snapshot = load_snapshot(directory)
        self.assertEqual(len(snapshot.entities), 4)
        entity_pages = [item for item in self.connection.pages if item[0] == "entities"]
        self.assertGreater(len(entity_pages), 1)

    def test_vector_of_wrong_length_is_marked_unusable(self):
        documents, chunks, entities, relations = _fixture()
        chunks[1]["embedding"] = [1.0, 0.0]
        self.connection = FakeConnection(documents, chunks, entities, relations)
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory)
            snapshot = load_snapshot(directory)
        np.testing.assert_array_equal(
            snapshot.vectors["chunk"].usable, np.array([True, False, True])
        )

    def test_manifest_records_vector_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory, notes="Testlauf")
            snapshot = load_snapshot(directory)
        self.assertEqual(snapshot.manifest.source, "neo4j-export")
        self.assertEqual(snapshot.manifest.notes, "Testlauf")
        self.assertEqual(snapshot.manifest.counts["entities"], 4)

    def test_float16_export_is_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            self._export(directory, vector_dtype="float16")
            snapshot = load_snapshot(directory)
        self.assertEqual(snapshot.manifest.vector_dtype, "float16")
        self.assertEqual(snapshot.vectors["chunk"].matrix.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
