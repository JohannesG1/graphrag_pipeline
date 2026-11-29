from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.snapshot import (
    SNAPSHOT_FORMAT_VERSION,
    GraphSnapshot,
    SnapshotManifest,
    build_snapshot,
    load_snapshot,
    save_snapshot,
)
from lab.synthetic import build_synthetic_snapshot
from lightRag.models import LightRagChunk, LightRagDocument, LightRagEntity


class SnapshotRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.snapshot, _ = build_synthetic_snapshot(dimensions=32)

    def test_synthetic_snapshot_is_populated(self):
        counts = self.snapshot.describe()["counts"]
        self.assertGreater(counts["chunks"], 10)
        self.assertGreater(counts["entities"], 10)
        self.assertGreater(counts["relations"], 10)
        self.assertEqual(counts["chunks"], counts["chunk_vectors"])
        self.assertEqual(counts["relations"], counts["relation_triple_vectors"])

    def test_round_trip_preserves_records_and_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            save_snapshot(self.snapshot, directory)
            restored = load_snapshot(directory)

        self.assertEqual(
            [item.id for item in restored.chunks],
            [item.id for item in self.snapshot.chunks],
        )
        self.assertEqual(
            [item.id for item in restored.relations],
            [item.id for item in self.snapshot.relations],
        )
        for kind in ("chunk", "entity", "relation", "relation_triple"):
            np.testing.assert_allclose(
                restored.vectors[kind].matrix,
                self.snapshot.vectors[kind].matrix,
                rtol=0,
                atol=0,
            )
            np.testing.assert_array_equal(
                restored.vectors[kind].usable, self.snapshot.vectors[kind].usable
            )

    def test_records_carry_no_embeddings(self):
        """Vektoren gehoeren in die Matrix, nicht doppelt in die JSONL."""
        self.assertTrue(all(not item.embedding for item in self.snapshot.chunks))
        self.assertTrue(all(not item.embedding for item in self.snapshot.entities))
        self.assertTrue(
            all(not item.triple_embedding for item in self.snapshot.relations)
        )

    def test_manifest_is_written_and_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            save_snapshot(self.snapshot, directory)
            payload = json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8")
            )
        self.assertEqual(payload["format_version"], SNAPSHOT_FORMAT_VERSION)
        self.assertEqual(payload["embedding_dimensions"], 32)
        self.assertEqual(payload["score_convention"], "neo4j")

    def test_unknown_format_version_is_rejected(self):
        with self.assertRaises(ValueError):
            SnapshotManifest.from_json({"format_version": 999})

    def test_float16_snapshot_loses_precision_but_stays_aligned(self):
        """float16 halbiert die Datei und kostet ~1e-3 Genauigkeit im Kosinus.

        Der Test haelt die Groessenordnung fest, damit spaeter niemand
        ueberrascht ist, wenn ein Konformitaetsvergleich mit float16 an
        Gleichstaenden scheitert.
        """
        small, _ = build_synthetic_snapshot(dimensions=32, vector_dtype="float16")
        with tempfile.TemporaryDirectory() as directory:
            save_snapshot(small, directory)
            restored = load_snapshot(directory)
        deviation = np.abs(
            restored.vectors["chunk"].matrix - self.snapshot.vectors["chunk"].matrix
        ).max()
        self.assertLess(float(deviation), 1e-2)
        self.assertGreater(float(deviation), 0.0)


class SnapshotValidationTest(unittest.TestCase):
    def test_vector_block_row_mismatch_is_rejected(self):
        snapshot, _ = build_synthetic_snapshot(dimensions=8)
        broken = dict(snapshot.vectors)
        broken["entity"] = snapshot.vectors["chunk"]
        with self.assertRaises(ValueError):
            GraphSnapshot(
                manifest=snapshot.manifest,
                documents=snapshot.documents,
                chunks=snapshot.chunks,
                entities=snapshot.entities,
                relations=snapshot.relations,
                vectors=broken,
            )

    def test_missing_embedding_is_marked_unusable(self):
        document = LightRagDocument(id="d", name="D", content_hash="h")
        chunks = [
            LightRagChunk(
                id="c1", document_id="d", document_name="D", position=0,
                text="mit Vektor", embedding=[1.0, 0.0],
            ),
            LightRagChunk(
                id="c2", document_id="d", document_name="D", position=1,
                text="ohne Vektor",
            ),
        ]
        snapshot = build_snapshot([document], chunks, [], [], embedding_dimensions=2)
        np.testing.assert_array_equal(
            snapshot.vectors["chunk"].usable, np.array([True, False])
        )

    def test_zero_vector_counts_as_unusable(self):
        """Ein Nullvektor hat keine Richtung - er darf keine Treffer erzeugen."""
        document = LightRagDocument(id="d", name="D", content_hash="h")
        entity = LightRagEntity(
            id="e", name="E", description="", embedding=[0.0, 0.0]
        )
        snapshot = build_snapshot(
            [document], [], [entity], [], embedding_dimensions=2
        )
        self.assertFalse(bool(snapshot.vectors["entity"].usable[0]))

    def test_wrong_dimension_is_rejected_loudly(self):
        document = LightRagDocument(id="d", name="D", content_hash="h")
        chunk = LightRagChunk(
            id="c", document_id="d", document_name="D", position=0,
            text="t", embedding=[1.0, 0.0, 0.0],
        )
        with self.assertRaises(ValueError):
            build_snapshot([document], [chunk], [], [], embedding_dimensions=2)


if __name__ == "__main__":
    unittest.main()
