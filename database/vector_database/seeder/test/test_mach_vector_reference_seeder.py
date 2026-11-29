from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from mach_vector_reference import mach_vector_folder_seeder as seeder
from mach_vector_reference import inspect_mach_chunking as inspection


class _FakeChunker:
    def split(self, text: str) -> list[str]:
        return [f"chunk: {text}"]


class _FakeEmbedder:
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    def batch_encode_documents(self, documents: list[str]) -> list[list[float]]:
        self.inputs.append(documents)
        return [[float(index)] for index in range(len(documents))]


class _FakeCollection:
    def __init__(self) -> None:
        self.deleted: list[dict[str, str]] = []
        self.upserts: list[dict] = []

    def delete(self, *, where: dict[str, str]) -> None:
        self.deleted.append(where)

    def upsert(self, **kwargs) -> None:
        self.upserts.append(kwargs)


class MachVectorReferenceSeederTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = seeder.SeederConfig(
            chroma_host="localhost",
            chroma_port=8000,
            collection_name="test",
            max_file_size_bytes=1024,
            chroma_batch_size=1,
        )

    def test_documents_are_found_recursively_and_binary_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            (nested / "guide.adoc").write_text("Text", encoding="utf-8")
            (root / "image.png").write_bytes(b"\x89PNG\x00")

            documents, skipped = seeder.chunk_documents(root, self.config, _FakeChunker())

        self.assertEqual(documents, [seeder.ChunkedDocument("nested/guide.adoc", ["chunk: Text"])])
        self.assertEqual(skipped, ["image.png"])

    def test_graph_embedding_text_includes_relative_document_name(self) -> None:
        collection = _FakeCollection()
        embedder = _FakeEmbedder()
        document = seeder.ChunkedDocument("module/guide.adoc", ["first", "second"])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            count = seeder.index_document(collection, document, embedder, self.config)

        self.assertEqual(count, 2)
        self.assertEqual(embedder.inputs, [["module/guide.adoc\nfirst", "module/guide.adoc\nsecond"]])
        self.assertEqual(collection.deleted, [{"source_path": "module/guide.adoc"}])
        self.assertEqual([item["documents"] for item in collection.upserts], [["first"], ["second"]])
        self.assertEqual(collection.upserts[0]["metadatas"][0]["title"], "module/guide.adoc")
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "indexed chunk [1/2]: module/guide.adoc",
                "indexed chunk [2/2]: module/guide.adoc",
            ],
        )

    def test_chunk_id_is_stable_and_distinguishes_positions(self) -> None:
        self.assertEqual(seeder.chunk_id("module/guide.adoc", 0), seeder.chunk_id("module/guide.adoc", 0))
        self.assertNotEqual(seeder.chunk_id("module/guide.adoc", 0), seeder.chunk_id("module/guide.adoc", 1))

    def test_chunker_defaults_match_the_graph_docling_configuration(self) -> None:
        chunker = seeder.MachDoclingChunker()

        self.assertEqual(chunker.chunk_size, 1000)
        self.assertEqual(chunker.overlap, 100)
        self.assertTrue(chunker.merge_peers)
        self.assertFalse(chunker.include_headings)

    def test_table_extraction_and_normalization_preserve_table_cells(self) -> None:
        source = "Einleitung\n|===\n| Spalte\na| Wert\n|===\nNachwort\n"

        tables = inspection.extract_tables("guide.adoc", source)

        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].characters_after_table, len("Nachwort"))
        self.assertEqual(tables[0].normalized_text, "Spalte\nWert")

    def test_chunk_scores_selects_table_content(self) -> None:
        table = inspection.AsciiDocTable("guide.adoc", 1, "", "Kontonummer Beschreibung", 0)

        scores = inspection.chunk_scores(table, ["Andere Inhalte", "Kontonummer und Beschreibung"])

        self.assertEqual(scores[0][0], 1)


if __name__ == "__main__":
    unittest.main()
