from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hippoRagRetrieval.source_cache import SourceCache
from hippoRagRetrieval.storage import Neo4jHippoRagGraphReader


class SourceCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sources.json"
        self.token = ("database-1", "bookmark-1")

    def connection(self):
        connection = Mock()
        connection.read_snapshot_token.return_value = self.token
        connection.iter_query.return_value = iter([
            {"element_id": "internal-1", "id": "entity-1", "source_chunk_ids": ["chunk-1"]},
        ])
        return connection

    def test_new_reader_reuses_unchanged_snapshot_without_graph_query(self):
        first = Neo4jHippoRagGraphReader(self.connection(), source_cache_path=self.path)
        expected = first.get_entity_chunk_sources()
        connection = self.connection()
        second = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        self.assertEqual(second.get_entity_chunk_sources(), expected)
        connection.iter_query.assert_not_called()
        connection.execute_query.assert_not_called()

    def test_changed_bookmark_or_database_rejects_file(self):
        cache = SourceCache(self.path)
        cache.save(self.token, {"old": ["old-chunk"]})
        for token in [("database-1", "bookmark-2"), ("database-2", "bookmark-1")]:
            with self.subTest(token=token):
                self.assertIsNone(cache.load(token))

    def test_write_during_fetch_does_not_persist_mixed_snapshot(self):
        connection = self.connection()
        connection.read_snapshot_token.side_effect = [self.token, ("database-1", "new")]
        reader = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        self.assertEqual(reader.get_entity_chunk_sources(), {"entity-1": ["chunk-1"]})
        self.assertFalse(self.path.exists())

    def test_write_during_file_load_forces_database_fetch(self):
        SourceCache(self.path).save(self.token, {"old": ["old-chunk"]})
        connection = self.connection()
        connection.read_snapshot_token.side_effect = [self.token, ("db", "new"), ("db", "new")]
        reader = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        self.assertEqual(reader.get_entity_chunk_sources(), {"entity-1": ["chunk-1"]})
        connection.iter_query.assert_called_once()

    def test_unavailable_snapshot_bypasses_existing_file(self):
        SourceCache(self.path).save(self.token, {"old": ["old-chunk"]})
        connection = self.connection()
        connection.read_snapshot_token.side_effect = RuntimeError("unavailable")
        reader = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        self.assertEqual(reader.get_entity_chunk_sources(), {"entity-1": ["chunk-1"]})

    def test_corrupt_or_incompatible_file_is_ignored(self):
        cache = SourceCache(self.path)
        for content in ["{", "[]", '{"version":999}', '{"version":1,"token":["database-1","bookmark-1"],"sources":{"e":42}}']:
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                self.assertIsNone(cache.load(self.token))

    def test_failed_replace_preserves_previous_file_and_cleans_temp(self):
        cache = SourceCache(self.path)
        cache.save(self.token, {"old": ["old-chunk"]})
        with patch("hippoRagRetrieval.source_cache.os.replace", side_effect=OSError("full")):
            cache.save(self.token, {"new": ["new-chunk"]})
        self.assertEqual(cache.load(self.token), {"old": ["old-chunk"]})
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_invalidate_removes_persistent_copy(self):
        reader = Neo4jHippoRagGraphReader(self.connection(), source_cache_path=self.path)
        reader.get_entity_chunk_sources()
        reader.invalidate()
        self.assertFalse(self.path.exists())

    def test_partial_stream_is_not_published_or_saved(self):
        def broken():
            yield {"id": "partial", "source_chunk_ids": ["chunk"]}
            raise RuntimeError("connection lost")
        connection = self.connection()
        connection.iter_query.return_value = broken()
        reader = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        with self.assertRaises(RuntimeError):
            reader.get_entity_chunk_sources()
        self.assertIsNone(reader._cached_chunk_sources)
        self.assertFalse(self.path.exists())

    def test_invalidate_forces_fetch_even_if_file_cannot_be_removed(self):
        SourceCache(self.path).save(self.token, {"old": ["old-chunk"]})
        connection = self.connection()
        reader = Neo4jHippoRagGraphReader(connection, source_cache_path=self.path)
        with patch.object(reader._source_cache, "clear"):
            reader.invalidate()
        self.assertEqual(reader.get_entity_chunk_sources(), {"entity-1": ["chunk-1"]})
        connection.iter_query.assert_called_once()

    def test_fallback_only_receives_missing_entities_and_reports_completion(self):
        connection = self.connection()
        connection.iter_query.return_value = iter([
            {"element_id": "stored", "id": "e1", "source_chunk_ids": ["property", "property"]},
            {"element_id": "empty", "id": "e2", "source_chunk_ids": []},
            {"element_id": "missing", "id": "e3", "source_chunk_ids": None},
        ])
        connection.execute_query.side_effect = [
            [{"total": 3}],
            [{"id": "e2", "source_chunk_ids": ["linked"]}, {"id": "e3", "source_chunk_ids": []}],
        ]
        progress = Mock()
        reader = Neo4jHippoRagGraphReader(connection)
        self.assertEqual(reader.get_entity_chunk_sources(progress), {"e1": ["property", "property"], "e2": ["linked"]})
        fallback = connection.execute_query.call_args
        self.assertEqual(fallback.args[1], {"entity_ids": ["empty", "missing"]})
        self.assertIn("collect(DISTINCT", fallback.args[0])
        self.assertEqual(progress.call_args.args, (3, 3))


if __name__ == "__main__":
    unittest.main()
