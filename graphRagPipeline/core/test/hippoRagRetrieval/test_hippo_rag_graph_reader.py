from __future__ import annotations

import unittest

from hippoRagRetrieval.storage import Neo4jHippoRagGraphReader


class _FakeConnection:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.calls = 0

    def execute_query(self, query: str):
        self.calls += 1
        return self.rows


class HippoRagGraphReaderCacheTest(unittest.TestCase):
    def test_edges_are_cached_within_ttl(self):
        connection = _FakeConnection(
            [{"source_id": "e1", "target_id": "e2", "weight": 1.0}]
        )
        reader = Neo4jHippoRagGraphReader(connection, cache_ttl_seconds=300.0)

        first = reader.get_entity_relation_edges()
        second = reader.get_entity_relation_edges()

        self.assertEqual(first, [("e1", "e2", 1.0)])
        self.assertEqual(second, [("e1", "e2", 1.0)])
        self.assertEqual(connection.calls, 1)

    def test_expired_cache_triggers_refetch(self):
        connection = _FakeConnection(
            [{"source_id": "e1", "target_id": "e2", "weight": 1.0}]
        )
        # TTL of 0 - "fresh" only for calls made in the exact same instant,
        # so any two calls in a real test run count as expired.
        reader = Neo4jHippoRagGraphReader(connection, cache_ttl_seconds=0.0)

        reader.get_entity_relation_edges()
        reader.get_entity_relation_edges()

        self.assertEqual(connection.calls, 2)

    def test_invalidate_forces_refetch_on_next_call(self):
        connection = _FakeConnection(
            [{"source_id": "e1", "target_id": "e2", "weight": 1.0}]
        )
        reader = Neo4jHippoRagGraphReader(connection, cache_ttl_seconds=300.0)

        reader.get_entity_relation_edges()
        reader.invalidate()
        reader.get_entity_relation_edges()

        self.assertEqual(connection.calls, 2)


if __name__ == "__main__":
    unittest.main()
