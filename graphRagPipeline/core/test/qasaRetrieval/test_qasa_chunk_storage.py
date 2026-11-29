import unittest
from unittest.mock import Mock, patch

from lightRag.models import GraphChunkCandidate
from lightRag.storage import Neo4jLightRagStorage
from qasaRetrieval.chunk_storage import Neo4jQasaStorage


class QasaChunkStorageTest(unittest.TestCase):
    def setUp(self):
        self.storage = Neo4jQasaStorage.__new__(Neo4jQasaStorage)
        self.storage.connection = Mock()
        self.storage.connection.execute_query.return_value = []

    def test_keeps_entity_support_for_a_chunk_promoted_by_relation_evidence(self):
        entities = [
            GraphChunkCandidate(chunk_id="first", supporting_item_ids=["e1"], vector_score=0.8),
            GraphChunkCandidate(chunk_id="shared", supporting_item_ids=["e2"], vector_score=0.2),
        ]
        self.storage.query_timeout_seconds = 4.0
        self.storage.connection.execute_query.side_effect = [[
            {"chunk_id": "first", "supporting_item_id": "e1", "vector_score": 0.8},
            {"chunk_id": "shared", "supporting_item_id": "e2", "vector_score": 0.2},
        ], [
            {"chunk_id": "shared", "supporting_item_id": "r1", "vector_score": 0.9},
        ]]
        with patch.object(Neo4jLightRagStorage, "get_graph_chunk_candidates", return_value=entities) as base:
            candidates = self.storage.get_graph_chunk_candidates(
                iter(["e1", "e2", "e1"]), iter(["r1", "r1"]), [1.0, 0.0], 3, 2, 1,
            )
        calls = self.storage.connection.execute_query.call_args_list
        self.assertEqual(calls[0].args[1]["item_ids"], ["e1", "e2"])
        self.assertTrue(all(call.kwargs["timeout_seconds"] == 4.0 for call in calls))
        self.assertEqual([item.chunk_id for item in candidates], ["shared"])
        self.assertEqual(candidates[0].supporting_item_ids, ["e2", "r1"])
        self.assertEqual(candidates[0].vector_score, 0.9)
        params = self.storage.connection.execute_query.call_args.args[1]
        self.assertEqual(params["item_ids"], ["r1"])
        self.assertEqual(params["per_item_limit"], 2)

    def test_ties_keep_source_order_and_missing_scores_sort_last(self):
        entities = [
            GraphChunkCandidate(chunk_id="z", supporting_item_ids=["e1"], vector_score=0.5),
        ]
        self.storage.connection.execute_query.side_effect = [[
            {"chunk_id": "z", "supporting_item_id": "e1", "vector_score": 0.5},
        ], [
            {"chunk_id": "a", "supporting_item_id": "r1", "vector_score": 0.5},
            {"chunk_id": "missing", "supporting_item_id": "r1", "vector_score": None},
            {"chunk_id": "a", "supporting_item_id": "r1", "vector_score": 0.5},
        ]]
        with patch.object(Neo4jLightRagStorage, "get_graph_chunk_candidates", return_value=entities):
            candidates = self.storage.get_graph_chunk_candidates(["e1"], ["r1"], [1.0], 3, 3, 3)
        self.assertEqual([item.chunk_id for item in candidates], ["z", "a", "missing"])
        self.assertEqual(candidates[1].supporting_item_ids, ["r1"])

    def test_no_relations_uses_only_entity_candidates(self):
        entities = [GraphChunkCandidate(chunk_id="c", supporting_item_ids=["e"])]
        self.storage.connection.execute_query.return_value = [
            {"chunk_id": "c", "supporting_item_id": "e", "vector_score": None},
        ]
        with patch.object(Neo4jLightRagStorage, "get_graph_chunk_candidates", return_value=entities):
            candidates = self.storage.get_graph_chunk_candidates(["e"], [], [1.0], 3, 3, 2)
        self.assertEqual(candidates, entities)
        self.storage.connection.execute_query.assert_called_once()

    def test_zero_budget_avoids_database_work(self):
        with patch.object(Neo4jLightRagStorage, "get_graph_chunk_candidates") as base:
            candidates = self.storage.get_graph_chunk_candidates(["e"], ["r"], [1.0], 3, 3, 0)
        self.assertEqual(candidates, [])
        base.assert_not_called()
        self.storage.connection.execute_query.assert_not_called()

    def test_schema_waits_for_existing_relation_index_under_either_name(self):
        for name in ("qasa_related_id", "lightrag_relation_light_rag_id"):
            self.storage.connection.execute_query.reset_mock()
            self.storage.connection.execute_query.side_effect = [[{"name": name}], []]
            with patch.object(Neo4jLightRagStorage, "initialize_schema"):
                self.storage.initialize_schema()
            self.assertEqual(self.storage.connection.execute_query.call_args.args[1]["name"], name)


if __name__ == "__main__":
    unittest.main()
