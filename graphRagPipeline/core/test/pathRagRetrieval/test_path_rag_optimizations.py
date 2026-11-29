import unittest
from unittest.mock import Mock

from hippoRagRetrieval.storage import Neo4jHippoRagGraphReader
from lightRag.storage import Neo4jLightRagStorage
from pathRagRetrieval.graph_cache import PathGraph, clear_path_graph, get_path_graph
from pathRagRetrieval.retrieval import _distance_to_targets
import test_path_rag_retrieval as fixtures


class PathRagOptimizationTest(unittest.TestCase):
    def tearDown(self):
        clear_path_graph()

    def test_sources_are_selected_and_full_property_and_fallback_are_preserved(self):
        connection = Mock()
        connection.execute_query.side_effect = [[
            {"id": "a", "element_id": "4:a", "source_chunk_ids": ["c1", "c1", "c2"]},
            {"id": "b", "element_id": "4:b", "source_chunk_ids": []},
            {"id": "4:c", "element_id": "4:c", "source_chunk_ids": None},
        ], [
            {"id": "b", "source_chunk_ids": ["c3"]},
            {"id": "4:c", "source_chunk_ids": []},
        ]]
        reader = Neo4jHippoRagGraphReader(connection)
        self.assertEqual(reader.get_entity_chunk_sources_for(["a", "b", "a", "4:c"]), {"a": ["c1", "c1", "c2"], "b": ["c3"]})
        self.assertEqual(connection.execute_query.call_args_list[0].args[1]["entity_ids"], ["a", "b", "4:c"])
        self.assertEqual(connection.execute_query.call_args_list[1].args[1]["entity_ids"], ["4:b", "4:c"])

    def test_retrieval_does_not_load_global_source_map(self):
        fixture = fixtures.PathRagRetrieverTest()
        retriever = fixture._retriever(fixture._storage())
        retriever.graph_reader.get_entity_chunk_sources = Mock(side_effect=AssertionError("global source scan"))
        retriever.graph_reader.get_entity_chunk_sources_for = Mock(wraps=retriever.graph_reader.get_entity_chunk_sources_for)
        result = retriever.retrieve("q")
        self.assertTrue(result.chunks)
        self.assertEqual(set(retriever.graph_reader.get_entity_chunk_sources_for.call_args.args[0]), {"e-Alice", "e-Bob", "e-Carol"})
        self.assertTrue(all(not item.chunk.embedding for item in result.chunks))

    def test_same_edge_count_after_invalidation_rebuilds_graph(self):
        connection = Mock()
        connection.execute_query.side_effect = [[{"source_id": "a", "target_id": "b", "weight": 1}], [{"source_id": "a", "target_id": "c", "weight": 1}]]
        reader = Neo4jHippoRagGraphReader(connection)
        first = get_path_graph(reader)
        self.assertIs(first, get_path_graph(reader))
        reader.invalidate()
        second = get_path_graph(reader)
        self.assertIsNot(first, second)
        self.assertEqual(second.neighbours("a"), [("c", 1)])

    def test_reverse_search_uses_incoming_capped_edges(self):
        graph = PathGraph({"a": [("t", 1)], "t": [("x", 9), ("a", 1)], "x": [("t", 9)]})
        distance = _distance_to_targets(graph, {"t"}, 1, neighbour_cap=1)
        self.assertEqual(distance["a"], 1)
        self.assertEqual(distance["x"], 1)
        self.assertIs(graph.traversal(1), graph.traversal(1))

    def test_light_rag_keeps_vectors_while_text_fetch_omits_them(self):
        storage = Neo4jLightRagStorage.__new__(Neo4jLightRagStorage)
        storage.connection = Mock()
        def rows(query, params):
            return [{"id": "c", "document_id": "d", "document_name": "D", "position": 0, "text": "evidence", "embedding": [1, 0] if "c.embedding" in query else []}]
        storage.connection.execute_query.side_effect = rows
        self.assertEqual(storage.get_chunks(["c"])[0].embedding, [1, 0])
        self.assertEqual(storage.get_chunk_texts(["c"])[0].embedding, [])
