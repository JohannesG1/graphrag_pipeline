import unittest
from unittest.mock import Mock

from lightRag.models import GraphChunkCandidate, LightRagChunk
from qasaRetrieval.models import QasaRankedEntity
import test_qasa_retrieval as fixtures


class QasaOptimizationTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.QasaRetrieverTest()

    def test_expansions_are_loaded_once_but_activation_is_reemitted(self):
        retriever = self.fixture._retriever()
        result = retriever.retrieve("Question", max_steps=3)
        queried = [source for frontier in retriever.graph_reader.frontiers for source, _ in frontier]
        self.assertEqual(len(queried), len(set(queried)))
        self.assertEqual(result.diagnostics.steps[1].sources_loaded, 2)
        self.assertEqual(result.diagnostics.steps[1].sources_reused, 1)
        self.assertGreater(next(item.activation for item in result.entities if item.entity.name == "Alice"), 1)
        self.assertGreater(result.execution["counters"]["expansion_sources_reused"], 0)
        first_count = len(queried)
        retriever.retrieve("Different question", max_steps=3)
        self.assertEqual(sum(len(frontier) for frontier in retriever.graph_reader.frontiers), first_count * 2)

    def test_isolated_source_is_also_cached(self):
        retriever = self.fixture._retriever(entity_extractor=fixtures.FakeExtractor(["Alice", "Carol"]))
        retriever.graph_reader.edges = [fixtures.QasaGraphEdge("e-Alice", "e-Bob", "r-ab", "related")]
        retriever.retrieve("Question", max_steps=3)
        queried = [source for frontier in retriever.graph_reader.frontiers for source, _ in frontier]
        self.assertEqual(queried.count("e-Carol"), 1)

    def test_rank_before_fetch_limits_texts_to_reranker_pool(self):
        retriever = self.fixture._retriever(reranker=fixtures.FakeReranker(["c0000"]))
        storage = retriever.storage
        candidates = [GraphChunkCandidate(chunk_id=f"c{i:04}", supporting_item_ids=["e-Alice"], vector_score=1-i/1000) for i in range(1000)]
        storage.get_graph_chunk_candidates = Mock(return_value=candidates)
        storage.chunks.update({item.chunk_id: LightRagChunk(id=item.chunk_id, document_id="d", document_name="D", position=0, text=item.chunk_id, embedding=[1, 0]) for item in candidates})
        storage.get_chunk_texts = Mock(wraps=storage.get_chunk_texts)
        result = retriever._select_chunks("q", [1, 0], [QasaRankedEntity(entity=storage.entities["e-Alice"], activation=1)], [], 5, True, None)
        self.assertEqual(len(retriever.reranker.calls[0][1]), 20)
        self.assertEqual(len(storage.get_chunk_texts.call_args_list), 1)
        self.assertEqual(result[0].chunk.id, "c0000")
        self.assertEqual(result[0].chunk.embedding, [])

    def test_missing_chunks_are_replenished_in_rank_order(self):
        retriever = self.fixture._retriever()
        storage = retriever.storage
        storage.get_graph_chunk_candidates = Mock(return_value=[
            GraphChunkCandidate(chunk_id="missing", supporting_item_ids=["e-Alice"], vector_score=1),
            GraphChunkCandidate(chunk_id="chunk-alice", supporting_item_ids=["e-Alice"], vector_score=0.8),
            GraphChunkCandidate(chunk_id="chunk-bob", supporting_item_ids=["e-Alice"], vector_score=0.6),
        ])
        fetched = []
        original = storage.get_chunk_texts
        def fetch(ids):
            ids = list(ids)
            fetched.append(ids)
            return original(ids)
        storage.get_chunk_texts = fetch
        result = retriever._select_chunks("q", [1, 0], [QasaRankedEntity(entity=storage.entities["e-Alice"], activation=1)], [], 2, False, None)
        self.assertEqual([item.chunk.id for item in result], ["chunk-alice", "chunk-bob"])
        self.assertEqual(fetched, [["missing", "chunk-alice"], ["chunk-bob"]])
