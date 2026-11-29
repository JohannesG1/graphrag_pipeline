from concurrent.futures import ThreadPoolExecutor
import math
from threading import Barrier
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lightRag.api import LightRagRetrieveRequest, lightRagRouter
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation, QueryKeywords
from lightRag.retrieval import LightRagRetriever, get_light_rag_retriever
from test_support import InMemoryLightRagStorage


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        self.storage = InMemoryLightRagStorage()
        embedding = [0.5, math.sqrt(0.75)]
        self.storage.chunks['c'] = LightRagChunk(
            id='c', document_id='d', document_name='Document', position=0,
            text='Alice knows Bob.', embedding=embedding,
        )
        for key in ('a', 'b'):
            self.storage.entities[key] = LightRagEntity(
                id=key, name=key, description=key, embedding=embedding,
                source_chunk_ids=['c'],
            )
        self.storage.relations['r'] = LightRagRelation(
            id='r', source_entity_id='a', target_entity_id='b',
            source_name='a', target_name='b', description='knows',
            embedding=embedding, source_chunk_ids=['c'],
        )
        self.analyzer = Mock()
        self.analyzer.analyze.return_value = QueryKeywords(
            low_level_keywords=['Alice'], high_level_keywords=['knows'],
        )
        embedder = Mock()
        embedder.batch_encode_queries.side_effect = lambda queries: [[1.0, 0.0] for _ in queries]
        self.retriever = LightRagRetriever(
            storage=self.storage, query_analyzer=self.analyzer, embedder=embedder,
        )
        app = FastAPI()
        app.include_router(lightRagRouter)
        app.dependency_overrides[get_light_rag_retriever] = lambda: self.retriever
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_api_threshold_filters_both_graph_channels_but_keeps_mix_chunks(self):
        for mode in ('local', 'global', 'mix'):
            with self.subTest(mode=mode):
                payload = {'question': 'Who knows Bob?', 'mode': mode, 'enable_rerank': False}
                low = self.client.post('/lightRag/retrieve', json={**payload, 'min_vector_score': 0.2})
                high = self.client.post('/lightRag/retrieve', json={**payload, 'min_vector_score': 0.8})
                self.assertEqual(low.status_code, 200, low.text)
                self.assertEqual(high.status_code, 200, high.text)
                self.assertTrue(low.json()['entities'])
                self.assertTrue(low.json()['relations'])
                self.assertEqual(high.json()['entities'], [])
                self.assertEqual(high.json()['relations'], [])
                self.assertEqual(bool(high.json()['chunks']), mode == 'mix')

    def test_omitted_api_threshold_remains_06_after_an_override(self):
        payload = {'question': 'Who?', 'mode': 'local', 'enable_rerank': False}
        self.client.post('/lightRag/retrieve', json={**payload, 'min_vector_score': 0.2})
        response = self.client.post('/lightRag/retrieve', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['entities'], [])
        self.assertEqual(self.retriever.min_vector_score, 0.6)
        self.assertEqual(LightRagRetrieveRequest(question='Who?').min_vector_score, 0.6)

    def test_invalid_thresholds_fail_before_retrieval(self):
        for score in (-0.1, 1.1):
            with self.subTest(score=score):
                response = self.client.post('/lightRag/retrieve', json={'question': 'Who?', 'min_vector_score': score})
                self.assertEqual(response.status_code, 422)
        for score in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(score=score):
                with self.assertRaises(ValidationError):
                    LightRagRetrieveRequest(question='Who?', min_vector_score=score)
                with self.assertRaises(ValueError):
                    self.retriever.retrieve('Who?', min_vector_score=score)
        self.analyzer.analyze.assert_not_called()

    def test_boundary_thresholds_are_supported(self):
        for score in (0.0, 1.0):
            with self.subTest(score=score):
                response = self.client.post('/lightRag/retrieve', json={'question': 'Who?', 'min_vector_score': score})
                self.assertEqual(response.status_code, 200, response.text)

    def test_parallel_requests_keep_their_own_entity_and_relation_thresholds(self):
        barrier = Barrier(2)
        search = self.storage.search_entities

        def interleaved_search(embeddings, top_k, min_score):
            barrier.wait(timeout=5)
            return search(embeddings, top_k, min_score)

        self.storage.search_entities = interleaved_search
        with ThreadPoolExecutor(max_workers=2) as executor:
            low = executor.submit(self.retriever.retrieve, 'Who?', min_vector_score=0.2)
            high = executor.submit(self.retriever.retrieve, 'Who?', min_vector_score=0.8)
            self.assertTrue(low.result().relations)
            self.assertEqual(high.result().entities, [])
            self.assertEqual(high.result().relations, [])
        self.assertEqual(self.retriever.min_vector_score, 0.6)
