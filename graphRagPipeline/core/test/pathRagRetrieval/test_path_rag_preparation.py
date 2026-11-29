import threading
import time
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pathRagRetrieval import api
from pathRagRetrieval.graph_cache import clear_path_graph
from pathRagRetrieval.preparation import PathGraphPreparation
from utils.retrieval_budget import current_budget, retrieval_budget
import test_path_rag_retrieval as fixtures


class Reader:
    def __init__(self):
        self.edges = [("e-Alice", "e-Bob", 1), ("e-Bob", "e-Carol", 1)]
        self.cached = None
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.fail = False

    def get_entity_relation_edges(self):
        self.calls += 1
        self.budget = current_budget()
        self.entered.set()
        if not self.release.wait(2):
            raise TimeoutError("test loader not released")
        if self.fail:
            raise ValueError("database unavailable")
        self.cached = self.edges
        return self.cached

    def peek_entity_relation_edges(self):
        return self.cached


class PathPreparationTest(unittest.TestCase):
    def setUp(self):
        clear_path_graph()
        self.reader = Reader()
        self.manager = PathGraphPreparation(timeout_seconds=3)

    def tearDown(self):
        self.reader.release.set()
        self.manager.clear()
        clear_path_graph()

    def wait_state(self, expected):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            state = self.manager.status(self.reader, 2)
            if state["status"] == expected:
                return state
            time.sleep(0.005)
        self.fail(f"Preparation did not reach {expected}: {state}")

    def test_parallel_callers_share_one_independent_preparation(self):
        with retrieval_budget("pathrag", 1) as request_budget:
            self.manager.start(self.reader, 2)
            self.assertTrue(self.reader.entered.wait(1))
            request_budget.cancelled.set()
            for _ in range(8):
                self.manager.start(self.reader, 2)
            self.assertIsNot(self.reader.budget, request_budget)
            self.assertFalse(self.reader.budget.cancelled.is_set())
            request_budget.cancelled.clear()
        self.reader.release.set()
        ready = self.wait_state("ready")
        self.assertEqual(self.reader.calls, 1)
        self.assertEqual(ready["nodes"], 3)
        graph = self.manager.graph(self.reader, 2)
        self.assertEqual(graph.neighbours("e-Alice"), [("e-Bob", 1)])
        self.reader.budget.started -= 10
        self.assertEqual(self.manager.status(self.reader, 2)["execution"], ready["execution"])

    def test_changed_snapshot_becomes_cold_even_with_same_edge_count(self):
        self.reader.release.set()
        self.manager.start(self.reader, 2)
        self.wait_state("ready")
        self.reader.edges = [("x", "y", 1), ("y", "z", 1)]
        self.reader.cached = self.reader.edges
        self.assertIsNone(self.manager.graph(self.reader, 2))
        self.assertEqual(self.manager.status(self.reader, 2)["status"], "cold")
        self.manager.start(self.reader, 2)
        self.wait_state("ready")
        self.assertEqual(self.manager.graph(self.reader, 2).neighbours("x"), [("y", 1)])

    def test_failed_loader_needs_explicit_retry(self):
        self.reader.fail = True
        self.reader.release.set()
        with patch("pathRagRetrieval.preparation.logger"):
            self.manager.start(self.reader, 2)
            self.assertIn("database unavailable", self.wait_state("failed")["error"])
        self.reader.fail = False
        self.manager.start(self.reader, 2)
        self.assertEqual(self.reader.calls, 1)
        self.manager.start(self.reader, 2, retry_failed=True)
        self.wait_state("ready")
        self.assertEqual(self.reader.calls, 2)

    def test_clear_cancels_preparation_without_publishing_stale_job(self):
        self.manager.start(self.reader, 2)
        self.assertTrue(self.reader.entered.wait(1))
        self.manager.clear()
        self.assertTrue(self.reader.budget.cancelled.is_set())
        self.reader.release.set()
        self.assertEqual(self.manager.status(self.reader, 2), {"status": "cold"})

    def test_cold_api_returns_503_before_query_analysis(self):
        fixture = fixtures.PathRagRetrieverTest()
        retriever = fixture._retriever(fixture._storage(), graph_reader=self.reader, max_neighbours_per_node=2)
        retriever.query_analyzer = Mock()
        app = FastAPI()
        app.include_router(api.pathRagRouter)
        async def factory():
            return lambda: retriever
        app.dependency_overrides[api._retriever_factory] = factory
        with patch.object(api, "path_graph_preparation", self.manager), TestClient(app) as client:
            response = client.post("/pathRag/retrieve", json={"question": "q"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["Retry-After"], "2")
        retriever.query_analyzer.analyze.assert_not_called()
