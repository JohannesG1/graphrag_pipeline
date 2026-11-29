import asyncio
import threading
import time
import unittest
from unittest.mock import Mock, patch

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from neo4j.exceptions import TransientError

from db.DbConnection import Neo4jConnection
from llm.clients import OpenAICompatibleChatClient
from pathRagRetrieval.api import pathRagRouter, _retriever_factory as path_factory
from qasaRetrieval.api import qasaRouter, _retriever_factory as qasa_factory
from utils.retrieval_budget import (
    RetrievalTimeout, bounded_timeout, budget_lock, check_budget, current_budget,
    retrieval_budget, retry_sleep,
)
from utils.retrieval_http import run_retrieval


class RetrievalBudgetTest(unittest.TestCase):
    def test_nested_scope_shares_deadline_and_restores_context(self):
        self.assertIsNone(current_budget())
        with retrieval_budget("qasa", 4) as outer:
            with retrieval_budget("pathrag", 30) as inner:
                self.assertIs(inner, outer)
                self.assertLessEqual(bounded_timeout(60), 4)
                self.assertEqual(bounded_timeout(1), 1)
        self.assertIsNone(current_budget())

    def test_cancelled_scope_cannot_start_more_work(self):
        with self.assertRaises(RetrievalTimeout):
            with retrieval_budget("qasa", 10) as budget:
                budget.cancelled.set()
                check_budget()
        self.assertIsNone(current_budget())

    def test_retry_exceeding_remaining_budget_is_not_slept(self):
        with self.assertRaises(RetrievalTimeout):
            with retrieval_budget("qasa", 0.01):
                retry_sleep(2)

    def test_busy_cache_lock_respects_deadline_without_releasing_owner(self):
        lock = threading.Lock()
        lock.acquire()
        try:
            with self.assertRaises(RetrievalTimeout):
                with retrieval_budget("pathrag", 0.02), budget_lock(lock):
                    self.fail("lock must not be acquired")
            self.assertTrue(lock.locked())
        finally:
            lock.release()

    def test_database_query_gets_remaining_transaction_timeout(self):
        connection = Neo4jConnection.__new__(Neo4jConnection)
        connection.driver = Mock()
        session = connection.driver.session.return_value.__enter__ = Mock()
        connection.driver.session.return_value.__exit__ = Mock(return_value=False)
        session.return_value.run.return_value = [{"value": 1}]
        with retrieval_budget("qasa", 4):
            self.assertEqual(connection.execute_query("RETURN 1 AS value", timeout_seconds=60), [{"value": 1}])
        query = session.return_value.run.call_args.args[0]
        self.assertGreater(query.timeout, 0)
        self.assertLessEqual(query.timeout, 4)

    def test_transient_database_retry_stops_at_deadline(self):
        connection = Neo4jConnection.__new__(Neo4jConnection)
        connection.driver = Mock()
        session = connection.driver.session.return_value.__enter__ = Mock()
        connection.driver.session.return_value.__exit__ = Mock(return_value=False)
        session.return_value.run.side_effect = TransientError("deadlock")
        with self.assertRaises(RetrievalTimeout):
            with retrieval_budget("qasa", 0.01):
                connection.execute_query("RETURN 1")
        self.assertEqual(session.return_value.run.call_count, 1)

    def test_chat_retry_uses_the_same_budget(self):
        session = Mock()
        session.post.return_value.status_code = 503
        session.post.return_value.headers = {}
        client = OpenAICompatibleChatClient(api_base="http://example.test/v1", model="test", session=session)
        with self.assertRaises(RetrievalTimeout):
            with retrieval_budget("qasa", 0.01):
                client.complete([{"role": "user", "content": "question"}])
        self.assertEqual(session.post.call_count, 1)
        self.assertLessEqual(session.post.call_args.kwargs["timeout"], 0.01)


class RetrievalHttpTest(unittest.IsolatedAsyncioTestCase):
    def request(self, disconnected=False):
        async def receive():
            if disconnected:
                return {"type": "http.disconnect"}
            await asyncio.Event().wait()
        return Request({"type": "http"}, receive)

    async def test_completed_response_does_not_wait_for_disconnect(self):
        waiting = threading.Event()
        cancelled = asyncio.Event()
        async def receive():
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        request = Request({"type": "http"}, receive)
        def work():
            self.assertTrue(waiting.wait(1))
            return "ready"
        result = await asyncio.wait_for(run_retrieval(request, "qasa", 2, work), 1)
        self.assertEqual(result, "ready")
        self.assertTrue(cancelled.is_set())

    async def test_database_timeout_returns_before_client_disconnect(self):
        error = TransientError("database limit")
        error._neo4j_code = "Neo.TransientError.Transaction.TransactionTimedOut"
        with self.assertRaises(HTTPException) as raised:
            await asyncio.wait_for(run_retrieval(self.request(), "qasa", 2, Mock(side_effect=error)), 1)
        self.assertEqual(raised.exception.status_code, 504)

    async def test_budget_expiring_after_worker_return_still_becomes_504(self):
        async def receive():
            try:
                await asyncio.Event().wait()
            finally:
                current_budget().started -= 10
        with self.assertRaises(HTTPException) as raised:
            await run_retrieval(Request({"type": "http"}, receive), "pathrag", 2, lambda: "ready")
        self.assertEqual(raised.exception.status_code, 504)

    async def test_outer_cancellation_stops_worker_and_disconnect_waiter(self):
        started, stopped = threading.Event(), threading.Event()
        def work():
            started.set()
            try:
                retry_sleep(1)
            finally:
                stopped.set()
        task = asyncio.create_task(run_retrieval(self.request(), "qasa", 2, work))
        await asyncio.to_thread(started.wait, 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        self.assertTrue(await asyncio.to_thread(stopped.wait, 1))

    async def test_deadline_returns_504_and_cooperative_worker_stops(self):
        stopped = threading.Event()
        def work():
            try:
                budget = current_budget()
                budget.started -= budget.timeout_seconds
                check_budget()
            finally:
                stopped.set()
        with self.assertRaises(HTTPException) as raised:
            await run_retrieval(self.request(), "qasa", 2, work)
        self.assertEqual(raised.exception.status_code, 504)
        self.assertIn("request_id", raised.exception.detail["execution"])
        await asyncio.to_thread(stopped.wait, 1)
        self.assertTrue(stopped.is_set())

    async def test_worker_queue_wait_is_part_of_budget(self):
        limiter = anyio.to_thread.current_default_thread_limiter()
        old_tokens = limiter.total_tokens
        limiter.total_tokens = 1
        release = threading.Event()
        started = threading.Event()
        def busy():
            started.set()
            release.wait(2)
        occupant = asyncio.create_task(anyio.to_thread.run_sync(busy))
        await asyncio.to_thread(started.wait, 1)
        work = Mock()
        try:
            with self.assertRaises(HTTPException) as raised:
                await run_retrieval(self.request(), "pathrag", 0.02, work)
            self.assertEqual(raised.exception.status_code, 504)
            work.assert_not_called()
        finally:
            release.set()
            await occupant
            limiter.total_tokens = old_tokens

    async def test_parallel_requests_have_independent_budgets(self):
        def work():
            return current_budget().request_id
        ids = await asyncio.gather(*(run_retrieval(self.request(), "qasa", 2, work) for _ in range(8)))
        self.assertEqual(len(set(ids)), 8)
        self.assertIsNone(current_budget())

    async def test_client_disconnect_cancels_work(self):
        stopped = threading.Event()
        def work():
            try:
                retry_sleep(1)
            finally:
                stopped.set()
        with self.assertRaises(HTTPException) as raised:
            await run_retrieval(self.request(True), "qasa", 2, work)
        self.assertEqual(raised.exception.status_code, 504)


class RetrievalApiTest(unittest.TestCase):
    def test_initialization_runs_inside_budget_on_both_routes(self):
        for router, dependency, endpoint in (
            (qasaRouter, qasa_factory, "/qasa/retrieve"),
            (pathRagRouter, path_factory, "/pathRag/retrieve"),
        ):
            app = FastAPI()
            app.include_router(router)
            def factory():
                self.assertIsNotNone(current_budget())
                raise RetrievalTimeout("initialization timed out")
            async def dependency_override():
                return factory
            app.dependency_overrides[dependency] = dependency_override
            with TestClient(app) as client:
                response = client.post(endpoint, json={"question": "q", "timeout_seconds": 0.2})
            self.assertEqual(response.status_code, 504)
            self.assertIn("initialization", response.json()["detail"]["execution"]["phase_seconds"])
