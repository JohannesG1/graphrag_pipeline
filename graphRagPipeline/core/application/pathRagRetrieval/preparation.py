from __future__ import annotations

import logging
import threading
import time
from contextvars import Context
from dataclasses import dataclass

from utils.retrieval_budget import RetrievalBudget, check_budget, phase, retrieval_budget

from .graph_cache import PathGraph, get_path_graph


logger = logging.getLogger("uvicorn.error.pathrag")
PREPARATION_TIMEOUT_SECONDS = 600.0


@dataclass
class _Job:
    reader: object
    cap: int
    started: float
    status: str = "loading"
    graph: PathGraph | None = None
    error: str | None = None
    budget: RetrievalBudget | None = None
    finished: float | None = None
    execution: dict | None = None


class PathGraphPreparation:
    """One independently budgeted cache build, shared by all waiting callers."""

    def __init__(self, timeout_seconds: float = PREPARATION_TIMEOUT_SECONDS):
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._job: _Job | None = None

    def _ready(self, job, reader, cap):
        return (
            job is not None and job.status == "ready"
            and job.reader is reader and job.cap == cap
            and reader.peek_entity_relation_edges() is job.graph.edge_snapshot
        )

    def graph(self, reader, cap) -> PathGraph | None:
        with self._lock:
            return self._job.graph if self._ready(self._job, reader, cap) else None

    def status(self, reader, cap) -> dict:
        with self._lock:
            job = self._job
            if job is None:
                return {"status": "cold"}
            state = job.status
            if state == "ready" and not self._ready(job, reader, cap):
                state = "cold"
            report = {
                "status": state,
                "elapsed_seconds": round((job.finished or time.monotonic()) - job.started, 3),
                "timeout_seconds": self.timeout_seconds,
            }
            if job.budget is not None:
                report["execution"] = job.execution if job.execution is not None else job.budget.report()
            if job.error:
                report["error"] = job.error
            if state == "ready":
                report["nodes"] = len(job.graph.adjacency)
            return report

    def start(self, reader, cap, *, retry_failed=False) -> None:
        with self._lock:
            job = self._job
            if self._ready(job, reader, cap) or (job and job.status == "loading"):
                return
            if job and job.status == "failed" and not retry_failed:
                return
            job = _Job(reader, cap, time.monotonic())
            self._job = job
            threading.Thread(
                target=Context().run, args=(self._build, job),
                name="pathrag-preparation", daemon=True,
            ).start()

    def _build(self, job):
        try:
            with retrieval_budget("pathrag_preparation", self.timeout_seconds) as budget:
                with self._lock:
                    if self._job is not job:
                        return
                    job.budget = budget
                graph = get_path_graph(job.reader)
                with phase("traversal_cache"):
                    graph.traversal(job.cap)
                check_budget()
                with self._lock:
                    if self._job is not job:
                        return
                    job.graph, job.status = graph, "ready"
                    job.finished = time.monotonic()
                    job.execution = budget.report()
                logger.info("PathRAG preparation ready: nodes=%d seconds=%.3f", len(graph.adjacency), time.monotonic() - job.started)
        except Exception as error:
            with self._lock:
                if self._job is not job:
                    return
                job.error, job.status = str(error), "failed"
                job.finished = time.monotonic()
                job.execution = job.budget.report() if job.budget else None
            logger.exception("PathRAG preparation failed")

    def clear(self):
        with self._lock:
            if self._job and self._job.budget:
                self._job.budget.cancelled.set()
            self._job = None


path_graph_preparation = PathGraphPreparation()
