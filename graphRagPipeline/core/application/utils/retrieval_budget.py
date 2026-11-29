from __future__ import annotations

import json
import logging
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from threading import Event
from uuid import uuid4


logger = logging.getLogger("uvicorn.error.retrieval")
DEFAULT_RETRIEVAL_TIMEOUT_SECONDS = 150.0
_CURRENT: ContextVar[RetrievalBudget | None] = ContextVar("retrieval_budget", default=None)


class RetrievalTimeout(TimeoutError):
    """The shared retrieval deadline or caller cancellation was reached."""


@dataclass
class RetrievalBudget:
    backend: str
    timeout_seconds: float
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.monotonic)
    cancelled: Event = field(default_factory=Event)
    phases: dict[str, float] = field(default_factory=dict)
    active_phases: dict[str, float] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def remaining(self) -> float:
        remaining = self.timeout_seconds - (time.monotonic() - self.started)
        if self.cancelled.is_set() or remaining <= 0:
            raise RetrievalTimeout(f"{self.backend} retrieval budget exhausted ({self.request_id})")
        return remaining

    def report(self) -> dict:
        return {
            "request_id": self.request_id,
            "timeout_seconds": self.timeout_seconds,
            "elapsed_seconds": round(time.monotonic() - self.started, 6),
            "phase_seconds": dict(self.phases),
            "active_phase_seconds": {name: round(time.monotonic() - started, 6) for name, started in self.active_phases.copy().items()},
            "counters": dict(self.counters),
        }


def current_budget() -> RetrievalBudget | None:
    return _CURRENT.get()


def check_budget() -> None:
    budget = current_budget()
    if budget is not None:
        budget.remaining()


def bounded_timeout(timeout_seconds: float | None = None) -> float | None:
    budget = current_budget()
    if budget is None:
        return timeout_seconds
    remaining = budget.remaining()
    return remaining if timeout_seconds is None else min(timeout_seconds, remaining)


def retry_sleep(seconds: float) -> None:
    budget = current_budget()
    if budget is None:
        time.sleep(seconds)
        return
    if seconds >= budget.remaining():
        raise RetrievalTimeout(f"Retry exceeds remaining budget ({budget.request_id})")
    budget.cancelled.wait(seconds)
    check_budget()


@contextmanager
def budget_lock(lock):
    budget = current_budget()
    if budget is None:
        lock.acquire()
    else:
        while not lock.acquire(timeout=min(0.1, budget.remaining())):
            pass
    try:
        check_budget()
        yield
    finally:
        lock.release()


@contextmanager
def retrieval_budget(backend: str, timeout_seconds: float = DEFAULT_RETRIEVAL_TIMEOUT_SECONDS):
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    existing = current_budget()
    if existing is not None:
        check_budget()
        yield existing
        return
    budget = RetrievalBudget(backend, timeout_seconds)
    token = _CURRENT.set(budget)
    outcome = "error"
    try:
        yield budget
        check_budget()
        outcome = "ok"
    except RetrievalTimeout:
        outcome = "timeout"
        raise
    finally:
        if budget.cancelled.is_set():
            outcome = "timeout"
        logger.info("retrieval %s", json.dumps({"backend": backend, "outcome": outcome, **budget.report()}))
        _CURRENT.reset(token)


def count_work(name: str, value: int = 1) -> None:
    budget = current_budget()
    if budget is not None:
        budget.counters[name] = budget.counters.get(name, 0) + value


@contextmanager
def phase(name: str):
    check_budget()
    budget = current_budget()
    started = time.monotonic()
    if budget is not None:
        budget.active_phases[name] = started
        logger.info("retrieval_phase_start request_id=%s phase=%s", budget.request_id, name)
    try:
        yield
        check_budget()
    finally:
        if budget is not None:
            budget.active_phases.pop(name, None)
            elapsed = time.monotonic() - started
            budget.phases[name] = round(budget.phases.get(name, 0.0) + elapsed, 6)
            logger.info("retrieval_phase_end request_id=%s phase=%s seconds=%.6f", budget.request_id, name, elapsed)


def measured(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with phase(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def budgeted(backend: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with retrieval_budget(backend) as budget:
                result = function(*args, **kwargs)
                check_budget()
                return result.model_copy(update={"execution": budget.report()})
        return wrapped
    return decorate
