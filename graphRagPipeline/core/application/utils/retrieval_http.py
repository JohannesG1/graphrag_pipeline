from __future__ import annotations

import asyncio

import anyio
from fastapi import HTTPException, Request
from neo4j.exceptions import Neo4jError

from utils.retrieval_budget import RetrievalTimeout, retrieval_budget


async def run_retrieval(request: Request, backend: str, timeout_seconds: float, call):
    """Bound queueing and execution while the worker cooperatively stops on cancellation."""
    budget = None
    try:
        with retrieval_budget(backend, timeout_seconds) as budget:
            async def disconnected():
                # FastAPI has consumed the body; waiting directly avoids cancellation-swallowing polls.
                while True:
                    message = await request.receive()
                    if message["type"] == "http.disconnect":
                        return

            worker = asyncio.create_task(anyio.to_thread.run_sync(call, abandon_on_cancel=True))
            watcher = asyncio.create_task(disconnected())
            try:
                done, _ = await asyncio.wait(
                    {worker, watcher}, timeout=budget.remaining(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if worker in done:
                    result = worker.result()
                else:
                    if watcher in done:
                        watcher.result()
                    budget.cancelled.set()
                    raise RetrievalTimeout("Caller disconnected" if watcher in done else "Retrieval deadline reached")
            except Neo4jError as error:
                if "TransactionTimedOut" in str(getattr(error, "code", "")):
                    budget.cancelled.set()
                raise
            finally:
                if not worker.done():
                    budget.cancelled.set()
                    worker.cancel()
                watcher.cancel()
                await asyncio.gather(worker, watcher, return_exceptions=True)
        return result
    except (RetrievalTimeout, Neo4jError) as error:
        if isinstance(error, Neo4jError) and "TransactionTimedOut" not in str(getattr(error, "code", "")):
            raise
        if budget is not None:
            budget.cancelled.set()
        raise HTTPException(504, detail={"message": str(error), "execution": budget.report() if budget else {}}) from error
