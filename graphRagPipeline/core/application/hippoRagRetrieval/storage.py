from __future__ import annotations

import os
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from db.DbConnection import Neo4jConnection, getDbConnection
from hippoRagRetrieval.source_cache import SourceCache
from utils.retrieval_budget import budget_lock, check_budget, measured


logger = logging.getLogger(__name__)


class HippoRagGraphReader(Protocol):
    def get_entity_relation_edges(self) -> list[tuple[str, str, float]]: ...
    def peek_entity_relation_edges(self) -> list[tuple[str, str, float]] | None: ...
    def get_entity_chunk_sources(self) -> dict[str, list[str]]: ...
    def get_entity_chunk_sources_for(self, entity_ids: list[str]) -> dict[str, list[str]]: ...


# Every /hippoRag/retrieve call pulls the whole entity-relation graph, which
# doesn't change during a benchmark run or between two requests seconds
# apart - without caching, N concurrent requests trigger N redundant full
# graph pulls, which is what was blowing past the benchmark client's 120s
# timeout under load.
# Deliberately long (1h, not e.g. 5min): a HotpotQA sweep across
# model/k/questions runs for hours against a corpus that isn't being
# re-indexed meanwhile, so a short TTL would just mean the same
# all-requests-wait-on-one-cold-fetch stall recurs mid-run. Main.py warms
# this cache once at server startup - see _warm_up_hippo_rag_graph_cache.
DEFAULT_GRAPH_CACHE_TTL_SECONDS = 3600.0


class Neo4jHippoRagGraphReader:
    """Reads the RELATED-edge structure of the shared Entity graph that
    LightRAG's indexer already populates (lightRag/storage.py). No writes,
    no new node/edge types, no separate index -

    Caches the fetched edges in memory for `cache_ttl_seconds`. A stale
    cache (up to `cache_ttl_seconds` old) can miss entities from documents
    indexed in that window - fine for a benchmark run against an
    already-indexed corpus; call invalidate() after indexing if a caller
    needs immediately-fresh results."""

    def __init__(
        self,
        connection: Neo4jConnection,
        cache_ttl_seconds: float = DEFAULT_GRAPH_CACHE_TTL_SECONDS,
        source_cache_path: Path | None = None,
    ) -> None:
        self.connection = connection
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cached_edges: list[tuple[str, str, float]] | None = None
        self._cached_at: float | None = None
        self._cached_chunk_sources: dict[str, list[str]] | None = None
        self._cached_chunk_sources_at: float | None = None
        self._cache_lock = threading.Lock()
        self._source_cache = SourceCache(source_cache_path) if source_cache_path else None
        self._skip_source_file = False

    def peek_entity_relation_edges(self) -> list[tuple[str, str, float]] | None:
        return self._cached_edges if self._is_cache_fresh() else None

    def get_entity_relation_edges(self) -> list[tuple[str, str, float]]:
        if self._is_cache_fresh():
            return self._cached_edges
        with budget_lock(self._cache_lock):
            if not self._is_cache_fresh():
                self._cached_edges = self._fetch_entity_relation_edges()
                self._cached_at = time.monotonic()
        return self._cached_edges

    @measured("path_sources")
    def get_entity_chunk_sources_for(self, entity_ids: list[str]) -> dict[str, list[str]]:
        """Read complete evidence for selected IDs, preserving the legacy fallback."""
        sources: dict[str, list[str]] = {}
        ids = list(dict.fromkeys(entity_ids))
        for start in range(0, len(ids), 500):
            rows = self.connection.execute_query(
                """UNWIND $entity_ids AS requested_id
                   MATCH (e:Entity)
                   WHERE e.lightRagId=requested_id OR elementId(e)=requested_id
                   RETURN coalesce(e.lightRagId,elementId(e)) AS id,
                          elementId(e) AS element_id,
                          e.lightRagAllSourceChunkIds AS source_chunk_ids""",
                {"entity_ids": ids[start:start + 500]},
            )
            missing = []
            for row in rows:
                if row["source_chunk_ids"]:
                    sources[row["id"]] = row["source_chunk_ids"]
                else:
                    missing.append(row["element_id"])
            if missing:
                fallback = self.connection.execute_query(
                    """UNWIND $entity_ids AS entity_id
                       MATCH (e:Entity) WHERE elementId(e)=entity_id
                       OPTIONAL MATCH (e)-[:referenced_in]->(chunk:Chunk)
                       RETURN coalesce(e.lightRagId,elementId(e)) AS id,
                              collect(DISTINCT coalesce(chunk.lightRagId,
                                     elementId(chunk))) AS source_chunk_ids""",
                    {"entity_ids": missing},
                )
                for row in fallback:
                    if row["source_chunk_ids"]:
                        sources[row["id"]] = row["source_chunk_ids"]
            check_budget()
        return sources

    def get_entity_chunk_sources(
        self, progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, list[str]]:
        """entity_id -> chunk ids it was extracted from, for the whole graph.

        HippoRAG scores a passage by summing the PPR mass of every entity in
        it, so chunk scoring wants the source chunks of thousands of entities
        per query. Fetching those per request (via LightRagStorage.get_entities)
        would also drag every entity's 2560-dim embedding and description
        across the wire for data we throw away. The mapping is static for the
        same reason the edge list is, so it is cached the same way."""
        if self._is_chunk_source_cache_fresh():
            return self._cached_chunk_sources
        with budget_lock(self._cache_lock):
            if not self._is_chunk_source_cache_fresh():
                self._cached_chunk_sources = self._load_entity_chunk_sources(progress)
                self._cached_chunk_sources_at = time.monotonic()
        return self._cached_chunk_sources

    def invalidate(self) -> None:
        with self._cache_lock:
            self._cached_edges = None
            self._cached_at = None
            self._cached_chunk_sources = None
            self._cached_chunk_sources_at = None
            self._skip_source_file = True
            if self._source_cache is not None:
                self._source_cache.clear()

    def _is_cache_fresh(self) -> bool:
        return (
            self._cached_edges is not None
            and self._cached_at is not None
            and time.monotonic() - self._cached_at < self.cache_ttl_seconds
        )

    def _is_chunk_source_cache_fresh(self) -> bool:
        return (
            self._cached_chunk_sources is not None
            and self._cached_chunk_sources_at is not None
            and time.monotonic() - self._cached_chunk_sources_at
            < self.cache_ttl_seconds
        )

    def _fetch_entity_relation_edges(self) -> list[tuple[str, str, float]]:
        rows = self.connection.execute_query(
            """MATCH (source:Entity)-[r:RELATED]->(target:Entity)
               WHERE elementId(source) <> elementId(target)
               RETURN coalesce(source.lightRagId,elementId(source)) AS source_id,
                      coalesce(target.lightRagId,elementId(target)) AS target_id,
                      toFloat(coalesce(r.weight,1.0)) AS weight"""
        )
        return [
            (row["source_id"], row["target_id"], row["weight"]) for row in rows
        ]

    def _snapshot_token(self) -> tuple[str, ...] | None:
        if self._source_cache is None:
            return None
        try:
            return self.connection.read_snapshot_token()
        except Exception:
            logger.warning("Database snapshot could not be checked; bypassing disk cache")
            return None

    def _load_entity_chunk_sources(self, progress) -> dict[str, list[str]]:
        token = self._snapshot_token()
        if token is not None and not self._skip_source_file:
            cached = self._source_cache.load(token)
            if cached is not None and self._snapshot_token() == token:
                print(f"HippoRAG-Chunk-Quellen: Datei-Cache geladen ({len(cached)} Entities)", flush=True)
                return cached
        sources = self._fetch_entity_chunk_sources(progress)
        if token is not None and self._snapshot_token() == token:
            self._source_cache.save(token, sources)
        self._skip_source_file = False
        return sources

    def _fetch_entity_chunk_sources(self, progress=None) -> dict[str, list[str]]:
        total = 0
        if progress is not None:
            total = self.connection.execute_query(
                "MATCH (e:Entity) RETURN count(e) AS total"
            )[0]["total"]
            progress(0, total)
        rows = self.connection.iter_query(
            """MATCH (e:Entity)
               RETURN elementId(e) AS element_id,
                      coalesce(e.lightRagId,elementId(e)) AS id,
                      e.lightRagAllSourceChunkIds AS source_chunk_ids"""
        )
        sources: dict[str, list[str]] = {}
        missing: list[str] = []
        scanned = 0
        for row in rows:
            if row["source_chunk_ids"]:
                sources[row["id"]] = row["source_chunk_ids"]
            else:
                missing.append(row["element_id"])
            scanned += 1
            if progress is not None and scanned % 1000 == 0:
                progress(scanned - len(missing), total)
        for start in range(0, len(missing), 2000):
            batch = missing[start:start + 2000]
            rows = self.connection.execute_query(
                """MATCH (e:Entity) WHERE elementId(e) IN $entity_ids
               OPTIONAL MATCH (e)-[:referenced_in]->(chunk:Chunk)
               WITH e, collect(DISTINCT coalesce(
                      chunk.lightRagId,elementId(chunk))) AS source_chunk_ids
               RETURN coalesce(e.lightRagId,elementId(e)) AS id,
                      source_chunk_ids""",
                {"entity_ids": batch},
            )
            for row in rows:
                if row["source_chunk_ids"]:
                    sources[row["id"]] = row["source_chunk_ids"]
            if progress is not None:
                progress(scanned - len(missing) + start + len(batch), total)
        if progress is not None:
            progress(scanned, total)
        return sources


_GRAPH_READER: Neo4jHippoRagGraphReader | None = None
_GRAPH_READER_LOCK = threading.Lock()


def get_hippo_rag_graph_reader() -> Neo4jHippoRagGraphReader:
    global _GRAPH_READER
    if _GRAPH_READER is None:
        with _GRAPH_READER_LOCK:
            if _GRAPH_READER is None:
                cache_ttl_seconds = float(
                    os.getenv(
                        "HIPPORAG_GRAPH_CACHE_TTL_SECONDS",
                        str(DEFAULT_GRAPH_CACHE_TTL_SECONDS),
                    )
                )
                _GRAPH_READER = Neo4jHippoRagGraphReader(
                    getDbConnection(), cache_ttl_seconds=cache_ttl_seconds,
                    source_cache_path=Path(__file__).resolve().parents[2]
                    / ".cache" / "hipporag" / "source-chunks.json",
                )
    return _GRAPH_READER


def clear_hippo_rag_graph_reader() -> None:
    global _GRAPH_READER
    with _GRAPH_READER_LOCK:
        _GRAPH_READER = None
