from __future__ import annotations

import os
import threading
from typing import Iterable

from lightRag.models import GraphChunkCandidate
from lightRag.storage import (
    Neo4jLightRagStorage,
    _merge_graph_chunk_candidates,
    get_light_rag_storage,
)


class Neo4jQasaStorage(Neo4jLightRagStorage):
    """Resolve QASA's native relations before traversing their chunk evidence."""

    # Klassenattribut, damit auch ueber `__new__` gebaute Instanzen (Tests)
    # das Feld haben. None = kein serverseitiges Limit, wie bisher.
    query_timeout_seconds: float | None = None

    def __init__(
        self,
        *args,
        query_timeout_seconds: float | None = None,
        **kwargs,
    ) -> None:
        # Vor super(), weil dessen __init__ bereits initialize_schema ruft.
        self.query_timeout_seconds = query_timeout_seconds
        super().__init__(*args, **kwargs)

    def initialize_schema(self) -> None:
        super().initialize_schema()
        indexes = self.connection.execute_query(
            "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties "
            "WHERE type='RANGE' AND entityType='RELATIONSHIP' "
            "AND labelsOrTypes=['RELATED'] AND properties=['lightRagId'] RETURN name"
        )
        for index in indexes:
            self.connection.execute_query(
                "CALL db.awaitIndex($name, $timeout_seconds)",
                {"name": index["name"], "timeout_seconds": 300},
            )

    def get_graph_chunk_candidates(
        self,
        entity_ids: Iterable[str],
        relation_ids: Iterable[str],
        query_embedding: list[float],
        chunks_per_entity: int,
        chunks_per_relation: int,
        max_candidates: int,
    ) -> list[GraphChunkCandidate]:
        if max_candidates <= 0:
            return []
        ordered_entity_ids = list(dict.fromkeys(entity_ids))
        ordered_relation_ids = list(dict.fromkeys(relation_ids))
        rows = []
        if ordered_entity_ids:
            rows.extend(self.connection.execute_query(
                _ENTITY_CHUNKS_QUERY,
                {
                    "item_ids": ordered_entity_ids,
                    "query_embedding": query_embedding,
                    "per_item_limit": chunks_per_entity,
                    "source_chunk_ids_property": "lightRagSourceChunkIds",
                },
                timeout_seconds=self.query_timeout_seconds,
            ))
        if ordered_relation_ids:
            rows.extend(self.connection.execute_query(
                _RELATION_CHUNKS_QUERY,
                {
                    "item_ids": ordered_relation_ids,
                    "query_embedding": query_embedding,
                    "per_item_limit": chunks_per_relation,
                    "source_chunk_ids_property": "lightRagSourceChunkIds",
                },
                timeout_seconds=self.query_timeout_seconds,
            ))
        return _merge_graph_chunk_candidates(
            rows, [*ordered_entity_ids, *ordered_relation_ids], max_candidates,
        )


_CHUNK_SCORES_QUERY = """
WITH c,collect(item_id) AS supporting_ids
WITH c,supporting_ids,
     CASE WHEN c.embedding IS NULL OR size(c.embedding) <> size($query_embedding)
          THEN null
          ELSE vector.similarity.cosine(c.embedding,$query_embedding)
     END AS vector_score
UNWIND supporting_ids AS item_id
WITH item_id,c,vector_score,coalesce(c.lightRagId,elementId(c)) AS chunk_id
ORDER BY item_id,vector_score DESC,coalesce(c.lightRagPosition,c.chunkNr,0),chunk_id
WITH item_id,collect({chunk_id:chunk_id,vector_score:vector_score})
     [..$per_item_limit] AS candidates
UNWIND candidates AS candidate
RETURN item_id AS supporting_item_id,candidate.chunk_id AS chunk_id,
       candidate.vector_score AS vector_score"""


_ENTITY_CHUNKS_QUERY = """UNWIND $item_ids AS item_id
MATCH (e:Entity) WHERE e.lightRagId=item_id OR elementId(e)=item_id
CALL (e) {
    WITH e WHERE size(coalesce(e[$source_chunk_ids_property],[])) > 0
    UNWIND e[$source_chunk_ids_property] AS source_chunk_id
    MATCH (c:Chunk)
    WHERE c.lightRagId=source_chunk_id OR elementId(c)=source_chunk_id
    RETURN c
    UNION ALL
    WITH e WHERE size(coalesce(e[$source_chunk_ids_property],[]))=0
    MATCH (e)-[:referenced_in]->(c:Chunk)
    RETURN c
}
""" + _CHUNK_SCORES_QUERY


_RELATION_CHUNKS_QUERY = """CALL () {
    MATCH (source:Entity)-[r:RELATED]->(target:Entity)
    WHERE r.lightRagId IN $item_ids
    RETURN source,r,target
    UNION ALL
    MATCH (source:Entity)-[r:RELATED]->(target:Entity)
    WHERE elementId(r) IN $item_ids AND r.lightRagId IS NULL
    RETURN source,r,target
}
WITH source,r,target,coalesce(r.lightRagId,elementId(r)) AS item_id
CALL (source,r,target) {
    WITH r WHERE size(coalesce(r[$source_chunk_ids_property],[])) > 0
    UNWIND r[$source_chunk_ids_property] AS source_chunk_id
    MATCH (c:Chunk)
    WHERE c.lightRagId=source_chunk_id OR elementId(c)=source_chunk_id
    RETURN c
    UNION ALL
    WITH source,r,target WHERE size(coalesce(r[$source_chunk_ids_property],[]))=0
    MATCH (source)-[:referenced_in]->(c:Chunk)<-[:referenced_in]-(target)
    RETURN c
}
""" + _CHUNK_SCORES_QUERY


_QASA_STORAGE: Neo4jQasaStorage | None = None
_QASA_STORAGE_LOCK = threading.Lock()


def get_qasa_storage() -> Neo4jQasaStorage:
    global _QASA_STORAGE
    if _QASA_STORAGE is None:
        with _QASA_STORAGE_LOCK:
            if _QASA_STORAGE is None:
                base = get_light_rag_storage()
                _QASA_STORAGE = Neo4jQasaStorage(
                    base.connection,
                    embedding_dimensions=base.embedding_dimensions,
                    max_source_ids_per_entity=base.max_source_ids_per_entity,
                    max_source_ids_per_relation=base.max_source_ids_per_relation,
                    query_timeout_seconds=get_qasa_query_timeout_seconds(),
                )
                # Ein Chunkvektor-Cache je Prozess, sonst laege die Matrix doppelt im Speicher.
                _QASA_STORAGE._chunk_vectors = base._chunk_vectors
    return _QASA_STORAGE


def clear_qasa_storage() -> None:
    global _QASA_STORAGE
    with _QASA_STORAGE_LOCK:
        _QASA_STORAGE = None


def get_qasa_query_timeout_seconds() -> float | None:
    """Serverseitiges Transaktionslimit fuer QASA-Queries.

    Muss unter dem Clienttimeout des Benchmarkadapters liegen. Sonst gibt der
    Client auf, waehrend Neo4j weiterrechnet, und die aufgegebene Arbeit
    ueberlagert sich mit den naechsten Anfragen. `0` schaltet das Limit ab.
    """
    raw = os.getenv("QASA_QUERY_TIMEOUT_SECONDS", "60")
    value = float(raw)
    return None if value <= 0 else value
