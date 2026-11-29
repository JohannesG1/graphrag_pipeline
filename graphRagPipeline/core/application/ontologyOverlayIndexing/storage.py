from __future__ import annotations

import threading
from typing import Protocol

from db.DbConnection import Neo4jConnection, getDbConnection
from lightRag.models import utc_now_iso


class OntologyOverlayStateStore(Protocol):
    def is_complete(self, document_id: str, overlay_key: str) -> bool: ...

    def mark_complete(self, document_id: str, overlay_key: str) -> None: ...


class Neo4jOntologyOverlayStateStore:
    def __init__(self, connection: Neo4jConnection) -> None:
        self.connection = connection

    def is_complete(self, document_id: str, overlay_key: str) -> bool:
        rows = self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$document_id})
               RETURN $overlay_key IN coalesce(d.ontologyOverlayVersions,[])
                 AS complete""",
            {"document_id": document_id, "overlay_key": overlay_key},
        )
        return bool(rows and rows[0]["complete"])

    def mark_complete(self, document_id: str, overlay_key: str) -> None:
        rows = self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$document_id})
               SET d.ontologyOverlayVersions=reduce(
                     result=coalesce(d.ontologyOverlayVersions,[]),
                     value IN [$overlay_key] |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   d.ontologyOverlayUpdatedAt=$updated_at
               RETURN d.lightRagId AS document_id""",
            {
                "document_id": document_id,
                "overlay_key": overlay_key,
                "updated_at": utc_now_iso(),
            },
        )
        if not rows:
            raise KeyError(f"Unknown LightRAG document: {document_id}")


class InMemoryOntologyOverlayStateStore:
    def __init__(self) -> None:
        self.completed: set[tuple[str, str]] = set()

    def is_complete(self, document_id: str, overlay_key: str) -> bool:
        return (document_id, overlay_key) in self.completed

    def mark_complete(self, document_id: str, overlay_key: str) -> None:
        self.completed.add((document_id, overlay_key))


_STORE: Neo4jOntologyOverlayStateStore | None = None
_STORE_LOCK = threading.Lock()


def get_ontology_overlay_state_store() -> Neo4jOntologyOverlayStateStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = Neo4jOntologyOverlayStateStore(getDbConnection())
    return _STORE


def clear_ontology_overlay_state_store() -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = None
