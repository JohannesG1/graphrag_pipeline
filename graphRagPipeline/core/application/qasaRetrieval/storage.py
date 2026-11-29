from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

from db.DbConnection import Neo4jConnection, getDbConnection

from .chunk_storage import clear_qasa_storage, get_qasa_query_timeout_seconds
from .expansion import expand_frontier


@dataclass(frozen=True)
class QasaExpansionEdge:
    source_id: str
    target_id: str
    relation_id: str
    gate: float
    relation_description: str


@dataclass(frozen=True)
class QasaGraphEdge:
    source_id: str
    target_id: str
    relation_id: str
    relation_description: str


class QasaGraphReader(Protocol):
    def expand(
        self,
        frontier: list[tuple[str, float]],
        query_embedding: list[float],
        enable_gate: bool,
        max_neighbours_per_node: int,
        *, similarity_cache: dict[str, float | None] | None = None,
        include_descriptions: bool = True,
        neighbour_cap: int | None = None,
    ) -> list[QasaExpansionEdge]: ...

    def get_active_edges(
        self,
        activations: dict[str, float],
        max_edges: int,
    ) -> tuple[list[QasaGraphEdge], bool]: ...


class Neo4jQasaGraphReader:
    """Read only the query-local frontier and activated subgraph from Neo4j.

    Missing or incompatible embeddings are excluded before Top-K when the
    gate is enabled. Target similarities are cached only within one question;
    the uniform ablation neither reads nor filters target embeddings.
    """

    # Klassenattribut, damit auch ohne __init__ gebaute Instanzen (Tests)
    # das Feld haben. None = kein serverseitiges Limit, wie bisher.
    query_timeout_seconds: float | None = None

    def __init__(
        self,
        connection: Neo4jConnection,
        query_timeout_seconds: float | None = None,
    ) -> None:
        self.connection = connection
        self.query_timeout_seconds = query_timeout_seconds

    def expand(
        self,
        frontier: list[tuple[str, float]],
        query_embedding: list[float],
        enable_gate: bool,
        max_neighbours_per_node: int,
        *, similarity_cache: dict[str, float | None] | None = None,
        include_descriptions: bool = True,
        neighbour_cap: int | None = None,
    ) -> list[QasaExpansionEdge]:
        if not frontier:
            return []
        rows = expand_frontier(
            self.connection, frontier, query_embedding, enable_gate,
            max_neighbours_per_node, self.query_timeout_seconds,
            similarity_cache if similarity_cache is not None else {},
            include_descriptions=include_descriptions,
            neighbour_cap=neighbour_cap,
        )
        return [
            QasaExpansionEdge(
                source_id=row["source_id"],
                target_id=row["target_id"],
                relation_id=row["relation_id"],
                gate=(
                    normalized_cosine_to_raw_gate(row.get("normalized_similarity"))
                    if enable_gate
                    else 1.0
                ),
                relation_description=_relation_text(row),
            )
            for row in rows
        ]

    def get_active_edges(
        self,
        activations: dict[str, float],
        max_edges: int,
    ) -> tuple[list[QasaGraphEdge], bool]:
        if not activations or max_edges < 1:
            return [], False
        active = [
            {"id": entity_id, "activation": activation}
            for entity_id, activation in activations.items()
        ]
        resolved = self.connection.execute_query(
            """UNWIND $active AS item
               MATCH (entity:Entity)
               WHERE entity.lightRagId=item.id OR elementId(entity)=item.id
               RETURN item.id AS input_id, elementId(entity) AS element_id,
                      coalesce(entity.lightRagId,elementId(entity)) AS entity_id""",
            {"active": active},
            timeout_seconds=self.query_timeout_seconds,
        )
        if not resolved:
            return [], False
        sources = [
            {"element_id": row["element_id"], "id": row["entity_id"],
             "activation": activations[row["input_id"]]}
            for row in resolved
        ]
        targets = {
            row["element_id"]: {"id": row["entity_id"], "activation": activations[row["entity_id"]]}
            for row in resolved if row["entity_id"] in activations
        }
        rows = self.connection.execute_query(
            """UNWIND $active AS source_state
               MATCH (source:Entity)
               WHERE elementId(source)=source_state.element_id
               MATCH (source)-[r:RELATED]-(target:Entity)
               WITH source_state,r,$target_by_element[elementId(target)] AS target_state
               WHERE target_state IS NOT NULL AND source_state.id < target_state.id
               WITH source_state.id AS source_id,target_state.id AS target_id,r,
                    source_state.activation AS source_activation,
                    target_state.activation AS target_activation
               ORDER BY (source_activation + target_activation) / 2.0 DESC,
                        toFloat(coalesce(r.weight,1.0)) DESC,
                        source_id,target_id
               LIMIT $query_limit
               RETURN source_id,target_id,
                      coalesce(r.lightRagId,elementId(r)) AS relation_id,
                      coalesce(r.description,'') AS description,
                      coalesce(r.keywords,[]) AS keywords""",
            {
                "active": sources,
                "target_by_element": targets,
                "query_limit": max_edges + 1,
            },
            timeout_seconds=self.query_timeout_seconds,
        )
        truncated = len(rows) > max_edges
        return (
            [
                QasaGraphEdge(
                    source_id=row["source_id"],
                    target_id=row["target_id"],
                    relation_id=row["relation_id"],
                    relation_description=_relation_text(row),
                )
                for row in rows[:max_edges]
            ],
            truncated,
        )


def normalized_cosine_to_raw_gate(score: float | None) -> float:
    if score is None:
        return 0.0
    return max(0.0, min(1.0, 2.0 * float(score) - 1.0))


def _relation_text(row: dict) -> str:
    keywords = ", ".join(str(item) for item in row.get("keywords", []) if item)
    return keywords or str(row.get("description") or "")


_QASA_GRAPH_READER: Neo4jQasaGraphReader | None = None
_QASA_GRAPH_READER_LOCK = threading.Lock()


def get_qasa_graph_reader() -> Neo4jQasaGraphReader:
    global _QASA_GRAPH_READER
    if _QASA_GRAPH_READER is None:
        with _QASA_GRAPH_READER_LOCK:
            if _QASA_GRAPH_READER is None:
                _QASA_GRAPH_READER = Neo4jQasaGraphReader(
                    getDbConnection(),
                    query_timeout_seconds=get_qasa_query_timeout_seconds(),
                )
    return _QASA_GRAPH_READER


def clear_qasa_graph_reader() -> None:
    global _QASA_GRAPH_READER
    with _QASA_GRAPH_READER_LOCK:
        _QASA_GRAPH_READER = None
    clear_qasa_storage()
