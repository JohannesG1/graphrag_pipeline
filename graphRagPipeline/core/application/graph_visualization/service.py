from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from neo4j import READ_ACCESS, unit_of_work
from neo4j.graph import Graph as Neo4jGraph
from neo4j.graph import Node as Neo4jNode
from neo4j.graph import Relationship as Neo4jRelationship

from db.DbConnection import Neo4jConnection, getDbConnection

from .models import (
    CypherGraphRequest,
    GraphNode,
    GraphRelationship,
    GraphVisualizationResult,
    QueryGraph,
)
from .renderer import SvgGraphRenderer


class EmptyGraphResultError(ValueError):
    pass


class GraphResultTooLargeError(ValueError):
    pass


class WriteCypherNotAllowedError(ValueError):
    pass


class CypherGraphSource(Protocol):
    def execute(self, cypher: str, parameters: dict[str, Any]) -> QueryGraph: ...


@dataclass(frozen=True)
class Neo4jCypherGraphSource:
    connection: Neo4jConnection
    timeout_seconds: float = 30.0
    max_result_nodes: int = 5_000
    max_result_relationships: int = 10_000

    def execute(self, cypher: str, parameters: dict[str, Any]) -> QueryGraph:
        def read_graph(transaction) -> QueryGraph:
            summary = transaction.run(
                f"EXPLAIN\n{cypher}", parameters
            ).consume()
            if summary.query_type != "r":
                raise WriteCypherNotAllowedError(
                    "Only read-only Cypher is allowed; Neo4j classified "
                    f"this query as {summary.query_type!r}"
                )
            result = transaction.run(cypher, parameters)
            graph = _convert_neo4j_graph(result.graph())
            if len(graph.nodes) > self.max_result_nodes:
                raise GraphResultTooLargeError(
                    f"Cypher returned more than {self.max_result_nodes} nodes; "
                    "reduce the result with WHERE or LIMIT"
                )
            if len(graph.relationships) > self.max_result_relationships:
                raise GraphResultTooLargeError(
                    "Cypher returned more than "
                    f"{self.max_result_relationships} relationships; "
                    "reduce the result with WHERE or LIMIT"
                )
            return graph

        timed_read_graph = unit_of_work(timeout=self.timeout_seconds)(read_graph)
        with self.connection.driver.session(
            default_access_mode=READ_ACCESS
        ) as session:
            return session.execute_read(timed_read_graph)


@dataclass(frozen=True)
class GraphVisualizationService:
    graph_source: CypherGraphSource
    renderer: SvgGraphRenderer = field(default_factory=SvgGraphRenderer)

    def visualize(self, request: CypherGraphRequest) -> GraphVisualizationResult:
        graph = self.graph_source.execute(request.cypher, request.parameters)
        if not graph.nodes:
            raise EmptyGraphResultError(
                "Cypher returned no graph values. Return nodes, relationships, "
                "or paths instead of scalar properties only."
            )
        rendered = self.renderer.render(
            graph,
            title=request.title,
            width=request.width,
            height=request.height,
            max_nodes=request.max_nodes,
            max_relationships=request.max_relationships,
        )
        return GraphVisualizationResult(
            svg=rendered.svg,
            total_nodes=len(graph.nodes),
            total_relationships=len(graph.relationships),
            rendered_nodes=rendered.rendered_nodes,
            rendered_relationships=rendered.rendered_relationships,
        )


def get_graph_visualization_service() -> GraphVisualizationService:
    return GraphVisualizationService(
        graph_source=Neo4jCypherGraphSource(getDbConnection())
    )


def _convert_neo4j_graph(graph: Neo4jGraph) -> QueryGraph:
    nodes = tuple(_convert_node(node) for node in graph.nodes)
    node_ids = {node.element_id for node in nodes}
    relationships: list[GraphRelationship] = []
    for relationship in graph.relationships:
        converted = _convert_relationship(relationship)
        if converted.source in node_ids and converted.target in node_ids:
            relationships.append(converted)
    return QueryGraph(nodes=nodes, relationships=tuple(relationships))


def _convert_node(node: Neo4jNode) -> GraphNode:
    properties = dict(node)
    labels = tuple(sorted(str(label) for label in node.labels))
    return GraphNode(
        element_id=str(node.element_id),
        caption=_node_caption(properties, labels, str(node.element_id)),
        labels=labels,
        tooltip=_entity_tooltip(labels, properties),
    )


def _convert_relationship(
    relationship: Neo4jRelationship,
) -> GraphRelationship:
    if relationship.start_node is None or relationship.end_node is None:
        raise ValueError("Neo4j returned a relationship without endpoint nodes")
    properties = dict(relationship)
    relationship_type = str(relationship.type)
    return GraphRelationship(
        element_id=str(relationship.element_id),
        source=str(relationship.start_node.element_id),
        target=str(relationship.end_node.element_id),
        relationship_type=relationship_type,
        tooltip=_relationship_tooltip(relationship_type, properties),
    )


def _node_caption(
    properties: dict[str, Any], labels: tuple[str, ...], element_id: str
) -> str:
    for key in ("name", "title", "label", "id", "key", "text"):
        value = properties.get(key)
        if value is not None and str(value).strip():
            return _truncate(" ".join(str(value).split()), 70)
    if labels:
        return f"{labels[0]} {element_id[-8:]}"
    return f"Node {element_id[-8:]}"


def _entity_tooltip(
    labels: tuple[str, ...], properties: dict[str, Any]
) -> str:
    label_text = ":".join(labels) if labels else "Node"
    details = _format_properties(properties)
    return f"{label_text}\n{details}" if details else label_text


def _relationship_tooltip(
    relationship_type: str, properties: dict[str, Any]
) -> str:
    details = _format_properties(properties)
    return f"{relationship_type}\n{details}" if details else relationship_type


def _format_properties(properties: dict[str, Any]) -> str:
    visible = {
        str(key): value
        for key, value in properties.items()
        if str(key).casefold() not in {"embedding", "vector"}
    }
    if not visible:
        return ""
    serialized = json.dumps(
        visible,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return _truncate(serialized, 1_000)


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."
