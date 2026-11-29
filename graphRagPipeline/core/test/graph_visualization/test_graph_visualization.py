from __future__ import annotations

import unittest
from types import SimpleNamespace
from xml.etree import ElementTree

from fastapi import FastAPI
from fastapi.testclient import TestClient
from neo4j import READ_ACCESS
from neo4j.graph import Graph as Neo4jGraph
from neo4j.graph import Node as Neo4jNode

from graph_visualization.api import (
    get_graph_visualization_service,
    graphVisualizationRouter,
)
from graph_visualization.models import (
    CypherGraphRequest,
    GraphNode,
    GraphRelationship,
    QueryGraph,
)
from graph_visualization.renderer import SvgGraphRenderer
from graph_visualization.service import (
    GraphVisualizationService,
    Neo4jCypherGraphSource,
    WriteCypherNotAllowedError,
)


def _query_graph() -> QueryGraph:
    return QueryGraph(
        nodes=(
            GraphNode(
                element_id="alice",
                caption="Alice <Admin>",
                labels=("Person",),
                tooltip='Person\n{"name": "Alice <Admin>"}',
            ),
            GraphNode(
                element_id="project",
                caption="Project X",
                labels=("Project",),
                tooltip='Project\n{"name": "Project X"}',
            ),
            GraphNode(
                element_id="lab",
                caption="Laboratory",
                labels=("Place",),
                tooltip="Place",
            ),
        ),
        relationships=(
            GraphRelationship(
                element_id="leads",
                source="alice",
                target="project",
                relationship_type="LEADS & MANAGES",
                tooltip="LEADS & MANAGES",
            ),
            GraphRelationship(
                element_id="located",
                source="project",
                target="lab",
                relationship_type="LOCATED_IN",
                tooltip="LOCATED_IN",
            ),
        ),
    )


class RecordingGraphSource:
    def __init__(self, graph: QueryGraph) -> None:
        self.graph = graph
        self.calls: list[tuple[str, dict]] = []

    def execute(self, cypher: str, parameters: dict) -> QueryGraph:
        self.calls.append((cypher, parameters))
        return self.graph


class FakeSummary:
    def __init__(self, query_type: str) -> None:
        self.query_type = query_type


class FakeResult:
    def __init__(self, graph: Neo4jGraph) -> None:
        self._graph = graph

    def graph(self) -> Neo4jGraph:
        return self._graph


class FakeExplainResult:
    def __init__(self, query_type: str) -> None:
        self.query_type = query_type

    def consume(self) -> FakeSummary:
        return FakeSummary(self.query_type)


class FakeTransaction:
    def __init__(self, graph: Neo4jGraph, query_type: str = "r") -> None:
        self.graph = graph
        self.query_type = query_type
        self.calls: list[tuple[str, dict]] = []

    def run(self, cypher: str, parameters: dict):
        self.calls.append((cypher, parameters))
        if cypher.startswith("EXPLAIN\n"):
            return FakeExplainResult(self.query_type)
        return FakeResult(self.graph)


class FakeSession:
    def __init__(self, transaction: FakeTransaction) -> None:
        self.transaction = transaction
        self.timeout: float | None = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def execute_read(self, callback):
        self.timeout = callback.timeout
        return callback(self.transaction)


class FakeDriver:
    def __init__(self, session: FakeSession) -> None:
        self.fake_session = session
        self.session_arguments: dict = {}

    def session(self, **kwargs) -> FakeSession:
        self.session_arguments = kwargs
        return self.fake_session


def _neo4j_graph() -> Neo4jGraph:
    graph = Neo4jGraph()
    alice = Neo4jNode(
        graph,
        "node-alice",
        1,
        ("Person",),
        {"name": "Alice", "embedding": [0.1, 0.2]},
    )
    project = Neo4jNode(
        graph,
        "node-project",
        2,
        ("Project",),
        {"title": "Project X"},
    )
    relationship_type = graph.relationship_type("LEADS")
    relationship = relationship_type(graph, "rel-leads", 3, {"since": 2024})
    relationship._start_node = alice
    relationship._end_node = project
    graph._nodes[alice.element_id] = alice
    graph._nodes[project.element_id] = project
    graph._relationships[relationship.element_id] = relationship
    return graph


class GraphVisualizationTests(unittest.TestCase):
    def test_service_executes_cypher_and_renders_result(self) -> None:
        source = RecordingGraphSource(_query_graph())
        service = GraphVisualizationService(source)
        request = CypherGraphRequest(
            cypher="MATCH p=(n)-[r]->(m) RETURN p LIMIT $limit",
            parameters={"limit": 5},
            title="Demo",
        )

        result = service.visualize(request)

        self.assertEqual(source.calls, [(request.cypher, {"limit": 5})])
        self.assertEqual(result.total_nodes, 3)
        self.assertEqual(result.total_relationships, 2)
        self.assertEqual(result.rendered_nodes, 3)
        self.assertEqual(result.rendered_relationships, 2)
        self.assertIn("<svg", result.svg)
        self.assertIn("Demo", result.svg)

    def test_neo4j_source_uses_read_transaction_and_converts_graph_values(self) -> None:
        transaction = FakeTransaction(_neo4j_graph())
        session = FakeSession(transaction)
        driver = FakeDriver(session)
        source = Neo4jCypherGraphSource(
            SimpleNamespace(driver=driver),
            timeout_seconds=12.5,
        )

        graph = source.execute("MATCH p=()-->() RETURN p", {"answer": 42})

        self.assertEqual(
            driver.session_arguments,
            {"default_access_mode": READ_ACCESS},
        )
        self.assertEqual(session.timeout, 12.5)
        self.assertEqual(
            transaction.calls,
            [
                ("EXPLAIN\nMATCH p=()-->() RETURN p", {"answer": 42}),
                ("MATCH p=()-->() RETURN p", {"answer": 42}),
            ],
        )
        self.assertEqual({node.caption for node in graph.nodes}, {"Alice", "Project X"})
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(graph.relationships[0].relationship_type, "LEADS")
        self.assertNotIn("embedding", graph.nodes[0].tooltip)

    def test_neo4j_source_rejects_query_not_classified_as_read_only(self) -> None:
        transaction = FakeTransaction(_neo4j_graph(), query_type="rw")
        session = FakeSession(transaction)
        source = Neo4jCypherGraphSource(
            SimpleNamespace(driver=FakeDriver(session))
        )

        with self.assertRaises(WriteCypherNotAllowedError):
            source.execute("MATCH (n) DELETE n", {})

        self.assertEqual(
            transaction.calls,
            [("EXPLAIN\nMATCH (n) DELETE n", {})],
        )

    def test_renderer_is_deterministic_and_escapes_database_content(self) -> None:
        renderer = SvgGraphRenderer()

        first = renderer.render(
            _query_graph(),
            title="A & B <Report>",
            width=900,
            height=600,
            max_nodes=20,
            max_relationships=20,
        )
        second = renderer.render(
            _query_graph(),
            title="A & B <Report>",
            width=900,
            height=600,
            max_nodes=20,
            max_relationships=20,
        )

        self.assertEqual(first.svg, second.svg)
        ElementTree.fromstring(first.svg)
        self.assertIn("A &amp; B &lt;Report&gt;", first.svg)
        self.assertIn("Alice &lt;Admin&gt;", first.svg)
        self.assertIn("LEADS &amp; MANAGES", first.svg)
        self.assertNotIn("<Admin>", first.svg)

    def test_renderer_uses_distinct_type_colors_and_a_counted_legend(self) -> None:
        graph = QueryGraph(
            nodes=(
                GraphNode("document", "Source", ("Document",), "Document"),
                GraphNode("chunk", "Paragraph", ("Chunk",), "Chunk"),
                GraphNode("entity", "Concept", ("Entity",), "Entity"),
            ),
            relationships=(),
        )

        result = SvgGraphRenderer().render(
            graph,
            title="Typed graph",
            width=900,
            height=600,
            max_nodes=20,
            max_relationships=20,
        )

        root = ElementTree.fromstring(result.svg)
        node_groups = [
            element
            for element in root.iter()
            if element.attrib.get("class") == "node-group"
        ]
        type_fills = {}
        for group in node_groups:
            node_rectangle = next(
                child
                for child in group
                if child.attrib.get("class") == "node"
            )
            type_fills[group.attrib["data-node-type"]] = node_rectangle.attrib["fill"]

        self.assertEqual(set(type_fills), {"Document", "Chunk", "Entity"})
        self.assertEqual(len(set(type_fills.values())), 3)
        self.assertIn("Document (1)", result.svg)
        self.assertIn("Chunk (1)", result.svg)
        self.assertIn("Entity (1)", result.svg)
        self.assertIn("Legende der Knotentypen", result.svg)

    def test_renderer_prefers_specific_label_over_generic_entity_label(self) -> None:
        graph = QueryGraph(
            nodes=(
                GraphNode(
                    "alice",
                    "Alice",
                    ("Entity", "Person"),
                    "Entity:Person",
                ),
            ),
            relationships=(),
        )

        result = SvgGraphRenderer().render(
            graph,
            title="Specific types",
            width=700,
            height=500,
            max_nodes=20,
            max_relationships=20,
        )

        self.assertIn('data-node-type="Person"', result.svg)
        self.assertIn("Person (1)", result.svg)
        self.assertIn("Entity:Person", result.svg)

    def test_service_reports_nodes_and_relationships_omitted_by_limits(self) -> None:
        service = GraphVisualizationService(RecordingGraphSource(_query_graph()))
        result = service.visualize(
            CypherGraphRequest(
                cypher="MATCH p=()--() RETURN p",
                max_nodes=2,
                max_relationships=1,
            )
        )

        self.assertEqual(result.rendered_nodes, 2)
        self.assertEqual(result.rendered_relationships, 1)
        self.assertEqual(result.omitted_nodes, 1)
        self.assertEqual(result.omitted_relationships, 1)

    def test_api_exposes_only_one_route_and_returns_svg(self) -> None:
        source = RecordingGraphSource(_query_graph())
        service = GraphVisualizationService(source)
        app = FastAPI()
        app.include_router(graphVisualizationRouter)
        app.dependency_overrides[get_graph_visualization_service] = lambda: service

        graph_routes = [
            route
            for route in app.routes
            if getattr(route, "path", "").startswith("/graphVisualization")
        ]
        self.assertEqual(len(graph_routes), 1)
        self.assertEqual(graph_routes[0].path, "/graphVisualization")
        self.assertEqual(graph_routes[0].methods, {"POST"})

        with TestClient(app) as client:
            response = client.post(
                "/graphVisualization",
                json={
                    "cypher": "MATCH p=(n)-[r]->(m) RETURN p LIMIT $limit",
                    "parameters": {"limit": 10},
                    "title": "Database graph",
                },
            )
            old_route_response = client.post(
                "/graphVisualization/svg",
                json={"cypher": "MATCH (n) RETURN n"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("image/svg+xml"))
        self.assertIn(
            'filename="Database_graph.svg"',
            response.headers["content-disposition"],
        )
        self.assertEqual(response.headers["x-graph-nodes"], "3")
        self.assertEqual(response.headers["x-graph-relationships"], "2")
        self.assertIn("<svg", response.text)
        self.assertEqual(old_route_response.status_code, 404)

    def test_api_rejects_scalar_only_cypher_result(self) -> None:
        service = GraphVisualizationService(
            RecordingGraphSource(QueryGraph(nodes=(), relationships=()))
        )
        app = FastAPI()
        app.include_router(graphVisualizationRouter)
        app.dependency_overrides[get_graph_visualization_service] = lambda: service

        with TestClient(app) as client:
            response = client.post(
                "/graphVisualization",
                json={"cypher": "MATCH (n) RETURN n.name"},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("no graph values", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
