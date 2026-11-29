import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from pathRagOntologyRetrieval import api
from pathRagOntologyRetrieval.planner import PromptPathOntologyPlanner, validate_plan
from pathRagOntologyRetrieval.storage import Neo4jPathOntologyStore
from utils.retrieval_budget import RetrievalTimeout
from ontology_path_fixtures import build, plan


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.retriever = build()
        self.app = FastAPI()
        self.app.include_router(api.pathRagOntologyRouter)

        async def factory():
            return lambda: self.retriever

        self.app.dependency_overrides[api._retriever_factory] = factory
        self.manager = Mock()
        self.manager.graph.return_value = self.retriever.native.prepared_graph
        self.patch = patch.object(api, "path_graph_preparation", self.manager)
        self.patch.start()
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.patch.stop()

    def test_registered_routes_and_default_ablation(self):
        schema = self.app.openapi()
        self.assertIn("/pathRagOntology/prepare", schema["paths"])
        self.assertIn("/pathRagOntology/ready", schema["paths"])
        response = self.client.post("/pathRagOntology/retrieve", json={"question": "q"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["ontology"]["settings"]["mode"], "guided")
        self.assertFalse(result["ontology"]["settings"]["expand_targets"])
        self.assertIn("request_id", result["execution"])
        self.assertEqual(result["ontology"]["ontology_version"], HEAVY_REFINED_ONTOLOGY.version)

    def test_explicit_plan_and_ablations_survive_serialization(self):
        response = self.client.post("/pathRagOntology/retrieve", json={
            "question": "q", "plan": plan().model_dump(),
            "ontology": {"evidence_selection": True, "render_ontology": True},
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.retriever.planner.plan.assert_not_called()
        self.assertTrue(response.json()["paths"][0]["ontology_hops"])
        self.assertIn("fact-directed_by", response.json()["context"])

    def test_cold_graph_returns_503_before_planning(self):
        self.manager.graph.return_value = None
        self.manager.status.return_value = {"status": "loading"}
        response = self.client.post("/pathRagOntology/retrieve", json={"question": "q"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["Retry-After"], "2")
        self.retriever.native.query_analyzer.analyze.assert_not_called()
        self.retriever.planner.plan.assert_not_called()

    def test_unknown_switch_and_invalid_strength_are_rejected(self):
        for settings in [{"mode": "typo"}, {"strength": 1}, {"strength": -1}, {"strength": "NaN"}, {"enabled": True}]:
            with self.subTest(settings=settings):
                response = self.client.post("/pathRagOntology/retrieve", json={"question": "q", "ontology": settings})
                self.assertEqual(response.status_code, 422)

    def test_unknown_explicit_anchor_returns_422(self):
        response = self.client.post("/pathRagOntology/retrieve", json={"question": "q", "plan": plan(("unknown",)).model_dump()})
        self.assertEqual(response.status_code, 422)

    def test_late_mode_cannot_silently_expand_candidates(self):
        response = self.client.post("/pathRagOntology/retrieve", json={"question": "q", "ontology": {"mode": "rerank", "expand_targets": True}})
        self.assertEqual(response.status_code, 422)

    def test_timeout_maps_to_504_with_diagnostics(self):
        self.retriever.planner.plan.side_effect = RetrievalTimeout("deadline")
        response = self.client.post("/pathRagOntology/retrieve", json={"question": "q"})
        self.assertEqual(response.status_code, 504)
        self.assertIn("request_id", response.json()["detail"]["execution"])


class PlannerTest(unittest.TestCase):
    def test_invalid_middle_step_is_not_silently_removed(self):
        invalid = plan()
        invalid.paths[0].steps[0].predicate = "imaginary"
        with self.assertRaises(ValueError):
            validate_plan(invalid, {"film"}, HEAVY_REFINED_ONTOLOGY)
        self.assertEqual(len(invalid.paths[0].steps), 2)

    def test_incompatible_chain_is_rejected(self):
        invalid = plan()
        invalid.paths[0].steps[1].predicate = "capital_of"
        invalid.paths[0].steps[1].expected_target_types = ["country"]
        with self.assertRaisesRegex(ValueError, "consecutive"):
            validate_plan(invalid, {"film"}, HEAVY_REFINED_ONTOLOGY)

    def test_unknown_target_type_is_rejected(self):
        invalid = plan()
        invalid.paths[0].steps[0].expected_target_types = ["imaginary"]
        with self.assertRaisesRegex(ValueError, "target class"):
            validate_plan(invalid, {"film"}, HEAVY_REFINED_ONTOLOGY)

    def test_prompt_planner_parses_grounded_anchor_ids(self):
        retriever = build()
        nodes = retriever.native._link_nodes("q", 40)
        client = Mock()
        client.complete.return_value = "```json\n" + plan().model_dump_json() + "\n```"
        planner = PromptPathOntologyPlanner(client, HEAVY_REFINED_ONTOLOGY)
        result = planner.plan("q", nodes, retriever.store.types)
        self.assertEqual(result.paths[0].anchor_entity_ids, ["film"])
        self.assertIn('"anchors"', client.complete.call_args.args[0][1]["content"])


class StoreTest(unittest.TestCase):
    def test_reads_are_versioned_batched_and_have_no_preselection_or_writes(self):
        connection = Mock()
        connection.execute_query.return_value = []
        store = Neo4jPathOntologyStore(connection)
        store.incident_assertions("2.1.0", [f"entity-{index}" for index in range(17)])
        self.assertEqual(connection.execute_query.call_count, 2)
        for call in connection.execute_query.call_args_list:
            query, params = call.args
            self.assertNotIn("LIMIT", query)
            self.assertNotIn("CREATE", query)
            self.assertIn("lightRagId:entity_id", query)
            self.assertEqual(params["version"], "2.1.0")

    def test_entity_types_are_read_from_the_requested_version(self):
        connection = Mock()
        connection.execute_query.return_value = [{"entity_id": "x", "types": ["city"]}]
        self.assertEqual(Neo4jPathOntologyStore(connection).entity_types("2.1.0", ["x"]), {"x": ["city"]})
        self.assertIn("ontologyVersion:$version", connection.execute_query.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
