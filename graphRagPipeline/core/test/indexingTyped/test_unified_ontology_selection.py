from __future__ import annotations

import importlib
import json
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from Indexing_onthologie.catalog import ONTOLOGIES, get_ontology
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from indexingTyped import api
from indexingTyped.answer_type import (
    _answer_type_messages,
    clear_answer_type_predictor,
    get_answer_type_predictor,
    parse_answer_type_output,
)
from indexingTyped.graph_reader import clear_typed_graph_reader, get_typed_graph_reader
from indexingTyped.HippoRag2TypedRetriever import HippoRag2PriorDiagnostics
from indexingTyped.LightRagTypedRetriever import clear_indexing_typed_retriever
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetrieval
from indexingTyped.UnifiedOntologyRetriever import (
    HippoRag2UnifiedRetrieval,
    clear_unified_ontology_retrievers,
)
from lightRag.retrieval import LightRagRetriever
from lightragOntPriorRetrieval.ontologyPathPrior import path_prior_messages, validate_path_prior


light_factory = importlib.import_module("indexingTyped.LightRagUnifiedRetriever")
typed_factory = importlib.import_module("indexingTyped.LightRagTypedRetriever")
hippo_factory = importlib.import_module("indexingTyped.UnifiedOntologyRetriever")


class OntologyFactoryTests(unittest.TestCase):
    def setUp(self):
        clear_typed_graph_reader()
        clear_indexing_typed_retriever()
        clear_unified_ontology_retrievers()
        clear_answer_type_predictor()
        self.addCleanup(clear_typed_graph_reader)
        self.addCleanup(clear_indexing_typed_retriever)
        self.addCleanup(clear_unified_ontology_retrievers)
        self.addCleanup(clear_answer_type_predictor)

    def test_light_components_and_caches_follow_successive_schema_selections(self):
        native = LightRagRetriever(storage=Mock(), query_analyzer=Mock(), embedder=Mock())
        client = Mock()
        with patch.object(typed_factory, "get_light_rag_retriever", return_value=native), \
             patch.object(typed_factory, "create_light_rag_chat_client", return_value=client), \
             patch.object(light_factory, "create_light_rag_chat_client", return_value=client), \
             patch.object(light_factory, "get_ontology_retrieval_store", return_value=Mock()), \
             patch.object(light_factory, "getPromptQuestionTypePredictor", return_value=Mock()), \
             patch("indexingTyped.answer_type.create_light_rag_chat_client", return_value=client), \
             patch("indexingTyped.graph_reader.getDbConnection", return_value=Mock()):
            results = {}
            for key, ontology in ONTOLOGIES.items():
                retriever = light_factory.get_light_rag_unified_retriever(ontology)
                results[key] = retriever
                self.assertIs(retriever.base.ontology, ontology)
                self.assertIs(retriever.base.typed_query_analyzer.ontology, ontology)
                self.assertIs(retriever.base.typed_graph_reader.ontology, ontology)
                self.assertIs(retriever.prior_predictor.ontology, ontology)
                self.assertIs(retriever.answer_type_predictor.ontology, ontology)
            self.assertEqual(len({id(r.base) for r in results.values()}), 4)
            self.assertEqual(len({id(r.base.typed_graph_reader) for r in results.values()}), 4)
            self.assertEqual(len({id(r.answer_type_predictor) for r in results.values()}), 4)
            again = light_factory.get_light_rag_unified_retriever(get_ontology("small"))
            self.assertIs(again.base, results["small"].base)

    def test_hippo_walk_gate_and_reader_share_selected_schema_without_cache_leak(self):
        native = HippoRag2Retriever(storage=Mock(), graph_reader=Mock(), embedder=Mock())
        with patch.object(hippo_factory, "get_hippo_rag_2_retriever", return_value=native), \
             patch("indexingTyped.graph_reader.getDbConnection", return_value=Mock()):
            results = [hippo_factory.get_unified_ontology_retriever(ontology=o)
                       for o in ONTOLOGIES.values()]
            self.assertEqual(len({id(r) for r in results}), 4)
            for ontology, retriever in zip(ONTOLOGIES.values(), results):
                self.assertIs(retriever.ontology, ontology)
                self.assertIs(retriever.base.ontology, ontology)
                self.assertIs(retriever.base.typed_graph_reader, retriever.typed_graph_reader)
                self.assertIs(retriever.typed_graph_reader.ontology, ontology)
                self.assertIs(hippo_factory.get_unified_ontology_retriever(ontology=ontology), retriever)

    def test_database_relation_filter_changes_with_schema(self):
        connection = Mock(execute_query=Mock(return_value=[]))
        with patch("indexingTyped.graph_reader.getDbConnection", return_value=connection):
            get_typed_graph_reader(get_ontology("dbpedia")).get_typed_adjacency()
            dbpedia_query = connection.execute_query.call_args.args[0]
            get_typed_graph_reader(get_ontology("refined")).get_typed_adjacency()
            refined_query = connection.execute_query.call_args.args[0]
        self.assertIn("BIRTH_PLACE", dbpedia_query)
        self.assertNotIn("BORN_IN", dbpedia_query)
        self.assertIn("BORN_IN", refined_query)
        self.assertNotEqual(dbpedia_query, refined_query)


class OntologyPromptTests(unittest.TestCase):
    def test_answer_type_example_uses_existing_class_even_for_small_schema(self):
        for ontology in ONTOLOGIES.values():
            with self.subTest(ontology=ontology.name):
                messages = _answer_type_messages("Where?", ontology)
                for message in messages:
                    if message["role"] == "assistant":
                        answer = json.loads(message["content"])
                        if answer["target_type"]:
                            self.assertIn(answer["target_type"], ontology.classes)

    def test_prior_examples_and_validation_use_selected_relation_names(self):
        dbpedia = get_ontology("dbpedia")
        message = path_prior_messages("Where was Alice born?", "bridge", dbpedia)[0]["content"]
        self.assertIn("`birth_place`", message)
        self.assertNotIn("`born_in`", message)
        self.assertNotIn("`directed_by`", message)
        raw = {
            "anchors": [{"name": "Alice", "entity_type": "person"}],
            "steps": [{"predicate": "birth_place", "direction": "outgoing", "target_type": "city"}],
            "answer_type": "city",
        }
        self.assertEqual(validate_path_prior(raw, "bridge", dbpedia).steps[0].predicate, "birth_place")
        self.assertEqual(validate_path_prior(raw, "bridge", get_ontology("refined")).steps[0].predicate, "born_in")

    def test_dbpedia_specific_answer_type_is_resolved_using_selected_schema(self):
        output = '{"answer_form":"typed_entity","target_type":"record_label"}'
        self.assertEqual(parse_answer_type_output(output, get_ontology("dbpedia")).target_type, "record_label")
        with self.assertRaises(ValueError):
            parse_answer_type_output(output, get_ontology("refined"))


class OntologyRequestTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(api.indexingTypedRouter)
        self.client = TestClient(self.app)

    def test_light_request_passes_all_four_choices_to_factory(self):
        retriever = Mock()
        retriever.retrieve.return_value = LightRagUnifiedRetrieval(question="Question", mode="mix", keywords={})
        factory = Mock(return_value=retriever)
        self.app.dependency_overrides[api._light_rag_unified_factory] = lambda: factory
        for key, ontology in ONTOLOGIES.items():
            response = self.client.post("/indexingTyped/unified/lightRag/retrieve",
                                        json={"question": "Question", "ontology": key})
            self.assertEqual(response.status_code, 200, response.text)
            factory.assert_called_with(ontology=ontology)
            self.assertNotIn("ontology", retriever.retrieve.call_args.kwargs)
        response = self.client.post("/indexingTyped/unified/lightRag/retrieve", json={"question": "Question"})
        self.assertEqual(response.status_code, 200, response.text)
        factory.assert_called_with(ontology=get_ontology("refined"))

    def test_hippo_request_passes_schema_to_retriever_and_both_predictors(self):
        retriever = Mock()
        retriever.retrieve.return_value = HippoRag2UnifiedRetrieval(
            question="Question", prior=HippoRag2PriorDiagnostics(question_type="bridge"))
        prior = Mock()
        client = Mock()
        client.complete.return_value = '{"answer_form":"typed_entity","target_type":"record_label"}'
        with patch.object(api, "get_unified_ontology_retriever", return_value=retriever) as factory, \
             patch.object(api, "create_light_rag_chat_client", return_value=client), \
             patch.object(api, "PromptOntologyPathPrior", return_value=prior) as prior_factory, \
             patch.object(api, "get_answer_type_predictor", wraps=get_answer_type_predictor) as answer_factory, \
             patch("indexingTyped.answer_type.create_light_rag_chat_client", return_value=client):
            clear_answer_type_predictor()
            self.addCleanup(clear_answer_type_predictor)
            for key, ontology in ONTOLOGIES.items():
                response = self.client.post("/indexingTyped/unified/hippoRag2/retrieve", json={
                    "question": "Question", "question_type": "bridge", "ontology": key})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIs(factory.call_args.kwargs["ontology"], ontology)
                prior_factory.assert_called_with(client, ontology=ontology)
                answer_factory.assert_called_with(ontology)

    def test_answer_override_is_validated_against_request_schema(self):
        retriever = Mock()
        retriever.retrieve.return_value = HippoRag2UnifiedRetrieval(
            question="Question", prior=HippoRag2PriorDiagnostics(question_type="unclear"))
        self.app.dependency_overrides[api._unified_prior_predictor] = lambda: Mock()
        with patch.object(api, "get_unified_ontology_retriever", return_value=retriever):
            body = {"question": "Question", "answer_type_override": "record_label",
                    "prior_restart_weight": 0, "signature_weights": {"mode": "off"},
                    "answer_type": {"enabled": False}}
            accepted = self.client.post("/indexingTyped/unified/hippoRag2/retrieve",
                                        json={**body, "ontology": "dbpedia"})
            rejected = self.client.post("/indexingTyped/unified/hippoRag2/retrieve",
                                        json={**body, "ontology": "refined"})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(rejected.status_code, 422, rejected.text)

    def test_unknown_ontology_is_rejected_before_initialization(self):
        with patch.object(api, "get_unified_ontology_retriever") as hippo, \
             patch.object(api, "get_light_rag_unified_retriever") as light, \
             patch.object(api, "create_light_rag_chat_client") as client:
            for method in ("lightRag", "hippoRag2"):
                response = self.client.post(f"/indexingTyped/unified/{method}/retrieve",
                                            json={"question": "Question", "ontology": "typo"})
                self.assertEqual(response.status_code, 422, response.text)
            hippo.assert_not_called()
            light.assert_not_called()
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
