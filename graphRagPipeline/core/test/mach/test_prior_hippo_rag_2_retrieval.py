import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hippoRag2Retrieval.graph_cache import clear_ppr_graph
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from indexingTyped.HippoRag2TypedRetriever import HippoRag2PriorRetriever
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from lightragOntPriorRetrieval import OntologyPathPrior, QuestionTypePrediction
from lightragOntPriorRetrieval.ontologyPathPrior import Anchor, PathStep
from mach.api import meinERPRouter
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from mach.retrieval import get_erp_prior_hippo_rag_2_retriever, get_erp_prior_predictor
from mach.table_storage import get_erp_table_store
from test_support import InMemoryLightRagStorage
from utils.retrieval_budget import current_budget


PRIOR_PATH = "/meinERP/prior/hippoRag2/retrieve"
QUESTION = "Zu welcher Tabelle gehoert die Importzeile?"


def _prior():
    return OntologyPathPrior(
        question_type="bridge", question=QUESTION,
        anchors=[Anchor(name="Importzeile", entity_type="source_table_row")],
        steps=[PathStep(predicate="contained_in", direction="outgoing", target_type="source_table")],
        answer_type="source_table",
    )


class MachPriorHippoRag2Tests(unittest.TestCase):
    def setUp(self):
        clear_ppr_graph()
        self.addCleanup(clear_ppr_graph)
        get_erp_prior_hippo_rag_2_retriever.cache_clear()
        self.addCleanup(get_erp_prior_hippo_rag_2_retriever.cache_clear)
        self.storage = InMemoryLightRagStorage()
        for entity_id, name, entity_type, chunk_id, text in (
            ("row", "Importzeile", "source_table_row", "table-row", "Tabelle: Import; Feld: Email"),
            ("table", "Import", "source_table", "text", "Beschreibung des Imports"),
        ):
            self.storage.upsert_entity(LightRagEntity(
                id=entity_id, name=name, description="", entity_type=entity_type,
                source_chunk_ids=[chunk_id], embedding=[1.0, 0.0],
            ))
            self.storage.chunks[chunk_id] = LightRagChunk(
                id=chunk_id, document_id="bhb", document_name="BHB", position=len(self.storage.chunks),
                text=text, embedding=[1.0, 0.0],
            )
        self.storage.upsert_relation(LightRagRelation(
            id="contained", source_entity_id="row", target_entity_id="table",
            source_name="Importzeile", target_name="Import", description="Zeile in Tabelle",
            triple_embedding=[1.0, 0.0], source_chunk_ids=["table-row"],
        ))
        self.graph = Mock()
        self.graph.get_entity_relation_edges.return_value = [("row", "table", 1.0)]
        self.graph.get_entity_chunk_sources.return_value = {"row": ["table-row"], "table": ["text"]}
        self.embedder = Mock()
        self.embedder.batch_encode_queries.side_effect = lambda queries: [[1.0, 0.0] for _ in queries]
        self.base = HippoRag2Retriever(
            storage=self.storage, graph_reader=self.graph, embedder=self.embedder, top_k_seed_passages=2,
        )
        self.reader = InMemoryTypedGraphReader(
            adjacency={"row": [TypedGraphEdge("contained", "row", "table", "contained_in", "valid")]},
            entity_types={"row": ["source_table_row"], "table": ["source_table"]},
        )
        self.budgets = []
        self.type_predictor = Mock()
        self.type_predictor.predict.return_value = QuestionTypePrediction(question_type="bridge")
        self.prior_predictor = Mock()
        self.prior_predictor.predict.side_effect = lambda **kwargs: (self.budgets.append(current_budget()), _prior())[1]
        for target, value in (
            ("mach.retrieval.get_hippo_rag_2_retriever", self.base),
            ("mach.retrieval.get_erp_typed_graph_reader", self.reader),
            ("mach.api.getPromptQuestionTypePredictor", self.type_predictor),
            ("mach.api.get_erp_prior_predictor", self.prior_predictor),
        ):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("get_erp_answer_type_predictor", "get_erp_answer_type_hippo_rag_2_retriever",
                     "get_erp_signature_weight_retriever", "get_erp_unified_retriever"):
            patcher = patch(f"mach.api.{name}", side_effect=AssertionError("Unexpected additional retrieval component"))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.table_store = Mock()
        self.table_store.get_tables_for_chunks.return_value = []
        app = FastAPI()
        app.include_router(meinERPRouter)
        app.dependency_overrides[get_erp_table_store] = lambda: self.table_store
        self.client = TestClient(app)

    def _post(self, **parameters):
        return self.client.post(PRIOR_PATH, json={
            "question": QUESTION, "top_k_chunks": 2,
            "enable_rerank": False, "enable_triple_filter": False, **parameters,
        })

    def test_factory_binds_direct_prior_retriever_to_erp_without_typed_query(self):
        retriever = get_erp_prior_hippo_rag_2_retriever()
        self.assertIs(type(retriever), HippoRag2PriorRetriever)
        self.assertIs(retriever, get_erp_prior_hippo_rag_2_retriever())
        self.assertIs(retriever.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(retriever.typed_graph_reader, self.reader)
        self.assertIs(retriever.storage, self.storage)
        self.assertIs(retriever.graph_reader, self.graph)
        self.assertFalse(retriever.enable_typed_query)

    def test_prior_predictor_uses_erp_ontology(self):
        get_erp_prior_predictor.cache_clear()
        self.addCleanup(get_erp_prior_predictor.cache_clear)
        with patch("mach.retrieval.create_light_rag_chat_client", return_value=Mock()):
            predictor = get_erp_prior_predictor()
        self.assertIs(predictor.ontology, ERP_MEDIUM_ONTOLOGY)

    def test_http_runs_erp_path_and_ppr_with_shared_text_and_table_top_k(self):
        retriever = get_erp_prior_hippo_rag_2_retriever()
        with patch.object(retriever, "retrieve_with_prior", wraps=retriever.retrieve_with_prior) as retrieve:
            response = self._post(linking_top_k=7, context_relations="matched")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["prior"]["completed_path_count"], 1)
        self.assertEqual(payload["prior"]["prior_seed_node_ids"], ["table"])
        self.assertAlmostEqual(payload["prior"]["effective_restart_mass"], 0.1)
        self.assertEqual({item["chunk"]["id"] for item in payload["chunks"]}, {"table-row", "text"})
        self.assertEqual(payload["table_chunks"], [])
        self.assertNotIn("answer_type", payload)
        self.assertNotIn("signature_weights", payload)
        self.assertIn("Feld: Email", payload["context"])
        self.assertIn("Beschreibung des Imports", payload["context"])
        self.table_store.search_table_chunks.assert_not_called()
        self.assertEqual(set(self.table_store.get_tables_for_chunks.call_args.args[0]), {"table-row", "text"})
        self.type_predictor.predict.assert_called_once_with(question=QUESTION)
        self.prior_predictor.predict.assert_called_once_with(
            question=QUESTION, questionTypePrediction=QuestionTypePrediction(question_type="bridge"),
        )
        self.assertIsNotNone(self.budgets[0])
        self.assertEqual(retrieve.call_args.kwargs["overrides"].linking_top_k, 7)
        self.assertFalse(retrieve.call_args.kwargs["enable_rerank"])
        self.assertEqual(sum(len(call.args[0]) for call in self.embedder.batch_encode_queries.call_args_list), 2)

    def test_question_type_override_and_custom_weight_are_forwarded(self):
        retriever = get_erp_prior_hippo_rag_2_retriever()
        with patch.object(retriever, "retrieve_with_prior", wraps=retriever.retrieve_with_prior) as retrieve:
            response = self._post(question_type="bridge", prior_restart_weight=0.25, enable_rerank=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.type_predictor.predict.assert_not_called()
        self.assertEqual(self.prior_predictor.predict.call_args.kwargs["questionTypePrediction"].question_type, "bridge")
        self.assertAlmostEqual(response.json()["prior"]["effective_restart_mass"], 0.25)
        self.assertTrue(retrieve.call_args.kwargs["enable_rerank"])

    def test_zero_weight_skips_predictions_and_preserves_native_result(self):
        response = self._post(prior_restart_weight=0)
        self.assertEqual(response.status_code, 200, response.text)
        self.type_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_not_called()
        payload = response.json()
        native = self.base.retrieve(QUESTION, top_k_chunks=2, enable_rerank=False, enable_triple_filter=False)
        self.assertEqual({key: value for key, value in payload.items() if key not in {"prior", "tables", "table_chunks"}},
                         native.model_dump(mode="json"))
        self.assertEqual(payload["prior"]["effective_restart_mass"], 0)

    def test_missing_erp_path_preserves_native_result(self):
        self.reader.get_typed_adjacency().clear()
        response = self._post()
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        native = self.base.retrieve(QUESTION, top_k_chunks=2, enable_rerank=False, enable_triple_filter=False)
        self.assertEqual(payload["context"], native.context)
        self.assertEqual(payload["prior"]["effective_restart_mass"], 0)
        self.assertEqual(payload["prior"]["fallback_reason"], "no_complete_prior_paths")

    def test_invalid_or_combined_method_controls_are_rejected(self):
        for parameters in (
            {"prior_restart_weight": -0.1}, {"prior_restart_weight": 1.1},
            {"enable_typed_query": True}, {"answer_type": {"enabled": True}},
            {"signature_weights": {"mode": "signature"}}, {"question_type": "invalid"},
            {"top_k_table_chunks": 1}, {"timeout_seconds": 0}, {"timeout_seconds": 601},
        ):
            with self.subTest(parameters=parameters):
                self.assertEqual(self._post(**parameters).status_code, 422)
        self.type_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
