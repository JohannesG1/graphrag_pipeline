import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from indexingTyped.models import AnswerTypeHint, TypedQueryTerms
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation, QueryKeywords, VectorHit
from lightRag.retrieval import LightRagRetriever
from lightragOntPriorRetrieval import OntologyPathPrior, QuestionTypePrediction
from lightragOntPriorRetrieval.ontologyPathPrior import Anchor, PathStep
from mach.api import meinERPRouter
from mach.light_rag_retrieval import (
    get_erp_answer_type_light_rag_retriever,
    get_erp_evidence_fusion_light_rag_retriever,
    get_erp_prior_light_rag_retriever,
    get_erp_typed_light_rag_retriever,
)
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from mach.table_storage import get_erp_table_store
from ontologyRetrieval.models import RetrievalAssertion
from ontologyRetrieval.storage import InMemoryOntologyRetrievalStore
from test_support import InMemoryLightRagStorage
from utils.retrieval_budget import RetrievalTimeout, current_budget


PATHS = {
    "typed": "/meinERP/typed/lightRag/retrieve",
    "answer": "/meinERP/answerType/lightRag/retrieve",
    "prior": "/meinERP/prior/lightRag/retrieve",
    "fusion": "/meinERP/evidenceFusion/lightRag/retrieve",
}
OFF = {
    "typed": {"enable_typed_query": False},
    "answer": {"answer_type": {"enabled": False}},
    "prior": {"enable_prior": False},
    "fusion": {"enable_ontology_channel": False},
}
FACTORIES = (
    get_erp_typed_light_rag_retriever, get_erp_answer_type_light_rag_retriever,
    get_erp_prior_light_rag_retriever, get_erp_evidence_fusion_light_rag_retriever,
)


class _Storage(InMemoryLightRagStorage):
    def search_chunks_by_vector(self, embedding, top_k, min_score=0.0):
        return [VectorHit(id=f"v{i}", score=1.0) for i in range(min(top_k, 20))]


class ErpLightRagVariantTests(unittest.TestCase):
    def setUp(self):
        for factory in FACTORIES:
            factory.cache_clear()
            self.addCleanup(factory.cache_clear)
        self.storage = _Storage()
        for chunk_id in ["entity", "relation", "table-row", "invalid", *[f"v{i}" for i in range(20)]]:
            self.storage.chunks[chunk_id] = LightRagChunk(
                id=chunk_id, document_id="bhb", document_name="BHB", position=len(self.storage.chunks),
                text=f"Beleg {chunk_id}", embedding=[1.0, 0.0],
            )
        types = ["business_process", "user", "functional_module", "screen", "source_table_row", "source_table"]
        for index, kind in enumerate(types, start=1):
            self.storage.entities[f"e{index}"] = LightRagEntity(
                id=f"e{index}", name=f"e{index}", description=f"Entitaet {index}", entity_type=kind,
                embedding=[1.0, 0.0] if index < 5 else [0.0, 1.0],
                source_chunk_ids=["entity"] if index == 1 else [],
            )
        for relation_id, source, target, chunk_id, embedding in (
            ("r1", "e1", "e2", "relation", [1.0, 0.0]),
            ("r2", "e5", "e6", "table-row", [0.0, 1.0]),
        ):
            self.storage.relations[relation_id] = LightRagRelation(
                id=relation_id, source_entity_id=source, target_entity_id=target,
                source_name=source, target_name=target, description=relation_id,
                native_type="contained_in", keywords=["contained_in"],
                source_chunk_ids=[chunk_id], embedding=embedding,
            )
        self.reader = InMemoryTypedGraphReader(
            adjacency={"e5": [TypedGraphEdge("r2", "e5", "e6", "contained_in", "valid")]},
            entity_types={f"e{i}": [kind] for i, kind in enumerate(types, start=1)},
        )
        self.typed_analyzer = Mock(analyze=Mock(return_value=TypedQueryTerms(
            entity_types=["source_table"], relation_predicates=["contained_in"],
        )))
        self.embedder = Mock(batch_encode_queries=Mock(side_effect=lambda queries: [
            [0.0, 1.0] if "Ontology types:" in query or "Ontology predicates:" in query else [1.0, 0.0]
            for query in queries
        ]))
        self.base = LightRagRetriever(
            storage=self.storage, embedder=self.embedder,
            query_analyzer=Mock(analyze=Mock(return_value=QueryKeywords(
                low_level_keywords=["e1"], high_level_keywords=["Import"],
            ))),
        )
        self.assertion = RetrievalAssertion(
            assertion_id="a1", relation_id="r1", source_entity_id="e1", target_entity_id="e2",
            source_name="e1", target_name="e2", predicate="contained_in",
            validation_status="valid", evidence_status="grounded", source_chunk_ids=["table-row"],
            ontology_version=ERP_MEDIUM_ONTOLOGY.version,
        )
        self.ontology_store = Mock(wraps=InMemoryOntologyRetrievalStore([
            self.assertion,
            self.assertion.model_copy(update={"assertion_id": "a2", "validation_status": "fallback",
                                               "source_chunk_ids": ["invalid"]}),
            self.assertion.model_copy(update={"assertion_id": "a3", "evidence_status": "unverified",
                                               "source_chunk_ids": ["invalid"]}),
        ]))
        self.answer_predictor = Mock(predict=Mock(return_value=AnswerTypeHint(
            answer_form="typed_entity", target_type="source_table", status="predicted",
        )))
        self.prior_predictor = Mock(predict=Mock(return_value=OntologyPathPrior(
            question_type="bridge", anchors=[Anchor(name="e5", entity_type="source_table_row")],
            steps=[PathStep(predicate="contained_in", direction="outgoing", target_type="source_table")],
        )))
        self.type_predictor = Mock(predict=Mock(return_value=QuestionTypePrediction(question_type="bridge")))
        self.patches = {}
        for target, value in (
            ("mach.light_rag_retrieval.get_light_rag_retriever", self.base),
            ("mach.light_rag_retrieval.PromptTypedQueryAnalyzer", self.typed_analyzer),
            ("mach.light_rag_retrieval.create_light_rag_chat_client", Mock()),
            ("mach.light_rag_retrieval.get_erp_typed_graph_reader", self.reader),
            ("mach.light_rag_retrieval.get_erp_answer_type_predictor", self.answer_predictor),
            ("mach.light_rag_retrieval.get_erp_ontology_retrieval_store", self.ontology_store),
            ("mach.light_rag_api.get_erp_prior_predictor", self.prior_predictor),
            ("mach.light_rag_api.getPromptQuestionTypePredictor", self.type_predictor),
        ):
            patcher = patch(target, return_value=value)
            self.patches[target] = patcher.start()
            self.addCleanup(patcher.stop)
        self.budgets = []
        self.table_store = Mock()
        self.table_store.get_tables_for_chunks.side_effect = lambda ids: (self.budgets.append(current_budget()), [])[1]
        app = FastAPI()
        app.include_router(meinERPRouter)
        app.dependency_overrides[get_erp_table_store] = lambda: self.table_store
        self.client = TestClient(app)

    def _post(self, method, **parameters):
        return self.client.post(PATHS[method], json={
            "question": "Welche Tabelle?", "top_k_chunks": 5, "enable_rerank": False, **parameters,
        })

    def _result(self, method, **parameters):
        response = self._post(method, **parameters)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_factories_bind_only_their_erp_components_and_cache_separately(self):
        typed = get_erp_typed_light_rag_retriever()
        native = get_erp_typed_light_rag_retriever(False)
        prior = get_erp_prior_light_rag_retriever()
        answer = get_erp_answer_type_light_rag_retriever()
        fusion = get_erp_evidence_fusion_light_rag_retriever()
        self.assertIs(typed, get_erp_typed_light_rag_retriever())
        self.assertIsNot(typed, native)
        self.assertTrue(typed.enable_typed_query)
        self.assertIs(typed.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIsNone(typed.typed_graph_reader)
        self.assertIsNone(native.typed_query_analyzer)
        self.assertFalse(prior.enable_typed_query)
        self.assertIs(prior.typed_graph_reader, self.reader)
        self.assertIs(prior.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(answer.base, native)
        self.assertIs(answer.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(fusion.ontology_store, self.ontology_store)
        self.assertEqual(fusion.ontology_version, ERP_MEDIUM_ONTOLOGY.version)
        self.assertFalse(fusion.gate.allow_validation_fallback)
        self.assertIs(self.patches["mach.light_rag_retrieval.PromptTypedQueryAnalyzer"].call_args.kwargs["ontology"],
                      ERP_MEDIUM_ONTOLOGY)

    def test_typed_query_adds_erp_hits_without_other_components(self):
        result = self._result("typed")
        self.assertIn("r2", [item["relation"]["id"] for item in result["relations"]])
        queries = self.embedder.batch_encode_queries.call_args.args[0]
        self.assertEqual(len(queries), 5)
        self.assertIn("Ontology types: Quellentabelle", " ".join(queries))
        self.typed_analyzer.analyze.assert_called_once()
        self.answer_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_not_called()
        self.ontology_store.get_assertions_by_relation_ids.assert_not_called()

    def test_answer_type_changes_graph_context_but_preserves_chunks(self):
        for entity_id in ("e5", "e6"):
            self.storage.entities[entity_id].embedding = [1.0, 0.0]
        disabled = self._result("answer", **OFF["answer"])
        self.answer_predictor.predict.assert_not_called()
        enabled = self._result("answer")
        self.assertTrue(enabled["answer_type"]["gate_admitted"])
        self.assertTrue(enabled["answer_type"]["types_rendered"])
        self.assertIn("e6", enabled["answer_type"]["promoted_entity_ids"])
        self.assertEqual(enabled["chunks"], disabled["chunks"])
        self.assertNotEqual(enabled["context"], disabled["context"])
        self.answer_predictor.predict.assert_called_once()
        self.typed_analyzer.analyze.assert_not_called()
        self.prior_predictor.predict.assert_not_called()
        self.ontology_store.get_assertions_by_relation_ids.assert_not_called()

    def test_prior_adds_erp_path_without_typed_queries_or_fusion(self):
        result = self._result("prior", question_type="bridge")
        self.assertEqual(result["prior"]["completed_path_count"], 1)
        self.assertIn("r2", [item["relation"]["id"] for item in result["relations"]])
        self.assertEqual(len(self.embedder.batch_encode_queries.call_args.args[0]), 3)
        self.type_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_called_once()
        self.typed_analyzer.analyze.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.ontology_store.get_assertions_by_relation_ids.assert_not_called()

    def test_fusion_includes_only_grounded_valid_evidence_in_common_top_k(self):
        result = self._result("fusion")
        self.assertEqual([item["chunk"]["id"] for item in result["chunks"]],
                         ["v0", "entity", "relation", "table-row", "v1"])
        self.assertEqual(result["ontology"]["assertions_admitted"], 1)
        self.assertEqual(result["ontology"]["rejected_unverified"], 1)
        self.assertEqual(result["ontology"]["rejected_validation"], 1)
        self.assertEqual(result["ontology"]["chunks_injected"], 1)
        self.assertEqual(result["table_chunks"], [])
        self.assertIn("table-row", self.table_store.get_tables_for_chunks.call_args.args[0])
        self.table_store.search_table_chunks.assert_not_called()
        self.typed_analyzer.analyze.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_not_called()

    def test_fusion_reranks_the_shared_pool_once_and_deduplicates(self):
        self.base.reranker = Mock(rerank=Mock(side_effect=lambda question, chunks, top_k: list(reversed(chunks))[:top_k]))
        result = self._result("fusion", enable_rerank=True, top_k_chunks=3)
        self.base.reranker.rerank.assert_called_once()
        candidates = self.base.reranker.rerank.call_args.args[1]
        candidate_ids = [item.chunk.id for item in candidates]
        self.assertIn("table-row", candidate_ids)
        self.assertEqual(len(candidate_ids), len(set(candidate_ids)))
        self.assertLessEqual(len(result["chunks"]), 3)

    def test_each_disabled_component_preserves_native_context_and_chunks(self):
        native = self.base.retrieve("Welche Tabelle?", mode="mix", top_k_chunks=5, enable_rerank=False)
        for method in PATHS:
            with self.subTest(method=method):
                result = self._result(method, **OFF[method])
                self.assertEqual(result["chunks"], native.model_dump(mode="json")["chunks"])
                self.assertEqual(result["context"], native.context)
        self.typed_analyzer.analyze.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.type_predictor.predict.assert_not_called()
        self.prior_predictor.predict.assert_not_called()
        self.ontology_store.get_assertions_by_relation_ids.assert_not_called()

    def test_request_context_controls_and_budget_do_not_mutate_cached_retrievers(self):
        for entity in self.storage.entities.values():
            entity.embedding = [1.0, 0.0]
        for method in PATHS:
            for blocks in ("none", "entities"):
                with self.subTest(method=method, blocks=blocks):
                    result = self._result(method, context_blocks=blocks, min_vector_score=0.9,
                                          max_context_characters=500, top_k_chunks=2)
                    self.assertNotIn("-----Relationships-----", result["context"])
                    if blocks == "none":
                        self.assertNotIn("-----Entities-----", result["context"])
                    self.assertLessEqual(len(result["context"]), 500)
                    self.assertLessEqual(len(result["chunks"]), 2)
        self.assertTrue(all(budget is not None for budget in self.budgets))
        self.assertEqual(get_erp_typed_light_rag_retriever().context_blocks, "expanded")
        self.assertEqual(get_erp_prior_light_rag_retriever().min_vector_score, self.base.min_vector_score)
        self.assertEqual(get_erp_evidence_fusion_light_rag_retriever().context_blocks, "expanded")

    def test_prior_prediction_failure_falls_back_but_timeout_propagates(self):
        self.prior_predictor.predict.side_effect = RuntimeError("offline")
        failed = self._result("prior")
        disabled = self._result("prior", **OFF["prior"])
        self.assertEqual(failed["context"], disabled["context"])
        self.assertIn("prior_prediction", failed["prior"]["expansion_error"])
        self.prior_predictor.predict.side_effect = RetrievalTimeout("expired")
        response = self._post("prior")
        self.assertEqual(response.status_code, 504, response.text)

    def test_missing_assertions_preserve_native_chunk_selection(self):
        self.ontology_store.get_assertions_by_relation_ids.return_value = []
        enabled = self._result("fusion")
        disabled = self._result("fusion", **OFF["fusion"])
        self.assertEqual(enabled["chunks"], disabled["chunks"])
        self.assertEqual(enabled["context"], disabled["context"])
        self.assertEqual(enabled["ontology"]["fallback_reason"], "no_assertions_for_relations")

    def test_endpoints_reject_other_components_and_extra_table_channel(self):
        for method in PATHS:
            for parameters in ({"mode": "hybrid"}, {"top_k_table_chunks": 1}, {"timeout_seconds": 0},
                               {"timeout_seconds": 601}, {"top_k_chunks": 0}, {"prior_restart_weight": 0.1}):
                with self.subTest(method=method, parameters=parameters):
                    self.assertEqual(self._post(method, **parameters).status_code, 422)
            for other_method, parameters in OFF.items():
                if other_method != method:
                    with self.subTest(method=method, other_method=other_method):
                        self.assertEqual(self._post(method, **parameters).status_code, 422)


if __name__ == "__main__":
    unittest.main()
