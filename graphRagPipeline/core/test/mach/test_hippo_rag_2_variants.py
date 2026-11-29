import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hippoRag2Retrieval.models import HippoRag2RankedChunk, HippoRag2RankedEntity, HippoRag2Retrieval
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from indexingTyped.AnswerTypeRetrievers import HippoRag2AnswerTypeRetriever
from indexingTyped.HippoRag2TypedRetriever import HippoRag2TypedRetriever
from indexingTyped.SignatureWeightRetriever import HippoRag2SignatureWeightRetrieval, HippoRag2SignatureWeightRetriever
from indexingTyped.graph_reader import InMemoryTypedGraphReader
from indexingTyped.models import AnswerTypeHint, AnswerTypeSelectionSettings, HippoRag2AnswerTypeRetrieval
from indexingTyped.signature_weights import SignatureWeightSettings, WeightProfile, multiplier_table
from lightRag.models import LightRagChunk
from lightragOntPriorRetrieval import QuestionTypePrediction
from mach.api import meinERPRouter
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from mach.retrieval import (
    _ANSWER_TYPE_RETRIEVERS,
    _SIGNATURE_WEIGHT_RETRIEVERS,
    _TYPED_RETRIEVERS,
    get_erp_answer_type_hippo_rag_2_retriever,
    get_erp_signature_weight_retriever,
    get_erp_typed_hippo_rag_2_retriever,
)
from mach.table_storage import get_erp_table_store
from utils.retrieval_budget import current_budget


SIGNATURE_PATH = "/meinERP/signatureWeights/hippoRag2/retrieve"
ANSWER_TYPE_PATH = "/meinERP/answerType/hippoRag2/retrieve"
TYPED_PATH = "/meinERP/typed/hippoRag2/retrieve"


def _hint():
    return AnswerTypeHint(answer_form="typed_entity", target_type="source_table", status="predicted")


def _chunks():
    return [HippoRag2RankedChunk(chunk=LightRagChunk(
        id=chunk_id, document_id="doc", document_name="BHB", position=index, text=text,
    ), score=1.0 / (index + 1)) for index, (chunk_id, text) in enumerate((
        ("table-row", "Tabelle: Import; Feld: Email"), ("text", "Importbeschreibung"),
    ))]


class ErpHippoVariantFactoryTests(unittest.TestCase):
    def setUp(self):
        for cache in (_ANSWER_TYPE_RETRIEVERS, _SIGNATURE_WEIGHT_RETRIEVERS, _TYPED_RETRIEVERS):
            patcher = patch.dict(cache, {}, clear=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.base = HippoRag2Retriever(storage=Mock(), graph_reader=Mock(), embedder=Mock())
        self.reader = InMemoryTypedGraphReader()
        self.predictor = Mock()
        self.predictor.predict.return_value = _hint()
        for target, value in (
            ("get_hippo_rag_2_retriever", self.base),
            ("get_erp_typed_graph_reader", self.reader),
            ("get_erp_answer_type_predictor", self.predictor),
        ):
            patcher = patch(f"mach.retrieval.{target}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_typed_factory_uses_direct_retriever_and_separate_ablation_instances(self):
        with patch("mach.retrieval.get_erp_answer_type_predictor") as predictor, \
             patch("mach.retrieval.get_erp_typed_graph_reader") as reader:
            retriever = get_erp_typed_hippo_rag_2_retriever()
            self.assertIs(type(retriever), HippoRag2TypedRetriever)
            self.assertTrue(retriever.enable_typed_query)
            self.assertIs(retriever.storage, self.base.storage)
            self.assertIs(retriever.graph_reader, self.base.graph_reader)
            self.assertIs(retriever.embedder, self.base.embedder)
            self.assertIs(retriever, get_erp_typed_hippo_rag_2_retriever())
            disabled = get_erp_typed_hippo_rag_2_retriever(False)
            self.assertIsNot(retriever, disabled)
            self.assertFalse(disabled.enable_typed_query)
            self.assertTrue(retriever.enable_typed_query)
        predictor.assert_not_called()
        reader.assert_not_called()

    def test_signature_factory_uses_erp_without_prior_or_typed_query_by_default(self):
        retriever = get_erp_signature_weight_retriever()
        self.assertIs(type(retriever), HippoRag2SignatureWeightRetriever)
        self.assertIs(retriever.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(retriever.typed_graph_reader, self.reader)
        self.assertIs(retriever.storage, self.base.storage)
        self.assertFalse(retriever.enable_typed_query)
        self.assertIs(retriever, get_erp_signature_weight_retriever())
        self.assertIsNot(retriever, get_erp_signature_weight_retriever(True))
        self.assertIsNot(retriever, get_erp_signature_weight_retriever(weight_settings=SignatureWeightSettings(mode="off")))

    def test_answer_type_factory_binds_predictor_and_gate_to_erp(self):
        retriever = get_erp_answer_type_hippo_rag_2_retriever()
        self.assertIs(type(retriever), HippoRag2AnswerTypeRetriever)
        self.assertIs(type(retriever.base), HippoRag2TypedRetriever)
        self.assertTrue(retriever.base.enable_typed_query)
        self.assertIs(retriever.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(retriever.predictor, self.predictor)
        self.assertIs(retriever.typed_graph_reader, self.reader)
        self.assertIs(retriever, get_erp_answer_type_hippo_rag_2_retriever())
        disabled = get_erp_answer_type_hippo_rag_2_retriever(False)
        self.assertIsNot(retriever, disabled)
        self.assertFalse(disabled.base.enable_typed_query)

    def test_signature_multiplier_understands_erp_classes(self):
        retriever = get_erp_signature_weight_retriever()
        values = multiplier_table(
            [(('source_table_row', 'contained_in', 'source_table'),), (('user', 'part_of', 'organization'),)],
            WeightProfile("bridge", "source_table"), SignatureWeightSettings(), retriever.ontology,
        )
        self.assertAlmostEqual(values[0], 1.6)
        self.assertAlmostEqual(values[1], 0.7)

    def test_answer_type_uses_erp_gate_and_preserves_native_chunks(self):
        retriever = get_erp_answer_type_hippo_rag_2_retriever()
        ids = ["user", "organization", "field_definition", "screen", "source_table", "source_table_row"]
        retriever.typed_graph_reader = InMemoryTypedGraphReader(entity_types={key: [key] for key in ids})
        native = HippoRag2Retrieval(
            question="Welche Tabelle?", chunks=_chunks(), context="native",
            entities=[HippoRag2RankedEntity(entity_id=key, name=key, ppr_score=0.9 - index / 10)
                      for index, key in enumerate(ids)],
        )
        with patch.object(retriever.base, "retrieve", return_value=native):
            result = retriever.retrieve(question=native.question)
            off = retriever.retrieve(question=native.question, answer_type_settings=AnswerTypeSelectionSettings(enabled=False))
        self.assertTrue(result.answer_type.gate_admitted)
        self.assertIn("source_table", result.answer_type.promoted_entity_ids)
        self.assertEqual(result.chunks, native.chunks)
        self.assertIn("[source_table]", result.context)
        self.assertEqual(off.context, native.context)
        self.assertEqual(off.chunks, native.chunks)
        self.predictor.predict.assert_called_once()


class ErpHippoVariantHttpTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(meinERPRouter)
        self.table_store = Mock()
        self.table_store.get_tables_for_chunks.return_value = []
        app.dependency_overrides[get_erp_table_store] = lambda: self.table_store
        self.client = TestClient(app)
        self.signature = Mock()
        self.signature.retrieve_with_signature_weights.return_value = HippoRag2SignatureWeightRetrieval(
            question="Welche Tabelle?", chunks=_chunks(), context="Tabelle und Text",
        )
        self.answer = Mock()
        self.answer.retrieve.return_value = HippoRag2AnswerTypeRetrieval(
            question="Welche Tabelle?", chunks=_chunks(), context="Typisierte Belege",
        )
        self.typed = Mock()
        self.typed.retrieve.return_value = HippoRag2Retrieval(
            question="Welche Tabelle?", chunks=_chunks(), context="Unveraenderter Graphkontext",
        )
        self.question_predictor = Mock()
        self.question_predictor.predict.return_value = QuestionTypePrediction(question_type="bridge")
        self.answer_predictor = Mock()
        self.answer_predictor.predict.return_value = _hint()
        self.factories = {}
        for name, result in (
            ("get_erp_signature_weight_retriever", self.signature),
            ("get_erp_answer_type_hippo_rag_2_retriever", self.answer),
            ("get_erp_typed_hippo_rag_2_retriever", self.typed),
            ("getPromptQuestionTypePredictor", self.question_predictor),
            ("get_erp_answer_type_predictor", self.answer_predictor),
        ):
            patcher = patch(f"mach.api.{name}", return_value=result)
            self.factories[name] = patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("get_erp_prior_predictor", "get_erp_unified_retriever"):
            patcher = patch(f"mach.api.{name}", side_effect=AssertionError("Prior must not run"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def _post(self, path, **parameters):
        return self.client.post(path, json={"question": "Welche Tabelle?", "top_k_chunks": 2, **parameters})

    def test_signature_predicts_only_weight_signals_and_keeps_common_chunks(self):
        budgets = []
        self.question_predictor.predict.side_effect = lambda question: (
            budgets.append(current_budget()), QuestionTypePrediction(question_type="bridge")
        )[1]
        response = self._post(SIGNATURE_PATH, enable_rerank=False, linking_top_k=7)
        self.assertEqual(response.status_code, 200, response.text)
        kwargs = self.signature.retrieve_with_signature_weights.call_args.kwargs
        self.assertEqual(kwargs["answer_type_hint"], _hint())
        self.assertEqual(kwargs["question_type"], "bridge")
        self.assertEqual(kwargs["overrides"].linking_top_k, 7)
        self.assertFalse(kwargs["enable_rerank"])
        self.assertEqual(kwargs["top_k_chunks"], 2)
        self.assertFalse(self.factories["get_erp_signature_weight_retriever"].call_args.args[0])
        self.assertIsNotNone(budgets[0])
        self.answer_predictor.predict.assert_called_once()
        payload = response.json()
        self.assertIn("signature_weights", payload)
        self.assertNotIn("prior", payload)
        self.assertEqual(payload["table_chunks"], [])
        self.assertEqual(payload["context"], "Tabelle und Text")
        self.assertEqual(len(payload["chunks"]), 2)
        self.table_store.get_tables_for_chunks.assert_called_once_with(["table-row", "text"])
        self.table_store.search_table_chunks.assert_not_called()

    def test_signature_off_skips_predictors_and_passes_ablation(self):
        response = self._post(SIGNATURE_PATH, signature_weights={"mode": "off"}, enable_typed_query=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.question_predictor.predict.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.assertTrue(self.factories["get_erp_signature_weight_retriever"].call_args.args[0])
        self.assertEqual(self.signature.retrieve_with_signature_weights.call_args.kwargs["weight_settings"].mode, "off")

    def test_signature_overrides_skip_predictions_and_use_erp_class(self):
        response = self._post(SIGNATURE_PATH, question_type="comparison", answer_type="source_table")
        self.assertEqual(response.status_code, 200, response.text)
        self.question_predictor.predict.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.assertEqual(self.signature.retrieve_with_signature_weights.call_args.kwargs["answer_type_hint"], _hint())

    def test_typed_answer_type_passes_defaults_and_independent_off_switches(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                parameters = {} if enabled else {"enable_typed_query": False, "answer_type": {"enabled": False}}
                response = self._post(ANSWER_TYPE_PATH, enable_rerank=enabled, context_relations="matched", **parameters)
                self.assertEqual(response.status_code, 200, response.text)
                self.factories["get_erp_answer_type_hippo_rag_2_retriever"].assert_called_with(enabled)
                kwargs = self.answer.retrieve.call_args.kwargs
                self.assertEqual(kwargs["answer_type_settings"].enabled, enabled)
                self.assertEqual(kwargs["enable_rerank"], enabled)
                self.assertEqual(kwargs["overrides"].context_relations, "matched")
                self.assertEqual(response.json()["context"], "Typisierte Belege")
                self.assertIn("answer_type", response.json())
                self.assertNotIn("signature_weights", response.json())
                self.assertNotIn("prior", response.json())
        self.question_predictor.predict.assert_not_called()
        self.table_store.search_table_chunks.assert_not_called()

    def test_typed_query_runs_without_answer_type_and_preserves_common_top_k(self):
        budgets = []
        result = self.typed.retrieve.return_value
        self.typed.retrieve.side_effect = lambda **kwargs: (budgets.append(current_budget()), result)[1]
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                parameters = {} if enabled else {"enable_typed_query": False}
                response = self._post(
                    TYPED_PATH, enable_rerank=enabled, enable_triple_filter=False,
                    linking_top_k=7, context_relations="expanded", **parameters,
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.factories["get_erp_typed_hippo_rag_2_retriever"].assert_called_with(enabled)
                kwargs = self.typed.retrieve.call_args.kwargs
                self.assertEqual(kwargs["enable_rerank"], enabled)
                self.assertFalse(kwargs["enable_triple_filter"])
                self.assertEqual(kwargs["overrides"].linking_top_k, 7)
                self.assertEqual(kwargs["overrides"].context_relations, "expanded")
                self.assertNotIn("answer_type_settings", kwargs)
                payload = response.json()
                self.assertEqual(payload["context"], result.context)
                self.assertEqual([chunk["chunk"]["id"] for chunk in payload["chunks"]], ["table-row", "text"])
                self.assertEqual(payload["table_chunks"], [])
                for field in ("answer_type", "signature_weights", "prior"):
                    self.assertNotIn(field, payload)
                self.table_store.get_tables_for_chunks.assert_called_with(["table-row", "text"])
        self.assertEqual(len(budgets), 2)
        self.assertTrue(all(budget is not None for budget in budgets))
        self.question_predictor.predict.assert_not_called()
        self.answer_predictor.predict.assert_not_called()
        self.factories["get_erp_answer_type_hippo_rag_2_retriever"].assert_not_called()
        self.factories["get_erp_signature_weight_retriever"].assert_not_called()
        self.table_store.search_table_chunks.assert_not_called()

    def test_typed_only_rejects_answer_type_and_signature_controls(self):
        for parameters in ({"answer_type": {"enabled": True}}, {"signature_weights": {"mode": "signature"}}):
            with self.subTest(parameters=parameters):
                self.assertEqual(self._post(TYPED_PATH, **parameters).status_code, 422)
        self.typed.retrieve.assert_not_called()

    def test_invalid_controls_and_prior_parameters_are_rejected(self):
        for path in (SIGNATURE_PATH, ANSWER_TYPE_PATH, TYPED_PATH):
            for parameters in ({"top_k_table_chunks": 1}, {"timeout_seconds": 0}, {"prior_restart_weight": 0.2}):
                with self.subTest(path=path, parameters=parameters):
                    self.assertEqual(self._post(path, **parameters).status_code, 422)
        for parameters in ({"answer_type": "not_an_erp_class"}, {"answer_type": "entity"},
                           {"question_type": "invalid"}, {"signature_weights": {"mode": "invalid"}}):
            self.assertEqual(self._post(SIGNATURE_PATH, **parameters).status_code, 422)
        self.signature.retrieve_with_signature_weights.assert_not_called()
        self.answer.retrieve.assert_not_called()
        self.typed.retrieve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
