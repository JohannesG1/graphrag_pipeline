import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from indexingTyped.SignatureWeightRetriever import HippoRag2SignatureWeightRetriever
from indexingTyped.HippoRag2TypedRetriever import _base_fields
from lightRag.models import LightRagChunk, LightRagRetrieval, QueryKeywords, RankedChunk
from mach.api import (
    ErpHippoRag2RetrieveRequest,
    ErpLightRagRetrieveRequest,
    ErpLightRagUnifiedRetrieveRequest,
    _retrieve_erp_unified_light_rag,
    ErpUnifiedRetrieveRequest,
    meinERPRouter,
    retrieve_erp_hippo_rag_2,
    retrieve_erp_light_rag,
    retrieve_erp_unified_hippo_rag_2,
)
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from mach.retrieval import (
    _UNIFIED_RETRIEVERS,
    get_erp_unified_retriever,
    get_erp_light_rag_unified_retriever,
    get_erp_light_rag_parallel_unified_retriever,
    ErpOntologyRetrievalStore,
)
from mach.table_retrieval import ErpLightRagRetrieval, ErpLightRagUnifiedRetrieval, attach_tables
from mach.table_storage import ErpTableStore, get_erp_table_store
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetrieval
from indexingTyped.LightRagParallelUnifiedRetriever import LightRagParallelUnifiedRetriever


def _chunk(id_, text):
    return LightRagChunk(
        id=id_, document_id="doc", document_name="BHB", position=0, text=text,
    )


class ErpRetrievalTest(unittest.TestCase):
    def test_routes_and_request_defaults(self):
        paths = {route.path: route.response_model for route in meinERPRouter.routes}
        self.assertIn("/meinERP/hippoRag2/retrieve", paths)
        self.assertIn("/meinERP/unified/hippoRag2/retrieve", paths)
        self.assertIn("/meinERP/lightRag/retrieve", paths)
        self.assertIs(paths["/meinERP/unified/lightRag/retrieve"], ErpLightRagUnifiedRetrieval)
        self.assertEqual(ErpLightRagRetrieveRequest(question="Feld?").mode, "mix")
        self.assertEqual(ErpHippoRag2RetrieveRequest(question="Feld?").top_k_table_chunks, 3)

    def test_table_store_reconstructs_one_table_from_multiple_chunk_hits(self):
        connection = Mock()
        connection.execute_query.side_effect = [
            [
                {"chunk_id": chunk_id, "matched_row_number": 1, "table_id": "table-1",
                 "document_id": "doc", "document_name": "BHB", "url": "bhb.adoc",
                 "number": 2, "caption": "Felder", "headings": ["Import"],
                 "headers": ["Feld", "Typ"], "start_line": 10, "end_line": 15,
                 "source": "|===\n|Feld |Typ\n|Email |Text\n|===\n"}
                for chunk_id in ("fragment-1", "fragment-2")
            ],
            [
                {"table_id": "table-1", "number": 1, "key": "Email", "role": "body",
                 "values": ["Email", "Text"],
                 "cells_json": '[{"text":"Email","rowspan":1,"colspan":1,"anchors":[]},{"text":"Text","rowspan":1,"colspan":1,"anchors":[]}]'},
                {"table_id": "table-1", "number": 2, "key": "Name", "role": "body",
                 "values": ["Name", "Text"],
                 "cells_json": '[{"text":"Name","rowspan":1,"colspan":1,"anchors":[]}]'},
            ],
        ]
        table, = ErpTableStore(connection).get_tables_for_chunks(
            ["fragment-1", "fragment-2", "fragment-1"]
        )
        self.assertEqual(table.matched_row_numbers, [1])
        self.assertEqual(table.matching_chunk_ids, ["fragment-1", "fragment-2"])
        self.assertEqual([row.key for row in table.rows], ["Email", "Name"])
        self.assertEqual(table.rows[0].cells[0].text, "Email")
        self.assertEqual(table.url, "bhb.adoc")
        self.assertIn('"matched_row_numbers":[1]', table.model_dump_json())
        self.assertEqual(connection.execute_query.call_args_list[0].args[1]["chunk_ids"],
                         ["fragment-1", "fragment-2"])

    def test_table_schema_backfills_existing_source_rows_once(self):
        connection = Mock()
        store = ErpTableStore(connection)
        store.ensure_schema()
        store.ensure_schema()
        connection._ensureVectorIndex.assert_called_once_with(
            "erp_table_chunk_embedding_index", "ERPTableChunk", "embedding",
        )
        query, params = connection.execute_query.call_args.args
        self.assertIn("SET c:ERPTableChunk", query)
        self.assertIn("version", params)

    def test_table_vector_search_uses_erp_index(self):
        connection = Mock()
        connection.execute_query.return_value = [{"id": "row-1", "score": 0.8}]
        store = ErpTableStore(connection)
        store.ensure_schema = Mock()
        self.assertEqual(store.search_table_chunks([1.0], 2),
                         [{"id": "row-1", "score": 0.8}])
        query, params = connection.execute_query.call_args.args
        self.assertIn("erp_table_chunk_embedding_index", query)
        self.assertEqual(params["top_k"], 2)
        self.assertIn("version", params)

    def test_independent_table_chunk_reaches_response_and_context(self):
        native = _chunk("native", "Normaler Absatz")
        table = _chunk("table-row", "Tabelle: Felder\nFeld: Email")
        result = LightRagRetrieval(
            question="Email", mode="mix", keywords=QueryKeywords(),
            chunks=[RankedChunk(chunk=native, score=0.7)],
            context="-----Sources-----\nNormaler Absatz",
        )
        store = Mock()
        store.search_table_chunks.return_value = [{"id": "table-row", "score": 0.9}]
        store.get_tables_for_chunks.return_value = []
        storage = Mock()
        storage.get_chunk_texts.return_value = [table]
        embedder = Mock()
        embedder.batch_encode_queries.return_value = [[1.0]]
        enriched = attach_tables(
            result, ErpLightRagRetrieval, store, storage, embedder, 1, 1000,
        )
        self.assertEqual(enriched.table_chunks[0].chunk.id, "table-row")
        self.assertIn("Feld: Email", enriched.context)
        self.assertIn("Normaler Absatz", enriched.context)
        self.assertEqual(set(store.get_tables_for_chunks.call_args.args[0]),
                         {"native", "table-row"})

    def test_native_table_chunk_is_resolved_when_extra_channel_is_off(self):
        result = LightRagRetrieval(
            question="Email", mode="mix", keywords=QueryKeywords(),
            chunks=[RankedChunk(chunk=_chunk("table-row", "Feld: Email"), score=0.7)],
            context="-----Sources-----\nFeld: Email",
        )
        store, storage, embedder = Mock(), Mock(), Mock()
        store.get_tables_for_chunks.return_value = []
        enriched = attach_tables(
            result, ErpLightRagRetrieval, store, storage, embedder, 0, 1000,
        )
        self.assertEqual(enriched.context, result.context)
        self.assertEqual(enriched.table_chunks, [])
        store.get_tables_for_chunks.assert_called_once_with(["table-row"])
        embedder.batch_encode_queries.assert_not_called()

    def test_plain_and_light_routes_delegate_without_changing_native_settings(self):
        table_store = Mock()
        retriever = Mock()
        expected = Mock()
        with patch("mach.api.attach_tables", return_value=expected) as attach:
            plain = retrieve_erp_hippo_rag_2(
                ErpHippoRag2RetrieveRequest(question="Feld?"), retriever, table_store,
            )
            self.assertIs(plain, expected)
            self.assertIs(attach.call_args.args[0], retriever.retrieve.return_value)
            self.assertEqual(retriever.retrieve.call_args.kwargs["top_k_chunks"], 5)
            light = retrieve_erp_light_rag(
                ErpLightRagRetrieveRequest(question="Feld?"), retriever, table_store,
            )
            self.assertIs(light, expected)
            self.assertEqual(retriever.retrieve.call_args.kwargs["mode"], "mix")

    def test_unified_factory_uses_erp_ontology_in_both_stages(self):
        base = HippoRag2Retriever(storage=Mock(), graph_reader=Mock(), embedder=Mock())
        _UNIFIED_RETRIEVERS.clear()
        with patch("mach.retrieval.get_hippo_rag_2_retriever", return_value=base), \
             patch("mach.retrieval.get_erp_typed_graph_reader", return_value=Mock()):
            unified = get_erp_unified_retriever()
        self.assertIs(unified.ontology, ERP_MEDIUM_ONTOLOGY)
        self.assertIs(unified.base.ontology, ERP_MEDIUM_ONTOLOGY)
        _UNIFIED_RETRIEVERS.clear()

    def test_light_unified_factory_uses_erp_ontology(self):
        with patch("mach.retrieval.get_light_rag_unified_retriever") as factory, \
             patch("mach.retrieval.get_erp_ontology_retrieval_store") as store:
            retriever = get_erp_light_rag_unified_retriever()
        factory.assert_called_once_with(ERP_MEDIUM_ONTOLOGY)
        self.assertIs(retriever.ontology_store, store.return_value)

    def test_light_parallel_unified_factory_uses_erp_ontology(self):
        with patch("mach.retrieval.get_light_rag_parallel_unified_retriever") as factory, \
             patch("mach.retrieval.get_erp_ontology_retrieval_store") as store:
            retriever = get_erp_light_rag_parallel_unified_retriever()
        factory.assert_called_once_with(ERP_MEDIUM_ONTOLOGY)
        self.assertIs(retriever.ontology_store, store.return_value)

    def test_light_unified_store_reads_types_without_tbox(self):
        connection = Mock()
        connection.execute_query.return_value = [
            {"entity_id": "entity-1", "ontology_types": ["erp_table"]}
        ]
        store = ErpOntologyRetrievalStore(connection)
        self.assertEqual(store.get_entity_types(ERP_MEDIUM_ONTOLOGY.version, ["entity-1"]),
                         {"entity-1": ["erp_table"]})
        self.assertIn("indexingOntologyTypes", connection.execute_query.call_args.args[0])

    def test_light_unified_route_passes_controls_and_attaches_tables(self):
        request = ErpLightRagUnifiedRetrieveRequest(
            question="Feld?", top_k_chunks=2, top_k_table_chunks=0,
            enable_prior=False, enable_ontology_channel=True,
        )
        retriever = Mock()
        with patch("mach.api.get_erp_light_rag_unified_retriever", return_value=retriever), \
             patch("mach.api.attach_tables", return_value=Mock()) as attach:
            _retrieve_erp_unified_light_rag(request, Mock())
        kwargs = retriever.retrieve.call_args.kwargs
        self.assertEqual(kwargs["top_k_chunks"], 2)
        self.assertEqual(kwargs["mode"], "mix")
        self.assertFalse(kwargs["enable_prior"])
        self.assertTrue(kwargs["enable_ontology_channel"])
        self.assertIs(kwargs["answer_type_settings"], request.answer_type)
        self.assertNotIn("top_k_table_chunks", kwargs)
        self.assertNotIn("timeout_seconds", kwargs)
        self.assertIs(attach.call_args.args[0], retriever.retrieve.return_value)
        self.assertIs(attach.call_args.args[1], ErpLightRagUnifiedRetrieval)
        self.assertEqual(attach.call_args.args[5], 0)

    def test_signature_group_cache_separates_erp_and_heavy_ontology(self):
        base = HippoRag2Retriever(storage=Mock(), graph_reader=Mock(), embedder=Mock())
        graph = Mock()
        graph.attachment.side_effect = lambda key, build: key
        heavy = HippoRag2SignatureWeightRetriever(
            **_base_fields(base), ontology=HEAVY_REFINED_ONTOLOGY,
        )
        erp = HippoRag2SignatureWeightRetriever(
            **_base_fields(base), ontology=ERP_MEDIUM_ONTOLOGY,
        )
        self.assertNotEqual(heavy._group_index(graph), erp._group_index(graph))

    def test_unified_route_keeps_disabled_stages_off(self):
        request = ErpUnifiedRetrieveRequest(
            question="Feld?", prior_restart_weight=0,
            signature_weights={"mode": "off"}, answer_type={"enabled": False},
            top_k_table_chunks=0,
        )
        retriever = Mock()
        with patch("mach.api.get_erp_unified_retriever", return_value=retriever), \
             patch("mach.api.attach_tables", return_value=Mock()) as attach:
            retrieve_erp_unified_hippo_rag_2(request, Mock())
        self.assertEqual(retriever.retrieve.call_args.kwargs["prior_restart_weight"], 0)
        self.assertIs(attach.call_args.args[0], retriever.retrieve.return_value)

    def test_unified_answer_override_resolves_against_erp_profile(self):
        target = next(
            key for key in ERP_MEDIUM_ONTOLOGY.classes
            if key != ERP_MEDIUM_ONTOLOGY.class_fallback
        )
        request = ErpUnifiedRetrieveRequest(
            question="Welcher Typ?", prior_restart_weight=0,
            signature_weights={"mode": "off"}, answer_type={"enabled": True},
            answer_type_override=target, top_k_table_chunks=0,
        )
        retriever = Mock()
        with patch("mach.api.get_erp_unified_retriever", return_value=retriever), \
             patch("mach.api.attach_tables", return_value=Mock()), \
             patch("mach.api.get_erp_answer_type_predictor") as predictor:
            retrieve_erp_unified_hippo_rag_2(request, Mock())
        hint = retriever.retrieve.call_args.kwargs["answer_type_prediction"].hint
        self.assertEqual(hint.target_type, target)
        predictor.assert_not_called()


class ErpUnifiedLightRagHttpTest(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(meinERPRouter)
        self.table_store = Mock()
        self.table_store.get_tables_for_chunks.return_value = []
        app.dependency_overrides[get_erp_table_store] = lambda: self.table_store
        self.client = TestClient(app)

    def test_http_endpoint_preserves_unified_context_and_diagnostics(self):
        result = LightRagUnifiedRetrieval(
            question="Welches Feld?", mode="mix", keywords=QueryKeywords(),
            chunks=[RankedChunk(chunk=_chunk("c1", "MACH-Beleg"), score=0.8)],
            context="-----Sources-----\nMACH-Beleg",
        )
        retriever = Mock()
        retriever.retrieve.return_value = result
        with patch("mach.api.get_erp_light_rag_unified_retriever", return_value=retriever):
            response = self.client.post("/meinERP/unified/lightRag/retrieve", json={
                "question": result.question, "top_k_chunks": 2, "top_k_table_chunks": 0,
                "enable_typed_query": False, "enable_prior": False,
                "enable_ontology_channel": False, "enable_rerank": False,
                "answer_type": {"enabled": False}, "context_blocks": "none",
            })
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        for field in ("context", "chunks", "prior", "ontology", "answer_type"):
            self.assertEqual(payload[field], result.model_dump(mode="json")[field])
        self.assertEqual(payload["table_chunks"], [])
        self.table_store.search_table_chunks.assert_not_called()
        self.table_store.get_tables_for_chunks.assert_called_once_with(["c1"])
        controls = retriever.retrieve.call_args.kwargs
        self.assertEqual(controls["top_k_chunks"], 2)
        self.assertEqual(controls["context_blocks"], "none")
        for flag in ("enable_typed_query", "enable_prior", "enable_ontology_channel", "enable_rerank"):
            self.assertFalse(controls[flag])
        self.assertFalse(controls["answer_type_settings"].enabled)

    def test_parallel_http_endpoint_uses_parallel_retriever_with_same_contract(self):
        paths = {route.path: route.response_model for route in meinERPRouter.routes}
        self.assertIs(paths["/meinERP/unified/lightRag/parallel/retrieve"], ErpLightRagUnifiedRetrieval)
        result = LightRagUnifiedRetrieval(
            question="Welches Feld?", mode="mix", keywords=QueryKeywords(),
            chunks=[RankedChunk(chunk=_chunk("c1", "MACH-Beleg"), score=0.8)],
            context="-----Sources-----\nMACH-Beleg",
        )
        retriever = Mock(spec=LightRagParallelUnifiedRetriever)
        retriever.retrieve.return_value = result
        retriever.base = Mock()
        with patch("mach.api.get_erp_light_rag_parallel_unified_retriever", return_value=retriever), \
             patch("mach.api.get_erp_light_rag_unified_retriever") as sequential:
            response = self.client.post("/meinERP/unified/lightRag/parallel/retrieve", json={
                "question": result.question, "top_k_chunks": 2, "top_k_table_chunks": 0,
                "enable_prior": False, "answer_type": {"enabled": False},
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["context"], result.context)
        sequential.assert_not_called()
        controls = retriever.retrieve.call_args.kwargs
        self.assertEqual(controls["top_k_chunks"], 2)
        self.assertEqual(controls["mode"], "mix")
        self.assertFalse(controls["enable_prior"])
        self.assertTrue(controls["enable_typed_query"])
        self.assertFalse(controls["answer_type_settings"].enabled)
        self.assertNotIn("timeout_seconds", controls)

    def test_http_endpoint_rejects_invalid_controls_before_retrieval(self):
        for invalid in ({"mode": "hybrid"}, {"top_k_table_chunks": -1}, {"timeout_seconds": 0}):
            with self.subTest(invalid=invalid), patch("mach.api.get_erp_light_rag_unified_retriever") as factory:
                response = self.client.post("/meinERP/unified/lightRag/retrieve", json={
                    "question": "Feld?", **invalid,
                })
                self.assertEqual(response.status_code, 422)
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
