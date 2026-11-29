import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightRag.models import GraphChunkCandidate, LightRagChunk, LightRagEntity
from mach.api import ErpFastQasaRetrieveRequest, meinERPRouter
from mach.table_retrieval import ErpTableView
from mach.table_storage import get_erp_table_store
from qasaRetrieval.api import QasaRetrieveRequest
from qasaRetrieval.retrieval import QasaRetriever


class FastQasaHttpTests(unittest.TestCase):
    def setUp(self):
        self.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id, document_id="doc", document_name="BHB", position=position, text=text,
            )
            for position, (chunk_id, text) in enumerate((
                ("table-email", "Tabelle: Importfelder\nFeld: Email; Typ: Text"),
                ("narrative", "Importdateien werden vor der Verarbeitung geprueft."),
                ("table-name", "Tabelle: Importfelder\nFeld: Name; Typ: Text"),
            ))
        }
        self.entity = LightRagEntity(id="import", name="Import", description="Dateiimport")
        self.storage = Mock()
        self.storage.find_entity_by_name.return_value = self.entity
        self.storage.get_entities.return_value = [self.entity]
        self.storage.get_graph_chunk_candidates.return_value = [
            GraphChunkCandidate(chunk_id=chunk_id, vector_score=score, supporting_item_ids=["import"])
            for chunk_id, score in zip(self.chunks, (0.9, 0.8, 0.7))
        ]
        self.storage.get_chunk_texts.side_effect = lambda ids: [self.chunks[item] for item in ids]
        self.reader = Mock()
        self.reader.expand.return_value = []
        self.reader.get_active_edges.return_value = ([], False)
        self.extractor = Mock()
        self.extractor.extract.return_value = ["Import"]
        self.embedder = Mock()
        self.embedder.batch_encode_queries.return_value = [[1.0, 0.0], [1.0, 0.0]]
        self.reranker = Mock()
        self.reranker.rerank.side_effect = lambda question, chunks, top_k: list(reversed(chunks))[:top_k]
        self.retriever = QasaRetriever(
            storage=self.storage, graph_reader=self.reader, entity_extractor=self.extractor,
            embedder=self.embedder, reranker=self.reranker,
        )
        self.table_store = Mock()
        self.table_store.get_tables_for_chunks.side_effect = self._tables_for_chunks
        app = FastAPI()
        app.include_router(meinERPRouter)
        app.dependency_overrides[get_erp_table_store] = lambda: self.table_store
        self.client = TestClient(app)

    def _tables_for_chunks(self, ids):
        matched = [item for item in ids if item.startswith("table-")]
        if not matched:
            return []
        return [ErpTableView(
            id="table", document_id="doc", document_name="BHB", number=1,
            caption="Importfelder", headings=["Import"], headers=["Feld", "Typ"],
            start_line=1, end_line=5, source="Vollstaendige Originaltabelle",
            matched_row_numbers=[1 if item == "table-email" else 2 for item in matched],
            matching_chunk_ids=matched, rows=[],
        )]

    def _post(self, **settings):
        with patch("mach.api.get_qasa_retriever", return_value=self.retriever):
            response = self.client.post("/meinERP/qasa/fast/retrieve", json={
                "question": "Welche Importfelder gibt es?", "enable_rerank": False, **settings,
            })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_table_and_text_share_top_k_and_only_selected_chunks_reach_context(self):
        payload = self._post(top_k_chunks=2)
        self.assertEqual([item["chunk"]["id"] for item in payload["chunks"]], ["table-email", "narrative"])
        self.assertIn(self.chunks["table-email"].text, payload["context"])
        self.assertIn(self.chunks["narrative"].text, payload["context"])
        self.assertNotIn(self.chunks["table-name"].text, payload["context"])
        self.assertNotIn("Vollstaendige Originaltabelle", payload["context"])
        self.assertNotIn("-----ERP Table Rows-----", payload["context"])
        self.assertEqual(payload["table_chunks"], [])
        self.assertEqual(payload["tables"][0]["matching_chunk_ids"], ["table-email"])
        self.assertEqual(payload["chunks"][0]["supporting_entity_ids"], ["import"])
        self.table_store.get_tables_for_chunks.assert_called_once_with(["table-email", "narrative"])
        self.table_store.search_table_chunks.assert_not_called()
        self.embedder.batch_encode_queries.assert_called_once()
        self.reranker.rerank.assert_not_called()

    def test_reranker_receives_one_mixed_pool_before_shared_top_k(self):
        payload = self._post(top_k_chunks=2, enable_rerank=True)
        self.assertEqual([item["chunk"]["id"] for item in payload["chunks"]], ["table-name", "narrative"])
        self.reranker.rerank.assert_called_once()
        question, candidates, top_k = self.reranker.rerank.call_args.args
        self.assertEqual([item.chunk.id for item in candidates], list(self.chunks))
        self.assertEqual(top_k, 2)
        self.assertNotIn(self.chunks["table-email"].text, payload["context"])

    def test_no_table_quota_when_text_ranks_first(self):
        self.storage.get_graph_chunk_candidates.return_value[1].vector_score = 0.99
        payload = self._post(top_k_chunks=1)
        self.assertEqual([item["chunk"]["id"] for item in payload["chunks"]], ["narrative"])
        self.assertEqual(payload["tables"], [])
        self.table_store.search_table_chunks.assert_not_called()

    def test_default_frontier_is_bounded_without_changing_base_qasa(self):
        self.assertEqual(ErpFastQasaRetrieveRequest(question="Feld?").max_frontier_nodes, 25)
        self.assertIsNone(QasaRetrieveRequest(question="Feld?").max_frontier_nodes)
        entities = [LightRagEntity(id=f"e{i}", name=f"Feld {i}", description="Feld") for i in range(30)]
        by_name = {item.name: item for item in entities}
        self.extractor.extract.return_value = list(by_name)
        self.storage.find_entity_by_name.side_effect = by_name.get
        self.storage.get_entities.return_value = entities
        self.embedder.batch_encode_queries.return_value = [[1.0, 0.0]] * 31
        payload = self._post(top_k_chunks=2)
        self.assertEqual(len(self.reader.expand.call_args.args[0]), 25)
        self.assertEqual(payload["diagnostics"]["steps"][0]["frontier_dropped"], 5)

    def test_empty_native_result_does_not_trigger_table_search(self):
        self.extractor.extract.return_value = []
        self.embedder.batch_encode_queries.return_value = [[1.0, 0.0]]
        payload = self._post(top_k_chunks=2)
        self.assertEqual(payload["chunks"], [])
        self.assertEqual(payload["tables"], [])
        self.assertEqual(payload["context"], "")
        self.table_store.search_table_chunks.assert_not_called()

    def test_invalid_limits_and_separate_table_channel_are_rejected(self):
        for settings in (
            {"top_k_chunks": 0}, {"top_k_table_chunks": 1}, {"timeout_seconds": 0},
            {"max_frontier_nodes": 0}, {"max_frontier_nodes": None},
        ):
            with self.subTest(settings=settings), patch("mach.api.get_qasa_retriever") as factory:
                response = self.client.post("/meinERP/qasa/fast/retrieve", json={"question": "Feld?", **settings})
                self.assertEqual(response.status_code, 422)
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
