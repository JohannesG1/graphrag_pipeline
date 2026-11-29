import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from lightRag.graph_creation import ExtractedEntity, ExtractedGraph, ExtractedRelation
from lightRag.models import IndexingResult, LightRagChunk, LightRagDocument
from mach.api import index_bhb_mach_specific_document_open_ie, meinERPRouter
from mach.openie_indexing import (
    MachOpenIeDocumentProcessor,
    MachOpenIeIndexer,
    MachOpenIeIndexingResult,
)
from mach.table_indexing import ErpTableChunk, ErpTableChunkingMixin, ErpTableDocumentProcessor
from mach.table_storage import ErpTableStore
from mach.tables import TABLE_INDEX_VERSION
from lightRag.LightRagDocumentProcessor import sha256, stable_id


SOURCE = '''== Import

.Felder IGPartner
[cols="1,1,2,4a",options="header"]
|===
|Feldname |Typ |Pflichtfeld |Bemerkung
|Email |String120 |wenn Zielkanal = E-Mail |Erster Absatz.
|Name |String40 |Nein |Name des Partners.
|===

Nachlauftext.
'''


def _processor(**overrides):
    embedder = Mock()
    embedder.batch_encode_documents.side_effect = lambda items: [[1.0] for _ in items]
    values = dict(
        storage=Mock(),
        graph_creator=Mock(),
        embedder=embedder,
        chunker=SimpleNamespace(split=lambda text: [text.strip()] if text.strip() else []),
        description_accumulator=Mock(),
        table_store=Mock(),
        token_counter=len,
    )
    values.update(overrides)
    return MachOpenIeDocumentProcessor(**values)


class MachOpenIeProcessorTest(unittest.TestCase):
    def test_both_processors_share_the_table_chunking(self):
        self.assertTrue(issubclass(MachOpenIeDocumentProcessor, ErpTableChunkingMixin))
        self.assertTrue(issubclass(ErpTableDocumentProcessor, ErpTableChunkingMixin))
        self.assertIs(
            MachOpenIeDocumentProcessor._split_embed_and_store_chunks,
            ErpTableDocumentProcessor._split_embed_and_store_chunks,
        )

    def test_table_rows_become_row_chunks_and_tables_are_stored(self):
        processor = _processor()
        document = LightRagDocument(id="doc-1", name="doc", content_hash="hash")
        chunks = processor._split_embed_and_store_chunks(document, SOURCE)
        table_chunks = [chunk for chunk in chunks if isinstance(chunk, ErpTableChunk)]
        self.assertEqual([chunk.row_numbers for chunk in table_chunks], [[1], [2]])
        self.assertTrue(any("Nachlauftext" in chunk.text for chunk in chunks))
        self.assertEqual([chunk.position for chunk in chunks], list(range(len(chunks))))
        processor.table_store.save.assert_called_once()
        processor.storage.upsert_chunks.assert_called_once()

    def test_text_without_table_uses_the_plain_chunker(self):
        processor = _processor()
        document = LightRagDocument(id="doc-2", name="doc", content_hash="hash")
        chunks = processor._split_embed_and_store_chunks(document, "Nur Fliesstext.")
        self.assertEqual(len(chunks), 1)
        self.assertNotIsInstance(chunks[0], ErpTableChunk)
        processor.table_store.save.assert_not_called()

    def test_table_chunk_graph_gets_the_scoped_row_subject(self):
        graph = ExtractedGraph(
            entities=[ExtractedEntity(name="Email", description="Ein Feld")],
            relationships=[ExtractedRelation(source="Email", target="Zielkanal", description="haengt ab von")],
        )
        processor = _processor(graph_creator=Mock(create=Mock(return_value=graph)))
        processor._index_entities = Mock(return_value=2)
        processor._index_relations = Mock(return_value=(1, 1))
        chunk = ErpTableChunk(
            id="c", document_id="d", document_name="doc", position=0, text="Typ: String120",
            table_number=1, row_numbers=[1], table_kind="row", table_caption="Felder IGPartner",
            row_key="Email", scoped_name="doc :: Felder IGPartner [1] :: Email",
        )
        self.assertEqual(processor._index_chunk(chunk), (3, 1))
        entity_names = [entity.name for entity in processor._index_entities.call_args.args[0]]
        relation = processor._index_relations.call_args.args[0][0]
        self.assertIn(chunk.scoped_name, entity_names)
        self.assertNotIn("Email", entity_names)
        self.assertEqual(relation.source, chunk.scoped_name)

    def test_text_chunk_graph_is_indexed_unchanged(self):
        graph = ExtractedGraph(entities=[ExtractedEntity(name="Email", description="Ein Feld")])
        processor = _processor(graph_creator=Mock(create=Mock(return_value=graph)))
        processor._index_entities = Mock(return_value=1)
        processor._index_relations = Mock(return_value=(0, 0))
        chunk = LightRagChunk(id="c", document_id="d", document_name="doc", position=0, text="Email")
        self.assertEqual(processor._index_chunk(chunk), (1, 0))
        self.assertEqual(processor._index_entities.call_args.args[0][0].name, "Email")


class MachOpenIeIndexerTest(unittest.TestCase):
    def _indexer(self, has_document=False):
        storage = Mock(has_document=Mock(return_value=has_document))
        processor = Mock()
        processor.index_new_document.return_value = IndexingResult(
            document_id="ignored", chunks_indexed=3, entities_upserted=5, relations_upserted=4
        )
        return MachOpenIeIndexer(storage=storage, document_processor=processor, table_store=Mock(spec=ErpTableStore))

    def test_table_document_uses_the_versioned_erp_id(self):
        indexer = self._indexer()
        result = indexer.index_document(name=" doc ", text=SOURCE, url="u")
        expected = stable_id("erp-doc", TABLE_INDEX_VERSION, "doc", sha256(SOURCE))
        indexer.table_store.assert_compatible.assert_called_once_with(expected)
        indexer.table_store.ensure_schema.assert_called_once()
        self.assertEqual(indexer.document_processor.index_new_document.call_args.args[3], expected)
        self.assertIsInstance(result, MachOpenIeIndexingResult)
        self.assertEqual((result.chunks_indexed, result.entities_upserted, result.relations_upserted), (3, 5, 4))

    def test_plain_document_uses_the_lightrag_id(self):
        indexer = self._indexer()
        indexer.index_document(name="doc", text="Nur Text.")
        expected = stable_id("lr-doc", "doc", sha256("Nur Text."))
        indexer.table_store.assert_compatible.assert_not_called()
        self.assertEqual(indexer.document_processor.index_new_document.call_args.args[3], expected)

    def test_existing_document_is_skipped(self):
        indexer = self._indexer(has_document=True)
        result = indexer.index_document(name="doc", text="Nur Text.", document_id="given")
        self.assertTrue(result.skipped)
        self.assertEqual(result.document_id, "given")
        indexer.document_processor.index_new_document.assert_not_called()

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self._indexer().index_document(name=" ", text="x")


class MachOpenIeRouteTest(unittest.TestCase):
    def test_route_is_registered_with_its_result_model(self):
        route = next(r for r in meinERPRouter.routes if r.path == "/meinERP/machSpecific/openIe/index")
        self.assertIs(route.endpoint, index_bhb_mach_specific_document_open_ie)
        self.assertIs(route.response_model, MachOpenIeIndexingResult)


if __name__ == "__main__":
    unittest.main()
