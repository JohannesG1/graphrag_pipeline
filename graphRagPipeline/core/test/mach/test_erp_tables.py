import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from lightRag.graph_creation import ExtractedEntity, ExtractedGraph, ExtractedRelation
from lightRag.models import LightRagDocument
from mach.tables import TableParseError, _delimiter_line, parse_tables, table_units
from mach.table_indexing import ErpTableChunk, ErpTableDocumentProcessor, ErpTableIndexer, scoped_table_graph
from mach.table_storage import ErpTableStore
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY


SOURCE = '''== Import

.Felder IGPartner
[cols="1,1,2,4a",options="header"]
|===
|Feldname |Typ |Pflichtfeld |Bemerkung
|Email |String120 |wenn Zielkanal = E-Mail |Erster Absatz.

[NOTE]
====
Nur mit passender Lizenz.
====

Zweiter Absatz mit einem escaped \\| Zeichen.
|Name |String40 |Nein |Name des Partners.
|===
'''


class ErpTablesTest(unittest.TestCase):
    def test_multiline_cells_conditions_and_escaped_pipes(self):
        table, = parse_tables(SOURCE)
        self.assertEqual(table.headers, ["Feldname", "Typ", "Pflichtfeld", "Bemerkung"])
        self.assertEqual(len(table.rows), 2)
        self.assertEqual(table.rows[0].values[:3], ["Email", "String120", "wenn Zielkanal = E-Mail"])
        self.assertIn("Nur mit passender Lizenz.", table.rows[0].values[3])
        self.assertIn("escaped | Zeichen", table.rows[0].values[3])
        self.assertEqual(table.headings, ["Import"])
        self.assertTrue(table.source.startswith("|==="))
        self.assertEqual(SOURCE.splitlines()[table.end_line - 1], "|===")

    def test_row_chunks_repeat_headers_without_cross_row_overlap(self):
        table, = parse_tables(SOURCE)
        units = table_units(table, "doc.adoc", len)
        self.assertEqual(len(units), 2)
        self.assertIn("Pflichtfeld: wenn Zielkanal = E-Mail", units[0].text)
        self.assertNotIn("passender Lizenz", units[1].text)
        self.assertTrue(all("Tabelle: Felder IGPartner" in unit.text for unit in units))

    def test_long_cell_fragments_keep_identity_conditions_and_all_words(self):
        table, = parse_tables(SOURCE)
        long_value = " ".join(f"Wort{i}." for i in range(600))
        table.rows = table.rows[:1]
        table.rows[0].values[3] = long_value
        units = table_units(table, "doc.adoc", len, 500)
        fragments = [unit for unit in units if "Spalte: Bemerkung\n" in unit.text]
        self.assertGreater(len(fragments), 1)
        restored = "".join(unit.text.split("Zellinhalt (ggf. Fortsetzung):\n", 1)[1] for unit in fragments)
        self.assertEqual(restored, long_value)
        self.assertTrue(all("Pflichtfeld: wenn Zielkanal = E-Mail" in unit.text for unit in fragments))
        self.assertTrue(all("Zeile 1 (body): Email" in unit.text for unit in fragments))
        self.assertTrue(all(len("doc.adoc\n" + unit.text) <= 500 for unit in units))

    def test_rowspan_and_colspan_are_preserved(self):
        source = '[cols="1,1,1",options="header"]\n|===\n|A |B |C\n.2+|shared |b1 |c1\n2+|wide\n|===\n'
        table, = parse_tables(source)
        self.assertEqual(table.rows[0].values, ["shared", "b1", "c1"])
        self.assertEqual(table.rows[1].values, ["shared", "wide", "wide"])
        self.assertEqual(table.rows[0].cells[0].rowspan, 2)
        self.assertEqual(table.rows[1].cells[0].colspan, 2)

    def test_table_syntax_inside_listing_is_not_indexed_as_table(self):
        self.assertEqual(parse_tables("----\n" + SOURCE + "----\n"), [])

    def test_header_only_table_is_left_for_text_chunking(self):
        source = '.Keine Systemparameter\n[options="header"]\n|===\n|Systemparameter\n|===\n\n' + SOURCE
        tables = parse_tables(source)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].caption, "Felder IGPartner")

    def test_nested_table_content_remains_in_parent_cell(self):
        source = '[cols="1,2",options="header"]\n|===\n|Name |Beschreibung\n|Typ\na|Vorhandene Werte:\n\n[cols="1,1"]\n!===\n!Wert !Bedeutung\n!A !Aktiv\n!===\n|===\n'
        table, = parse_tables(source)
        self.assertEqual(len(table.rows), 1)
        self.assertIn("Aktiv", table.rows[0].values[1])
        self.assertIn("Wert", table.rows[0].values[1])

    def test_unclosed_table_fails_instead_of_flattening(self):
        with self.assertRaises(TableParseError):
            parse_tables(SOURCE.rsplit("|===", 1)[0])

    def test_reported_attribute_line_advances_to_the_delimiter(self):
        # asciidoctor.js meldet in Beschreibungslisten teils die [cols]-Zeile statt des Delimiters.
        lines = ["Register B::\n", "+\n", ".Titel\n", '[cols="1,1",options="header"]\n', "|===\n", "|a |b\n", "|===\n"]
        self.assertEqual(_delimiter_line(lines, 3), 4)
        self.assertEqual(_delimiter_line(lines, 2), 4)
        self.assertEqual(_delimiter_line(lines, 4), 4)

    def test_boundary_search_does_not_skip_content_lines(self):
        lines = ["Fliesstext\n", "|===\n", "|a\n", "|===\n"]
        with self.assertRaisesRegex(TableParseError, "Unsupported table source boundary at line 1"):
            _delimiter_line(lines, 0)

    def test_unbreakable_oversize_content_is_not_silently_truncated(self):
        table, = parse_tables(SOURCE)
        table.rows[0].values[3] = "X" * 2000
        with self.assertRaises(TableParseError):
            table_units(table, "doc", len, 500)

    def test_includes_are_not_read(self):
        table, = parse_tables(SOURCE.replace("Erster Absatz.", "include::C:/Windows/win.ini[]"))
        self.assertNotIn("[fonts]", str(table.rows))

    def test_source_store_uses_separate_labels_and_preserves_cells(self):
        table, = parse_tables(SOURCE)
        connection = Mock()
        store = ErpTableStore(connection)
        doc = LightRagDocument(id="d", name="doc", content_hash="hash")
        store.save(doc, [table], [])
        query, params = connection.execute_query.call_args.args
        self.assertIn("ERPTableRow", query)
        self.assertNotIn(":RELATED", query)
        self.assertEqual(params["tables"][0]["source"], table.source)
        self.assertEqual(params["rows"][0]["values"], table.rows[0].values)

    def test_processor_passes_tables_to_embedding_with_provenance(self):
        storage, store = Mock(), Mock()
        embedder = Mock()
        embedder.batch_encode_documents.side_effect = lambda items: [[1.0] for _ in items]
        chunker = SimpleNamespace(split=lambda text: [text.strip()] if text.strip() else [])
        processor = ErpTableDocumentProcessor(storage=storage, graph_creator=Mock(), embedder=embedder, chunker=chunker, description_accumulator=Mock(), overlay_annotator=Mock(), typed_store=Mock(), metadata_store=Mock(), ontology=ERP_MEDIUM_ONTOLOGY, table_store=store, token_counter=len)
        document = LightRagDocument(id="doc-1", name="doc", content_hash="hash")
        chunks = processor._split_embed_and_store_chunks(document, SOURCE)
        table_chunks = [c for c in chunks if isinstance(c, ErpTableChunk)]
        self.assertEqual(len(table_chunks), 2)
        self.assertEqual(table_chunks[0].row_numbers, [1])
        self.assertIn("Pflichtfeld: wenn Zielkanal", table_chunks[0].text)
        self.assertEqual(store.save.call_count, 1)
        self.assertEqual([c.position for c in chunks], list(range(len(chunks))))

    def test_graph_subject_is_scoped_before_overlay_annotation(self):
        chunk = SimpleNamespace(row_key="Name", scoped_name="IGPartner::Name", text="Typ: String40")
        graph = ExtractedGraph(entities=[ExtractedEntity(name="Name", description="Ein Feld"), ExtractedEntity(name="Partner", description="Bezug")], relationships=[ExtractedRelation(source="Name", target="Partner", description="beschreibt")])
        scoped = scoped_table_graph(graph, chunk)
        self.assertEqual(scoped.relationships[0].source, "IGPartner::Name")
        self.assertNotIn("Name", [e.name for e in scoped.entities])
        self.assertIn("Partner", [e.name for e in scoped.entities])

    def test_legacy_document_id_is_rejected(self):
        connection = Mock()
        connection.execute_query.return_value = [{"version": None}]
        with self.assertRaisesRegex(ValueError, "different indexing version"):
            ErpTableStore(connection).assert_compatible("old")

    def test_failed_or_interrupted_attempt_without_version_can_be_retried(self):
        for status in ("failed", "pending", "processing"):
            connection = Mock()
            connection.execute_query.return_value = [{"version": None, "status": status}]
            ErpTableStore(connection).assert_compatible("erp-doc-1")

    def test_completed_document_without_version_is_rejected(self):
        connection = Mock()
        connection.execute_query.return_value = [{"version": None, "status": "complete"}]
        with self.assertRaisesRegex(ValueError, "different indexing version"):
            ErpTableStore(connection).assert_compatible("old")

    def test_other_table_version_is_rejected_even_after_failure(self):
        connection = Mock()
        connection.execute_query.return_value = [{"version": "erp-tables-v0", "status": "failed"}]
        with self.assertRaisesRegex(ValueError, "different indexing version"):
            ErpTableStore(connection).assert_compatible("old")


if __name__ == "__main__":
    unittest.main()
