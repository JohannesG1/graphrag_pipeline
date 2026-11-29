"""Offline-Tests der Stufen 1 bis 4; kein Netz, kein Modellaufruf, kein rdflib."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline import ingestion, relations, taxonomy
from pipeline.consolidate import consolidate
from pipeline.extract import parse_terms
from pipeline.llmio import extract_json
from pipeline.models import (
    Chunk,
    Evidence,
    ModuleOntology,
    OntologyClass,
    PropertyCandidate,
    TaxonomyEdge,
    TermMention,
)
from pipeline.export_core import build_terms, core_key, render_module, statistics
from pipeline.naming import class_id, normalize_label, property_id
from pipeline.profiles import ENCYCLOPEDIC, ERP_MANUAL

from tests.fakes import FakeChatClient

MANUAL = """# Finanzbuchhaltung

Die Finanzbuchhaltung bildet alle Geschaeftsvorfaelle ab.

## Eingangsrechnung erfassen

Ein Beleg ist ein Nachweis eines Geschaeftsvorfalls. Die Eingangsrechnung ist ein
Beleg eines Lieferanten. Die Rechnungspruefung prueft die Eingangsrechnung gegen
die Bestellung.

## Ausgangsrechnung erfassen

Die Ausgangsrechnung ist ein Beleg an einen Kunden. Das Belegdokument wird
archiviert.
"""


def _mention(label: str, upper: str, chunk_id: str, *, definition: str = "", aliases=None) -> TermMention:
    return TermMention(
        label=label,
        upper_class=upper,
        definition=definition,
        aliases=list(aliases or []),
        evidence=Evidence(chunk_id=chunk_id, document="handbuch.md"),
    )


class IngestionTest(unittest.TestCase):
    def test_markdown_headings_become_path(self) -> None:
        sections = ingestion.split_sections(MANUAL, detect_numbered=False)
        paths = [section.heading_path for section in sections]
        self.assertIn(["Finanzbuchhaltung", "Eingangsrechnung erfassen"], paths)

    def test_chunk_ids_are_stable(self) -> None:
        sections = ingestion.split_sections(MANUAL, detect_numbered=False)
        first = ingestion.chunk_sections(sections, "handbuch.md")
        second = ingestion.chunk_sections(sections, "handbuch.md")
        self.assertEqual([item.id for item in first], [item.id for item in second])
        self.assertTrue(all(item.heading_path for item in first))

    def test_numbered_headings_are_detected(self) -> None:
        text = "1.2 Belege erfassen\nEin Beleg wird erfasst.\n"
        sections = ingestion.split_sections(text, detect_numbered=True)
        self.assertEqual(sections[0].heading_path, ["1.2 Belege erfassen"])

    def test_hotpotqa_paragraphs_become_documents(self) -> None:
        payload = [
            {
                "context": [["Ed Wood", ["Ed Wood was an American filmmaker."]]],
                "supporting_facts": [["Ed Wood", 0]],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hotpot.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            chunks = list(ingestion.load_hotpotqa(path))
        self.assertEqual(chunks[0].document, "Ed Wood")
        self.assertEqual(chunks[0].heading_path, ["Ed Wood"])


class ExtractionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = Chunk(id="c1", document="handbuch.md", heading_path=["A"], text="x")

    def test_unknown_upper_class_is_rejected(self) -> None:
        payload = {
            "terms": [
                {"label": "Beleg", "upper_class": "Geschaeftsobjekt"},
                {"label": "Unfug", "upper_class": "Erfunden"},
            ]
        }
        mentions = parse_terms(payload, self.chunk, ERP_MANUAL)
        self.assertEqual([item.label for item in mentions], ["Beleg"])

    def test_duplicates_within_a_chunk_collapse(self) -> None:
        payload = {
            "terms": [
                {"label": "Beleg", "upper_class": "Geschaeftsobjekt"},
                {"label": "beleg", "upper_class": "Geschaeftsobjekt"},
            ]
        }
        self.assertEqual(len(parse_terms(payload, self.chunk, ERP_MANUAL)), 1)

    def test_json_is_recovered_from_prose(self) -> None:
        self.assertEqual(extract_json('Hier ist das JSON:\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Antwort: {"a": 2} -- fertig'), {"a": 2})


class ConsolidationTest(unittest.TestCase):
    def test_case_and_article_variants_merge(self) -> None:
        mentions = [
            _mention("Beleg", "Geschaeftsobjekt", "c1"),
            _mention("der Beleg", "Geschaeftsobjekt", "c2"),
        ]
        classes = consolidate(mentions, ERP_MANUAL)
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0].support, 2)

    def test_alias_pulls_two_candidates_together(self) -> None:
        mentions = [
            _mention("Eingangsrechnung", "Geschaeftsobjekt", "c1", aliases=["Kreditorenrechnung"]),
            _mention("Kreditorenrechnung", "Geschaeftsobjekt", "c2"),
        ]
        classes = consolidate(mentions, ERP_MANUAL)
        self.assertEqual(len(classes), 1)
        self.assertIn("Kreditorenrechnung", classes[0].aliases)

    def test_model_merges_only_within_one_upper_class(self) -> None:
        mentions = [
            _mention("Beleg", "Geschaeftsobjekt", "c1"),
            _mention("Belegdokument", "Geschaeftsobjekt", "c2"),
            _mention("Belegdokument", "Maske", "c3"),
        ]
        classes = consolidate(mentions, ERP_MANUAL, client=FakeChatClient())
        by_upper = {item.upper_class for item in classes}
        self.assertEqual(by_upper, {"Geschaeftsobjekt", "Maske"})
        self.assertEqual(len(classes), 2)

    def test_min_support_drops_singletons(self) -> None:
        mentions = [_mention("Beleg", "Geschaeftsobjekt", "c1")]
        self.assertEqual(consolidate(mentions, ERP_MANUAL, min_support=2), [])


class TaxonomyTest(unittest.TestCase):
    def _classes(self, *labels: str) -> list[OntologyClass]:
        return [
            OntologyClass(id=class_id(label), label=label, upper_class="Geschaeftsobjekt", support=2)
            for label in labels
        ]

    def test_edges_are_induced_and_orphans_attached(self) -> None:
        classes = self._classes("Beleg", "Eingangsrechnung", "Ausgangsrechnung")
        edges = taxonomy.induce(classes, ERP_MANUAL, client=FakeChatClient())
        pairs = {(edge.child, edge.parent) for edge in edges}
        self.assertIn(("Eingangsrechnung", "Beleg"), pairs)
        self.assertIn(("Beleg", "Geschaeftsobjekt"), pairs)

    def test_cycles_are_broken(self) -> None:
        edges = [
            TaxonomyEdge(child="A", parent="B"),
            TaxonomyEdge(child="B", parent="C"),
            TaxonomyEdge(child="C", parent="A"),
        ]
        cleaned = taxonomy._break_cycles(edges)
        parent_of = {edge.child: edge.parent for edge in cleaned}
        self.assertLess(len(cleaned), 3)
        for start in parent_of:
            seen, node = set(), start
            while node in parent_of:
                self.assertNotIn(node, seen)
                seen.add(node)
                node = parent_of[node]

    def test_transitive_edge_is_removed(self) -> None:
        edges = [TaxonomyEdge(child="A", parent="B"), TaxonomyEdge(child="B", parent="C")]
        kept = taxonomy._transitive_reduction(edges + [TaxonomyEdge(child="A", parent="C")])
        self.assertEqual({(e.child, e.parent) for e in kept}, {("A", "B"), ("B", "C")})

    def test_every_class_reaches_an_upper_class(self) -> None:
        classes = self._classes("Beleg", "Eingangsrechnung", "Ausgangsrechnung")
        edges = taxonomy.induce(classes, ERP_MANUAL, client=FakeChatClient())
        parent_of = {edge.child: edge.parent for edge in edges}
        for item in classes:
            node, hops = item.id, 0
            while node in parent_of and hops < 10:
                node = parent_of[node]
                hops += 1
            self.assertIn(node, ERP_MANUAL.upper_class_ids)


class RelationTest(unittest.TestCase):
    def test_label_index_covers_aliases(self) -> None:
        classes = [
            OntologyClass(id="Beleg", label="Beleg", upper_class="Geschaeftsobjekt", aliases=["Belegdokument"])
        ]
        index = relations.build_label_index(classes)
        self.assertEqual(index[normalize_label("Belegdokument")], "Beleg")

    def test_relations_are_extracted_between_known_classes(self) -> None:
        classes = [
            OntologyClass(id="Rechnungspruefung", label="Rechnungspruefung", upper_class="Vorgang"),
            OntologyClass(id="Eingangsrechnung", label="Eingangsrechnung", upper_class="Geschaeftsobjekt"),
        ]
        chunk = Chunk(id="c1", document="d", text="Die Rechnungspruefung prueft die Eingangsrechnung.")
        mentions = [
            _mention("Rechnungspruefung", "Vorgang", "c1"),
            _mention("Eingangsrechnung", "Geschaeftsobjekt", "c1"),
        ]
        found = relations.extract_relations(
            FakeChatClient(), [chunk], mentions, classes, ERP_MANUAL
        )
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0].domain, found[0].range), ("Rechnungspruefung", "Eingangsrechnung"))

    def test_conflicting_signatures_get_separate_ids(self) -> None:
        base = dict(label="verarbeitet", support=1)
        items = [
            PropertyCandidate(id=property_id("verarbeitet"), domain="A", range="B", **base),
            PropertyCandidate(id=property_id("verarbeitet"), domain="C", range="D", **base),
        ]
        result = relations.disambiguate(items)
        self.assertEqual(len({item.id for item in result}), 2)


class CoreExportTest(unittest.TestCase):
    def _ontology(self) -> ModuleOntology:
        return ModuleOntology(
            name="Test",
            profile=ERP_MANUAL.name,
            base_iri=ERP_MANUAL.base_iri,
            classes=[
                OntologyClass(id="Beleg", label="Beleg", upper_class="Geschaeftsobjekt", definition="Nachweis.", support=3),
                OntologyClass(id="Eingangsrechnung", label="Eingangsrechnung", upper_class="Geschaeftsobjekt", aliases=["Kreditorenrechnung"], support=2),
            ],
            taxonomy=[
                TaxonomyEdge(child="Eingangsrechnung", parent="Beleg"),
                TaxonomyEdge(child="Beleg", parent="Geschaeftsobjekt", source="profile"),
            ],
            properties=[
                PropertyCandidate(id="betrifft", label="betrifft", domain="Beleg", range="Eingangsrechnung", support=2),
                PropertyCandidate(id="zeigt", label="zeigt", domain="Beleg", range="GibtEsNicht", support=1),
            ],
        )

    def test_keys_follow_the_core_normalisation(self) -> None:
        self.assertEqual(core_key("Eingangsrechnung"), "eingangsrechnung")
        self.assertEqual(core_key("Geschaeftsobjekt"), "geschaeftsobjekt")
        self.assertEqual(core_key("Beleg pruefen"), "beleg_pruefen")
        self.assertEqual(core_key("Belegprüfung"), "belegpruefung")

    def test_root_class_and_fallback_relation_are_added(self) -> None:
        classes, relations = build_terms(self._ontology(), ERP_MANUAL)
        self.assertEqual(classes[0][0], "entity")
        self.assertIn("related_to", {entry[0] for entry in relations})

    def test_every_class_chains_up_to_entity(self) -> None:
        classes, _ = build_terms(self._ontology(), ERP_MANUAL)
        parent_of = {entry[0]: entry[3] for entry in classes}
        for key in parent_of:
            node, hops = key, 0
            while parent_of.get(node) and hops < 20:
                node = parent_of[node]
                hops += 1
            self.assertEqual(node, "entity")

    def test_relation_into_an_unknown_class_is_dropped(self) -> None:
        _, relations = build_terms(self._ontology(), ERP_MANUAL)
        self.assertNotIn("zeigt", {entry[0] for entry in relations})
        self.assertIn("betrifft", {entry[0] for entry in relations})

    def test_rendered_module_is_valid_python_and_defines_the_ontology(self) -> None:
        source = render_module(self._ontology(), ERP_MANUAL, name="learned", version="1.0.0", run_id="x")
        compile(source, "learned_ontology.py", "exec")
        self.assertIn("LEARNED_ONTOLOGY = HardcodedOntology(", source)
        self.assertIn("from .ontology import HardcodedOntology", source)
        self.assertIn("OntologyClass('entity'", source)

    def test_statistics_report_depth_and_pairs(self) -> None:
        classes, relations = build_terms(self._ontology(), ERP_MANUAL)
        numbers = statistics(classes, relations)
        self.assertGreaterEqual(numbers["max_depth"], 3)
        self.assertEqual(numbers["connected_class_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
