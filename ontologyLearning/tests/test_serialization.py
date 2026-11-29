"""Tests der Serialisierung, Validierung und des Gesamtlaufs.

Braucht rdflib; darum in einer eigenen Datei, damit die Stufen 1 bis 4 auch
ohne installierte RDF-Bibliothek testbar bleiben.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph

from pipeline.models import (
    ModuleOntology,
    OntologyClass,
    PropertyCandidate,
    TaxonomyEdge,
)
from pipeline.profiles import ERP_MANUAL
from pipeline.run import create_run, execute
from pipeline.serialize import to_turtle
from pipeline.validate import validate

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


class SerializationTest(unittest.TestCase):
    def _ontology(self) -> ModuleOntology:
        return ModuleOntology(
            name="Test",
            profile=ERP_MANUAL.name,
            base_iri=ERP_MANUAL.base_iri,
            classes=[
                OntologyClass(id="Beleg", label="Beleg", upper_class="Geschaeftsobjekt", definition="Nachweis.", support=3),
                OntologyClass(id="Eingangsrechnung", label="Eingangsrechnung", upper_class="Geschaeftsobjekt", definition="Beleg eines Lieferanten.", support=2),
            ],
            taxonomy=[
                TaxonomyEdge(child="Eingangsrechnung", parent="Beleg"),
                TaxonomyEdge(child="Beleg", parent="Geschaeftsobjekt", source="profile"),
            ],
            properties=[
                PropertyCandidate(id="betrifft", label="betrifft", domain="Beleg", range="Eingangsrechnung", support=2)
            ],
        )

    def test_turtle_parses_and_validates(self) -> None:
        ontology = self._ontology()
        turtle = to_turtle(ontology, ERP_MANUAL)
        report = validate(ontology, ERP_MANUAL, turtle)
        self.assertTrue(report.ok, [item.model_dump() for item in report.findings])
        self.assertGreater(report.triple_count, 10)

    def test_serialization_is_reproducible(self) -> None:
        ontology = self._ontology()
        first = Graph().parse(data=to_turtle(ontology, ERP_MANUAL), format="turtle")
        second = Graph().parse(data=to_turtle(ontology, ERP_MANUAL), format="turtle")
        # Gleicher Inhalt statt gleicher Zeichenkette: die Tripelmenge ist die Zusicherung.
        self.assertTrue(first.isomorphic(second))
        self.assertEqual(len(first), len(second))

    def test_dangling_signature_is_an_error(self) -> None:
        ontology = self._ontology()
        ontology.properties[0].range = "GibtEsNicht"
        report = validate(ontology, ERP_MANUAL, to_turtle(ontology, ERP_MANUAL))
        self.assertFalse(report.ok)
        self.assertIn("dangling_signature", {item.code for item in report.findings})

    def test_orphan_class_is_an_error(self) -> None:
        ontology = self._ontology()
        ontology.taxonomy = []
        report = validate(ontology, ERP_MANUAL, to_turtle(ontology, ERP_MANUAL))
        self.assertIn("orphan_class", {item.code for item in report.findings})


class EndToEndTest(unittest.TestCase):
    def test_run_produces_turtle_and_resumes(self) -> None:
        client = FakeChatClient(
            terms={
                "Eingangsrechnung erfassen": [
                    {"label": "Beleg", "upper_class": "Geschaeftsobjekt", "definition": "Nachweis eines Geschaeftsvorfalls.", "quote": "Ein Beleg ist ein Nachweis"},
                    {"label": "Eingangsrechnung", "upper_class": "Geschaeftsobjekt", "definition": "Beleg eines Lieferanten."},
                    {"label": "Rechnungspruefung", "upper_class": "Vorgang"},
                ],
                "Ausgangsrechnung erfassen": [
                    {"label": "Ausgangsrechnung", "upper_class": "Geschaeftsobjekt", "definition": "Beleg an einen Kunden."},
                    {"label": "Belegdokument", "upper_class": "Geschaeftsobjekt"},
                ],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = root / "handbuch.md"
            document.write_text(MANUAL, encoding="utf-8")
            run = create_run("Finanzbuchhaltung", "erp_manual", [str(document)], runs_root=root / "runs")

            report = execute(run, client=client)
            self.assertTrue(report.ok, [item.model_dump() for item in report.findings])
            turtle = run.path("ontology.ttl").read_text(encoding="utf-8")
            self.assertIn("Eingangsrechnung", turtle)
            self.assertTrue(run.load_manifest().finished)

            calls_before = len(client.calls)
            execute(run, client=client)
            # Erledigte Stufen duerfen beim zweiten Lauf keinen einzigen Aufruf mehr kosten.
            self.assertEqual(len(client.calls), calls_before)

    def test_hotpotqa_profile_runs_in_english(self) -> None:
        client = FakeChatClient(
            terms={
                "Ed Wood": [
                    {"label": "filmmaker", "upper_class": "Person", "definition": "A person who makes films."},
                    {"label": "Ed Wood", "upper_class": "Person", "kind": "individual"},
                ]
            }
        )
        payload = [
            {
                "context": [["Ed Wood", ["Ed Wood was an American filmmaker."]]],
                "supporting_facts": [["Ed Wood", 0]],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "hotpot.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            run = create_run("HotpotQA", "encyclopedic", [str(source)], runs_root=root / "runs")
            report = execute(run, client=client)
            turtle = run.path("ontology.ttl").read_text(encoding="utf-8")
        self.assertTrue(report.ok, [item.model_dump() for item in report.findings])
        self.assertGreaterEqual(report.class_count, 1)
        self.assertIn("@en", turtle)


if __name__ == "__main__":
    unittest.main()
