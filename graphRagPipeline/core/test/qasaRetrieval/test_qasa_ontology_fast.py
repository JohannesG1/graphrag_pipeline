"""Offline-Tests der ontologiegefilterten Expansion; keine Datenbank."""

from __future__ import annotations

import unittest

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY as ONTOLOGY
from qasaOntologyFast.filters import (
    FastSettings,
    baue_filter,
    baue_topologie_query,
)


def _label(key: str) -> str:
    return "".join(teil.capitalize() for teil in key.split("_"))


LABEL_MAP = {key: _label(key) for key in ONTOLOGY.classes}
RELATION_MAP = {key: key.upper() for key in ONTOLOGY.relations if key != "related_to"}


def _filter(target: str | None, **kwargs):
    settings = FastSettings(**kwargs)
    return baue_filter(
        ontology=ONTOLOGY,
        label_map=LABEL_MAP,
        relation_type_map=RELATION_MAP,
        target_type=target,
        settings=settings,
    )


class FilterAufbauTest(unittest.TestCase):
    def test_beide_kanaele_aus_ergibt_keinen_filter(self):
        filter_, diagnose = _filter("city")
        self.assertIsNone(filter_)
        self.assertFalse(diagnose.applied)
        self.assertEqual(diagnose.fallback_reason, "filters_off")

    def test_zielklasse_und_ihre_nachfahren_sind_zugelassen(self):
        filter_, _ = _filter("place", node_filter=True, min_class_depth=2)
        self.assertIn("Place", filter_.admitted_labels)
        self.assertIn("City", filter_.admitted_labels)
        # Eine Schwesterklasse gehoert nicht dazu.
        self.assertNotIn("Person", filter_.admitted_labels)

    def test_generische_zielklasse_wird_nicht_angewandt(self):
        filter_, diagnose = _filter("entity", node_filter=True, min_class_depth=3)
        self.assertIsNone(filter_)
        self.assertEqual(diagnose.fallback_reason, "answer_class_too_generic")

    def test_unbekannte_zielklasse_faellt_nicht_auf_entity_zurueck(self):
        filter_, diagnose = _filter("gibtsnicht", node_filter=True)
        self.assertIsNone(filter_)
        self.assertEqual(diagnose.fallback_reason, "answer_class_not_in_ontology")

    def test_fehlende_vorhersage_wird_gemeldet(self):
        filter_, diagnose = _filter(None, node_filter=True)
        self.assertIsNone(filter_)
        self.assertEqual(diagnose.fallback_reason, "no_answer_class_predicted")

    def test_kantenfilter_enthaelt_die_offenen_praedikate(self):
        filter_, _ = _filter("city", edge_filter=True)
        # part_of hat Range entity und kann auf jeder Klasse landen.
        self.assertIn("PART_OF", filter_.relation_types)
        self.assertIn("LOCATED_IN", filter_.relation_types)

    def test_kantenfilter_schliesst_unpassende_praedikate_aus(self):
        filter_, _ = _filter("city", edge_filter=True)
        # spouse_of verbindet ausschliesslich Personen.
        self.assertNotIn("SPOUSE_OF", filter_.relation_types)

    def test_kantenfilter_ist_echt_kleiner_als_die_gesamtmenge(self):
        filter_, diagnose = _filter("city", edge_filter=True)
        self.assertLess(diagnose.relation_types, len(RELATION_MAP))
        self.assertGreater(diagnose.relation_types, 0)


class TopologieQueryTest(unittest.TestCase):
    def test_ohne_kantenfilter_bleibt_related(self):
        filter_, _ = _filter("city", node_filter=True)
        query, parameter = baue_topologie_query(filter_)
        self.assertIn("[r:`RELATED`]", query)
        self.assertIn("admitted_labels", parameter)

    def test_knotenfilter_erzeugt_das_labelpraedikat_und_die_passierregel(self):
        filter_, _ = _filter("city", node_filter=True)
        query, parameter = baue_topologie_query(filter_)
        self.assertIn("any(label IN labels(dst) WHERE label IN $admitted_labels)", query)
        self.assertIn("NOT any(label IN labels(dst) WHERE label IN $depth_peer_labels)", query)
        self.assertIn("City", parameter["admitted_labels"])
        # Gleiche Tiefe wie city, aber andere Klasse: gehoert in die Passierregel.
        self.assertTrue(parameter["depth_peer_labels"])

    def test_kantenfilter_erzeugt_eine_typliste_im_pattern(self):
        filter_, _ = _filter("city", edge_filter=True)
        query, parameter = baue_topologie_query(filter_)
        self.assertIn("`LOCATED_IN`", query)
        self.assertNotIn("$relation_types", query)
        self.assertNotIn("admitted_labels", parameter)

    def test_beide_kanaele_zusammen(self):
        filter_, _ = _filter("city", node_filter=True, edge_filter=True)
        query, parameter = baue_topologie_query(filter_)
        self.assertIn("`LOCATED_IN`", query)
        self.assertIn("$admitted_labels", query)
        self.assertIn("admitted_labels", parameter)

    def test_query_behaelt_die_rueckgabespalten_des_originals(self):
        filter_, _ = _filter("city", node_filter=True, edge_filter=True)
        query, _ = baue_topologie_query(filter_)
        for spalte in (
            "source_position",
            "source_id",
            "target_element_id",
            "relation_element_id",
        ):
            self.assertIn(spalte, query)

    def test_bezeichner_werden_gequotet(self):
        filter_, _ = _filter("city", edge_filter=True)
        query, _ = baue_topologie_query(filter_)
        for typ in filter_.relation_types:
            self.assertIn(f"`{typ}`", query)


if __name__ == "__main__":
    unittest.main()
