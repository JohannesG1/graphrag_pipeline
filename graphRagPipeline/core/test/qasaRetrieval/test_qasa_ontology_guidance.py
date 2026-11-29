"""Offline-Tests des Ontologiekanals; keine Datenbank, kein Modellaufruf."""

from __future__ import annotations

import unittest

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY as ONTOLOGY
from qasaOntologyGuided.guidance import (
    GuidanceSettings,
    build_frontier_boost,
    class_depth,
    permute_class,
)


ENTITY_TYPES = {
    "treffer": ["city"],
    "fremd": ["person"],
    "vorfahre": ["place"],
    "untypisiert": [],
}


def _boost(mode: str, target: str | None, **kwargs):
    settings = GuidanceSettings(mode=mode, **kwargs)
    return build_frontier_boost(
        ontology=ONTOLOGY,
        entity_types=ENTITY_TYPES,
        target_type=target,
        settings=settings,
    )


class BuildFrontierBoostTest(unittest.TestCase):
    def test_off_returns_no_boost_and_names_the_reason(self):
        boost, diagnostics = _boost("off", "city")
        self.assertIsNone(boost)
        self.assertFalse(diagnostics.applied)
        self.assertEqual(diagnostics.fallback_reason, "mode_off")

    def test_guided_boosts_match_stronger_than_lineage(self):
        boost, diagnostics = _boost("guided", "city", strength=0.5)
        self.assertTrue(diagnostics.applied)
        self.assertAlmostEqual(boost("treffer"), 1.5)
        self.assertAlmostEqual(boost("vorfahre"), 1.25)
        self.assertAlmostEqual(boost("fremd"), 1.0)
        self.assertAlmostEqual(boost("untypisiert"), 1.0)

    def test_generic_answer_class_is_not_applied(self):
        # Tiefe 1; auf der generischen Haelfte liegt QASA ohnehin vorn.
        boost, diagnostics = _boost("guided", "entity", min_class_depth=3)
        self.assertIsNone(boost)
        self.assertEqual(diagnostics.fallback_reason, "answer_class_too_generic")
        self.assertEqual(diagnostics.class_depth, 1)

    def test_unknown_answer_class_does_not_fall_back_to_entity(self):
        boost, diagnostics = _boost("guided", "nicht_in_der_ontologie")
        self.assertIsNone(boost)
        self.assertEqual(
            diagnostics.fallback_reason, "answer_class_not_in_ontology"
        )

    def test_missing_prediction_is_reported(self):
        boost, diagnostics = _boost("guided", None)
        self.assertIsNone(boost)
        self.assertEqual(
            diagnostics.fallback_reason, "no_answer_class_predicted"
        )

    def test_strength_zero_leaves_every_factor_neutral(self):
        boost, diagnostics = _boost("guided", "city", strength=0.0)
        self.assertTrue(diagnostics.applied)
        for entity_id in ENTITY_TYPES:
            self.assertAlmostEqual(boost(entity_id), 1.0)

    def test_permuted_uses_a_different_class(self):
        _, guided = _boost("guided", "city")
        _, permuted = _boost("permuted", "city")
        self.assertEqual(guided.effective_target_type, "city")
        self.assertNotEqual(permuted.effective_target_type, "city")
        self.assertTrue(permuted.applied)

    def test_diagnostics_report_selectivity(self):
        _, diagnostics = _boost("guided", "city")
        self.assertEqual(diagnostics.typed_entities, len(ENTITY_TYPES))
        self.assertEqual(diagnostics.matching_entities, 1)


class PermutationTest(unittest.TestCase):
    def test_permutation_has_no_fixed_point(self):
        for key in ONTOLOGY.classes:
            self.assertNotEqual(permute_class(ONTOLOGY, key), key)

    def test_permutation_is_deterministic(self):
        first = {key: permute_class(ONTOLOGY, key) for key in ONTOLOGY.classes}
        second = {key: permute_class(ONTOLOGY, key) for key in ONTOLOGY.classes}
        self.assertEqual(first, second)

    def test_permutation_stays_inside_the_ontology(self):
        for key in ONTOLOGY.classes:
            self.assertIn(permute_class(ONTOLOGY, key), ONTOLOGY.classes)


class ClassDepthTest(unittest.TestCase):
    def test_root_class_has_depth_one(self):
        self.assertEqual(class_depth(ONTOLOGY, "entity"), 1)

    def test_specific_class_is_deeper_than_its_parent(self):
        self.assertGreater(
            class_depth(ONTOLOGY, "city"), class_depth(ONTOLOGY, "place")
        )

    def test_unknown_class_has_depth_zero(self):
        self.assertEqual(class_depth(ONTOLOGY, "nicht_in_der_ontologie"), 0)


class SettingsValidationTest(unittest.TestCase):
    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            GuidanceSettings(mode="irgendwas").validate()

    def test_negative_strength_is_rejected(self):
        with self.assertRaises(ValueError):
            GuidanceSettings(mode="guided", strength=-0.1).validate()

    def test_lineage_signal_outside_unit_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            GuidanceSettings(mode="guided", lineage_signal=1.5).validate()


if __name__ == "__main__":
    unittest.main()
