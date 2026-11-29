from __future__ import annotations

import unittest

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_yago45 import YAGO45_ONTOLOGY


class Yago45OntologyTests(unittest.TestCase):
    def test_static_schema_uses_the_existing_ontology_model(self) -> None:
        ontology = YAGO45_ONTOLOGY
        self.assertIsInstance(ontology, HardcodedOntology)
        self.assertEqual(len(ontology.classes), 41)
        self.assertEqual(len(ontology.relations), 107)
        self.assertEqual(ontology.class_fallback, "entity")
        self.assertEqual(ontology.relation_fallback, "related_to")
        self.assertNotIn("http", repr(ontology.as_dict()))

    def test_short_class_and_relation_signatures(self) -> None:
        ontology = YAGO45_ONTOLOGY
        self.assertEqual(ontology.classes["person"].parent, "entity")
        self.assertEqual(ontology.classes["movie"].parent, "creative_work")
        self.assertEqual(ontology.relations["birth_place"].domain, ("person",))
        self.assertEqual(ontology.relations["birth_place"].range, ("place",))
        self.assertEqual(ontology.relations["birth_date"].range, ("literal_value",))
        self.assertEqual(ontology.relations["group_director"].domain, ("performing_group",))
        self.assertTrue(ontology.accepts("birth_place", ["person"], ["city"]))
        self.assertFalse(ontology.accepts("birth_place", ["person"], ["movie"]))

    def test_literal_projection_and_fallback_are_explicit(self) -> None:
        ontology = YAGO45_ONTOLOGY
        self.assertEqual(ontology.classes["literal_value"].parent, "entity")
        self.assertEqual(ontology.resolve_relation("unknown"), "related_to")
        self.assertEqual(ontology.as_dict()["relation_count"], 107)


if __name__ == "__main__":
    unittest.main()
