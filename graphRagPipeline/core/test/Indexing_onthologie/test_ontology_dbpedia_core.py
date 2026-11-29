from __future__ import annotations

import unittest

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_dbpedia_core import DBPEDIA_CORE_ONTOLOGY


class DbpediaCoreOntologyTests(unittest.TestCase):
    def test_profile_uses_the_existing_ontology_model(self) -> None:
        ontology = DBPEDIA_CORE_ONTOLOGY
        self.assertIsInstance(ontology, HardcodedOntology)
        self.assertEqual(len(ontology.classes), 84)
        self.assertEqual(len(ontology.relations), 131)
        self.assertEqual(ontology.class_fallback, "entity")
        self.assertEqual(ontology.relation_fallback, "related_to")
        self.assertNotIn("http", repr(ontology.as_dict()))

    def test_dbpedia_hierarchy_is_kept_unchanged(self) -> None:
        ontology = DBPEDIA_CORE_ONTOLOGY
        self.assertEqual(
            ontology.lineage("actor"),
            ["actor", "artist", "person", "animal", "species", "entity"],
        )
        self.assertEqual(ontology.classes["organization"].parent, "agent")
        self.assertEqual(ontology.classes["city"].parent, "settlement")
        self.assertEqual(ontology.classes["record_label"].parent, "company")

    def test_signatures_follow_dbpedia_domain_and_range(self) -> None:
        ontology = DBPEDIA_CORE_ONTOLOGY
        self.assertEqual(ontology.relations["birth_place"].domain, ("animal",))
        self.assertEqual(ontology.relations["director"].domain, ("film",))
        self.assertTrue(ontology.accepts("birth_place", ["actor"], ["city"]))
        self.assertTrue(ontology.accepts("director", ["film"], ["person"]))
        self.assertFalse(ontology.accepts("director", ["album"], ["person"]))
        # Person is not an agent in DBpedia, so agent-range relations reject persons.
        self.assertFalse(ontology.accepts("founded_by", ["company"], ["person"]))
        self.assertTrue(ontology.accepts("founded_by", ["company"], ["company"]))

    def test_labels_resolve_without_ambiguity(self) -> None:
        ontology = DBPEDIA_CORE_ONTOLOGY
        self.assertEqual(ontology.resolve_relation("performer"), "performer")
        self.assertEqual(ontology.resolve_relation("artist"), "artist")
        self.assertEqual(ontology.resolve_relation("chief executive officer"), "ceo")
        self.assertEqual(ontology.resolve_class("movie"), "film")
        self.assertEqual(ontology.resolve_relation("unknown"), "related_to")


if __name__ == "__main__":
    unittest.main()
