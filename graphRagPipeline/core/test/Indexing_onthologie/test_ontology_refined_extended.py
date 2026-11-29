from __future__ import annotations

import unittest

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.ontology_refined_extended import (
    HEAVY_REFINED_EXTENDED_ONTOLOGY,
    REFINED_EXTENDED_CLASSES,
    REFINED_EXTENDED_RELATIONS,
)


class RefinedExtendedOntologyTests(unittest.TestCase):
    def test_refined_definitions_are_preserved(self) -> None:
        base = HEAVY_REFINED_ONTOLOGY
        extended = HEAVY_REFINED_EXTENDED_ONTOLOGY
        self.assertNotEqual((base.name, base.version), (extended.name, extended.version))
        for key, ontology_class in base.classes.items():
            with self.subTest(ontology_class=key):
                self.assertEqual(extended.classes[key], ontology_class)
        self.assertEqual(len(extended.classes), 60)
        self.assertEqual(
            set(extended.classes) - set(base.classes),
            {ontology_class.key for ontology_class in REFINED_EXTENDED_CLASSES},
        )
        self.assertEqual(len(base.relations), 34)
        self.assertEqual(len(extended.relations), 73)
        for key, relation in base.relations.items():
            with self.subTest(relation=key):
                self.assertEqual(extended.relations[key], relation)
        self.assertEqual(
            set(extended.relations) - set(base.relations),
            {relation.key for relation in REFINED_EXTENDED_RELATIONS},
        )

    def test_new_signatures_and_directions(self) -> None:
        ontology = HEAVY_REFINED_EXTENDED_ONTOLOGY
        for relation in REFINED_EXTENDED_RELATIONS:
            for source in relation.domain:
                for target in relation.range:
                    with self.subTest(relation=relation.key, source=source, target=target):
                        self.assertTrue(ontology.accepts(relation.key, [source], [target]))
        accepted = (
            ("sibling_of", "actor", "scientist"),
            ("portrayed_by", "fictional_character", "actor"),
            ("influenced_by", "film", "writer"),
            ("owned_by", "sports_team", "company"),
            ("organized_by", "competition", "government_organization"),
            ("sponsored_by", "competition", "company"),
            ("about", "book", "person"),
            ("in_language", "film", "language"),
            ("official_language", "country", "language"),
            ("led_by", "institution", "politician"),
            ("lived_in", "scientist", "city"),
            ("speaks_language", "actor", "language"),
            ("died_of", "writer", "disease"),
            ("studied_field", "scientist", "discipline"),
            ("subsidiary_of", "company", "company"),
            ("place_of_founding", "company", "city"),
            ("operates_in", "sports_team", "region"),
            ("dissolved_on", "music_group", "year"),
            ("sequel_to", "film", "film"),
            ("translated_from", "book", "book"),
            ("set_in", "film", "period"),
            ("published_on", "book", "date"),
            ("distributed_by", "film", "company"),
            ("filmed_in", "television_work", "city"),
            ("composed_by", "song", "musician"),
            ("held_in", "competition", "venue"),
            ("conferred_by", "award", "institution"),
            ("borders", "country", "region"),
            ("flows_into", "natural_place", "natural_place"),
            ("named_after", "city", "person"),
            ("sister_city_of", "city", "city"),
            ("started_on", "conflict", "date"),
            ("ended_on", "competition", "year"),
            ("treats", "chemical_substance", "disease"),
            ("inhabits", "species", "region"),
            ("manufactured_by", "product", "company"),
            ("made_of", "facility", "material"),
            ("runs_on", "software", "product"),
            ("discovered_by", "species", "scientist"),
        )
        rejected = (
            ("sibling_of", "person", "organization"),
            ("portrayed_by", "film", "actor"),
            ("portrayed_by", "actor", "fictional_character"),
            ("influenced_by", "country", "writer"),
            ("owned_by", "person", "company"),
            ("organized_by", "company", "competition"),
            ("sponsored_by", "company", "competition"),
            ("about", "person", "book"),
            ("in_language", "person", "language"),
            ("official_language", "book", "language"),
            ("led_by", "person", "institution"),
            ("speaks_language", "language", "person"),
            ("died_of", "person", "country"),
            ("subsidiary_of", "person", "company"),
            ("sequel_to", "person", "film"),
            ("set_in", "city", "film"),
            ("published_on", "book", "city"),
            ("held_in", "venue", "competition"),
            ("made_of", "material", "facility"),
            ("runs_on", "product", "software"),
        )
        for relation, source, target in accepted:
            with self.subTest(relation=relation, source=source, target=target):
                self.assertTrue(ontology.accepts(relation, [source], [target]))
        for relation, source, target in rejected:
            with self.subTest(relation=relation, source=source, target=target):
                self.assertFalse(ontology.accepts(relation, [source], [target]))

    def test_sibling_symmetry_and_new_aliases(self) -> None:
        ontology = HEAVY_REFINED_EXTENDED_ONTOLOGY
        self.assertTrue(ontology.relations["sibling_of"].symmetric)
        self.assertTrue(ontology.relations["borders"].symmetric)
        self.assertTrue(ontology.relations["sister_city_of"].symmetric)
        self.assertTrue(ontology.accepts("sibling_of", ["scientist"], ["actor"]))
        self.assertEqual(ontology.resolve_relation("brother of"), "sibling_of")
        self.assertEqual(ontology.resolve_relation("hosted by"), "organized_by")
        self.assertEqual(ontology.resolve_relation("written in language"), "in_language")
        self.assertEqual(ontology.resolve_relation("founded in"), "dated_on")
        self.assertEqual(ontology.resolve_relation("place of founding"), "place_of_founding")
        self.assertEqual(ontology.as_dict()["relation_count"], 73)


if __name__ == "__main__":
    unittest.main()
