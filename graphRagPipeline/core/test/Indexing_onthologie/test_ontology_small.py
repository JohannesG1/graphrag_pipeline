from __future__ import annotations

import unittest

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.ontology_small import (
    SMALL_CLASS_BY_REFINED,
    SMALL_ONTOLOGY,
    SMALL_RELATION_BY_REFINED,
)


class SmallOntologyProjectionTests(unittest.TestCase):
    def test_every_refined_signature_remains_admissible_after_projection(self) -> None:
        self.assertEqual(set(SMALL_CLASS_BY_REFINED), set(HEAVY_REFINED_ONTOLOGY.classes))
        self.assertEqual(set(SMALL_RELATION_BY_REFINED), set(HEAVY_REFINED_ONTOLOGY.relations))
        self.assertEqual(set(SMALL_ONTOLOGY.relations), set(HEAVY_REFINED_ONTOLOGY.relations))
        for key, relation in HEAVY_REFINED_ONTOLOGY.relations.items():
            projected = SMALL_RELATION_BY_REFINED[key]
            small_relation = SMALL_ONTOLOGY.relations[projected]
            self.assertEqual(small_relation.label, relation.label)
            self.assertEqual(small_relation.description, relation.description)
            self.assertEqual(small_relation.aliases, relation.aliases)
            self.assertEqual(small_relation.symmetric, relation.symmetric)
            for source in relation.domain:
                for target in relation.range:
                    with self.subTest(relation=key, source=source, target=target):
                        self.assertTrue(
                            SMALL_ONTOLOGY.accepts(
                                projected,
                                [SMALL_CLASS_BY_REFINED[source]],
                                [SMALL_CLASS_BY_REFINED[target]],
                            )
                        )

    def test_question_critical_predicates_and_direction_remain_distinct(self) -> None:
        for pair in (
            ("born_on", "died_on"),
            ("born_in", "died_in"),
            ("won", "nominated_for"),
            ("directed_by", "written_by"),
            ("spouse_of", "parent_of"),
        ):
            with self.subTest(pair=pair):
                self.assertNotEqual(SMALL_RELATION_BY_REFINED[pair[0]], SMALL_RELATION_BY_REFINED[pair[1]])
        self.assertTrue(SMALL_ONTOLOGY.accepts("created_by", ["work"], ["person"]))
        self.assertFalse(SMALL_ONTOLOGY.accepts("created_by", ["person"], ["work"]))
        self.assertTrue(SMALL_ONTOLOGY.accepts("holds_position", ["person"], ["concept"]))
        self.assertTrue(SMALL_ONTOLOGY.accepts("holds_position", ["person"], ["organization"]))


if __name__ == "__main__":
    unittest.main()
