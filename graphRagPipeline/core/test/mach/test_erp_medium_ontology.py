import unittest
from pathlib import Path

from mach._generate_ontology import parse_skeleton
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY


class ErpMediumOntologyTest(unittest.TestCase):
    def test_generated_module_matches_skeleton(self):
        skeleton = (
            Path(__file__).parents[2]
            / "application"
            / "mach"
            / "skel_erp_medium.txt"
        )

        classes, relations = parse_skeleton(skeleton)

        self.assertEqual(len(classes), len(ERP_MEDIUM_ONTOLOGY.classes))
        self.assertEqual(len(relations), len(ERP_MEDIUM_ONTOLOGY.relations))
        self.assertEqual(103, len(classes))
        self.assertEqual(121, len(relations))

    def test_representative_erp_signatures_are_directional(self):
        ontology = ERP_MEDIUM_ONTOLOGY

        self.assertTrue(ontology.accepts("has_price", ["order_line"], ["price"]))
        self.assertTrue(ontology.accepts("payment_for", ["payment"], ["invoice"]))
        self.assertTrue(
            ontology.accepts("has_condition", ["business_rule"], ["precondition"])
        )
        self.assertTrue(ontology.accepts("uses_screen", ["how_to_step"], ["screen"]))
        self.assertFalse(ontology.accepts("payment_for", ["invoice"], ["payment"]))

    def test_mapping_relations_are_symmetric(self):
        ontology = ERP_MEDIUM_ONTOLOGY

        self.assertTrue(ontology.accepts("exact_match", ["invoice"], ["order"]))
        self.assertTrue(ontology.accepts("exact_match", ["order"], ["invoice"]))


if __name__ == "__main__":
    unittest.main()
