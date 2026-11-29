import os
import sys
import unittest
from pathlib import Path


os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
APPLICATION_DIR = Path(__file__).resolve().parents[2] / "application"
sys.path.insert(0, str(APPLICATION_DIR))

from objects import TextChunk
from steps.tripletExtraction.openInformationExtraction.openIEExtractor import (
    OpenIETriple,
    OpenIETripletExtractor,
)


class OpenIETripletExtractorTest(unittest.TestCase):
    def test_normalizes_deduplicates_and_converts_to_graph_input(self):
        triples = [
            OpenIETriple(
                subject=" Radio City ",
                subjectType="ORGANIZATION",
                predicate="is a",
                object="private FM radio station",
                objectType="OTHER",
            ),
            OpenIETriple(
                subject="radio city",
                subjectType="ORGANIZATION",
                predicate="is a",
                object="PRIVATE FM RADIO STATION",
                objectType="OTHER",
            ),
            OpenIETriple(
                subject="Radio City",
                subjectType="ORGANIZATION",
                predicate="launched",
                object="PlanetRadiocity.com",
                objectType="PRODUCT",
            ),
            OpenIETriple(
                subject="Radio City",
                subjectType="ORGANIZATION",
                predicate="references",
                object="Radio City",
                objectType="ORGANIZATION",
            ),
        ]

        graph_input = OpenIETripletExtractor.to_graph_input(
            text_chunk=TextChunk.createFromText("Radio City launched PlanetRadiocity.com."),
            triples=triples,
        )

        self.assertEqual(2, len(graph_input.relations))
        self.assertEqual(3, len(graph_input.entities))
        self.assertEqual("is_a", graph_input.relations[0].predicate)
        self.assertEqual("ORGANIZATION", graph_input.relations[0].subjectType)
        self.assertEqual("OTHER", graph_input.relations[0].objectType)
        self.assertEqual("PRODUCT", graph_input.relations[1].objectType)

        entity_types = {
            entity.name: entity.entityType
            for entity in graph_input.entities
        }
        self.assertEqual("ORGANIZATION", entity_types["Radio City"])
        self.assertEqual("OTHER", entity_types["private FM radio station"])
        self.assertEqual("PRODUCT", entity_types["PlanetRadiocity.com"])

    def test_empty_text_can_be_represented_without_graph_objects(self):
        graph_input = OpenIETripletExtractor.to_graph_input(
            text_chunk=TextChunk.createFromText(""),
            triples=[],
        )

        self.assertEqual([], graph_input.entities)
        self.assertEqual([], graph_input.relations)


if __name__ == "__main__":
    unittest.main()
