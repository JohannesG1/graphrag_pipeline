import os
import sys
import unittest
from pathlib import Path


os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
APPLICATION_DIR = Path(__file__).resolve().parents[2] / "application"
sys.path.insert(0, str(APPLICATION_DIR))

from hippoRag.hippoRag import HippoGraphService, HippoNodeRanking
from objects import Entity, TextChunk


class RecordingEntityQueryService:
    def __init__(self):
        self.entity_scores = []
        self.limit = None

    def select_top_text_references_by_entity_scores(self, entity_scores, limit):
        self.entity_scores = entity_scores
        self.limit = limit
        return [TextChunk(id="chunk-1", text="ranked passage")]


class PassageRankingTest(unittest.TestCase):
    def test_passage_ranking_uses_all_ppr_nodes(self):
        query_service = RecordingEntityQueryService()
        service = HippoGraphService(
            embedder=None,
            entityQueryService=query_service,
            questionEntityRetriever=None,
        )
        entities = {
            f"entity-{index}_OTHER": Entity(
                entityName=f"entity-{index}",
                type="OTHER",
            )
            for index in range(3)
        }
        service._rank_graph_nodes = lambda **_: HippoNodeRanking(
            seed_entities=[],
            entities_by_key=entities,
            node_scores=[
                ("entity-0_OTHER", 0.6),
                ("entity-1_OTHER", 0.3),
                ("entity-2_OTHER", 0.1),
            ],
        )

        result = service.retrieve_subgraph_hippo_passages(
            question="test",
            topKDocuments=5,
            top_k_entities=1,
            hops=2,
            fetchOnlyLocalGraph=True,
            max_nodes=1000,
        )

        self.assertEqual(3, len(query_service.entity_scores))
        self.assertEqual(5, query_service.limit)
        self.assertEqual(["chunk-1"], [chunk.id for chunk in result.textchunks])


if __name__ == "__main__":
    unittest.main()
