from __future__ import annotations

import sys
import unittest
from pathlib import Path


CORE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CORE / "application"))
sys.path.insert(0, str(CORE / "test" / "lightRag"))

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from hippoRag2Ogr2Retrieval.api import (
    HippoRag2Ogr2RetrieveRequest,
    hippoRag2Ogr2Router,
    retrieve_hippo_rag_2_ogr_2_context,
)
from hippoRag2Ogr2Retrieval.models import (
    OntologyPathPlan,
    OntologyPlanStep,
    OntologyQueryPlan,
)
from hippoRag2Ogr2Retrieval.planner import _parse_plan
from hippoRag2Ogr2Retrieval.retrieval import HippoRag2Ogr2Retriever
from hippoRag2OgrRetrieval.api import hippoRag2OgrRouter
from hippoRag2Retrieval.graph_cache import clear_ppr_graph
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from ontologyRetrieval.models import RetrievalAssertion
from ontologyRetrieval.storage import InMemoryOntologyRetrievalStore
from test_support import InMemoryLightRagStorage


VERSION = HEAVY_ONTOLOGY.version


class _GraphReader:
    def get_entity_relation_edges(self):
        return [("film", "person", 1.0)]

    def get_entity_chunk_sources(self):
        return {
            "film": ["native-film"],
            "person": ["native-person"],
        }


class _Embedder:
    def batch_encode_queries(self, queries):
        return [[1.0, 0.0] for _ in queries]


class _Planner:
    def __init__(self, plan):
        self.result = plan
        self.calls = []

    def plan(self, question, triples):
        self.calls.append((question, [item.relation_id for item in triples]))
        return self.result


class _OrderingReranker:
    def __init__(self, order, max_candidates=12):
        self.order = order
        self.max_candidates = max_candidates
        self.seen = []

    def rerank(self, question, chunks, top_k):
        self.seen = [item.chunk.id for item in chunks]
        by_id = {item.chunk.id: item for item in chunks}
        ranked = [by_id[item] for item in self.order if item in by_id]
        ranked.extend(item for item in chunks if item.chunk.id not in self.order)
        return ranked[:top_k]


class _FailingReranker(_OrderingReranker):
    def rerank(self, question, chunks, top_k):
        raise RuntimeError("reranker unavailable")


class _FailingStore(InMemoryOntologyRetrievalStore):
    def get_assertions_by_entity_ids(self, *args, **kwargs):
        raise RuntimeError("store unavailable")


def _chunk(chunk_id: str, document_id: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id=document_id,
        document_name=document_id,
        position=0,
        text=f"Evidence in {chunk_id}",
        embedding=[1.0, 0.0],
    )


def _storage() -> InMemoryLightRagStorage:
    storage = InMemoryLightRagStorage()
    storage.entities = {
        "film": LightRagEntity(
            id="film",
            name="Film",
            description="A film",
            source_chunk_ids=["native-film"],
            embedding=[1.0, 0.0],
        ),
        "person": LightRagEntity(
            id="person",
            name="Director",
            description="A director",
            source_chunk_ids=["native-person"],
            embedding=[1.0, 0.0],
        ),
    }
    storage.relations = {
        "relation": LightRagRelation(
            id="relation",
            source_entity_id="film",
            target_entity_id="person",
            source_name="Film",
            target_name="Director",
            description="Film directed by Director",
            embedding=[1.0, 0.0],
            triple_embedding=[1.0, 0.0],
        )
    }
    storage.chunks = {
        "native-film": _chunk("native-film", "doc-native-film"),
        "native-person": _chunk("native-person", "doc-native-person"),
        "onto-director": _chunk("onto-director", "doc-director"),
        "onto-birth": _chunk("onto-birth", "doc-birth"),
    }
    return storage


def _assertion(
    assertion_id: str,
    source: str,
    target: str,
    predicate: str,
    chunk_id: str,
) -> RetrievalAssertion:
    return RetrievalAssertion(
        assertion_id=assertion_id,
        relation_id="shared-pair-id",
        source_entity_id=source,
        target_entity_id=target,
        source_name=source,
        target_name=target,
        predicate=predicate,
        validation_status="valid",
        evidence_status="grounded",
        source_chunk_ids=[chunk_id],
        ontology_version=VERSION,
    )


def _ontology_store(place_type: str = "city"):
    return InMemoryOntologyRetrievalStore(
        [
            _assertion(
                "assert-director",
                "film",
                "person",
                "directed_by",
                "onto-director",
            ),
            _assertion(
                "assert-birth",
                "person",
                "place",
                "born_in",
                "onto-birth",
            ),
        ],
        entity_types={
            "film": ["film"],
            "person": ["director"],
            "place": [place_type],
        },
    )


def _plan(anchor: str = "film") -> OntologyQueryPlan:
    return OntologyQueryPlan(
        question_type="bridge",
        paths=[
            OntologyPathPlan(
                anchor_entity_ids=[anchor],
                steps=[
                    OntologyPlanStep(
                        predicate="directed_by",
                        direction="outgoing",
                        expected_target_types=["person"],
                    ),
                    OntologyPlanStep(
                        predicate="born_in",
                        direction="outgoing",
                        expected_target_types=["place"],
                    ),
                ],
            )
        ],
    )


def _retriever(**overrides) -> HippoRag2Ogr2Retriever:
    reranker = _OrderingReranker(
        ["onto-birth", "onto-director", "native-film", "native-person"]
    )
    defaults = dict(
        storage=_storage(),
        graph_reader=_GraphReader(),
        embedder=_Embedder(),
        reranker=reranker,
        ontology_reranker=reranker,
        ontology_store=_ontology_store(),
        query_planner=_Planner(_plan()),
        ontology_version=VERSION,
        rerank_candidate_multiplier=2,
        min_ontology_score=0.0,
    )
    defaults.update(overrides)
    return HippoRag2Ogr2Retriever(**defaults)


class PlannerTests(unittest.TestCase):
    def test_parser_rejects_unknown_schema_terms_and_anchor_ids(self):
        raw = """{"question_type":"bridge","paths":[
        {"anchor_entity_ids":["film"],"steps":[{"predicate":"unknown"}]},
        {"anchor_entity_ids":["wrong"],"steps":[{"predicate":"born_in"}]}
        ]}"""

        plan = _parse_plan(raw, HEAVY_ONTOLOGY, {"film"})

        self.assertEqual(plan.paths, [])

    def test_parser_normalizes_valid_aliases(self):
        raw = """{"question_type":"comparison","paths":[{
        "anchor_entity_ids":["film"],"steps":[{
        "predicate":"birth place","direction":"outgoing",
        "expected_target_types":["location"],"confidence":0.8}]}]}"""

        plan = _parse_plan(raw, HEAVY_ONTOLOGY, {"film"})

        self.assertEqual(plan.paths[0].steps[0].predicate, "born_in")
        self.assertEqual(
            plan.paths[0].steps[0].expected_target_types, ["place"]
        )


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        clear_ppr_graph()

    def test_old_and_new_endpoints_are_isolated(self):
        self.assertEqual(hippoRag2OgrRouter.prefix, "/hippoRag2Ogr")
        self.assertEqual(hippoRag2Ogr2Router.prefix, "/hippoRag2Ogr2")

    def test_disabled_channel_matches_native_chunk_ids_and_context(self):
        native = HippoRag2Retriever(
            storage=_storage(),
            graph_reader=_GraphReader(),
            embedder=_Embedder(),
            reranker=None,
            rerank_candidate_multiplier=2,
        ).retrieve("Where was the director born?", top_k_chunks=2)
        planner = _Planner(_plan())
        result = _retriever(
            enable_ontology_channel=False,
            reranker=None,
            ontology_reranker=None,
            query_planner=planner,
        ).retrieve("Where was the director born?", top_k_chunks=2)

        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            [item.chunk.id for item in native.chunks],
        )
        self.assertEqual(result.context, native.context)
        self.assertEqual(planner.calls, [])

    def test_no_reranker_skips_planner_and_assertion_store(self):
        planner = _Planner(_plan())
        store = _ontology_store()

        result = _retriever(
            reranker=None,
            ontology_reranker=None,
            query_planner=planner,
            ontology_store=store,
        ).retrieve("Where was the director born?", top_k_chunks=2)

        self.assertEqual(planner.calls, [])
        self.assertEqual(store.index_calls, 0)
        self.assertEqual(
            result.ontology.fallback_reason,
            "reranker_required_for_safe_injection",
        )

    def test_two_hop_expansion_adds_novel_chunks_after_native_pool(self):
        reranker = _OrderingReranker(
            ["onto-birth", "onto-director", "native-film", "native-person"]
        )
        result = _retriever(
            reranker=reranker,
            ontology_reranker=reranker,
        ).retrieve("Where was the director born?", top_k_chunks=5)

        self.assertEqual(
            reranker.seen[:2], ["native-film", "native-person"]
        )
        self.assertEqual(set(reranker.seen[2:]), {"onto-director", "onto-birth"})
        self.assertEqual(result.ontology.ontology_novel_candidates, 2)
        self.assertEqual(result.ontology.ontology_candidates_appended, 2)
        self.assertEqual(result.ontology.final_ontology_selected, 2)
        ontology_chunks = [
            item for item in result.chunks if item.channels == ["ontology"]
        ]
        self.assertEqual({item.hop_count for item in ontology_chunks}, {1, 2})

    def test_final_quota_prevents_ontology_monopoly(self):
        result = _retriever().retrieve(
            "Where was the director born?", top_k_chunks=3
        )

        ontology_chunks = [
            item for item in result.chunks if item.channels == ["ontology"]
        ]
        self.assertEqual(len(ontology_chunks), 1)
        self.assertEqual(result.ontology.final_ontology_quota, 1)
        self.assertTrue(any(item.channels == ["ppr"] for item in result.chunks))

    def test_direction_is_relative_to_the_selected_anchor(self):
        plan = OntologyQueryPlan(
            paths=[
                OntologyPathPlan(
                    anchor_entity_ids=["person"],
                    steps=[
                        OntologyPlanStep(
                            predicate="directed_by",
                            direction="outgoing",
                        )
                    ],
                )
            ]
        )
        result = _retriever(query_planner=_Planner(plan)).retrieve(
            "Question", top_k_chunks=3
        )

        self.assertEqual(result.ontology.ontology_candidates_appended, 0)
        self.assertEqual(
            result.ontology.fallback_reason, "no_novel_ontology_candidates"
        )

    def test_incompatible_target_type_blocks_the_second_hop(self):
        result = _retriever(ontology_store=_ontology_store("company")).retrieve(
            "Where was the director born?", top_k_chunks=5
        )

        ids = {item.chunk.id for item in result.chunks}
        self.assertIn("onto-director", ids)
        self.assertNotIn("onto-birth", ids)
        self.assertGreater(result.ontology.rejected_type, 0)

    def test_expansion_failure_falls_back_to_native_selection(self):
        store = _FailingStore()

        result = _retriever(ontology_store=store).retrieve(
            "Where was the director born?", top_k_chunks=2
        )

        self.assertTrue(
            all(item.channels == ["ppr"] for item in result.chunks)
        )
        self.assertEqual(
            result.ontology.fallback_reason, "ontology_expansion_failed"
        )

    def test_expanded_reranker_failure_uses_the_native_reranker(self):
        native_reranker = _OrderingReranker(
            ["native-person", "native-film"], max_candidates=4
        )
        expanded_reranker = _FailingReranker([], max_candidates=12)

        result = _retriever(
            reranker=native_reranker,
            ontology_reranker=expanded_reranker,
        ).retrieve("Where was the director born?", top_k_chunks=2)

        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            ["native-person", "native-film"],
        )
        self.assertEqual(
            result.ontology.fallback_reason, "combined_reranker_failed"
        )

    def test_request_overrides_do_not_mutate_shared_dependency(self):
        retriever = _retriever()
        request = HippoRag2Ogr2RetrieveRequest(
            question="Question",
            enable_ontology_channel=False,
            max_ontology_candidates=1,
            max_final_ontology_fraction=0.1,
        )

        result = retrieve_hippo_rag_2_ogr_2_context(request, retriever)

        self.assertFalse(result.ontology.enabled)
        self.assertTrue(retriever.enable_ontology_channel)
        self.assertEqual(retriever.max_ontology_candidates, 8)
        self.assertAlmostEqual(retriever.max_final_ontology_fraction, 1 / 3)


if __name__ == "__main__":
    unittest.main()
