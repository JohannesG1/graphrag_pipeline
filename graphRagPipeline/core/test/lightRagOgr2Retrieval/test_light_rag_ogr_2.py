from __future__ import annotations

import sys
import unittest
from pathlib import Path


CORE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CORE / "application"))
sys.path.insert(0, str(CORE / "test" / "lightRag"))

from lightRag.models import (
    LightRagChunk,
    LightRagEntity,
    LightRagRelation,
    QueryKeywords,
    RankedRelation,
)
from lightRag.retrieval import LightRagRetriever
from lightRagOgr2Retrieval.api import (
    LightRagOgr2RetrieveRequest,
    _gate_with_overrides,
    lightRagOgr2Router,
    retrieve_light_rag_ogr_2_context,
)
from lightRagOgr2Retrieval.retrieval import LightRagOgr2Retriever
from lightRagOgrRetrieval.api import lightRagOgrRouter
from ontologyRetrieval.gate import AssertionGate
from ontologyRetrieval.models import RetrievalAssertion
from ontologyRetrieval.storage import InMemoryOntologyRetrievalStore
from test_support import InMemoryLightRagStorage


VERSION = "test-ontology"


class _Analyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=["Alice"],
            high_level_keywords=["leads"],
        )


class _Embedder:
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]


class _RecordingReranker:
    def __init__(self, max_candidates: int = 4) -> None:
        self.max_candidates = max_candidates
        self.seen: list[str] = []

    def rerank(self, question, chunks, top_k):
        self.seen = [item.chunk.id for item in chunks]
        ranked = sorted(
            chunks,
            key=lambda item: (
                0 if "ontology" in getattr(item, "channels", []) else 1,
                -item.score,
                item.chunk.id,
            ),
        )
        return ranked[:top_k]


def _chunk(
    chunk_id: str,
    embedding: list[float],
    position: int,
) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id="doc",
        document_name="Document",
        position=position,
        text=f"Text for {chunk_id}",
        embedding=embedding,
    )


def _relation(relation_id: str = "rel-1") -> LightRagRelation:
    return LightRagRelation(
        id=relation_id,
        source_entity_id="ent-a",
        target_entity_id="ent-b",
        source_name="Alice",
        target_name="Project",
        description="Alice leads Project",
        keywords=["leads"],
        source_chunk_ids=["native-1", "native-2"],
        embedding=[1.0, 0.0],
        triple_embedding=[1.0, 0.0],
    )


def _storage() -> InMemoryLightRagStorage:
    storage = InMemoryLightRagStorage()
    storage.chunks = {
        "native-1": _chunk("native-1", [1.0, 0.0], 0),
        "native-2": _chunk("native-2", [0.99, 0.1], 1),
        "onto-high": _chunk("onto-high", [0.8, 0.6], 2),
        "onto-low": _chunk("onto-low", [0.6, 0.8], 3),
        "onto-fallback": _chunk("onto-fallback", [1.0, 0.0], 4),
        "onto-rel-2": _chunk("onto-rel-2", [1.0, 0.0], 5),
    }
    storage.entities = {
        "ent-a": LightRagEntity(
            id="ent-a",
            name="Alice",
            description="Alice",
            source_chunk_ids=["native-1", "native-2"],
            embedding=[1.0, 0.0],
        ),
        "ent-b": LightRagEntity(
            id="ent-b",
            name="Project",
            description="Project",
            source_chunk_ids=["native-1", "native-2"],
            embedding=[1.0, 0.0],
        ),
    }
    storage.relations = {"rel-1": _relation()}
    return storage


def _assertion(
    assertion_id: str,
    chunks: tuple[str, ...],
    relation_id: str = "rel-1",
    validation_status: str = "valid",
) -> RetrievalAssertion:
    return RetrievalAssertion(
        assertion_id=assertion_id,
        relation_id=relation_id,
        source_entity_id="ent-a",
        target_entity_id="ent-b",
        source_name="Alice",
        target_name="Project",
        predicate="leads",
        validation_status=validation_status,
        evidence_status="grounded",
        source_chunk_ids=list(chunks),
        ontology_version=VERSION,
    )


def _store() -> InMemoryOntologyRetrievalStore:
    return InMemoryOntologyRetrievalStore(
        [
            _assertion("a-overlap", ("native-1",)),
            _assertion("a-high", ("onto-high",)),
            _assertion("a-low", ("onto-low",)),
        ]
    )


def _retriever(**overrides) -> LightRagOgr2Retriever:
    defaults = dict(
        storage=_storage(),
        query_analyzer=_Analyzer(),
        embedder=_Embedder(),
        ontology_store=_store(),
        ontology_version=VERSION,
        rerank_candidate_multiplier=2,
    )
    defaults.update(overrides)
    return LightRagOgr2Retriever(**defaults)


class EndpointIsolationTests(unittest.TestCase):
    def test_old_and_new_routers_have_distinct_prefixes(self) -> None:
        self.assertEqual(lightRagOgrRouter.prefix, "/lightRagOgr")
        self.assertEqual(lightRagOgr2Router.prefix, "/lightRagOgr2")

    def test_gate_override_does_not_mutate_the_shared_gate(self) -> None:
        gate = AssertionGate()
        request = LightRagOgr2RetrieveRequest(
            question="Question",
            require_grounded=False,
            allow_validation_fallback=False,
        )

        configured = _gate_with_overrides(gate, request)

        self.assertTrue(gate.require_grounded)
        self.assertTrue(gate.allow_validation_fallback)
        self.assertFalse(configured.require_grounded)
        self.assertFalse(configured.allow_validation_fallback)

    def test_request_overrides_do_not_mutate_the_dependency(self) -> None:
        retriever = _retriever(reranker=None)
        request = LightRagOgr2RetrieveRequest(
            question="Who leads Project?",
            mode="local",
            enable_ontology_channel=False,
            max_ontology_candidates=1,
            min_ontology_score=0.7,
        )

        result = retrieve_light_rag_ogr_2_context(request, retriever)

        self.assertFalse(result.ontology.enabled)
        self.assertTrue(retriever.enable_ontology_channel)
        self.assertEqual(retriever.max_ontology_candidates, 12)
        self.assertAlmostEqual(retriever.min_ontology_score, 0.05)


class NativePathTests(unittest.TestCase):
    def test_without_reranker_the_native_result_is_unchanged(self) -> None:
        base = LightRagRetriever(
            storage=_storage(),
            query_analyzer=_Analyzer(),
            embedder=_Embedder(),
            rerank_candidate_multiplier=2,
        ).retrieve(
            "Who leads Project?",
            mode="local",
            top_k=10,
            top_k_chunks=2,
        )
        ontology_store = _store()
        result = _retriever(
            reranker=None,
            ontology_store=ontology_store,
        ).retrieve(
            "Who leads Project?",
            mode="local",
            top_k=10,
            top_k_chunks=2,
        )

        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            [item.chunk.id for item in base.chunks],
        )
        self.assertEqual(result.context, base.context)
        self.assertEqual(ontology_store.index_calls, 0)
        self.assertEqual(
            result.ontology.fallback_reason,
            "reranker_required_for_safe_injection",
        )

    def test_disabled_channel_keeps_the_native_reranker_input(self) -> None:
        baseline_reranker = _RecordingReranker()
        enabled_reranker = _RecordingReranker()
        _retriever(
            reranker=baseline_reranker,
            enable_ontology_channel=False,
        ).retrieve(
            "Who leads Project?",
            mode="local",
            top_k=10,
            top_k_chunks=1,
        )
        result = _retriever(reranker=enabled_reranker).retrieve(
            "Who leads Project?",
            mode="local",
            top_k=10,
            top_k_chunks=1,
        )

        self.assertEqual(
            enabled_reranker.seen[: len(baseline_reranker.seen)],
            baseline_reranker.seen,
        )
        self.assertEqual(enabled_reranker.seen.count("native-1"), 1)
        self.assertIn("onto-high", enabled_reranker.seen)
        self.assertEqual(result.chunks[0].chunk.id, "onto-high")
        self.assertEqual(result.ontology.ontology_overlap_candidates, 1)
        self.assertEqual(result.ontology.ontology_novel_candidates, 2)
        self.assertEqual(result.ontology.ontology_candidates_appended, 2)
        self.assertEqual(result.ontology.chunks_injected, 1)
        self.assertEqual(result.ontology.candidate_limit, 4)

    def test_full_native_pool_uses_no_ontology_store_lookup(self) -> None:
        ontology_store = _store()
        result = _retriever(
            reranker=_RecordingReranker(max_candidates=2),
            ontology_store=ontology_store,
        ).retrieve(
            "Who leads Project?",
            mode="local",
            top_k=10,
            top_k_chunks=1,
        )

        self.assertEqual(ontology_store.index_calls, 0)
        self.assertEqual(result.ontology.fallback_reason, "no_reranker_capacity")
        self.assertEqual(result.ontology.ontology_candidates_appended, 0)


class OntologyRankingTests(unittest.TestCase):
    def test_similarity_gate_weight_and_relation_rank_shape_the_order(
        self,
    ) -> None:
        store = InMemoryOntologyRetrievalStore(
            [
                _assertion("a-high", ("onto-high",)),
                _assertion("a-low", ("onto-low",)),
                _assertion(
                    "a-fallback",
                    ("onto-fallback",),
                    validation_status="fallback",
                ),
                _assertion(
                    "a-rel-2",
                    ("onto-rel-2",),
                    relation_id="rel-2",
                ),
            ]
        )
        retriever = _retriever(ontology_store=store)
        relations = [
            RankedRelation(relation=_relation("rel-1"), score=1.0),
            RankedRelation(relation=_relation("rel-2"), score=0.9),
        ]

        ranked = retriever._rank_ontology_candidates(
            relations,
            [1.0, 0.0],
            set(),
        )

        self.assertEqual(
            [item.chunk.id for item in ranked],
            ["onto-high", "onto-rel-2", "onto-low", "onto-fallback"],
        )
        self.assertAlmostEqual(ranked[0].score, 0.8)
        self.assertAlmostEqual(ranked[1].score, 1.0 / (2.0**0.5))
        self.assertAlmostEqual(ranked[2].score, 0.6)
        self.assertAlmostEqual(ranked[3].score, 0.5)

    def test_multiple_assertions_are_deduplicated_with_all_metadata(self) -> None:
        store = InMemoryOntologyRetrievalStore(
            [
                _assertion("a-1", ("onto-high",)),
                _assertion(
                    "a-2",
                    ("onto-high",),
                    relation_id="rel-2",
                ),
            ]
        )
        retriever = _retriever(ontology_store=store)
        relations = [
            RankedRelation(relation=_relation("rel-1"), score=1.0),
            RankedRelation(relation=_relation("rel-2"), score=0.9),
        ]

        ranked = retriever._rank_ontology_candidates(
            relations,
            [1.0, 0.0],
            set(),
        )

        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0].assertion_ids, ["a-1", "a-2"])
        self.assertEqual(ranked[0].supporting_item_ids, ["rel-1", "rel-2"])


if __name__ == "__main__":
    unittest.main()
