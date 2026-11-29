from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "lightRag")
)

from hippoRag2OgrRetrieval.models import HippoRag2OgrRankedChunk
from hippoRag2OgrRetrieval.retrieval import HippoRag2OgrRetriever
from lightRag.models import (
    LightRagChunk,
    LightRagEntity,
    LightRagRelation,
    QueryKeywords,
)
from lightRag.retrieval import LightRagRetriever
from lightRagOgrRetrieval.retrieval import LightRagOgrRetriever
from ontologyRetrieval.fusion import (
    reciprocal_rank_fusion,
    round_robin_unique,
)
from ontologyRetrieval.gate import AssertionGate, admit
from ontologyRetrieval.models import RetrievalAssertion
from ontologyRetrieval.storage import InMemoryOntologyRetrievalStore
from test_support import InMemoryLightRagStorage


VERSION = "1.0.0"


def _assertion(
    assertion_id: str,
    relation_id: str = "rel-1",
    predicate: str = "directed_by",
    evidence: str = "grounded",
    validation: str = "valid",
    chunks: tuple[str, ...] = ("chunk-onto",),
    source: str = "ent-a",
    target: str = "ent-b",
) -> RetrievalAssertion:
    return RetrievalAssertion(
        assertion_id=assertion_id,
        relation_id=relation_id,
        source_entity_id=source,
        target_entity_id=target,
        source_name="A",
        target_name="B",
        predicate=predicate,
        validation_status=validation,
        evidence_status=evidence,
        source_chunk_ids=list(chunks),
        ontology_version=VERSION,
    )


class GateTests(unittest.TestCase):
    """Massnahme aus 6.2: jede Lockerung ist eine eigene Ablation."""

    def test_grounded_and_valid_is_admitted_at_full_weight(self) -> None:
        decision = AssertionGate().decide(_assertion("a1"))

        self.assertTrue(decision.admitted)
        self.assertAlmostEqual(decision.weight, 1.0)

    def test_unverified_is_rejected_by_default(self) -> None:
        decision = AssertionGate().decide(
            _assertion("a1", evidence="unverified")
        )

        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, "unverified")

    def test_domain_range_violation_is_rejected_by_default(self) -> None:
        decision = AssertionGate().decide(
            _assertion("a1", validation="domain_range_violation")
        )

        self.assertEqual(decision.reason, "domain_range_violation")

    def test_validation_fallback_is_admitted_with_a_penalty(self) -> None:
        decision = AssertionGate().decide(
            _assertion("a1", validation="fallback")
        )

        self.assertTrue(decision.admitted)
        self.assertLess(decision.weight, 1.0)

    def test_related_to_is_not_a_first_expansion_step(self) -> None:
        decision = AssertionGate().decide(
            _assertion("a1", predicate="related_to")
        )

        self.assertEqual(decision.reason, "fallback_predicate")

    def test_each_relaxation_is_switchable_on_its_own(self) -> None:
        gate = AssertionGate(allow_fallback_predicate=True)

        self.assertTrue(
            gate.decide(_assertion("a1", predicate="related_to")).admitted
        )
        self.assertFalse(
            gate.decide(_assertion("a2", evidence="unverified")).admitted
        )

    def test_rejection_reasons_are_counted_separately(self) -> None:
        admitted, rejected = admit(
            [
                _assertion("a1"),
                _assertion("a2", evidence="unverified"),
                _assertion("a3", predicate="related_to"),
                _assertion("a4", validation="domain_range_violation"),
            ],
            AssertionGate(),
            "test",
        )

        self.assertEqual([item.assertion.assertion_id for item in admitted],
                         ["a1"])
        self.assertEqual(rejected["unverified"], 1)
        self.assertEqual(rejected["fallback_predicate"], 1)
        self.assertEqual(rejected["domain_range_violation"], 1)

    def test_invalid_fallback_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AssertionGate(fallback_weight=0.0)


class FusionTests(unittest.TestCase):
    def test_an_item_in_both_channels_outranks_a_single_channel_leader(
        self,
    ) -> None:
        fused = reciprocal_rank_fusion(
            {"ppr": ["a", "b"], "ontology": ["b", "c"]}
        )

        self.assertEqual([item.id for item in fused][0], "b")
        self.assertEqual(fused[0].channels, ["ppr", "ontology"])

    def test_zero_weight_disables_a_channel_entirely(self) -> None:
        fused = reciprocal_rank_fusion(
            {"ppr": ["a"], "ontology": ["b"]},
            {"ppr": 1.0, "ontology": 0.0},
        )

        self.assertEqual([item.id for item in fused], ["a"])

    def test_ties_are_broken_deterministically_by_id(self) -> None:
        first = reciprocal_rank_fusion({"x": ["b", "a"], "y": ["a", "b"]})
        second = reciprocal_rank_fusion({"y": ["a", "b"], "x": ["b", "a"]})

        self.assertEqual(
            [item.id for item in first], [item.id for item in second]
        )

    def test_duplicates_inside_one_channel_are_ranked_once(self) -> None:
        fused = reciprocal_rank_fusion({"ppr": ["a", "a", "b"]})

        self.assertEqual([item.id for item in fused], ["a", "b"])

    def test_round_robin_matches_light_rag_semantics(self) -> None:
        self.assertEqual(
            round_robin_unique(["v1", "v2"], ["e1"], ["v1", "r1"]),
            ["v1", "e1", "v2", "r1"],
        )


class StoreTests(unittest.TestCase):
    def test_relation_lookup_filters_by_ontology_version(self) -> None:
        store = InMemoryOntologyRetrievalStore([_assertion("a1")])

        self.assertEqual(
            store.get_assertions_by_relation_ids("9.9.9", ["rel-1"]), []
        )
        self.assertEqual(
            len(store.get_assertions_by_relation_ids(VERSION, ["rel-1"])), 1
        )

    def test_grounded_and_valid_are_ordered_first(self) -> None:
        store = InMemoryOntologyRetrievalStore(
            [
                _assertion("a3", evidence="unverified"),
                _assertion("a2", validation="fallback"),
                _assertion("a1"),
            ]
        )

        found = store.get_assertions_by_relation_ids(VERSION, ["rel-1"])

        self.assertEqual(
            [item.assertion_id for item in found], ["a1", "a2", "a3"]
        )

    def test_anchor_access_caps_per_entity(self) -> None:
        """Hub-Entitaeten duerfen den Kandidatenraum nicht sprengen."""
        store = InMemoryOntologyRetrievalStore(
            [
                _assertion(f"a{index}", relation_id=f"rel-{index}")
                for index in range(50)
            ]
        )

        found = store.get_assertions_by_entity_ids(
            VERSION, ["ent-a"], per_entity_limit=8
        )

        self.assertEqual(len(found), 8)

    def test_anchor_access_filters_by_predicate(self) -> None:
        store = InMemoryOntologyRetrievalStore(
            [
                _assertion("a1", predicate="directed_by"),
                _assertion("a2", relation_id="rel-2", predicate="born_in"),
            ]
        )

        found = store.get_assertions_by_entity_ids(
            VERSION, ["ent-a"], predicates=["born_in"]
        )

        self.assertEqual([item.assertion_id for item in found], ["a2"])

    def test_empty_input_touches_no_index(self) -> None:
        store = InMemoryOntologyRetrievalStore([_assertion("a1")])

        store.get_assertions_by_relation_ids(VERSION, [])

        self.assertEqual(store.index_calls, 0)


class _Analyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=["Alice"], high_level_keywords=["leads"]
        )


class _Embedder:
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]

    def encode_document(self, document: str) -> list[float]:
        return [1.0, 0.0]


def _graph_storage() -> InMemoryLightRagStorage:
    storage = InMemoryLightRagStorage()
    for chunk_id in ("chunk-native", "chunk-onto"):
        storage.chunks[chunk_id] = LightRagChunk(
            id=chunk_id,
            document_id="doc",
            document_name="Doc",
            position=0,
            text=f"text of {chunk_id}",
            embedding=[1.0, 0.0],
        )
    storage.entities["ent-a"] = LightRagEntity(
        id="ent-a",
        name="Alice",
        description="Alice",
        source_chunk_ids=["chunk-native"],
        embedding=[1.0, 0.0],
    )
    storage.entities["ent-b"] = LightRagEntity(
        id="ent-b",
        name="Project X",
        description="Project X",
        source_chunk_ids=["chunk-native"],
        embedding=[1.0, 0.0],
    )
    storage.relations["rel-1"] = LightRagRelation(
        id="rel-1",
        source_entity_id="ent-a",
        target_entity_id="ent-b",
        source_name="Alice",
        target_name="Project X",
        description="Alice leads Project X",
        keywords=["directed_by"],
        source_chunk_ids=["chunk-native"],
        embedding=[1.0, 0.0],
        triple_embedding=[1.0, 0.0],
    )
    return storage


class LightRagOgrTests(unittest.TestCase):
    """L1a aus Abschnitt 16.2."""

    def _ogr(self, **overrides) -> LightRagOgrRetriever:
        defaults = dict(
            storage=_graph_storage(),
            query_analyzer=_Analyzer(),
            embedder=_Embedder(),
            ontology_version=VERSION,
            ontology_store=InMemoryOntologyRetrievalStore([_assertion("a1")]),
        )
        defaults.update(overrides)
        return LightRagOgrRetriever(**defaults)

    def test_disabled_channel_reproduces_the_base_retriever_exactly(
        self,
    ) -> None:
        """Ohne diese Invariante waere jede Ablation wertlos."""
        base = LightRagRetriever(
            storage=_graph_storage(),
            query_analyzer=_Analyzer(),
            embedder=_Embedder(),
        ).retrieve("Who leads Project X?", mode="local", top_k=10)
        ogr = self._ogr(enable_ontology_channel=False).retrieve(
            "Who leads Project X?", mode="local", top_k=10
        )

        self.assertEqual(
            [item.chunk.id for item in ogr.chunks],
            [item.chunk.id for item in base.chunks],
        )
        self.assertEqual(ogr.context, base.context)
        self.assertFalse(ogr.ontology.enabled)

    def test_missing_store_falls_back_to_the_base_behaviour(self) -> None:
        result = self._ogr(ontology_store=None).retrieve(
            "Who leads Project X?", mode="local", top_k=10
        )

        self.assertFalse(result.ontology.enabled)

    def test_admitted_assertion_adds_its_source_chunk(self) -> None:
        result = self._ogr().retrieve(
            "Who leads Project X?", mode="local", top_k=10, top_k_chunks=5
        )

        self.assertIn(
            "chunk-onto", [item.chunk.id for item in result.chunks]
        )
        self.assertEqual(result.ontology.assertions_admitted, 1)
        self.assertEqual(result.ontology.chunks_injected, 1)

    def test_rejected_assertion_leaves_the_result_unchanged(self) -> None:
        store = InMemoryOntologyRetrievalStore(
            [_assertion("a1", evidence="unverified")]
        )

        result = self._ogr(ontology_store=store).retrieve(
            "Who leads Project X?", mode="local", top_k=10
        )

        self.assertNotIn(
            "chunk-onto", [item.chunk.id for item in result.chunks]
        )
        self.assertEqual(result.ontology.rejected_unverified, 1)
        self.assertEqual(result.ontology.fallback_reason, "gate_rejected_all")

    def test_diagnostics_name_the_reason_when_nothing_was_found(self) -> None:
        result = self._ogr(
            ontology_store=InMemoryOntologyRetrievalStore([])
        ).retrieve("Who leads Project X?", mode="local", top_k=10)

        self.assertEqual(
            result.ontology.fallback_reason, "no_assertions_for_relations"
        )


class _StubGraphReader:
    def read(self, *args, **kwargs):
        raise AssertionError("PPR graph must not be built in this test")


class HippoRag2OgrTests(unittest.TestCase):
    """H1 aus Abschnitt 17.2, direkt auf der Chunkauswahl geprüft."""

    def _retriever(self, **overrides) -> HippoRag2OgrRetriever:
        defaults = dict(
            storage=_graph_storage(),
            graph_reader=_StubGraphReader(),
            embedder=_Embedder(),
            ontology_version=VERSION,
            ontology_store=InMemoryOntologyRetrievalStore([_assertion("a1")]),
        )
        defaults.update(overrides)
        return HippoRag2OgrRetriever(**defaults)

    def _select(self, retriever: HippoRag2OgrRetriever, top_k: int = 5):
        from hippoRag2OgrRetrieval.retrieval import _KEPT_TRIPLES
        from hippoRag2Retrieval.models import HippoRag2Triple

        token = _KEPT_TRIPLES.set(
            [
                HippoRag2Triple(
                    relation_id="rel-1",
                    source_entity_id="ent-a",
                    target_entity_id="ent-b",
                    source_name="Alice",
                    target_name="Project X",
                    description="Alice leads Project X",
                    similarity=0.9,
                )
            ]
        )
        try:
            return retriever._select_chunks(
                "Who leads Project X?",
                {"chunk-native": 0.7},
                frozenset({"chunk-native"}),
                top_k,
                False,
            )
        finally:
            _KEPT_TRIPLES.reset(token)

    def test_assertion_chunk_enters_the_candidate_list(self) -> None:
        chunks = self._select(self._retriever())

        self.assertIn("chunk-onto", [item.chunk.id for item in chunks])

    def test_channel_membership_is_recorded_per_chunk(self) -> None:
        chunks = {item.chunk.id: item for item in self._select(self._retriever())}

        self.assertEqual(chunks["chunk-native"].channels, ["ppr"])
        self.assertEqual(chunks["chunk-onto"].channels, ["ontology"])
        self.assertEqual(chunks["chunk-onto"].assertion_ids, ["a1"])

    def test_disabled_channel_returns_only_the_ppr_ranking(self) -> None:
        chunks = self._select(
            self._retriever(enable_ontology_channel=False)
        )

        self.assertEqual(
            [item.chunk.id for item in chunks], ["chunk-native"]
        )

    def test_candidate_budget_is_never_exceeded(self) -> None:
        chunks = self._select(self._retriever(), top_k=1)

        self.assertLessEqual(len(chunks), 1)

    def test_ranked_chunk_stays_compatible_with_the_base_model(self) -> None:
        chunk = HippoRag2OgrRankedChunk(
            chunk=_graph_storage().chunks["chunk-onto"], score=0.1
        )

        self.assertEqual(chunk.channels, [])


if __name__ == "__main__":
    unittest.main()
