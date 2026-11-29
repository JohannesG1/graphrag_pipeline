from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lightRag"))

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from hippoRag2Retrieval.graph_cache import clear_ppr_graph
from indexingTyped.SignatureWeightRetriever import (
    HippoRag2SignatureWeightRetriever,
)
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from indexingTyped.models import AnswerTypeHint
from indexingTyped.signature_weights import (
    SignatureWeightSettings,
    WeightProfile,
    _permuted_classes,
    build_group_index,
    build_pair_signatures,
    multiplier_table,
    resolve_multipliers,
)
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from test_support import InMemoryLightRagStorage


class _GraphReader:
    def __init__(self, edges, chunk_sources) -> None:
        self.edges = list(edges)
        self.chunk_sources = dict(chunk_sources)

    def get_entity_relation_edges(self):
        return list(self.edges)

    def get_entity_chunk_sources(self):
        return dict(self.chunk_sources)


class _Embedder:
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]


def _entity(entity_id: str, name: str, chunk_id: str) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id,
        name=name,
        description="",
        entity_type="",
        source_chunk_ids=[chunk_id],
        embedding=[1.0, 0.0],
    )


def _chunk(chunk_id: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id=f"doc-{chunk_id}",
        document_name=f"Document {chunk_id}",
        position=0,
        text=f"Text {chunk_id}",
        embedding=[1.0, 0.0],
    )


ADJACENCY = {
    "film": [
        TypedGraphEdge(
            relation_id="r-directed",
            source_entity_id="film",
            target_entity_id="director",
            predicate="directed_by",
            validation_status="valid",
        )
    ],
    "director": [
        TypedGraphEdge(
            relation_id="r-born",
            source_entity_id="director",
            target_entity_id="city",
            predicate="born_in",
            validation_status="valid",
        ),
        TypedGraphEdge(
            relation_id="r-school",
            source_entity_id="director",
            target_entity_id="school",
            predicate="educated_at",
            validation_status="valid",
        ),
    ],
}
ENTITY_TYPES = {
    "film": ["film"],
    "director": ["director"],
    "city": ["city"],
    "school": ["educational_institution"],
}


class PairSignatureTests(unittest.TestCase):
    def test_signatures_keep_the_direction_of_the_typed_fact(self) -> None:
        pairs = build_pair_signatures(ADJACENCY, ENTITY_TYPES)
        self.assertEqual(
            pairs[("film", "director")],
            (("film", "directed_by", "director"),),
        )
        # Die Gegenrichtung traegt keinen Fakt - genau deshalb kann ein
        # Uebergang anders gewichtet werden als sein Rueckweg.
        self.assertNotIn(("director", "film"), pairs)

    def test_untyped_endpoints_are_skipped(self) -> None:
        pairs = build_pair_signatures(ADJACENCY, {})
        self.assertEqual(pairs, {})

    def test_identical_signature_sets_share_one_group(self) -> None:
        pairs = {
            ("a", "b"): (("person", "born_in", "city"),),
            ("c", "d"): (("person", "born_in", "city"),),
            ("e", "f"): (("person", "educated_at", "educational_institution"),),
        }
        nodelist = ["a", "b", "c", "d", "e", "f"]
        rows = np.array([0, 2, 4], dtype=np.int64)
        cols = np.array([1, 3, 5], dtype=np.int64)
        index = build_group_index(nodelist, rows, cols, pairs)
        self.assertEqual(len(index.group_signatures), 2)
        self.assertEqual(index.group_of_entry[0], index.group_of_entry[1])
        self.assertNotEqual(index.group_of_entry[0], index.group_of_entry[2])
        self.assertEqual(index.typed_entries, 3)

    def test_entries_without_a_typed_edge_keep_weight_one(self) -> None:
        pairs = {("a", "b"): (("person", "born_in", "city"),)}
        index = build_group_index(
            ["a", "b", "c"],
            np.array([0, 2], dtype=np.int64),
            np.array([1, 0], dtype=np.int64),
            pairs,
        )
        multipliers = resolve_multipliers(index, np.array([2.0]))
        self.assertEqual(list(multipliers), [2.0, 1.0])


class MultiplierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = SignatureWeightSettings()

    def _table(self, signatures, profile, settings=None):
        return multiplier_table(
            [signatures], profile, settings or self.settings, HEAVY_REFINED_ONTOLOGY
        )[0]

    def test_answer_type_at_the_tail_boosts_most(self) -> None:
        value = self._table(
            (("director", "born_in", "city"),),
            WeightProfile("bridge", "city"),
        )
        self.assertAlmostEqual(value, 1.6)

    def test_subclasses_of_the_answer_type_count(self) -> None:
        # `city` ist eine Unterklasse von `place`; ein Antworttyp `place` muss
        # die Kante deshalb ebenfalls treffen.
        value = self._table(
            (("director", "born_in", "city"),),
            WeightProfile("bridge", "place"),
        )
        self.assertGreater(value, 1.0)

    def test_answer_type_at_the_head_boosts_less(self) -> None:
        value = self._table(
            (("city", "capital_of", "country"),),
            WeightProfile("bridge", "city"),
        )
        self.assertAlmostEqual(value, 1.2)

    def test_two_typed_ends_without_a_match_are_penalized(self) -> None:
        value = self._table(
            (("director", "educated_at", "educational_institution"),),
            WeightProfile("bridge", "city"),
        )
        self.assertAlmostEqual(value, 0.7)

    def test_an_untyped_end_is_never_penalized(self) -> None:
        value = self._table(
            (("director", "educated_at", ""),),
            WeightProfile("bridge", "city"),
        )
        self.assertAlmostEqual(value, 1.0)

    def test_one_matching_fact_outweighs_a_mismatching_one(self) -> None:
        value = self._table(
            (
                ("director", "educated_at", "educational_institution"),
                ("director", "born_in", "city"),
            ),
            WeightProfile("bridge", "city"),
        )
        self.assertAlmostEqual(value, 1.6)

    def test_comparison_boosts_edges_between_equal_classes(self) -> None:
        value = self._table(
            (("person", "spouse_of", "person"),),
            WeightProfile("comparison", None),
        )
        self.assertAlmostEqual(value, 1.3)

    def test_multipliers_are_clamped(self) -> None:
        settings = SignatureWeightSettings(
            answer_tail_boost=9.0, max_multiplier=2.0
        )
        value = self._table(
            (("director", "born_in", "city"),),
            WeightProfile("bridge", "city"),
            settings,
        )
        self.assertAlmostEqual(value, 2.0)


class PermutationControlTests(unittest.TestCase):
    def test_the_permutation_has_no_fixed_point(self) -> None:
        mapping = _permuted_classes(HEAVY_REFINED_ONTOLOGY, 20260904)
        self.assertEqual(len(mapping), len(HEAVY_REFINED_ONTOLOGY.classes))
        self.assertEqual(sorted(mapping), sorted(mapping.values()))
        self.assertEqual([key for key, value in mapping.items() if key == value], [])

    def test_the_permutation_is_deterministic(self) -> None:
        first = _permuted_classes(HEAVY_REFINED_ONTOLOGY, 7)
        second = _permuted_classes(HEAVY_REFINED_ONTOLOGY, 7)
        third = _permuted_classes(HEAVY_REFINED_ONTOLOGY, 8)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

    def test_permuted_mode_destroys_the_match(self) -> None:
        signatures = [(("director", "born_in", "city"),)]
        profile = WeightProfile("bridge", "city")
        signature = multiplier_table(
            signatures, profile, SignatureWeightSettings(), HEAVY_REFINED_ONTOLOGY
        )
        permuted = multiplier_table(
            signatures,
            profile,
            SignatureWeightSettings(mode="permuted"),
            HEAVY_REFINED_ONTOLOGY,
        )
        self.assertGreater(signature[0], 1.0)
        self.assertNotAlmostEqual(signature[0], permuted[0])


class SignatureWeightRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_ppr_graph()

    def tearDown(self) -> None:
        clear_ppr_graph()

    def _retriever(
        self, settings: SignatureWeightSettings
    ) -> HippoRag2SignatureWeightRetriever:
        storage = InMemoryLightRagStorage()
        for entity_id, name in (
            ("film", "Elephant"),
            ("director", "Gus Van Sant"),
            ("city", "Louisville"),
            ("school", "Brown University"),
        ):
            chunk_id = f"chunk-{entity_id}"
            storage.upsert_entity(_entity(entity_id, name, chunk_id))
            storage.chunks[chunk_id] = _chunk(chunk_id)
        storage.upsert_relation(
            LightRagRelation(
                id="r-directed",
                source_entity_id="film",
                target_entity_id="director",
                source_name="Elephant",
                target_name="Gus Van Sant",
                description="Elephant was directed by Gus Van Sant",
                triple_embedding=[1.0, 0.0],
            )
        )
        return HippoRag2SignatureWeightRetriever(
            storage=storage,
            graph_reader=_GraphReader(
                [
                    ("film", "director", 1.0),
                    ("director", "city", 1.0),
                    ("director", "school", 1.0),
                ],
                {
                    "film": ["chunk-film"],
                    "director": ["chunk-director"],
                    "city": ["chunk-city"],
                    "school": ["chunk-school"],
                },
            ),
            embedder=_Embedder(),
            typed_graph_reader=InMemoryTypedGraphReader(
                adjacency=ADJACENCY, entity_types=ENTITY_TYPES
            ),
            enable_typed_query=False,
            top_k_seed_passages=4,
            weight_settings=settings,
        )

    def _scores(self, result) -> dict[str, float]:
        return {ranked.chunk.id: ranked.score for ranked in result.chunks}

    def _retrieve(self, settings: SignatureWeightSettings, answer_type: str | None):
        retriever = self._retriever(settings)
        hint = (
            AnswerTypeHint(
                answer_form="typed_entity",
                target_type=answer_type,
                status="predicted",
            )
            if answer_type
            else AnswerTypeHint()
        )
        return retriever.retrieve_with_signature_weights(
            question="Where was the director of Elephant born?",
            question_type="bridge",
            answer_type_hint=hint,
            top_k_chunks=4,
            enable_rerank=False,
            enable_triple_filter=False,
        )

    def test_mode_off_is_an_exact_no_op(self) -> None:
        off = self._retrieve(SignatureWeightSettings(mode="off"), "city")
        self.assertFalse(off.signature_weights.applied)
        self.assertEqual(off.signature_weights.fallback_reason, "mode_off")
        clear_ppr_graph()
        weighted = self._retrieve(SignatureWeightSettings(), "city")
        self.assertTrue(weighted.signature_weights.applied)
        # Die Kontrollzelle muss sich von der Wirkzelle unterscheiden, sonst
        # misst der Vergleich nichts.
        self.assertNotEqual(
            self._scores(off)["chunk-city"], self._scores(weighted)["chunk-city"]
        )

    def test_the_answer_type_moves_mass_toward_the_compatible_edge(self) -> None:
        off = self._scores(
            self._retrieve(SignatureWeightSettings(mode="off"), "city")
        )
        clear_ppr_graph()
        weighted = self._scores(self._retrieve(SignatureWeightSettings(), "city"))
        self.assertAlmostEqual(off["chunk-city"], off["chunk-school"], places=6)
        self.assertGreater(weighted["chunk-city"], weighted["chunk-school"])

    def test_without_a_usable_query_signal_the_native_path_runs(self) -> None:
        result = self._retrieve(SignatureWeightSettings(), None)
        self.assertFalse(result.signature_weights.applied)
        self.assertEqual(
            result.signature_weights.fallback_reason, "no_usable_query_signal"
        )

    def test_diagnostics_report_what_was_touched(self) -> None:
        result = self._retrieve(SignatureWeightSettings(), "city")
        diagnostics = result.signature_weights
        self.assertTrue(diagnostics.applied)
        self.assertEqual(diagnostics.answer_type, "city")
        self.assertEqual(diagnostics.question_type, "bridge")
        self.assertGreater(diagnostics.boosted_entries, 0)
        self.assertGreater(diagnostics.penalized_entries, 0)
        self.assertGreater(diagnostics.signature_groups, 0)
        self.assertIn("bridge/city", diagnostics.matrix_cache_key)
        self.assertTrue(diagnostics.top_groups)

    def test_a_missing_typed_reader_falls_back(self) -> None:
        retriever = self._retriever(SignatureWeightSettings())
        retriever.typed_graph_reader = None
        result = retriever.retrieve_with_signature_weights(
            question="Where was the director of Elephant born?",
            question_type="bridge",
            answer_type_hint=AnswerTypeHint(
                answer_form="typed_entity",
                target_type="city",
                status="predicted",
            ),
            top_k_chunks=4,
            enable_rerank=False,
            enable_triple_filter=False,
        )
        self.assertFalse(result.signature_weights.applied)
        self.assertEqual(
            result.signature_weights.fallback_reason, "no_typed_graph_reader"
        )

    def test_an_empty_question_is_rejected(self) -> None:
        retriever = self._retriever(SignatureWeightSettings())
        with self.assertRaises(ValueError):
            retriever.retrieve_with_signature_weights(
                question="   ",
                question_type="bridge",
                answer_type_hint=AnswerTypeHint(),
            )


if __name__ == "__main__":
    unittest.main()
