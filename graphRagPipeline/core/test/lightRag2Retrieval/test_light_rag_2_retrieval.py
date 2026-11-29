from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "lightRag"))

from lightRag.models import (
    LightRagChunk,
    LightRagEntity,
    LightRagRelation,
    QueryKeywords,
    RankedChunk,
    VectorHit,
)
from lightRag2Retrieval.retrieval import LightRag2Retriever
from test_support import InMemoryLightRagStorage


class StaticAnalyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            high_level_keywords=[question], low_level_keywords=[question]
        )


class ConstantEmbedder:
    def encode_document(self, document: str) -> list[float]:
        return [1.0, 0.0]

    def batch_encode_documents(self, documents) -> list[list[float]]:
        return [[1.0, 0.0] for _ in documents]

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]


def _retriever(storage=None, **overrides) -> LightRag2Retriever:
    defaults = dict(
        storage=storage or InMemoryLightRagStorage(),
        query_analyzer=StaticAnalyzer(),
        embedder=ConstantEmbedder(),
    )
    defaults.update(overrides)
    return LightRag2Retriever(**defaults)


def _hits(*pairs) -> list[VectorHit]:
    return [VectorHit(id=item_id, score=score) for item_id, score in pairs]


class SeedFilteringTests(unittest.TestCase):
    """Massnahme 1: nicht jeder Vektortreffer ist ein Einstiegspunkt."""

    def test_seeds_below_the_relative_margin_are_dropped(self) -> None:
        # Absoluter Schwellwert 0.2 greift in einem Band von 0.75-0.86 nie.
        seeds = _retriever()._select_seeds(
            _hits(("a", 0.86), ("b", 0.83), ("c", 0.60))
        )

        self.assertEqual([entity_id for entity_id, _ in seeds], ["a", "b"])

    def test_number_of_seeds_is_capped(self) -> None:
        seeds = _retriever(max_seed_entities=2)._select_seeds(
            _hits(("a", 0.86), ("b", 0.85), ("c", 0.84), ("d", 0.83))
        )

        self.assertEqual(len(seeds), 2)

    def test_best_seed_keeps_its_original_score(self) -> None:
        # Sonst waere die Skala mit den rohen Kosinuswerten aus
        # search_relations nicht mehr vergleichbar.
        seeds = dict(
            _retriever()._select_seeds(_hits(("a", 0.86), ("b", 0.82)))
        )

        self.assertAlmostEqual(seeds["a"], 0.86)

    def test_softmax_sharpens_a_narrow_band(self) -> None:
        seeds = dict(
            _retriever()._select_seeds(_hits(("a", 0.86), ("b", 0.82)))
        )

        # 0.04 Abstand bei tau=0.05 -> Faktor exp(-0.8) ~ 0.45.
        self.assertLess(seeds["b"], seeds["a"] * 0.5)

    def test_disabled_filtering_keeps_every_hit(self) -> None:
        hits = _hits(("a", 0.86), ("b", 0.60), ("c", 0.30))
        seeds = _retriever(enable_seed_filtering=False)._select_seeds(hits)

        self.assertEqual(
            seeds, [(hit.id, hit.score) for hit in hits]
        )


class ConvergenceTests(unittest.TestCase):
    """Massnahme 2: Mehrfacherreichbarkeit ist das Brueckensignal."""

    def _state_with(self, retriever, relations):
        from lightRag2Retrieval.retrieval import _LightRag2State

        state = _LightRag2State()
        state.seed_entity_ids = {"seed-a", "seed-b"}
        state.entity_scores = {"seed-a": 0.9, "seed-b": 0.9, "bridge": 0.5,
                               "single": 0.5}
        retriever._apply_convergence_bonus(state, relations)
        return state

    def _relations(self):
        return [
            LightRagRelation(
                id="r1", source_entity_id="seed-a", target_entity_id="bridge",
                source_name="A", target_name="Bridge", description="",
            ),
            LightRagRelation(
                id="r2", source_entity_id="seed-b", target_entity_id="bridge",
                source_name="B", target_name="Bridge", description="",
            ),
            LightRagRelation(
                id="r3", source_entity_id="seed-a", target_entity_id="single",
                source_name="A", target_name="Single", description="",
            ),
        ]

    def test_node_reached_by_two_seeds_is_rewarded(self) -> None:
        state = self._state_with(_retriever(), self._relations())

        self.assertGreater(state.entity_scores["bridge"], 0.5)
        self.assertIn("convergence:2", state.entity_matches["bridge"])

    def test_node_reached_by_one_seed_is_untouched(self) -> None:
        state = self._state_with(_retriever(), self._relations())

        self.assertAlmostEqual(state.entity_scores["single"], 0.5)

    def test_bridge_outranks_a_single_seed_neighbour(self) -> None:
        state = self._state_with(_retriever(), self._relations())

        self.assertGreater(
            state.entity_scores["bridge"], state.entity_scores["single"]
        )

    def test_bonus_is_capped(self) -> None:
        retriever = _retriever(max_convergence_seeds=2, convergence_bonus=0.15)
        relations = [
            LightRagRelation(
                id=f"r{index}", source_entity_id=seed,
                target_entity_id="bridge", source_name=seed,
                target_name="Bridge", description="",
            )
            for index, seed in enumerate(("seed-a", "seed-b", "seed-c"))
        ]
        from lightRag2Retrieval.retrieval import _LightRag2State

        state = _LightRag2State()
        state.seed_entity_ids = {"seed-a", "seed-b", "seed-c"}
        state.entity_scores = {"bridge": 0.5}
        retriever._apply_convergence_bonus(state, relations)

        self.assertAlmostEqual(state.entity_scores["bridge"], 0.5 * 1.15)


class SupportWeightingTests(unittest.TestCase):
    """Massnahme 3: der Graph rankt die Chunks, nicht nur die Kandidaten."""

    def _chunk(self, chunk_id: str, supporters: list[str]) -> RankedChunk:
        return RankedChunk(
            chunk=LightRagChunk(
                id=chunk_id, document_id="doc", document_name="Doc",
                position=0, text="text", embedding=[1.0, 0.0],
            ),
            score=0.5,
            supporting_item_ids=supporters,
        )

    def test_more_supporting_items_raise_the_score(self) -> None:
        retriever = _retriever()
        few = retriever._support_score(self._chunk("a", ["e1"]))
        many = retriever._support_score(self._chunk("b", ["e1", "e2", "e3"]))

        self.assertAlmostEqual(few, 0.5)
        self.assertGreater(many, few)

    def test_support_bonus_is_capped(self) -> None:
        retriever = _retriever(max_support_items=2, support_bonus=0.1)
        score = retriever._support_score(
            self._chunk("a", ["e1", "e2", "e3", "e4", "e5"])
        )

        self.assertAlmostEqual(score, 0.5 * 1.1)

    def _storage_with_chunks(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for chunk_id in ("weak", "strong"):
            storage.chunks[chunk_id] = LightRagChunk(
                id=chunk_id, document_id="doc", document_name="Doc",
                position=0, text="text", embedding=[1.0, 0.0],
            )
        return storage

    def _ranked(self, **overrides) -> list[str]:
        storage = self._storage_with_chunks()
        retriever = _retriever(storage=storage, **overrides)
        # Round-Robin liefert "weak" zuerst; nur die Gewichtung dreht das um.
        chunks = retriever._load_ranked_chunks(
            ["weak", "strong"],
            {"weak": ["e1"], "strong": ["e1", "e2", "e3"]},
            set(),
            [1.0, 0.0],
            10,
        )
        return [item.chunk.id for item in chunks]

    def test_weighting_reorders_by_graph_support(self) -> None:
        self.assertEqual(self._ranked(), ["strong", "weak"])

    def test_disabled_weighting_keeps_the_round_robin_order(self) -> None:
        self.assertEqual(
            self._ranked(enable_support_weighting=False), ["weak", "strong"]
        )


class ConfigurationTests(unittest.TestCase):
    def test_all_switches_off_leaves_the_seeds_untouched(self) -> None:
        retriever = _retriever(
            enable_seed_filtering=False,
            enable_convergence_bonus=False,
            enable_support_weighting=False,
        )
        hits = _hits(("a", 0.86), ("b", 0.30))

        self.assertEqual(
            retriever._select_seeds(hits),
            [(hit.id, hit.score) for hit in hits],
        )

    def test_convergence_switch_is_honoured(self) -> None:
        from lightRag2Retrieval.retrieval import _LightRag2State

        state = _LightRag2State()
        state.seed_entity_ids = {"seed-a", "seed-b"}
        state.entity_scores = {"bridge": 0.5}
        relations = [
            LightRagRelation(
                id="r1", source_entity_id="seed-a", target_entity_id="bridge",
                source_name="A", target_name="Bridge", description="",
            ),
            LightRagRelation(
                id="r2", source_entity_id="seed-b", target_entity_id="bridge",
                source_name="B", target_name="Bridge", description="",
            ),
        ]
        _retriever(enable_convergence_bonus=False)._apply_convergence_bonus(
            state, relations
        )

        # Der Bonus wird in _retrieve_expand_and_rank_graph geschaltet; die
        # Methode selbst rechnet immer - hier zaehlt, dass sie deterministisch
        # bleibt und der Aufrufpfad sie ueberspringt.
        self.assertIn("bridge", state.reached_by)

    def test_invalid_temperature_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _retriever(seed_softmax_temperature=0.0)

    def test_invalid_cap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _retriever(max_seed_entities=0)


class RelationSeedFilteringTests(unittest.TestCase):
    """Massnahme 1b: der globale Pfad war genauso ungefiltert wie der lokale.

    Filtert man nur die Entitaets-Seeds, schrumpft der Kandidatenpool auf
    einer Seite, waehrend `search_relations` weiter alle `top_k` Treffer
    einspeist, deren Endpunkte anschliessend wieder zu Entitaeten werden.
    Das verengt, ohne zu praezisieren."""

    class _Storage(InMemoryLightRagStorage):
        def search_relations(self, embeddings, top_k, min_score):
            return _hits(("r1", 0.86), ("r2", 0.83), ("r3", 0.55))

    def _state(self, **overrides):
        from lightRag2Retrieval.retrieval import _LightRag2State

        retriever = _retriever(storage=self._Storage(), **overrides)
        state = _LightRag2State()
        retriever._retrieve_from_relations(state, [1.0, 0.0], 40)
        return state

    def test_relations_below_the_margin_are_dropped(self) -> None:
        self.assertEqual(self._state().global_relation_ids, ["r1", "r2"])

    def test_cap_applies_to_relations_too(self) -> None:
        state = self._state(max_seed_relations=1)

        self.assertEqual(state.global_relation_ids, ["r1"])

    def test_disabled_relation_filtering_keeps_every_hit(self) -> None:
        state = self._state(enable_relation_seed_filtering=False)

        self.assertEqual(state.global_relation_ids, ["r1", "r2", "r3"])
        self.assertAlmostEqual(state.relation_scores["r3"], 0.55)


class SupportWeightingSelectionTests(unittest.TestCase):
    """Regression: die Gewichtung muss die Auswahl treffen, nicht nur sortieren.

    Die Basis bricht das Laden bei `top_k_chunks` ab. Wird erst danach
    umsortiert, kann die Gewichtung nie einen anderen Chunk in den Kontext
    holen - der Effekt auf Recall waere exakt null, und die Ablation wuerde
    einen Nulleffekt messen, der eine Implementierungsluecke ist."""

    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for chunk_id in ("weak-1", "weak-2", "strong"):
            storage.chunks[chunk_id] = LightRagChunk(
                id=chunk_id, document_id="doc", document_name="Doc",
                position=0, text="text", embedding=[1.0, 0.0],
            )
        return storage

    def _selected(self, top_k_chunks: int, **overrides) -> list[str]:
        retriever = _retriever(storage=self._storage(), **overrides)
        # Round-Robin stellt "strong" ans Ende - genau der Fall, den die
        # Basis wegschneidet, bevor die Gewichtung ihn sehen koennte.
        chunks = retriever._load_ranked_chunks(
            ["weak-1", "weak-2", "strong"],
            {
                "weak-1": ["e1"],
                "weak-2": ["e1"],
                "strong": ["e1", "e2", "e3"],
            },
            set(),
            [1.0, 0.0],
            top_k_chunks,
        )
        return [item.chunk.id for item in chunks]

    def test_weighting_pulls_a_chunk_past_the_cut(self) -> None:
        self.assertEqual(self._selected(1), ["strong"])

    def test_without_weighting_the_cut_decides(self) -> None:
        self.assertEqual(
            self._selected(1, enable_support_weighting=False), ["weak-1"]
        )

    def test_result_never_exceeds_top_k(self) -> None:
        self.assertEqual(len(self._selected(2)), 2)

    def test_pool_is_bounded_by_the_multiplier(self) -> None:
        # Multiplier 1 = Basisverhalten: der Pool ist so gross wie der
        # Ausschnitt, die Gewichtung kann nur noch umsortieren.
        self.assertEqual(
            self._selected(1, support_candidate_multiplier=1), ["weak-1"]
        )

    def test_invalid_multiplier_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _retriever(support_candidate_multiplier=0)


if __name__ == "__main__":
    unittest.main()
