from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "lightRag"))

from hippoRagRetrieval.retrieval import HippoRagRetriever
from hippoRagRetrieval.storage import Neo4jHippoRagGraphReader
from lightRag.models import (
    LightRagChunk,
    LightRagEntity,
    LightRagRelation,
    QueryKeywords,
)
from test_support import InMemoryLightRagStorage


class FakeGraphReader:
    def __init__(
        self,
        edges: list[tuple[str, str, float]],
        chunk_sources: dict[str, list[str]] | None = None,
    ) -> None:
        self.edges = edges
        # Mirrors the real reader's whole-graph entity -> source chunk map.
        # Defaults to the convention the entity fixtures use (e-alice ->
        # chunk-alice) so existing tests need no extra wiring.
        self.chunk_sources = chunk_sources or {
            f"e-{name}": [f"chunk-{name}"] for name in ("alice", "bob", "carol")
        }

    def get_entity_relation_edges(self):
        return list(self.edges)

    def get_entity_chunk_sources(self):
        return dict(self.chunk_sources)


class FakeQueryAnalyzer:
    def __init__(self, low_level_keywords: list[str]) -> None:
        self.low_level_keywords = low_level_keywords

    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=self.low_level_keywords,
            high_level_keywords=[],
        )


class FakeEmbedder:
    """Maps phrases to fixed vectors via an explicit lookup table."""

    def __init__(self, vectors_by_phrase: dict[str, list[float]]) -> None:
        self.vectors_by_phrase = vectors_by_phrase

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [self.vectors_by_phrase[query] for query in queries]


def _entity(
    entity_id: str,
    name: str,
    embedding: list[float],
    chunk_id: str,
    extra_chunk_ids: list[str] | None = None,
) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id,
        name=name,
        description="",
        source_chunk_ids=[chunk_id, *(extra_chunk_ids or [])],
        embedding=embedding,
    )


def _chunk(chunk_id: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id="doc-1",
        document_name="Doc",
        position=0,
        text=f"text of {chunk_id}",
    )


class FakeReranker:
    """Reorders/truncates by a fixed chunk-id order, like the real
    PromptChunkReranker but without an LLM call - records every call."""

    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, question, chunks, top_k):
        self.calls.append((question, [item.chunk.id for item in chunks], top_k))
        by_id = {item.chunk.id: item for item in chunks}
        reordered = [by_id[chunk_id] for chunk_id in self.order if chunk_id in by_id]
        return reordered[:top_k]


class HippoRagRetrieverTest(unittest.TestCase):
    def _build_storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        storage.upsert_entity(_entity("e-alice", "Alice", [1.0, 0.0, 0.0], "chunk-alice"))
        storage.upsert_entity(_entity("e-bob", "Bob", [0.0, 1.0, 0.0], "chunk-bob"))
        storage.upsert_entity(_entity("e-carol", "Carol", [0.0, 0.0, 1.0], "chunk-carol"))
        storage.chunks["chunk-alice"] = _chunk("chunk-alice")
        storage.chunks["chunk-bob"] = _chunk("chunk-bob")
        storage.chunks["chunk-carol"] = _chunk("chunk-carol")
        return storage

    def test_retrieve_seeds_runs_ppr_and_ranks_chunks_by_ppr_mass(self):
        storage = self._build_storage()
        # Alice is the only seed; Alice-Bob are connected, Carol is isolated
        # and unrelated to any RELATED edge - PPR mass should never reach her.
        graph_reader = FakeGraphReader([("e-alice", "e-bob", 1.0)])
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )

        result = retriever.retrieve("Where does Alice work with Bob?")

        self.assertIsNone(result.message)
        self.assertEqual(len(result.seed_entities), 1)
        self.assertEqual(result.seed_entities[0].entity_id, "e-alice")
        self.assertAlmostEqual(result.seed_entities[0].seed_weight, 1.0)

        entity_ids = {item.entity_id for item in result.entities}
        self.assertEqual(entity_ids, {"e-alice", "e-bob"})
        scores = {item.entity_id: item.ppr_score for item in result.entities}
        self.assertGreater(scores["e-alice"], scores["e-bob"])

        chunk_ids = {item.chunk.id for item in result.chunks}
        self.assertEqual(chunk_ids, {"chunk-alice", "chunk-bob"})
        chunk_scores = {item.chunk.id: item.score for item in result.chunks}
        self.assertGreater(chunk_scores["chunk-alice"], chunk_scores["chunk-bob"])

        self.assertIn("-----Sources-----", result.context)
        self.assertIn("-----Entities-----", result.context)

    def test_retrieve_returns_message_when_no_seed_entities_link(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Nowhere"]),
            embedder=FakeEmbedder({"Nowhere": [-1.0, -1.0, -1.0]}),
            min_seed_score=0.9,
        )

        result = retriever.retrieve("Unrelated question")

        self.assertIsNotNone(result.message)
        self.assertEqual(result.entities, [])
        self.assertEqual(result.chunks, [])

    def test_link_seed_entities_dedups_across_keywords_and_normalizes_weights(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Alice", "Bob"]),
            embedder=FakeEmbedder(
                {"Alice": [1.0, 0.0, 0.0], "Bob": [0.0, 1.0, 0.0]}
            ),
        )

        seeds = retriever._link_seed_entities("question")

        self.assertEqual({seed.entity_id for seed in seeds}, {"e-alice", "e-bob"})
        total_weight = sum(seed.seed_weight for seed in seeds)
        self.assertAlmostEqual(total_weight, 1.0)

    def test_seed_candidates_per_keyword_defaults_to_15_not_1(self):
        # Regression guard: defaulting to 1 meant only the single nearest
        # entity per keyword was ever considered (narrowed further by
        # Neo4jLightRagStorage._search_nodes pulling only top_k*3 raw
        # neighbours) - real runs showed this locking onto wrong entities
        # with no fallback.
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer([]),
            embedder=FakeEmbedder({}),
        )

        self.assertEqual(retriever.seed_candidates_per_keyword, 15)

    def test_multiple_seed_candidates_per_keyword_recovers_a_second_relevant_entity(
        self,
    ):
        # Bob is the closer match for this keyword's embedding, but Alice is
        # also above min_seed_score - with seed_candidates_per_keyword=1
        # only Bob would seed the PPR walk; with >1, both do.
        storage = self._build_storage()
        embedder = FakeEmbedder({"AliceOrBob": [0.6, 0.8, 0.0]})

        narrow = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["AliceOrBob"]),
            embedder=embedder,
            seed_candidates_per_keyword=1,
        )
        wide = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["AliceOrBob"]),
            embedder=embedder,
            seed_candidates_per_keyword=2,
        )

        narrow_seeds = {seed.entity_id for seed in narrow._link_seed_entities("q")}
        wide_seeds = {seed.entity_id for seed in wide._link_seed_entities("q")}

        self.assertEqual(narrow_seeds, {"e-bob"})
        self.assertEqual(wide_seeds, {"e-alice", "e-bob"})

    def test_seed_weight_is_driven_by_similarity_not_by_specificity(self):
        # "Common" is the exact match for the query but appears in 6 chunks
        # (specificity 1/6); "Rare" is a much weaker match appearing in 1
        # (specificity 1). The original (1/n)*specificity*similarity formula
        # ranked seeds essentially by specificity - specificity spans an order
        # of magnitude, similarity ~0.2 - so "Rare" outweighed the entity the
        # question was actually about.
        storage = InMemoryLightRagStorage()
        storage.upsert_entity(
            _entity(
                "e-common",
                "Common",
                [1.0, 0.0, 0.0],
                "chunk-common",
                [f"chunk-c{index}" for index in range(5)],
            )
        )
        storage.upsert_entity(_entity("e-rare", "Rare", [0.8, 0.6, 0.0], "chunk-rare"))
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Common"]),
            embedder=FakeEmbedder({"Common": [1.0, 0.0, 0.0]}),
        )

        seeds = {seed.entity_id: seed for seed in retriever._link_seed_entities("q")}

        self.assertEqual(set(seeds), {"e-common", "e-rare"})
        self.assertLess(seeds["e-common"].specificity, seeds["e-rare"].specificity)
        self.assertGreater(
            seeds["e-common"].seed_weight, seeds["e-rare"].seed_weight
        )

    def test_max_seed_entities_keeps_only_the_most_similar_candidates(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Anything"]),
            # Closest to Alice, then Bob, then Carol.
            embedder=FakeEmbedder({"Anything": [0.8, 0.5, 0.33]}),
            max_seed_entities=2,
        )

        seeds = retriever._link_seed_entities("q")

        self.assertEqual({seed.entity_id for seed in seeds}, {"e-alice", "e-bob"})
        self.assertAlmostEqual(sum(seed.seed_weight for seed in seeds), 1.0)

    def test_exact_name_match_seeds_an_entity_the_vector_search_misses(self):
        # The embedder places this keyword nowhere near the node that the
        # question names verbatim - vector-only seeding drops it entirely.
        storage = self._build_storage()
        storage.upsert_entity(
            _entity("e-bsg", "Big Stone Gap", [0.0, 0.0, 1.0], "chunk-bsg")
        )
        storage.chunks["chunk-bsg"] = _chunk("chunk-bsg")
        # Lands near Alice instead - a good-but-wrong cosine neighbour.
        embedder = FakeEmbedder({"Big Stone Gap": [0.9, 0.4359, 0.0]})

        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Big Stone Gap"]),
            embedder=embedder,
        )

        seeds = {seed.entity_id: seed for seed in retriever._link_seed_entities("q")}

        self.assertIn("e-bsg", seeds)
        self.assertEqual(seeds["e-bsg"].link_source, "name")
        self.assertAlmostEqual(seeds["e-bsg"].similarity, 1.0)
        # It matched by name, so it must outrank the merely-nearby entity.
        self.assertGreater(seeds["e-bsg"].seed_weight, seeds["e-alice"].seed_weight)

    def test_link_source_reports_when_a_seed_matched_both_ways(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )

        seeds = retriever._link_seed_entities("q")

        self.assertEqual(seeds[0].link_source, "vector+name")

    def test_chunk_scoring_looks_beyond_the_reported_top_k_entities(self):
        # PPR mass reaches Carol through the Alice-Bob-Carol chain, but the
        # response only reports 1 entity. Chunk scoring must still see Carol -
        # HippoRAG scores a passage by summing over all its entities, and
        # truncating that sum to the display top-k was dropping most of it.
        storage = self._build_storage()
        graph_reader = FakeGraphReader(
            [("e-alice", "e-bob", 1.0), ("e-bob", "e-carol", 1.0)]
        )
        common = dict(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )
        wide = HippoRagRetriever(**common, chunk_scoring_entity_limit=3)
        narrow = HippoRagRetriever(**common, chunk_scoring_entity_limit=1)

        wide_result = wide.retrieve("q", top_k_entities=1, top_k_chunks=5)
        narrow_result = narrow.retrieve("q", top_k_entities=1, top_k_chunks=5)

        self.assertEqual(len(wide_result.entities), 1)
        self.assertEqual(
            {item.chunk.id for item in wide_result.chunks},
            {"chunk-alice", "chunk-bob", "chunk-carol"},
        )
        # Only the single top-PPR entity contributes, so two thirds of the
        # passage evidence never gets scored at all.
        self.assertEqual(len(narrow_result.chunks), 1)

    def test_top_k_rerank_candidates_overrides_the_multiplier(self):
        storage = self._build_storage()
        graph_reader = FakeGraphReader(
            [("e-alice", "e-bob", 1.0), ("e-bob", "e-carol", 1.0)]
        )
        reranker = FakeReranker(order=["chunk-alice"])
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
            reranker=reranker,
            # Would hand the reranker 1 * 4 = 4 candidates by default.
            rerank_candidate_multiplier=4,
        )

        retriever.retrieve("q", top_k_chunks=1, top_k_rerank_candidates=2)

        _, candidate_ids, _ = reranker.calls[0]
        self.assertEqual(len(candidate_ids), 2)

    def test_rerank_candidates_default_to_the_multiplier(self):
        storage = self._build_storage()
        graph_reader = FakeGraphReader(
            [("e-alice", "e-bob", 1.0), ("e-bob", "e-carol", 1.0)]
        )
        reranker = FakeReranker(order=["chunk-alice"])
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
            reranker=reranker,
            rerank_candidate_multiplier=3,
        )

        retriever.retrieve("q", top_k_chunks=1)

        _, candidate_ids, _ = reranker.calls[0]
        self.assertEqual(len(candidate_ids), 3)

    def test_rerank_candidates_never_fall_below_top_k_chunks(self):
        # A value smaller than k should narrow the reranker's view, not
        # silently return fewer chunks than the caller asked for.
        storage = self._build_storage()
        graph_reader = FakeGraphReader(
            [("e-alice", "e-bob", 1.0), ("e-bob", "e-carol", 1.0)]
        )
        reranker = FakeReranker(
            order=["chunk-alice", "chunk-bob", "chunk-carol"]
        )
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
            reranker=reranker,
        )

        result = retriever.retrieve(
            "q", top_k_chunks=3, top_k_rerank_candidates=1
        )

        self.assertEqual(len(result.chunks), 3)

    def test_retrieve_rejects_invalid_top_k_rerank_candidates(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )

        with self.assertRaises(ValueError):
            retriever.retrieve("question", top_k_rerank_candidates=0)

    def test_retrieve_rejects_invalid_input(self):
        storage = self._build_storage()
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )

        with self.assertRaises(ValueError):
            retriever.retrieve("   ")
        with self.assertRaises(ValueError):
            retriever.retrieve("question", top_k_entities=0)
        with self.assertRaises(ValueError):
            retriever.retrieve("question", top_k_chunks=0)

    def test_constructor_validates_damping_factor_and_seed_candidates(self):
        storage = self._build_storage()
        with self.assertRaises(ValueError):
            HippoRagRetriever(
                storage=storage,
                graph_reader=FakeGraphReader([]),
                query_analyzer=FakeQueryAnalyzer([]),
                embedder=FakeEmbedder({}),
                damping_factor=1.5,
            )
        with self.assertRaises(ValueError):
            HippoRagRetriever(
                storage=storage,
                graph_reader=FakeGraphReader([]),
                query_analyzer=FakeQueryAnalyzer([]),
                embedder=FakeEmbedder({}),
                seed_candidates_per_keyword=0,
            )

    def test_constructor_validates_rerank_candidate_multiplier(self):
        storage = self._build_storage()
        with self.assertRaises(ValueError):
            HippoRagRetriever(
                storage=storage,
                graph_reader=FakeGraphReader([]),
                query_analyzer=FakeQueryAnalyzer([]),
                embedder=FakeEmbedder({}),
                rerank_candidate_multiplier=0,
            )

    def test_constructor_validates_seed_and_chunk_scoring_limits(self):
        storage = self._build_storage()
        common = dict(
            storage=storage,
            graph_reader=FakeGraphReader([]),
            query_analyzer=FakeQueryAnalyzer([]),
            embedder=FakeEmbedder({}),
        )
        with self.assertRaises(ValueError):
            HippoRagRetriever(**common, max_seed_entities=0)
        with self.assertRaises(ValueError):
            HippoRagRetriever(**common, seed_softmax_temperature=0.0)
        with self.assertRaises(ValueError):
            HippoRagRetriever(**common, chunk_scoring_entity_limit=0)

    def test_retrieve_reranks_chunk_candidates_with_configured_reranker(self):
        storage = self._build_storage()
        # Same connected graph as the PPR test above, so PPR alone would
        # rank chunk-alice first - the reranker flips that order to prove
        # its output, not the PPR order, decides the final selection.
        graph_reader = FakeGraphReader([("e-alice", "e-bob", 1.0)])
        reranker = FakeReranker(order=["chunk-bob", "chunk-alice"])
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
            reranker=reranker,
            rerank_candidate_multiplier=1,
        )

        result = retriever.retrieve(
            "Where does Alice work with Bob?", top_k_chunks=2
        )

        self.assertEqual(
            [item.chunk.id for item in result.chunks], ["chunk-bob", "chunk-alice"]
        )
        self.assertEqual(len(reranker.calls), 1)
        question, candidate_ids, top_k = reranker.calls[0]
        self.assertEqual(set(candidate_ids), {"chunk-alice", "chunk-bob"})
        self.assertEqual(top_k, 2)

    def test_retrieve_skips_reranker_when_enable_rerank_is_false(self):
        storage = self._build_storage()
        graph_reader = FakeGraphReader([("e-alice", "e-bob", 1.0)])
        reranker = FakeReranker(order=["chunk-bob", "chunk-alice"])
        retriever = HippoRagRetriever(
            storage=storage,
            graph_reader=graph_reader,
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
            reranker=reranker,
        )

        result = retriever.retrieve(
            "question", top_k_chunks=2, enable_rerank=False
        )

        self.assertEqual(reranker.calls, [])
        # Falls back to PPR order: Alice's own chunk ranks first.
        self.assertEqual(result.chunks[0].chunk.id, "chunk-alice")


class RecordingConnection:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.queries: list[str] = []

    def execute_query(self, query: str, params=None):
        self.queries.append(" ".join(query.split()))
        return self.rows

    def iter_query(self, query: str):
        return iter(self.execute_query(query))


class SequencedConnection:
    """Returns a fresh row set per call so cache hits are distinguishable."""

    def __init__(self, row_sets: list[list[dict]]) -> None:
        self.row_sets = row_sets
        self.call_count = 0

    def execute_query(self, query: str, params=None):
        rows = self.row_sets[min(self.call_count, len(self.row_sets) - 1)]
        self.call_count += 1
        return rows

    def iter_query(self, query: str):
        return iter(self.execute_query(query))


class Neo4jHippoRagGraphReaderTest(unittest.TestCase):
    def test_get_entity_relation_edges_maps_rows_to_tuples(self):
        connection = RecordingConnection(
            [
                {"source_id": "e-alice", "target_id": "e-bob", "weight": 2.0},
                {"source_id": "e-bob", "target_id": "e-carol", "weight": 1.0},
            ]
        )
        reader = Neo4jHippoRagGraphReader(connection)

        edges = reader.get_entity_relation_edges()

        self.assertEqual(
            edges,
            [("e-alice", "e-bob", 2.0), ("e-bob", "e-carol", 1.0)],
        )
        self.assertIn("MATCH (source:Entity)-[r:RELATED]->(target:Entity)", connection.queries[0])

    def test_chunk_source_query_reads_properties_once_without_traversal(self):
        connection = RecordingConnection([])
        Neo4jHippoRagGraphReader(connection).get_entity_chunk_sources()

        query = connection.queries[0]
        self.assertNotIn("referenced_in", query)
        self.assertNotIn("UNION", query)
        self.assertEqual(query.count("e.lightRagAllSourceChunkIds"), 1)

    def test_get_entity_chunk_sources_maps_rows_and_drops_empty_entities(self):
        connection = RecordingConnection(
            [
                {"id": "e-alice", "source_chunk_ids": ["chunk-1", "chunk-2"]},
                {"id": "e-bob", "source_chunk_ids": ["chunk-2"]},
                # An entity with no source chunks can never support a chunk -
                # keeping it would only grow the cached map.
                {"element_id": "db-orphan", "id": "e-orphan", "source_chunk_ids": []},
            ]
        )
        reader = Neo4jHippoRagGraphReader(connection)

        sources = reader.get_entity_chunk_sources()

        self.assertEqual(
            sources, {"e-alice": ["chunk-1", "chunk-2"], "e-bob": ["chunk-2"]}
        )

    def test_get_entity_chunk_sources_is_cached_independently_of_the_edges(self):
        connection = SequencedConnection(
            [
                [{"source_id": "e-alice", "target_id": "e-bob", "weight": 1.0}],
                [{"id": "e-alice", "source_chunk_ids": ["chunk-1"]}],
                [{"id": "e-should-never-be-read", "source_chunk_ids": ["x"]}],
            ]
        )
        reader = Neo4jHippoRagGraphReader(connection)

        reader.get_entity_relation_edges()
        first = reader.get_entity_chunk_sources()
        second = reader.get_entity_chunk_sources()

        self.assertEqual(first, {"e-alice": ["chunk-1"]})
        self.assertEqual(second, first)
        self.assertEqual(connection.call_count, 2)

    def test_invalidate_clears_the_chunk_source_cache_too(self):
        connection = SequencedConnection(
            [
                [{"id": "e-alice", "source_chunk_ids": ["chunk-1"]}],
                [{"id": "e-alice", "source_chunk_ids": ["chunk-1", "chunk-2"]}],
            ]
        )
        reader = Neo4jHippoRagGraphReader(connection)

        reader.get_entity_chunk_sources()
        reader.invalidate()

        self.assertEqual(
            reader.get_entity_chunk_sources(),
            {"e-alice": ["chunk-1", "chunk-2"]},
        )


class HippoRagContextRelationsTest(unittest.TestCase):
    """Der Faktenblock im gerenderten Kontext.

    Bis 2026-09-03 rendete `_render_context` nur Chunks und nackte
    Entitaetsnamen, waehrend LightRAG denselben Benchmark-Prompt mit
    beschriebenen Relationen fuellt - der Systemvergleich mass damit
    Retrieval *und* Promptzusammensetzung in einer Zahl."""

    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for entity_id, name, vector, chunk in (
            ("e-alice", "Alice", [1.0, 0.0, 0.0], "chunk-alice"),
            ("e-bob", "Bob", [0.0, 1.0, 0.0], "chunk-bob"),
        ):
            entity = _entity(entity_id, name, vector, chunk)
            storage.upsert_entity(
                entity.model_copy(update={"description": f"{name} beschrieben"})
            )
            storage.chunks[chunk] = _chunk(chunk)
        storage.upsert_relation(
            LightRagRelation(
                id="r-ab",
                source_entity_id="e-alice",
                target_entity_id="e-bob",
                source_name="Alice",
                target_name="Bob",
                description="Alice arbeitet mit Bob",
                keywords=["zusammenarbeit"],
            )
        )
        return storage

    def _retriever(self, storage, **overrides) -> HippoRagRetriever:
        defaults = dict(
            storage=storage,
            graph_reader=FakeGraphReader([("e-alice", "e-bob", 1.0)]),
            query_analyzer=FakeQueryAnalyzer(["Alice"]),
            embedder=FakeEmbedder({"Alice": [1.0, 0.0, 0.0]}),
        )
        defaults.update(overrides)
        return HippoRagRetriever(**defaults)

    def test_expanded_is_the_default_and_fills_a_relationship_block(self):
        result = self._retriever(self._storage()).retrieve("Alice und Bob?")

        self.assertEqual(
            [item.relation_id for item in result.relations], ["r-ab"]
        )
        self.assertIn("-----Relationships-----", result.context)
        self.assertIn("Alice arbeitet mit Bob", result.context)
        self.assertIn("zusammenarbeit", result.context)

    def test_none_restores_the_previous_context(self):
        result = self._retriever(
            self._storage(), context_relations="none"
        ).retrieve("Alice und Bob?")

        self.assertEqual(result.relations, [])
        self.assertNotIn("-----Relationships-----", result.context)
        # Auch ohne Entitaetsbeschreibungen - sonst waere die Kontrollzelle
        # keine exakte Reproduktion des Kontexts vor 2026-09-03.
        self.assertNotIn("beschrieben", result.context)
        self.assertIn("-----Entities-----", result.context)
        self.assertTrue(all(item.description for item in result.entities))

    def test_the_request_can_switch_the_block_off(self):
        # Ablation ueber die Konfiguration des Laufs, ohne den Core neu zu
        # starten - dieselbe Konvention wie top_k_rerank_candidates.
        result = self._retriever(self._storage()).retrieve(
            "Alice und Bob?", context_relations="none"
        )

        self.assertEqual(result.relations, [])

    def test_a_zero_limit_switches_the_block_off(self):
        result = self._retriever(
            self._storage(), context_relation_limit=0
        ).retrieve("Alice und Bob?")

        self.assertEqual(result.relations, [])

    def test_entity_descriptions_are_rendered(self):
        result = self._retriever(self._storage()).retrieve("Alice und Bob?")

        self.assertIn("Alice beschrieben", result.context)
        self.assertTrue(all(item.description for item in result.entities))

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(self._storage(), context_relations="everything")

    def test_sources_stay_ahead_of_the_facts(self):
        result = self._retriever(self._storage()).retrieve("Alice und Bob?")

        self.assertLess(
            result.context.index("-----Sources-----"),
            result.context.index("-----Relationships-----"),
        )


if __name__ == "__main__":
    unittest.main()
