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
)
from pathRagRetrieval.graph_cache import clear_path_graph
from pathRagRetrieval.retrieval import PathRagRetriever
from test_support import InMemoryLightRagStorage


class FakeGraphReader:
    def __init__(self, edges, chunk_sources) -> None:
        self.edges = edges
        self.chunk_sources = chunk_sources

    def get_entity_relation_edges(self):
        return list(self.edges)

    def get_entity_chunk_sources(self):
        return dict(self.chunk_sources)

    def get_entity_chunk_sources_for(self, entity_ids):
        return {key: self.chunk_sources[key] for key in entity_ids if key in self.chunk_sources}


class FakeAnalyzer:
    def __init__(self, keywords: list[str]) -> None:
        self.keywords = keywords

    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(low_level_keywords=list(self.keywords))


class FakeEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [self.vector for _ in queries]


class FakeReranker:
    def __init__(self, order: list[str]) -> None:
        self.calls: list[tuple[str, list[str], int]] = []
        self.order = order

    def rerank(self, question, chunks, top_k):
        self.calls.append((question, [c.chunk.id for c in chunks], top_k))
        by_id = {c.chunk.id: c for c in chunks}
        return [by_id[i] for i in self.order if i in by_id][:top_k]


def _entity(name: str, chunk_id: str, embedding: list[float]) -> LightRagEntity:
    return LightRagEntity(
        id=f"e-{name}", name=name, description="",
        source_chunk_ids=[chunk_id], embedding=embedding,
    )


def _chunk(chunk_id: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id, document_id=f"doc-{chunk_id}", document_name=f"Doc {chunk_id}",
        position=0, text=f"text of {chunk_id}", embedding=[0.0, 0.0, 1.0],
    )


def _relation(source: str, target: str, keywords: list[str]) -> LightRagRelation:
    return LightRagRelation(
        id=f"r-{source}-{target}",
        source_entity_id=f"e-{source}", target_entity_id=f"e-{target}",
        source_name=source, target_name=target,
        description=f"{source} relates to {target}", keywords=keywords,
    )


class PathRagRetrieverTest(unittest.TestCase):
    def setUp(self):
        # The adjacency is cached process-wide; each test builds its own.
        clear_path_graph()

    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        # Only Alice and Carol are close to the query vector, so the path
        # between them has to be found through Bob, who is not linked.
        storage.upsert_entity(_entity("Alice", "chunk-alice", [1.0, 0.0, 0.0]))
        storage.upsert_entity(_entity("Bob", "chunk-bob", [0.0, 0.0, 1.0]))
        storage.upsert_entity(_entity("Carol", "chunk-carol", [1.0, 0.0, 0.0]))
        for chunk_id in ("chunk-alice", "chunk-bob", "chunk-carol"):
            storage.chunks[chunk_id] = _chunk(chunk_id)
        storage.upsert_relation(_relation("Alice", "Bob", ["mentoring"]))
        storage.upsert_relation(_relation("Bob", "Carol", ["funding"]))
        return storage

    def _retriever(self, storage, **overrides) -> PathRagRetriever:
        defaults = dict(
            storage=storage,
            graph_reader=FakeGraphReader(
                [("e-Alice", "e-Bob", 1.0), ("e-Bob", "e-Carol", 1.0)],
                {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"],
                 "e-Carol": ["chunk-carol"]},
            ),
            query_analyzer=FakeAnalyzer(["Alice", "Carol"]),
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        )
        defaults.update(overrides)
        return PathRagRetriever(**defaults)

    def test_finds_the_two_hop_path_through_an_unlinked_node(self):
        storage = self._storage()

        result = self._retriever(storage).retrieve("Who funds whom?")

        self.assertEqual(len(result.paths), 1)
        self.assertEqual(result.paths[0].names, ["Alice", "Bob", "Carol"])
        self.assertEqual(result.paths[0].hops, 2)

    def test_path_carries_the_relation_text_of_every_hop(self):
        # Without this it is a list of entity names, not path-based prompting.
        storage = self._storage()

        result = self._retriever(storage).retrieve("q")

        self.assertEqual(
            result.paths[0].edge_descriptions, ["mentoring", "funding"]
        )
        self.assertIn("-[mentoring]->", result.context)

    def test_most_reliable_path_is_rendered_last(self):
        # The paper's "golden memory region" - ascending order in the prompt.
        storage = self._storage()
        storage.upsert_entity(_entity("Dave", "chunk-dave", [1.0, 0.0, 0.0]))
        storage.chunks["chunk-dave"] = _chunk("chunk-dave")
        storage.upsert_relation(_relation("Alice", "Dave", ["direct"]))
        retriever = self._retriever(
            storage,
            query_analyzer=FakeAnalyzer(["Alice", "Carol", "Dave"]),
            graph_reader=FakeGraphReader(
                [("e-Alice", "e-Bob", 1.0), ("e-Bob", "e-Carol", 1.0),
                 ("e-Alice", "e-Dave", 1.0)],
                {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"],
                 "e-Carol": ["chunk-carol"], "e-Dave": ["chunk-dave"]},
            ),
        )

        result = retriever.retrieve("q")
        rendered = result.context.split("-----Relational Paths-----")[1]
        lines = [line for line in rendered.strip().splitlines() if line]

        self.assertGreater(len(lines), 1)
        best = max(result.paths, key=lambda path: path.reliability)
        self.assertIn(best.names[0], lines[-1])
        self.assertIn(best.names[-1], lines[-1])

    def test_pruning_lowers_reliability_instead_of_removing_the_path(self):
        # As in the reference: an edge below the threshold stops propagating,
        # so later hops stay unweighted and the top-K cut does the discarding.
        storage = self._storage()

        loose = self._retriever(storage).retrieve("q").paths[0]
        clear_path_graph()
        strict = self._retriever(
            storage, pruning_threshold=10.0
        ).retrieve("q").paths[0]

        self.assertLess(strict.reliability, loose.reliability)

    def test_disconnected_nodes_leave_no_path(self):
        storage = self._storage()
        retriever = self._retriever(
            storage,
            graph_reader=FakeGraphReader(
                [], {"e-Alice": ["chunk-alice"], "e-Carol": ["chunk-carol"]}
            ),
        )

        result = retriever.retrieve("q")

        self.assertEqual(result.paths, [])
        self.assertEqual(
            result.message, "No relational path between the linked nodes"
        )

    def test_chunks_fall_back_to_linked_nodes_without_any_path(self):
        # A single-passage question must not return an empty result.
        storage = self._storage()
        retriever = self._retriever(
            storage,
            graph_reader=FakeGraphReader(
                [], {"e-Alice": ["chunk-alice"], "e-Carol": ["chunk-carol"]}
            ),
        )

        result = retriever.retrieve("q")

        self.assertTrue(result.chunks)
        self.assertIn(
            "chunk-alice", [item.chunk.id for item in result.chunks]
        )

    def test_chunks_of_every_entity_on_a_path_are_scored(self):
        # Bob is not linked, but he is on the path - his passage counts.
        storage = self._storage()

        result = self._retriever(storage).retrieve("q")

        self.assertEqual(
            {item.chunk.id for item in result.chunks},
            {"chunk-alice", "chunk-bob", "chunk-carol"},
        )

    def test_max_hops_bounds_the_walk(self):
        storage = self._storage()

        result = self._retriever(storage, max_hops=1).retrieve("q")

        self.assertEqual(result.paths, [])

    def test_reranker_decides_the_final_order(self):
        storage = self._storage()
        reranker = FakeReranker(["chunk-carol", "chunk-alice"])

        result = self._retriever(storage, reranker=reranker).retrieve(
            "q", top_k_chunks=2
        )

        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            ["chunk-carol", "chunk-alice"],
        )
        self.assertEqual(len(reranker.calls), 1)

    def test_disabled_reranker_keeps_reliability_order(self):
        storage = self._storage()
        reranker = FakeReranker(["chunk-carol"])

        result = self._retriever(storage, reranker=reranker).retrieve(
            "q", enable_rerank=False, top_k_chunks=2
        )

        self.assertEqual(reranker.calls, [])
        self.assertEqual(len(result.chunks), 2)

    def test_unlinkable_question_returns_a_reason_instead_of_raising(self):
        storage = InMemoryLightRagStorage()

        result = self._retriever(storage).retrieve("q")

        self.assertEqual(result.paths, [])
        self.assertEqual(
            result.message, "No query keywords could be linked to the graph"
        )

    def test_reverse_of_a_path_is_not_counted_twice(self):
        storage = self._storage()

        result = self._retriever(storage).retrieve("q")

        keys = {tuple(path.entity_ids) for path in result.paths}
        self.assertEqual(len(keys), len(result.paths))
        self.assertEqual(len(result.paths), 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(self._storage()).retrieve("   ")

    def test_invalid_decay_rate_is_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(self._storage(), decay_rate=0.0)


if __name__ == "__main__":
    unittest.main()
