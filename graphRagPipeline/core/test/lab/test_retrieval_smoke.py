from __future__ import annotations

import time
import unittest

from lab.factories import build_hippo_rag_2, open_snapshot
from lab.synthetic import build_synthetic_snapshot, embed_question


DIMENSIONS = 64


class SyntheticQueryEmbedder:
    """Fragevektoren in derselben Geometrie wie der synthetische Korpus.

    Ersetzt keinen echten Embedder - er macht nur den Durchstich ohne
    Netzwerk moeglich. Echte Fragevektoren kommen mit dem Replay-Cache in
    Stufe 3 dazu.
    """

    def __init__(self, topic_by_question: dict[str, str]) -> None:
        self._topics = dict(topic_by_question)
        self.calls: list[list[str]] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.append(list(queries))
        return [
            embed_question(query, self._topics.get(query, "astronomie"), DIMENSIONS)
            for query in queries
        ]


class HippoRag2SmokeTest(unittest.TestCase):
    """HippoRAG 2 ohne Tripelfilter und ohne Reranker: null LLM-Aufrufe.

    Das ist die Zelle, in der die offenen Seeding-Sweeps gemessen werden
    sollen. Der Test beweist, dass sie ohne Neo4j, ohne HTTP und ohne Modell
    durchlaeuft.
    """

    @classmethod
    def setUpClass(cls):
        cls.snapshot, cls.questions = build_synthetic_snapshot(
            dimensions=DIMENSIONS
        )
        cls.backend = open_snapshot(cls.snapshot)
        cls.embedder = SyntheticQueryEmbedder(
            {
                cls.questions[0].question: "astronomie",
                cls.questions[1].question: "astronomie",
                cls.questions[2].question: "musik",
                cls.questions[3].question: "geografie",
                cls.questions[4].question: "geografie",
                cls.questions[5].question: "biologie",
            }
        )

    def test_retrieval_returns_ranked_chunks_without_llm(self):
        retriever = build_hippo_rag_2(self.backend, self.embedder)
        result = retriever.retrieve(
            question=self.questions[0].question,
            top_k_chunks=3,
            enable_rerank=False,
            enable_triple_filter=False,
        )
        self.assertGreater(len(result.chunks), 0)
        self.assertLessEqual(len(result.chunks), 3)
        scores = [item.score for item in result.chunks]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_every_question_retrieves_something(self):
        retriever = build_hippo_rag_2(self.backend, self.embedder)
        for question in self.questions:
            with self.subTest(question=question.question):
                result = retriever.retrieve(
                    question=question.question,
                    top_k_chunks=5,
                    enable_rerank=False,
                    enable_triple_filter=False,
                )
                self.assertGreater(len(result.chunks), 0)

    def test_seeding_knobs_change_the_ranking(self):
        """Wenn die Stellschraube nichts bewegt, misst der Sweep nichts.

        Der Prüfstand existiert, um genau diese Parameter zu variieren -
        also muss belegt sein, dass sie im Snapshot-Pfad ankommen und nicht
        von einem Default ueberschrieben werden.
        """
        question = self.questions[1].question
        graph_heavy = build_hippo_rag_2(
            self.backend, self.embedder, passage_node_weight=0.001
        )
        passage_heavy = build_hippo_rag_2(
            self.backend, self.embedder, passage_node_weight=25.0
        )
        arguments = dict(
            question=question, top_k_chunks=5,
            enable_rerank=False, enable_triple_filter=False,
        )
        graph_scores = [
            item.score for item in graph_heavy.retrieve(**arguments).chunks
        ]
        passage_scores = [
            item.score for item in passage_heavy.retrieve(**arguments).chunks
        ]
        self.assertNotEqual(graph_scores, passage_scores)

    def test_relation_edge_weight_mode_is_reachable(self):
        constant = build_hippo_rag_2(
            self.backend, self.embedder, relation_edge_weight_mode="constant"
        )
        result = constant.retrieve(
            question=self.questions[2].question, top_k_chunks=3,
            enable_rerank=False, enable_triple_filter=False,
        )
        self.assertGreater(len(result.chunks), 0)

    def test_retrieval_is_fast_enough_to_sweep(self):
        """Grobe Schranke, kein Benchmark - sie faengt eine Rueckkehr zur
        Python-Schleife in der Vektorsuche."""
        retriever = build_hippo_rag_2(self.backend, self.embedder)
        started = time.perf_counter()
        for question in self.questions:
            retriever.retrieve(
                question=question.question, top_k_chunks=5,
                enable_rerank=False, enable_triple_filter=False,
            )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0)

    def test_repeated_runs_are_identical(self):
        retriever = build_hippo_rag_2(self.backend, self.embedder)
        arguments = dict(
            question=self.questions[3].question, top_k_chunks=5,
            enable_rerank=False, enable_triple_filter=False,
        )
        first = [item.chunk.id for item in retriever.retrieve(**arguments).chunks]
        second = [item.chunk.id for item in retriever.retrieve(**arguments).chunks]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
