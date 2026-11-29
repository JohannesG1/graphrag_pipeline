import unittest

from config import QUERY_INSTRUCTION_TASK
from retriever import VectorRetriever, format_query


class _FakeCollection:
    def __init__(self):
        self.requested_candidates = []

    def query(self, *, query_embeddings, n_results):
        self.requested_candidates.append(n_results)
        return {
            "documents": [[f"text {index}" for index in range(n_results)]],
            "metadatas": [[
                {"title": f"document {index}"}
                for index in range(n_results)
            ]],
        }


class _FakeChromaClient:
    def __init__(self):
        self.collection = _FakeCollection()

    def get_collection(self, name):
        return self.collection


class _FakeReranker:
    max_candidates = 20

    def __init__(self):
        self.calls = []

    def rerank(self, question, documents, top_k):
        self.calls.append((question, len(documents), top_k))
        return list(reversed(documents))[:top_k]


class VectorRetrieverTests(unittest.TestCase):
    def test_reranking_retrieves_four_times_k_then_returns_k(self):
        chroma = _FakeChromaClient()
        reranker = _FakeReranker()
        retriever = VectorRetriever(
            k=5,
            enable_reranker=True,
            chroma_client=chroma,
            embedder=lambda _query: [0.1, 0.2],
            reranker=reranker,
        )

        result = retriever.retrieve("question")

        self.assertEqual(chroma.collection.requested_candidates, [20])
        self.assertEqual(reranker.calls, [("question", 20, 5)])
        self.assertEqual(len(result), 5)
        self.assertEqual(result[0].title, "document 19")
        self.assertEqual(retriever.candidate_pool_size, 20)
        self.assertEqual(retriever.reranker_max_candidates, 20)

    def test_disabled_reranking_retrieves_and_returns_only_k(self):
        chroma = _FakeChromaClient()
        retriever = VectorRetriever(
            k=5,
            enable_reranker=False,
            chroma_client=chroma,
            embedder=lambda _query: [0.1, 0.2],
        )

        result = retriever.retrieve("question")

        self.assertEqual(chroma.collection.requested_candidates, [5])
        self.assertEqual(len(result), 5)
        self.assertEqual(result[0].title, "document 0")
        self.assertEqual(retriever.candidate_pool_size, 5)
        self.assertIsNone(retriever.reranker_max_candidates)


class QueryInstructionTests(unittest.TestCase):
    def test_embedder_receives_the_instruction_wrapped_question(self):
        # Qwen3-Embedding wants the instruction on the query side only; the
        # corpus is embedded bare. Getting this backwards is what the seeder
        # used to do.
        chroma = _FakeChromaClient()
        seen = []

        def _embedder(text):
            seen.append(text)
            return [0.1, 0.2]

        VectorRetriever(
            k=2,
            enable_reranker=False,
            chroma_client=chroma,
            embedder=_embedder,
        ).retrieve("Who directed Big Stone Gap?")

        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0].startswith(f"Instruct: {QUERY_INSTRUCTION_TASK}"))
        self.assertTrue(seen[0].endswith("\nQuery: Who directed Big Stone Gap?"))

    def test_reranker_still_sees_the_raw_question(self):
        chroma = _FakeChromaClient()
        reranker = _FakeReranker()

        VectorRetriever(
            k=2,
            enable_reranker=True,
            chroma_client=chroma,
            embedder=lambda _query: [0.1, 0.2],
            reranker=reranker,
        ).retrieve("Who directed Big Stone Gap?")

        self.assertEqual(reranker.calls[0][0], "Who directed Big Stone Gap?")

    def test_format_query_shape(self):
        self.assertEqual(
            format_query("q"), f"Instruct: {QUERY_INSTRUCTION_TASK}\nQuery: q"
        )


if __name__ == "__main__":
    unittest.main()
