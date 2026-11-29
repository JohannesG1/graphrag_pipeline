import json
import unittest
from dataclasses import dataclass

from reranker import PromptDocumentReranker


@dataclass
class _Document:
    title: str
    text: str


class _FakeChatClient:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    def complete(self, messages, *, temperature=0.0, max_tokens=None):
        self.calls.append((messages, temperature, max_tokens))
        return self.response


class PromptDocumentRerankerTests(unittest.TestCase):
    def test_uses_light_rag_prompt_and_ranks_by_returned_score(self):
        client = _FakeChatClient(
            json.dumps(
                {
                    "results": [
                        {"index": 0, "score": 0.1},
                        {"index": 1, "score": 0.9},
                        {"index": 2, "score": 0.4},
                    ]
                }
            )
        )
        reranker = PromptDocumentReranker(client=client)
        documents = [
            _Document("A", "first"),
            _Document("B", "second"),
            _Document("C", "third"),
        ]

        result = reranker.rerank("multi-hop question", documents, top_k=2)

        self.assertEqual([document.title for document in result], ["B", "C"])
        messages, temperature, max_tokens = client.calls[0]
        self.assertEqual(temperature, 0.0)
        self.assertEqual(max_tokens, 1024)
        self.assertIn("Reward complementary evidence", messages[0]["content"])
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["question"], "multi-hop question")
        self.assertEqual(len(payload["candidates"]), 3)

    def test_sends_at_most_twenty_candidates_like_light_rag(self):
        results = [
            {"index": index, "score": float(index) / 20}
            for index in range(20)
        ]
        client = _FakeChatClient(json.dumps({"results": results}))
        reranker = PromptDocumentReranker(client=client)
        documents = [
            _Document(str(index), f"text {index}")
            for index in range(25)
        ]

        result = reranker.rerank("question", documents, top_k=5)

        payload = json.loads(client.calls[0][0][1]["content"])
        self.assertEqual(len(payload["candidates"]), 20)
        self.assertEqual(
            [document.title for document in result],
            ["19", "18", "17", "16", "15"],
        )

    def test_falls_back_to_vector_order_when_reranking_fails(self):
        client = _FakeChatClient("not-json")
        reranker = PromptDocumentReranker(client=client)
        documents = [
            _Document("A", "first"),
            _Document("B", "second"),
            _Document("C", "third"),
        ]

        result = reranker.rerank("question", documents, top_k=2)

        self.assertEqual([document.title for document in result], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
