from __future__ import annotations

import unittest
from unittest.mock import patch

from answer_generator import VECTOR_PROMPT_TEMPERATURE, generateAnswerHybrid
from graphRagObjects import HybridKgRetrieval, TextChunk, Usage


class _Retriever:
    def retrieve(self, question, topKDocuments):
        return HybridKgRetrieval(
            text=question,
            textchunks=[
                TextChunk(document="A", text="First paragraph."),
                TextChunk(document="B", text="Second paragraph."),
            ][:topKDocuments],
            context="Entities:\nHidden graph entity\nRelations:\nHidden relation",
            prior={"anchors": [{"entity_id": "entity-1"}], "steps": []},
            answer_type={"gate_admitted": True},
        )


class HybridPromptModeTests(unittest.TestCase):
    @staticmethod
    def _usage():
        return Usage(
            prompt_tokens=10,
            completion_tokens=1,
            total_tokens=11,
        )

    def test_vector_mode_matches_vector_benchmark_prompt_and_omits_graph(self):
        expected = """You are an expert assistant. Answer the question below using only the provided documents as context.
        Your answer must be extremely concise: 1-5 words, usually just the entity name or a 'yes'/'no'.
        Do not use full sentences.

        Context Documents:
        Document [1]: First paragraph.
Document [2]: Second paragraph.


        Question: Question?

        Answer (1-5 words):
    """

        with patch(
            "answer_generator.call_llm",
            return_value=("answer", self._usage()),
        ) as call_llm:
            result = generateAnswerHybrid(
                question="Question?",
                retriever=_Retriever(),
                model="model",
                k=2,
                use_vector_prompt=True,
            )

        prompt = call_llm.call_args.args[0]
        self.assertEqual(prompt, expected)
        self.assertNotIn("Hidden graph entity", prompt)
        self.assertNotIn("Hidden relation", prompt)
        self.assertEqual(
            call_llm.call_args.kwargs,
            {"model": "model", "temperature": VECTOR_PROMPT_TEMPERATURE},
        )
        self.assertEqual(result.fetchedTitles, ["A", "B"])
        self.assertEqual(result.prior["anchors"][0]["entity_id"], "entity-1")
        self.assertTrue(result.answer_type["gate_admitted"])

    def test_default_mode_keeps_backend_graph_context(self):
        with patch(
            "answer_generator.call_llm",
            return_value=("answer", self._usage()),
        ) as call_llm:
            generateAnswerHybrid(
                question="Question?",
                retriever=_Retriever(),
                model="model",
                k=2,
            )

        prompt = call_llm.call_args.args[0]
        self.assertIn("using only the provided context", prompt)
        self.assertIn("Hidden graph entity", prompt)
        self.assertIn("Hidden relation", prompt)
        self.assertEqual(call_llm.call_args.kwargs, {"model": "model"})


if __name__ == "__main__":
    unittest.main()
