import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import Main
from HippoRag2Retriever import MachContextHippoRag2Retriever
from LightRagRetriever import MachContextLightRagRetriever
from MachReranker import PromptMachReranker
from PureNativeRetriever import MachContextPureHippoRag2Retriever, MachContextPureLightRagRetriever
from UnifiedHippoRag2Retriever import MachContextUnifiedHippoRag2Retriever
from UnifiedLightRagRetriever import MachContextParallelUnifiedLightRagRetriever, MachContextUnifiedLightRagRetriever
from VectorRetriever import MachContextVectorRetriever


class GraphRerankConfigurationTests(unittest.TestCase):
    def test_each_mach_adapter_passes_both_rerank_settings(self):
        adapters = (
            MachContextHippoRag2Retriever, MachContextLightRagRetriever,
            MachContextPureHippoRag2Retriever, MachContextPureLightRagRetriever,
            MachContextUnifiedHippoRag2Retriever, MachContextUnifiedLightRagRetriever,
            MachContextParallelUnifiedLightRagRetriever,
        )
        for adapter in adapters:
            for enabled in (True, False):
                with self.subTest(adapter=adapter.__name__, enabled=enabled), \
                     patch(f"{adapter.__module__}.requests.post") as post:
                    post.return_value.json.return_value = {"context": "evidence", "table_chunks": []}
                    retriever = adapter(enable_rerank=enabled)
                    self.assertEqual(retriever.retrieve("question", 3), "evidence")
                    self.assertIs(post.call_args.kwargs["json"]["enable_rerank"], enabled)


class VectorRerankConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.collection = Mock()
        self.collection.query.return_value = {
            "documents": [["first", "second", "third"]],
            "metadatas": [[{"source_path": "a"}, {"source_path": "b"}, {"source_path": "c"}]],
            "distances": [[0.1, 0.2, 0.3]],
        }
        self.client = Mock()
        self.client.get_collection.return_value = self.collection

    def test_enabled_reranking_requests_more_candidates_and_changes_order(self):
        reranker = Mock(max_candidates=20)
        reranker.rerank.side_effect = lambda question, chunks, top_k: [chunks[1], chunks[0]][:top_k]
        retriever = MachContextVectorRetriever("localhost", 7000, "mach", enable_rerank=True,
                                               reranker=reranker, chroma_client=self.client)
        retriever.embed_question = Mock(return_value=[0.1])
        self.assertEqual(retriever.retrieve("question", 2), "second\n\nfirst")
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 8)
        reranker.rerank.assert_called_once()
        self.assertEqual(reranker.rerank.call_args.args[0], "question")

    def test_disabled_reranking_keeps_vector_order_and_k_candidates(self):
        retriever = MachContextVectorRetriever("localhost", 7000, "mach", chroma_client=self.client)
        retriever.embed_question = Mock(return_value=[0.1])
        self.assertEqual(retriever.retrieve("question", 2), "first\n\nsecond")
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 2)
        self.assertIsNone(retriever.reranker)

    def test_prompt_matches_core_format_and_respects_scores(self):
        client = Mock()
        client.complete.return_value = json.dumps({"results": [
            {"index": 0, "score": 0.2}, {"index": 1, "score": 0.9},
        ]})
        reranker = PromptMachReranker(client=client)
        chunks = [Mock(text="first", source_path="a"), Mock(text="second", source_path="b")]
        self.assertEqual(reranker.rerank("question", chunks, 1), [chunks[1]])
        messages = client.complete.call_args.args[0]
        self.assertIn("Rank retrieved evidence chunks", messages[0]["content"])
        self.assertEqual(json.loads(messages[1]["content"])["candidates"][0],
                         {"index": 0, "document": "a", "text": "first"})
        self.assertEqual(client.complete.call_args.kwargs["max_tokens"], 1024)


class BenchmarkOutputTests(unittest.TestCase):
    def test_main_uses_core_reranker_settings_for_vector_run(self):
        with patch("Main.MachContextVectorRetriever") as vector, \
             patch("Main.validate_retriever_endpoints"), \
             patch("Main.BasicAnswerGenerator"), \
             patch("Main.OntologyIrCotAnswerGenerator"), \
             patch("Main.run_benchmark", return_value={"summary": {}}), \
             patch("builtins.print"):
            self.assertEqual(Main.main(), 0)
        settings = vector.call_args.kwargs
        self.assertEqual((settings["chromahost"], settings["chroma_port"], settings["collection"]),
                         (Main.CHROMA_HOST, Main.CHROMA_PORT, Main.COLLECTION_NAME))
        self.assertTrue(settings["enable_rerank"])
        self.assertEqual(settings["candidate_multiplier"], 4)
        reranker = settings["reranker"]
        self.assertIsInstance(reranker, PromptMachReranker)
        self.assertEqual((reranker.client.model, reranker.max_candidates,
                          reranker.max_characters_per_chunk, reranker.max_output_tokens),
                         ("chat-fast", 20, 1600, 1024))

    def test_result_records_reranking_and_names_the_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / "questions.jsonl"
            corpus = root / "corpus.jsonl"
            questions.write_text(json.dumps({
                "id": "q1", "question": "Question?", "answer": "answer", "gold_passage_ids": ["p1"],
            }) + "\n", encoding="utf-8")
            corpus.write_text(json.dumps({"passage_id": "p1", "text": "Evidence"}) + "\n", encoding="utf-8")
            retriever = Mock(spec=["enable_rerank", "top_k_table_chunks", "retrieve"])
            retriever.enable_rerank = False
            retriever.top_k_table_chunks = 0
            retriever.retrieve.return_value = "Evidence"
            adapter = Mock()
            adapter.get_Answer.return_value = "answer"
            with patch("Main.judge_answer", return_value=("yes", "yes")):
                output = Main.run_benchmark(
                    questions_path=questions, corpus_path=corpus, output_dir=root / "results",
                    top_k=2, question_limit=1, retriever=retriever, adapter=adapter, max_workers=1,
                )
            self.assertFalse(output["enable_rerank"])
            self.assertEqual(len(list((root / "results").glob("*no_rerank*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
