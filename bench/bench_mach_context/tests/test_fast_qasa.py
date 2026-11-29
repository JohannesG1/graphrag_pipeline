import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import Main
from FastQasaRetriever import MachContextFastQasaRetriever


class FastQasaAdapterTests(unittest.TestCase):
    def test_adapter_uses_fast_mach_route_and_preserves_mixed_context(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch("FastQasaRetriever.requests.post") as post:
                post.return_value.json.return_value = {
                    "context": "Absatz\nFeld: Email", "chunks": [{"id": "text"}, {"id": "table"}],
                    "table_chunks": [], "tables": [{"source": "Zusaetzliche Tabellenzeilen"}],
                }
                retriever = MachContextFastQasaRetriever(base_url="http://core/", enable_rerank=enabled)
                self.assertEqual(retriever.retrieve("Welches Feld?", 2), "Absatz\nFeld: Email")
                post.assert_called_once_with(
                    "http://core/meinERP/qasa/fast/retrieve",
                    json={"question": "Welches Feld?", "top_k_chunks": 2, "top_k_table_chunks": 0,
                          "max_frontier_nodes": 25, "timeout_seconds": 150, "enable_rerank": enabled},
                    timeout=180,
                )
                post.return_value.raise_for_status.assert_called_once()

    def test_invalid_mixed_chunk_contract_is_rejected(self):
        for extra in (
            {"table_chunks": [{"chunk": "extra"}]},
            {"context": "-----ERP Table Rows-----\nextra"},
            {"chunks": [{"id": "text"}, {"id": "table"}]},
        ):
            with self.subTest(extra=extra), patch("FastQasaRetriever.requests.post") as post:
                post.return_value.json.return_value = {"context": "Beleg", "chunks": [], **extra}
                with self.assertRaises(RuntimeError):
                    MachContextFastQasaRetriever().retrieve("Feld?", 1)

    def test_preflight_accepts_only_the_mach_fast_post_route(self):
        retriever = MachContextFastQasaRetriever()
        with patch("FastQasaRetriever.requests.get") as get, patch("FastQasaRetriever.requests.post") as post:
            get.return_value.json.return_value = {"paths": {retriever.endpoint_path: {"post": {}}}}
            retriever.validate_endpoint()
            post.assert_not_called()
            for paths in ({"/qasa/retrieve": {"post": {}}}, {retriever.endpoint_path: {"get": {}}}):
                get.return_value.json.return_value = {"paths": paths}
                with self.assertRaisesRegex(RuntimeError, "Core mit dem aktuellen Code neu starten"):
                    retriever.validate_endpoint()

    def test_preflight_reports_unavailable_core(self):
        with patch("FastQasaRetriever.requests.get", side_effect=requests.ConnectionError("offline")):
            with self.assertRaisesRegex(RuntimeError, "nicht pruefbar"):
                MachContextFastQasaRetriever().validate_endpoint()

    def test_missing_endpoint_aborts_benchmark_before_questions_and_models(self):
        with patch("FastQasaRetriever.requests.get") as get, \
             patch("Main.load_questions") as load, patch("Main.ThreadPoolExecutor") as executor:
            get.return_value.json.return_value = {"paths": {}}
            with self.assertRaisesRegex(RuntimeError, "fehlt im laufenden Core"):
                Main.run_benchmark(
                    questions_path=Path("questions.jsonl"), corpus_path=Path("corpus.jsonl"),
                    output_dir=Path("results"), top_k=2, question_limit=1,
                    retriever=MachContextFastQasaRetriever(), adapter=Mock(),
                )
        load.assert_not_called()
        executor.assert_not_called()

    def test_runner_includes_fast_qasa_for_each_k(self):
        with patch("Main.MachContextVectorRetriever"), \
             patch("Main.validate_retriever_endpoints"), patch("Main.BasicAnswerGenerator"), \
             patch("Main.OntologyIrCotAnswerGenerator"), patch("Main.run_benchmark") as run, \
             patch("builtins.print"):
            self.assertEqual(Main.main(), 0)
        qasa_runs = [call.kwargs for call in run.call_args_list
                     if isinstance(call.kwargs["retriever"], MachContextFastQasaRetriever)]
        self.assertEqual(
            [(call["retriever"].enable_rerank, call["top_k"]) for call in qasa_runs],
            [(enabled, k) for enabled in (True, False) for k in (2, 3, 5, 10)],
        )

    def test_benchmark_saves_frontier_limit_and_shared_chunk_budget(self):
        retriever = MachContextFastQasaRetriever(max_frontier_nodes=12, enable_rerank=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions, corpus = root / "questions.jsonl", root / "corpus.jsonl"
            questions.write_text(json.dumps({
                "id": "q", "question": "Feld?", "answer": "Email", "gold_passage_ids": ["p"],
            }) + "\n", encoding="utf-8")
            corpus.write_text(json.dumps({"passage_id": "p", "text": "Feld: Email"}) + "\n", encoding="utf-8")
            adapter = Mock()
            adapter.get_Answer.return_value = "Email"
            with patch("FastQasaRetriever.requests.get") as get, \
                 patch("FastQasaRetriever.requests.post") as post, \
                 patch("Main.judge_answer", return_value=("yes", "yes")), patch("builtins.print"):
                get.return_value.json.return_value = {"paths": {retriever.endpoint_path: {"post": {}}}}
                post.return_value.json.return_value = {"context": "Feld: Email", "chunks": [{}]}
                Main.run_benchmark(
                    questions_path=questions, corpus_path=corpus, output_dir=root / "results",
                    top_k=2, question_limit=1, retriever=retriever, adapter=adapter, max_workers=1,
                )
            saved, = (root / "results").glob("*MachContextFastQasaRetriever*no_rerank*.json")
            output = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual(output["max_frontier_nodes"], 12)
        self.assertEqual(output["top_k_table_chunks"], 0)
        self.assertEqual(output["top_k"], 2)
        self.assertFalse(output["enable_rerank"])
        self.assertEqual(output["results"][0]["retrieved_context"], "Feld: Email")


if __name__ == "__main__":
    unittest.main()
