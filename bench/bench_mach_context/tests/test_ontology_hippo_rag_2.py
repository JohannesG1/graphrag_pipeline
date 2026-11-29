import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import Main
from OntologyHippoRag2Retriever import (
    MachContextPriorHippoRag2Retriever,
    MachContextSignatureWeightHippoRag2Retriever,
    MachContextTypedHippoRag2Retriever,
    MachContextTypedAnswerTypeHippoRag2Retriever,
)


ADAPTERS = (
    MachContextPriorHippoRag2Retriever,
    MachContextSignatureWeightHippoRag2Retriever,
    MachContextTypedHippoRag2Retriever,
    MachContextTypedAnswerTypeHippoRag2Retriever,
)


class OntologyHippoRag2AdapterTests(unittest.TestCase):
    def test_each_adapter_passes_its_method_and_both_reranking_settings(self):
        for adapter in ADAPTERS:
            for enabled in (True, False):
                with self.subTest(adapter=adapter.__name__, enabled=enabled), \
                     patch("OntologyHippoRag2Retriever.requests.post") as post:
                    post.return_value.json.return_value = {
                        "context": "Tabelle und Absatz", "chunks": [{}, {}], "table_chunks": [],
                        "tables": [{"source": "Weitere Zeilen"}],
                    }
                    retriever = adapter(base_url="http://core/", timeout_seconds=120, enable_rerank=enabled)
                    self.assertEqual(retriever.retrieve("Welche Tabelle?", 2), "Tabelle und Absatz")
                    request = post.call_args.kwargs["json"]
                    self.assertEqual(post.call_args.args[0], f"http://core{retriever.endpoint_path}")
                    self.assertEqual(post.call_args.kwargs["timeout"], 150)
                    self.assertEqual(request["timeout_seconds"], 120)
                    self.assertEqual(request["top_k_chunks"], 2)
                    self.assertEqual(request["top_k_table_chunks"], 0)
                    self.assertEqual(request["enable_rerank"], enabled)
                    if adapter is MachContextPriorHippoRag2Retriever:
                        self.assertEqual(retriever.endpoint_path, "/meinERP/prior/hippoRag2/retrieve")
                        self.assertFalse(request["enable_typed_query"])
                        self.assertEqual(request["prior_restart_weight"], 0.1)
                        self.assertNotIn("signature_weights", request)
                        self.assertNotIn("answer_type", request)
                    elif adapter is MachContextSignatureWeightHippoRag2Retriever:
                        self.assertFalse(request["enable_typed_query"])
                        self.assertEqual(request["signature_weights"], {"mode": "signature"})
                        self.assertNotIn("answer_type", request)
                    else:
                        self.assertTrue(request["enable_typed_query"])
                        if adapter is MachContextTypedAnswerTypeHippoRag2Retriever:
                            self.assertEqual(request["answer_type"], {"enabled": True})
                        else:
                            self.assertNotIn("answer_type", request)
                            self.assertEqual(retriever.endpoint_path, "/meinERP/typed/hippoRag2/retrieve")
                        self.assertNotIn("signature_weights", request)
                    if adapter is not MachContextPriorHippoRag2Retriever:
                        self.assertNotIn("prior_restart_weight", request)
                    post.return_value.raise_for_status.assert_called_once()

    def test_preflight_requires_each_exact_post_route(self):
        for adapter in ADAPTERS:
            retriever = adapter()
            with self.subTest(adapter=adapter.__name__), patch("OntologyHippoRag2Retriever.requests.get") as get:
                get.return_value.json.return_value = {"paths": {retriever.endpoint_path: {"post": {}}}}
                retriever.validate_endpoint()
                for paths in ({"/meinERP/unified/hippoRag2/retrieve": {"post": {}}},
                              {retriever.endpoint_path: {"get": {}}}):
                    get.return_value.json.return_value = {"paths": paths}
                    with self.assertRaisesRegex(RuntimeError, "Core mit dem aktuellen Code neu starten"):
                        retriever.validate_endpoint()

    def test_unavailable_core_is_reported_before_any_benchmark_question(self):
        for adapter in ADAPTERS:
            with self.subTest(adapter=adapter.__name__), \
                 patch("OntologyHippoRag2Retriever.requests.get", side_effect=requests.ConnectionError("offline")), \
                 patch("Main.load_questions") as load, patch("Main.ThreadPoolExecutor") as pool:
                with self.assertRaisesRegex(RuntimeError, "nicht pruefbar"):
                    Main.run_benchmark(
                        questions_path=Path("questions.jsonl"), corpus_path=Path("corpus.jsonl"),
                        output_dir=Path("results"), top_k=2, question_limit=1, retriever=adapter(), adapter=Mock(),
                    )
                load.assert_not_called()
                pool.assert_not_called()

    def test_separate_table_channel_and_excess_chunks_are_rejected(self):
        for adapter in ADAPTERS:
            for extra in ({"table_chunks": [{}]}, {"chunks": [{}, {}]},
                          {"context": "-----ERP Table Rows-----\nextra"}):
                with self.subTest(adapter=adapter.__name__, extra=extra), \
                     patch("OntologyHippoRag2Retriever.requests.post") as post:
                    post.return_value.json.return_value = {"context": "Beleg", "chunks": [], **extra}
                    with self.assertRaises(RuntimeError):
                        adapter().retrieve("Frage", 1)

    def test_result_files_capture_method_and_reranking_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions, corpus = root / "questions.jsonl", root / "corpus.jsonl"
            questions.write_text(json.dumps({
                "id": "q", "question": "Feld?", "answer": "Email", "gold_passage_ids": ["p"],
            }) + "\n", encoding="utf-8")
            corpus.write_text(json.dumps({"passage_id": "p", "text": "Feld: Email"}) + "\n", encoding="utf-8")
            generator = Mock()
            generator.get_Answer.return_value = "Email"
            for adapter in ADAPTERS:
                for enabled in (True, False):
                    retriever = adapter(enable_rerank=enabled)
                    with patch("OntologyHippoRag2Retriever.requests.get") as get, \
                         patch("OntologyHippoRag2Retriever.requests.post") as post, \
                         patch("Main.judge_answer", return_value=("yes", "yes")), patch("builtins.print"):
                        get.return_value.json.return_value = {"paths": {retriever.endpoint_path: {"post": {}}}}
                        post.return_value.json.return_value = {"context": "Feld: Email", "chunks": [{}]}
                        Main.run_benchmark(
                            questions_path=questions, corpus_path=corpus, output_dir=root / "results",
                            top_k=2, question_limit=1, retriever=retriever, adapter=generator, max_workers=1,
                        )
            files = list((root / "results").glob("results_*.json"))
            self.assertEqual(len(files), 8)
            for path in files:
                output = json.loads(path.read_text(encoding="utf-8"))
                expected_prior = output["retriever"] == "MachContextPriorHippoRag2Retriever"
                self.assertEqual(output["retriever_config"]["enable_prior"], expected_prior)
                if expected_prior:
                    self.assertEqual(output["retriever_config"]["prior_restart_weight"], 0.1)
                self.assertEqual(output["top_k_table_chunks"], 0)
                expected_typed = output["retriever"] in {
                    "MachContextTypedHippoRag2Retriever", "MachContextTypedAnswerTypeHippoRag2Retriever",
                }
                self.assertEqual(output["retriever_config"]["enable_typed_query"], expected_typed)
                self.assertIn("reranked" if output["enable_rerank"] else "no_rerank", path.name)

    def test_runner_includes_all_four_variants_for_each_k(self):
        with patch("Main.validate_retriever_endpoints"), patch("Main.BasicAnswerGenerator"), \
             patch("Main.OntologyIrCotAnswerGenerator"), patch("Main.run_benchmark") as run, \
             patch("builtins.print"):
            self.assertEqual(Main.main(), 0)
        for adapter in ADAPTERS:
            runs = [call.kwargs for call in run.call_args_list if isinstance(call.kwargs["retriever"], adapter)]
            self.assertEqual([call["top_k"] for call in runs], [2, 3, 5, 10])
            self.assertTrue(all(not call["retriever"].enable_rerank for call in runs))

    def test_prior_weight_is_validated_and_persisted_for_ablation(self):
        for weight in (-0.1, 1.1, float("nan")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                MachContextPriorHippoRag2Retriever(prior_restart_weight=weight)
        for weight in (0, 0.25, 1):
            with self.subTest(weight=weight), patch("OntologyHippoRag2Retriever.requests.post") as post:
                post.return_value.json.return_value = {"context": "Beleg", "chunks": [{}]}
                retriever = MachContextPriorHippoRag2Retriever(prior_restart_weight=weight)
                retriever.retrieve("Frage", 1)
                self.assertEqual(post.call_args.kwargs["json"]["prior_restart_weight"], weight)
                self.assertEqual(retriever.retriever_config["prior_restart_weight"], weight)
                self.assertEqual(retriever.retriever_config["enable_prior"], weight > 0)


if __name__ == "__main__":
    unittest.main()
