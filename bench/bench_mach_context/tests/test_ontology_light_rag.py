import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import Main
from OntologyLightRagRetriever import (
    MachContextAnswerTypeLightRagRetriever,
    MachContextEvidenceFusionLightRagRetriever,
    MachContextPriorLightRagRetriever,
    MachContextTypedLightRagRetriever,
)


VARIANTS = (
    (MachContextTypedLightRagRetriever, "/meinERP/typed/lightRag/retrieve", {"enable_typed_query": True}),
    (MachContextAnswerTypeLightRagRetriever, "/meinERP/answerType/lightRag/retrieve", {"answer_type": {"enabled": True}}),
    (MachContextPriorLightRagRetriever, "/meinERP/prior/lightRag/retrieve", {"enable_prior": True}),
    (MachContextEvidenceFusionLightRagRetriever, "/meinERP/evidenceFusion/lightRag/retrieve", {"enable_ontology_channel": True}),
)


class OntologyLightRagAdapterTests(unittest.TestCase):
    def test_requests_enable_only_their_component_with_both_reranking_settings(self):
        for adapter, endpoint, switches in VARIANTS:
            for rerank in (True, False):
                with self.subTest(adapter=adapter.__name__, rerank=rerank), \
                     patch("OntologyLightRagRetriever.requests.post") as post:
                    post.return_value.json.return_value = {
                        "context": "Text und Tabellenzeile", "chunks": [{}, {}], "table_chunks": [],
                        "tables": [{"source": "Zusaetzliche Tabellenzeilen"}],
                    }
                    retriever = adapter(base_url="http://core/", timeout_seconds=120, enable_rerank=rerank)
                    self.assertEqual(retriever.retrieve("Frage", 2), "Text und Tabellenzeile")
                    self.assertEqual(post.call_args.args[0], f"http://core{endpoint}")
                    self.assertEqual(post.call_args.kwargs["timeout"], 150)
                    self.assertEqual(post.call_args.kwargs["json"], {
                        "question": "Frage", "mode": "mix", "top_k_chunks": 2, "top_k_table_chunks": 0,
                        "timeout_seconds": 120, "enable_rerank": rerank, **switches,
                    })
                    post.return_value.raise_for_status.assert_called_once()

    def test_preflight_requires_the_exact_post_route(self):
        for adapter, endpoint, _ in VARIANTS:
            with self.subTest(adapter=adapter.__name__), patch("OntologyLightRagRetriever.requests.get") as get:
                get.return_value.json.return_value = {"paths": {endpoint: {"post": {}}}}
                adapter().validate_endpoint()
                for paths in ({"/meinERP/unified/lightRag/retrieve": {"post": {}}}, {endpoint: {"get": {}}}):
                    get.return_value.json.return_value = {"paths": paths}
                    with self.assertRaisesRegex(RuntimeError, "Core mit dem aktuellen Code neu starten"):
                        adapter().validate_endpoint()

    def test_offline_preflight_stops_before_scheduling_questions(self):
        for adapter, _, _ in VARIANTS:
            with self.subTest(adapter=adapter.__name__), \
                 patch("OntologyLightRagRetriever.requests.get", side_effect=requests.ConnectionError("offline")), \
                 patch("Main.load_questions") as load, patch("Main.ThreadPoolExecutor") as pool:
                with self.assertRaisesRegex(RuntimeError, "nicht pruefbar"):
                    Main.run_benchmark(
                        questions_path=Path("questions.jsonl"), corpus_path=Path("corpus.jsonl"),
                        output_dir=Path("results"), top_k=2, question_limit=1, retriever=adapter(), adapter=Mock(),
                    )
                load.assert_not_called()
                pool.assert_not_called()

    def test_extra_table_channel_or_excess_chunks_are_rejected(self):
        for adapter, _, _ in VARIANTS:
            for extra in ({"table_chunks": [{}]}, {"chunks": [{}, {}]},
                          {"context": "-----ERP Table Rows-----\nextra"}):
                with self.subTest(adapter=adapter.__name__, extra=extra), \
                     patch("OntologyLightRagRetriever.requests.post") as post:
                    post.return_value.json.return_value = {"context": "Beleg", "chunks": [], **extra}
                    with self.assertRaises(RuntimeError):
                        adapter().retrieve("Frage", 1)

    def test_result_files_distinguish_all_methods_and_reranking_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions, corpus = root / "questions.jsonl", root / "corpus.jsonl"
            questions.write_text(json.dumps({
                "id": "q", "question": "Feld?", "answer": "Email", "gold_passage_ids": ["p"],
            }) + "\n", encoding="utf-8")
            corpus.write_text(json.dumps({"passage_id": "p", "text": "Feld: Email"}) + "\n", encoding="utf-8")
            generator = Mock(get_Answer=Mock(return_value="Email"))
            expected = {}
            for adapter, endpoint, switches in VARIANTS:
                expected[adapter.__name__] = (endpoint, {
                    "enable_typed_query": False, "enable_prior": False,
                    "enable_ontology_channel": False, "answer_type": {"enabled": False}, **switches,
                })
                for rerank in (True, False):
                    with patch("OntologyLightRagRetriever.requests.get") as get, \
                         patch("OntologyLightRagRetriever.requests.post") as post, \
                         patch("Main.judge_answer", return_value=("yes", "yes")), patch("builtins.print"):
                        get.return_value.json.return_value = {"paths": {endpoint: {"post": {}}}}
                        post.return_value.json.return_value = {"context": "Feld: Email", "chunks": [{}]}
                        Main.run_benchmark(
                            questions_path=questions, corpus_path=corpus, output_dir=root / "results",
                            top_k=2, question_limit=1, retriever=adapter(enable_rerank=rerank),
                            adapter=generator, max_workers=1,
                        )
            files = list((root / "results").glob("results_*.json"))
            self.assertEqual(len(files), 8)
            for path in files:
                result = json.loads(path.read_text(encoding="utf-8"))
                endpoint, switches = expected[result["retriever"]]
                config = result["retriever_config"]
                self.assertEqual(config, {"endpoint_path": endpoint, "mode": "mix", "timeout_seconds": 240, **switches})
                self.assertEqual(result["top_k_table_chunks"], 0)
                self.assertIn("reranked" if result["enable_rerank"] else "no_rerank", path.name)

    def test_runner_includes_all_four_variants_without_reranking_for_each_k(self):
        with patch("Main.validate_retriever_endpoints"), patch("Main.BasicAnswerGenerator"), \
             patch("Main.OntologyIrCotAnswerGenerator"), patch("Main.run_benchmark") as run, patch("builtins.print"):
            self.assertEqual(Main.main(), 0)
        for adapter, _, _ in VARIANTS:
            runs = [call.kwargs for call in run.call_args_list if isinstance(call.kwargs["retriever"], adapter)]
            self.assertEqual([call["top_k"] for call in runs], [2, 3, 5, 10])
            self.assertTrue(all(not call["retriever"].enable_rerank for call in runs))


if __name__ == "__main__":
    unittest.main()
