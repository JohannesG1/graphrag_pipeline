import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import Main
from UnifiedLightRagRetriever import (
    MachContextParallelUnifiedLightRagRetriever,
    MachContextUnifiedLightRagRetriever,
)


class UnifiedLightRagTests(unittest.TestCase):
    def test_preflight_accepts_mach_post_without_retrieval(self):
        retriever = MachContextUnifiedLightRagRetriever(base_url="http://core/")
        with patch("UnifiedLightRagRetriever.requests.get") as get, \
             patch("UnifiedLightRagRetriever.requests.post") as post:
            get.return_value.json.return_value = {"paths": {retriever.endpoint_path: {"post": {}}}}
            retriever.validate_endpoint()
        get.assert_called_once_with("http://core/openapi.json", timeout=10)
        post.assert_not_called()

    def test_preflight_rejects_generic_route_and_wrong_method(self):
        retriever = MachContextUnifiedLightRagRetriever()
        for paths in (
            {"/indexingTyped/unified/lightRag/retrieve": {"post": {}}},
            {retriever.endpoint_path: {"get": {}}},
        ):
            with self.subTest(paths=paths), patch("UnifiedLightRagRetriever.requests.get") as get:
                get.return_value.json.return_value = {"paths": paths}
                with self.assertRaisesRegex(RuntimeError, "Core mit dem aktuellen Code neu starten"):
                    retriever.validate_endpoint()

    def test_preflight_reports_unreachable_core_and_invalid_openapi(self):
        retriever = MachContextUnifiedLightRagRetriever()
        with patch("UnifiedLightRagRetriever.requests.get", side_effect=requests.ConnectionError("offline")):
            with self.assertRaisesRegex(RuntimeError, "nicht pruefbar"):
                retriever.validate_endpoint()
        with patch("UnifiedLightRagRetriever.requests.get") as get:
            get.return_value.json.side_effect = ValueError("invalid JSON")
            with self.assertRaisesRegex(RuntimeError, "nicht pruefbar"):
                retriever.validate_endpoint()

    def test_adapter_preserves_context_and_mach_request(self):
        retriever = MachContextUnifiedLightRagRetriever(base_url="http://core/", timeout_seconds=120)
        with patch("UnifiedLightRagRetriever.requests.post") as post:
            post.return_value.json.return_value = {"context": "MACH-Belege"}
            self.assertEqual(retriever.retrieve("Welches Feld?", 3), "MACH-Belege")
        post.assert_called_once_with(
            "http://core/meinERP/unified/lightRag/retrieve",
            json={"question": "Welches Feld?", "top_k_chunks": 3,
                  "top_k_table_chunks": 0, "timeout_seconds": 120, "enable_rerank": True},
            timeout=150,
        )
        post.return_value.raise_for_status.assert_called_once()

    def test_missing_endpoint_aborts_cell_before_loading_questions(self):
        retriever = MachContextUnifiedLightRagRetriever()
        adapter = Mock()
        with patch("UnifiedLightRagRetriever.requests.get") as get, \
             patch("Main.load_questions") as load, \
             patch("Main.ThreadPoolExecutor") as executor:
            get.return_value.json.return_value = {"paths": {}}
            with self.assertRaisesRegex(RuntimeError, "fehlt im laufenden Core"):
                Main.run_benchmark(
                    questions_path=Path("questions.jsonl"), corpus_path=Path("corpus.jsonl"),
                    output_dir=Path("results"), top_k=2, question_limit=1200,
                    retriever=retriever, adapter=adapter,
                )
        load.assert_not_called()
        executor.assert_not_called()
        adapter.get_Answer.assert_not_called()

    def test_missing_endpoint_aborts_sweep_before_other_retrievers(self):
        with patch("Main.MachContextVectorRetriever", return_value=MachContextParallelUnifiedLightRagRetriever()), \
             patch("UnifiedLightRagRetriever.requests.get") as get, \
             patch("Main.BasicAnswerGenerator") as adapter, \
             patch("Main.run_benchmark") as run, patch("builtins.print"):
            get.return_value.json.return_value = {"paths": {}}
            self.assertEqual(Main.main(), 1)
        run.assert_not_called()
        adapter.assert_not_called()

    def test_parallel_adapter_posts_same_request_to_parallel_route(self):
        retriever = MachContextParallelUnifiedLightRagRetriever(base_url="http://core/", timeout_seconds=120)
        with patch("UnifiedLightRagRetriever.requests.post") as post:
            post.return_value.json.return_value = {"context": "MACH-Belege"}
            self.assertEqual(retriever.retrieve("Welches Feld?", 3), "MACH-Belege")
        post.assert_called_once_with(
            "http://core/meinERP/unified/lightRag/parallel/retrieve",
            json={"question": "Welches Feld?", "top_k_chunks": 3,
                  "top_k_table_chunks": 0, "timeout_seconds": 120, "enable_rerank": True},
            timeout=150,
        )

    def test_parallel_preflight_rejects_core_with_only_sequential_route(self):
        retriever = MachContextParallelUnifiedLightRagRetriever()
        with patch("UnifiedLightRagRetriever.requests.get") as get:
            get.return_value.json.return_value = {
                "paths": {"/meinERP/unified/lightRag/retrieve": {"post": {}}},
            }
            with self.assertRaisesRegex(RuntimeError, "fehlt im laufenden Core"):
                retriever.validate_endpoint()

    def test_retrievers_without_preflight_remain_supported(self):
        Main.validate_retriever_endpoints([Main.MachContextPureLightRagRetriever()])


if __name__ == "__main__":
    unittest.main()
