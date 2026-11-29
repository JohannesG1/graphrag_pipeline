import io
import json
import unittest
from unittest.mock import Mock, patch

import requests

from answer_generator import generateAnswerHybrid
from benchmark_retrieval_load import quantile, retrieve, run_cell
from graphRagObjects import Usage
from KgEval import HybridRunner
from pathRagBenchmark.PathRagRetriever import PathRagRetriever
from qasaBenchmark.QasaRetriever import QasaRetriever


class RetrievalTimeoutImprovementsTest(unittest.TestCase):
    def test_pathrag_does_not_repeat_timed_out_requests(self):
        for error in (requests.ReadTimeout("timeout"), requests.HTTPError(response=Mock(status_code=504))):
            client = Mock()
            client.post.side_effect = error
            retriever = PathRagRetriever(http_client=client, sleep_fn=Mock())
            with self.assertRaises(type(error)):
                retriever.retrieve("q")
            self.assertEqual(client.post.call_count, 1)
            retriever.sleep_fn.assert_not_called()

    def test_adapter_budget_is_below_client_timeout(self):
        for constructor in (PathRagRetriever, QasaRetriever):
            client = Mock()
            client.post.return_value.json.return_value = {"chunks": []}
            constructor(http_client=client, timeout_seconds=20).retrieve("q")
            self.assertEqual(client.post.call_args.kwargs["json"]["timeout_seconds"], 18)

    def test_diagnostics_reach_serialized_evaluation(self):
        execution = {"request_id": "r", "phase_seconds": {"database": 2}, "timeout_seconds": 150}
        diagnostics = {"steps": [{"step": 1, "sources_loaded": 1, "sources_reused": 0}]}
        client = Mock()
        client.post.return_value.json.return_value = {"chunks": [], "execution": execution, "diagnostics": diagnostics}
        retriever = QasaRetriever(http_client=client)
        with patch("answer_generator.call_llm", return_value=("yes", Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2))):
            generated = generateAnswerHybrid("q", retriever, "model", k=5)
        with patch("KgEval.generateAnswerHybrid", return_value=generated), patch("KgEval.llm_as_judge", return_value="yes"):
            result = HybridRunner(retriever).run({"question": "q", "answer": "yes", "type": "bridge", "supporting_facts": {"title": ["A"]}}, "model", 0, 5)
        self.assertEqual(json.loads(result.model_dump_json())["retrieval_diagnostics"], {"execution": execution, "qasa": diagnostics})

    def test_load_probe_retains_timeout_diagnostics_without_retry(self):
        client = Mock()
        client.post.return_value.status_code = 504
        client.post.return_value.ok = False
        detail = {"detail": {"execution": {"request_id": "r", "active_phase_seconds": {"database": 10}}}}
        client.post.return_value.json.return_value = detail
        result = retrieve("http://localhost", "qasa", {"question": "q"}, {"timeout_seconds": 10}, client)
        self.assertEqual(result["error"], detail)
        self.assertFalse(result["ok"])
        client.post.assert_called_once()

    def test_load_cell_counts_failures_in_latency_statistics(self):
        def request(_url, _backend, row, _payload):
            return {"ok": row["ok"], "elapsed_seconds": row["seconds"], "status": 200 if row["ok"] else 504}
        with patch("benchmark_retrieval_load.retrieve", side_effect=request):
            for workers in (1, 2, 4, 8):
                output = io.StringIO()
                summary = run_cell("http://localhost", "qasa", [{"ok": True, "seconds": 1}, {"ok": False, "seconds": 10}], {}, workers, output)
                self.assertEqual(summary["successful"], 1)
                self.assertEqual(summary["timeouts"], 1)
                self.assertEqual(summary["all_requests_p50_seconds"], 5.5)
                self.assertEqual(len(output.getvalue().splitlines()), 3)
        self.assertIsNone(quantile([], 0.95))
