import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pathRagBenchmark.PathRagRetriever import PathRagRetriever
import run_hotpotqa
import run_2wiki


class Dataset(list):
    def select(self, indices):
        return Dataset(self[i] for i in indices)


class PathPreparationTest(unittest.TestCase):
    def test_adapter_posts_once_then_polls_until_ready(self):
        client = Mock()
        client.post.return_value.json.return_value = {"status": "loading"}
        ready = {"status": "ready", "nodes": 3, "elapsed_seconds": 2}
        client.get.return_value.json.return_value = ready
        sleep = Mock()
        retriever = PathRagRetriever(http_client=client, sleep_fn=sleep)
        self.assertEqual(retriever.prepare(), ready)
        client.post.assert_called_once()
        self.assertTrue(client.post.call_args.args[0].endswith("/pathRag/prepare"))
        self.assertTrue(client.get.call_args.args[0].endswith("/pathRag/ready"))
        sleep.assert_called_once()

    def test_failed_preparation_is_not_polled_or_retried(self):
        client = Mock()
        client.post.return_value.json.return_value = {"status": "failed", "error": "database unavailable"}
        with self.assertRaisesRegex(RuntimeError, "database unavailable"):
            PathRagRetriever(http_client=client).prepare()
        client.post.assert_called_once()
        client.get.assert_not_called()

    def test_both_runners_prepare_before_questions_and_record_sidecar(self):
        for module, function in ((run_hotpotqa, run_hotpotqa.run_hotpotqa_evaluation), (run_2wiki, run_2wiki.run_evaluation)):
            events = []
            def prepare():
                events.append("prepare")
                return {"status": "ready", "nodes": 3}
            def run(**kwargs):
                events.append("question")
                return "result"
            runner = SimpleNamespace(retriever=SimpleNamespace(prepare=prepare), run=run)
            with tempfile.TemporaryDirectory() as directory, patch.object(module, "BenchmarkResult") as benchmark:
                benchmark.from_results.return_value.averages = SimpleNamespace(retrievalRecall=1, em=1, llm_judge_accuracy=1)
                path = Path(directory) / "results.json"
                function(runner, "model", 1, Dataset([{"question": "q"}]), path, 2, max_workers=1)
                self.assertEqual(events, ["prepare", "question"])
                self.assertEqual(json.loads(Path(f"{path}.preparation.json").read_text()), {"status": "ready", "nodes": 3})

    def test_both_runners_do_not_launch_questions_after_preparation_error(self):
        for function in (run_hotpotqa.run_hotpotqa_evaluation, run_2wiki.run_evaluation):
            runner = SimpleNamespace(retriever=SimpleNamespace(prepare=Mock(side_effect=RuntimeError("not ready"))), run=Mock())
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                function(runner, "model", 1, Dataset([{"question": "q"}]), "unused.json", 2)
            runner.run.assert_not_called()
