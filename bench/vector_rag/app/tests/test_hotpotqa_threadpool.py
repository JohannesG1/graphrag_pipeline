import errno
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch


def _load_bench_module():
    modules = {
        "datasets": {"load_dataset": lambda *args, **kwargs: None},
        "retriever": {"VectorRetriever": object},
        "evaluator": {
            "compute_scores": lambda *args: None,
            "llm_as_judge": lambda *args: None,
            "semantic_answer_similarity": lambda *args: None,
        },
        "answer_generator": {
            "generate_answer": lambda *args, **kwargs: None,
            "TimeUsage": object,
            "generateAnswerIrCOT": lambda *args, **kwargs: None,
        },
    }
    previous = {name: sys.modules.get(name) for name in modules}
    try:
        for name, attributes in modules.items():
            module = types.ModuleType(name)
            for attribute, value in attributes.items():
                setattr(module, attribute, value)
            sys.modules[name] = module

        path = Path(__file__).resolve().parents[1] / "run_hotpotqa.py"
        spec = importlib.util.spec_from_file_location("hotpotqa_threadpool_subject", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


bench = _load_bench_module()


class _Retriever:
    enable_reranker = False
    candidate_pool_size = 2
    k = 2
    reranker_model = None
    reranker_max_candidates = None


def _result(index):
    return {
        "question_index": index,
        "level": "hard",
        "type": "bridge",
        "question": f"question {index}",
        "ground_truth": "answer",
        "num_retrieved_docs": 2,
        "evidence": [],
        "supportingFactsTitles": [],
        "recall_at_k": 1.0,
        "duration_seconds": 1.0,
        "duration_retrieval": 0.5,
        "duration_generator": 0.5,
        "llm_answer": "answer",
        "llm_judge_opinion": "yes",
        "semantic_similarity": 1.0,
        "metrics": {"em": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0},
    }


class ThreadPoolTests(unittest.TestCase):
    def test_atomic_checkpoint_retries_windows_invalid_argument(self):
        payload = {"detailed_results": [_result(0)]}

        with tempfile.TemporaryDirectory() as output_dir:
            output_path = os.path.join(output_dir, "results.json")
            real_replace = bench.os.replace
            replace_calls = 0

            def replace_with_transient_error(source, destination):
                nonlocal replace_calls
                replace_calls += 1
                if replace_calls == 1:
                    raise OSError(errno.EINVAL, "Invalid argument", destination)
                real_replace(source, destination)

            with patch.object(bench.os, "replace", new=replace_with_transient_error):
                with patch.object(bench, "_retry_file_delay"):
                    bench._write_json_atomic(output_path, payload)

            with open(output_path, "r", encoding="utf-8") as handle:
                stored_payload = json.load(handle)

        self.assertEqual(replace_calls, 2)
        self.assertEqual(stored_payload, payload)

    def test_questions_run_concurrently_and_results_are_sorted(self):
        lock = threading.Lock()
        first_workers_started = threading.Barrier(2)
        active = 0
        peak = 0

        def run_question(index, row, retriever, model, ir_cot, question_count):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if index < 2:
                    first_workers_started.wait(timeout=2)
                time.sleep(0.03 if index == 0 else 0.005)
                return _result(index)
            finally:
                with lock:
                    active -= 1

        dataset = [{"question": f"question {index}"} for index in range(3)]
        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(bench, "_run_question", new=run_question):
                bench.run_hotpotqa_evaluation(
                    _Retriever(),
                    x=3,
                    LLM_MODEL="model",
                    k=2,
                    dataset=dataset,
                    output_dir=output_dir,
                    max_workers=2,
                )

            output_path = os.path.join(
                output_dir,
                "results_vector_rag_baseline_no_rerank_QuestionNum3_"
                "EvidenceNum_2_model_model.json",
            )
            with open(output_path, "r", encoding="utf-8") as handle:
                output = json.load(handle)

        self.assertEqual(peak, 2)
        self.assertEqual(
            [item["question_index"] for item in output["detailed_results"]],
            [0, 1, 2],
        )


if __name__ == "__main__":
    unittest.main()
