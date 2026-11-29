from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_hotpotqa
from graphRagObjects import BenchmarkResult, EvaluationResult


def _result(index: int) -> EvaluationResult:
    return EvaluationResult(
        retrievalRecall=1.0, duration=1.0, duration_retrieval=1.0,
        duration_generator=0.0, em=1.0, f1=1.0, recall=1.0, precision=1.0,
        prompt_tokens=1.0, completion_tokens=1.0, total_tokens=2.0,
        question_index=index, type="comparison", question="q", ground_truth="a",
    )


class AtomicWriteTests(unittest.TestCase):
    def test_no_temp_files_are_left_behind(self):
        benchmark = BenchmarkResult.from_results([_result(0)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results_x.json"
            benchmark.write_json(file_path=path)

            self.assertTrue(path.exists())
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_overwriting_never_leaves_a_truncated_file(self):
        # os.replace is atomic, so a reader either sees the old file or the
        # new one - a crash mid-write cannot leave a half-written result.
        big = BenchmarkResult.from_results([_result(i) for i in range(50)])
        small = BenchmarkResult.from_results([_result(0)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results_x.json"
            big.write_json(file_path=path)
            small.write_json(file_path=path)

            reloaded = BenchmarkResult.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            self.assertEqual(len(reloaded.results), 1)

    def test_concurrent_writes_to_distinct_files_all_survive(self):
        benchmark = BenchmarkResult.from_results([_result(0)])
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"results_{i}.json" for i in range(16)]
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(
                    lambda p: benchmark.write_json(file_path=p), paths
                ))

            self.assertTrue(all(path.exists() for path in paths))
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


class SweepTests(unittest.TestCase):
    def test_every_cell_gets_a_distinct_filename(self):
        cells = list(run_hotpotqa._sweep_cells(
            [lambda: None, lambda: None],
            ["m1"], [10, 100], [2, 3, 5], [False, True], "stamp",
        ))
        self.assertEqual(len(cells), 24)

        # Config comes from the retriever, so name uniqueness depends on
        # config x questions x k - the shared timestamp cannot separate cells.
        configs = {}
        names = {
            run_hotpotqa.getFileName(
                sanitized_model_name=model,
                questions=questions,
                time=stamp,
                k=k,
                config=run_hotpotqa.config_with_prompt_mode(
                    configs.setdefault(id(factory), f"cfg{len(configs)}"),
                    use_vector_prompt,
                ),
            )
            for factory, model, questions, k, use_vector_prompt, stamp in cells
        }
        self.assertEqual(len(names), len(cells))

    def test_vector_prompt_mode_is_a_sweep_dimension(self):
        cells = list(run_hotpotqa._sweep_cells(
            [lambda: None], ["m1"], [1000], [2, 3], [True, False], "stamp"
        ))

        self.assertEqual([cell[4] for cell in cells], [True, False, True, False])

    def test_duplicate_filenames_are_rejected_before_the_sweep_runs(self):
        # Two cells writing the same file would silently lose one result.
        with self.assertRaisesRegex(ValueError, "identische Dateinamen"):
            run_hotpotqa._check_unique(["a.json", "b.json", "a.json"])

    def test_unique_filenames_pass_the_check(self):
        run_hotpotqa._check_unique(["a.json", "b.json"])

    def test_max_workers_is_the_only_concurrency_knob(self):
        # Cells run sequentially, so the question pool alone bounds the load
        # on the Core - nothing may reintroduce a second, nesting pool.
        self.assertGreaterEqual(run_hotpotqa.MAX_WORKERS, 1)
        self.assertFalse(hasattr(run_hotpotqa, "SWEEP_WORKERS"))
        self.assertFalse(hasattr(run_hotpotqa, "_REQUEST_SLOTS"))


if __name__ == "__main__":
    unittest.main()
