from __future__ import annotations

import unittest

import run_2wiki
from graphRagObjects import BenchmarkResult, EvaluationResult


def _result(question_type: str, retrieval_recall: float, em: float = 0.0):
    return EvaluationResult(
        retrievalRecall=retrieval_recall,
        duration=1.0,
        duration_retrieval=1.0,
        duration_generator=0.0,
        em=em,
        f1=em,
        recall=em,
        precision=em,
        prompt_tokens=10.0,
        completion_tokens=1.0,
        total_tokens=11.0,
        question_index=0,
        type=question_type,
        question="q",
        ground_truth="a",
    )


class PerTypeAggregationTests(unittest.TestCase):
    def test_by_type_separates_the_question_types(self):
        # bridge_comparison has 4 gold paragraphs, so at k=2 it is capped at
        # 0.5 recall. Without the split that cap silently drags the aggregate
        # down and looks like a retrieval failure.
        results = [
            _result("compositional", 1.0, em=1.0),
            _result("compositional", 1.0, em=1.0),
            _result("bridge_comparison", 0.5),
            _result("bridge_comparison", 0.5),
        ]

        benchmark = BenchmarkResult.from_results(results)

        self.assertAlmostEqual(benchmark.averages.retrievalRecall, 0.75)
        self.assertAlmostEqual(
            benchmark.by_type["compositional"].retrievalRecall, 1.0
        )
        self.assertAlmostEqual(
            benchmark.by_type["bridge_comparison"].retrievalRecall, 0.5
        )
        self.assertEqual(
            benchmark.counts_by_type,
            {"bridge_comparison": 2, "compositional": 2},
        )

    def test_averages_match_the_previous_manual_computation(self):
        results = [_result("comparison", 1.0, em=1.0), _result("comparison", 0.0)]

        benchmark = BenchmarkResult.from_results(results)

        self.assertAlmostEqual(benchmark.averages.retrievalRecall, 0.5)
        self.assertAlmostEqual(benchmark.averages.em, 0.5)
        self.assertAlmostEqual(benchmark.averages.total_tokens, 11.0)

    def test_empty_type_falls_back_to_unknown(self):
        benchmark = BenchmarkResult.from_results([_result("", 1.0)])

        self.assertIn("unknown", benchmark.by_type)

    def test_by_type_is_optional_for_backwards_compatibility(self):
        # Existing HotpotQA runs construct BenchmarkResult directly; the new
        # fields must stay optional so those keep working unchanged.
        benchmark = BenchmarkResult(
            results=[_result("comparison", 1.0)],
            averages=BenchmarkResult.from_results(
                [_result("comparison", 1.0)]
            ).averages,
        )

        self.assertIsNone(benchmark.by_type)
        self.assertIn("results_count=1", str(benchmark))


class SweepConfigurationTests(unittest.TestCase):
    def test_vector_prompt_cli_flag_defaults_off_and_can_be_enabled(self):
        self.assertFalse(run_2wiki._parse_args([]).vector_prompt)
        self.assertTrue(run_2wiki._parse_args(["--vector-prompt"]).vector_prompt)

    def test_result_filenames_are_namespaced_to_the_dataset(self):
        name = run_2wiki.getFileName(
            sanitized_model_name="gemma4-31b",
            questions=100,
            time="t",
            k=2,
            config="light_reranking",
        )

        self.assertTrue(name.startswith("results_2wiki_"))
        self.assertIn("_k_2_", name)

    def test_runner_imports_its_neighbours_without_path_manipulation(self):
        # The runner lives next to KgEval/graphRagObjects/the retriever
        # adapters, so these are plain sibling imports - no sys.path games,
        # and no way to bind the vector bench's identically-named modules.
        import inspect

        source = inspect.getsource(run_2wiki)
        self.assertNotIn("sys.path", source)
        self.assertNotIn("noqa", source)


if __name__ == "__main__":
    unittest.main()
