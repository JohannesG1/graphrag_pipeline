from __future__ import annotations

import unittest

import run_2wiki as bench


def _entry(question_type: str, recall: float, em: float = 0.0, judge: str = "yes"):
    return {
        "question_index": 0,
        "type": question_type,
        "recall_at_k": recall,
        "duration_seconds": 1.0,
        "duration_retrieval": 0.5,
        "duration_generator": 0.5,
        "llm_judge_opinion": judge,
        "semantic_similarity": 0.9,
        "metrics": {"em": em, "f1": em, "precision": em, "recall": em},
    }


class PerTypeMetricsTests(unittest.TestCase):
    def test_bridge_comparison_is_reported_separately(self):
        # 4 gold paragraphs cap recall@2 at 0.5 for this type; in the
        # aggregate that is indistinguishable from a retrieval failure.
        results = [
            _entry("compositional", 1.0, em=1.0),
            _entry("compositional", 1.0, em=1.0),
            _entry("bridge_comparison", 0.5),
            _entry("bridge_comparison", 0.5),
        ]

        by_type = bench.metrics_by_type(results)

        self.assertAlmostEqual(
            by_type["compositional"]["avg_retrieval_recall_at_k"], 1.0
        )
        self.assertAlmostEqual(
            by_type["bridge_comparison"]["avg_retrieval_recall_at_k"], 0.5
        )
        self.assertEqual(by_type["bridge_comparison"]["count"], 2)
        self.assertAlmostEqual(
            bench._metrics(results)["avg_retrieval_recall_at_k"], 0.75
        )

    def test_unscored_answers_do_not_drag_the_averages_down(self):
        # A question whose generation failed has metrics=None; it still counts
        # for recall@k but must not be averaged in as em=0.
        results = [_entry("comparison", 1.0, em=1.0), {
            "type": "comparison",
            "recall_at_k": 1.0,
            "metrics": None,
        }]

        metrics = bench._metrics(results)

        self.assertAlmostEqual(metrics["avg_em"], 1.0)
        self.assertAlmostEqual(metrics["avg_retrieval_recall_at_k"], 1.0)
        self.assertEqual(metrics["count"], 2)

    def test_missing_type_falls_back_to_unknown(self):
        self.assertIn("unknown", bench.metrics_by_type([{"recall_at_k": 1.0}]))

    def test_empty_results_do_not_divide_by_zero(self):
        metrics = bench._metrics([])

        self.assertEqual(metrics["count"], 0)
        self.assertEqual(metrics["avg_em"], 0.0)
        self.assertEqual(metrics["llm_judge_accuracy"], 0.0)


class ModuleResolutionTests(unittest.TestCase):
    def test_evaluator_resolves_to_the_vector_bench_not_the_graph_bench(self):
        # hotpotqa_bench/graph_rag/ and hotpotqa_bench/vector_rag/app/ both
        # contain evaluator.py, answer_generator.py, utils.py and config.py.
        # The graph one exports only compute_scores, so binding it here would
        # blow up on llm_as_judge / semantic_answer_similarity - which is
        # exactly what the IDE flagged.
        import evaluator

        self.assertTrue(hasattr(evaluator, "semantic_answer_similarity"))
        self.assertTrue(hasattr(evaluator, "llm_as_judge"))
        self.assertIn("vector_rag", evaluator.__file__.replace("\\", "/"))

    def test_runner_imports_its_neighbours_without_path_manipulation(self):
        # The runner lives next to evaluator.py/retriever.py, so these are
        # plain sibling imports. Nothing can bind the graph bench's
        # identically-named evaluator, which lacks these two functions.
        import inspect

        source = inspect.getsource(bench)
        self.assertNotIn("sys.path", source)
        self.assertNotIn("noqa", source)


class SweepConfigurationTests(unittest.TestCase):
    def test_both_reranker_settings_are_swept(self):
        self.assertEqual(set(bench.RERANKER_SETTINGS), {True, False})

    def test_reranked_and_unreranked_runs_write_to_different_files(self):
        reranked = bench.output_filename(
            model="m", questions=1000, k=2, reranking="reranked", prompting="baseline"
        )
        plain = bench.output_filename(
            model="m", questions=1000, k=2, reranking="no_rerank", prompting="baseline"
        )

        self.assertNotEqual(reranked, plain)

    def test_empty_collection_is_rejected_before_any_question_runs(self):
        # A run against an unseeded collection would report recall@k=0 for
        # every question, which reads as catastrophic retrieval rather than
        # as missing data.
        class _Collection:
            def count(self):
                return 0

        class _Retriever:
            collection = _Collection()
            collection_name = "two_wiki_pooled_for_baseline_validation"

        with self.assertRaisesRegex(RuntimeError, "ist leer"):
            bench._check_collection(_Retriever(), 1000)

    def test_undersized_collection_warns_but_continues(self):
        class _Collection:
            def count(self):
                return 5

        class _Retriever:
            collection = _Collection()
            collection_name = "c"

        bench._check_collection(_Retriever(), 1000)  # must not raise


class LabellingTests(unittest.TestCase):
    def test_labels_follow_the_hotpotqa_thresholds(self):
        self.assertEqual(bench._label(1, 1.0, 0.99, "yes"), "exact_match")
        self.assertEqual(bench._label(0, 0.6, 0.4, "no"), "partial_lexical_match")
        self.assertEqual(
            bench._label(0, 0.1, 0.9, "yes"), "likely_equivalent_alias"
        )
        self.assertEqual(
            bench._label(0, 0.1, 0.7, "no"), "semantically_related_needs_review"
        )
        self.assertEqual(bench._label(0, 0.1, 0.1, "no"), "likely_incorrect")


class OutputNamingTests(unittest.TestCase):
    def test_filenames_are_namespaced_to_the_dataset(self):
        name = bench.output_filename(
            model="gemma4-31b",
            questions=1000,
            k=2,
            reranking="reranked",
            prompting="baseline",
        )

        self.assertTrue(name.startswith("results_2wiki_vector_rag_"))
        self.assertIn("QuestionNum1000", name)
        self.assertIn("EvidenceNum_2", name)

    def test_all_questions_variant(self):
        name = bench.output_filename(
            model="m", questions=None, k=5, reranking="no_rerank", prompting="baseline"
        )

        self.assertIn("AllQuestions", name)

    def test_collection_defaults_to_the_two_wiki_corpus(self):
        # Must never silently query the HotpotQA collection.
        self.assertEqual(
            bench.COLLECTION_NAME, "two_wiki_pooled_for_baseline_validation"
        )


if __name__ == "__main__":
    unittest.main()
