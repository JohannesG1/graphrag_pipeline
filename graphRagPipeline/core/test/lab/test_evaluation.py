from __future__ import annotations

import unittest

from lab.evaluation import (
    RetrievalRecord,
    reciprocal_rank,
    retrieval_recall,
    summarize,
)
from lab.statistics import compare_cells, detectable_delta, paired_bootstrap


def _record(
    cell: str, question_id: str, k: int, gold, retrieved,
    question_type: str = "bridge", error: str | None = None,
) -> RetrievalRecord:
    return RetrievalRecord(
        cell=cell, question_id=question_id, question=question_id, type=question_type,
        k=k, gold_titles=list(gold), retrieved_titles=list(retrieved), error=error,
    )


class RetrievalRecallTest(unittest.TestCase):
    """Muss wortgleich mit `KgEval.compute_retrieval_recall` rechnen."""

    def test_partial_hit(self):
        self.assertAlmostEqual(retrieval_recall(["A", "B"], ["A", "X"]), 0.5)

    def test_full_hit(self):
        self.assertAlmostEqual(retrieval_recall(["A", "B"], ["B", "A", "X"]), 1.0)

    def test_duplicates_do_not_inflate(self):
        self.assertAlmostEqual(retrieval_recall(["A", "A", "B"], ["A", "A"]), 0.5)

    def test_without_gold_titles_it_is_zero(self):
        self.assertEqual(retrieval_recall([], ["A"]), 0.0)


class ReciprocalRankTest(unittest.TestCase):
    def test_first_position(self):
        self.assertAlmostEqual(reciprocal_rank(["A"], ["A", "B"]), 1.0)

    def test_third_position(self):
        self.assertAlmostEqual(reciprocal_rank(["C"], ["A", "B", "C"]), 1 / 3)

    def test_no_hit(self):
        self.assertEqual(reciprocal_rank(["Z"], ["A", "B"]), 0.0)

    def test_duplicates_do_not_shift_the_rank(self):
        self.assertAlmostEqual(reciprocal_rank(["B"], ["A", "A", "B"]), 0.5)


class SummarizeTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            _record("c", "q1", 2, ["A", "B"], ["A", "X"]),
            _record("c", "q2", 2, ["A", "B"], ["A", "B"]),
            _record("c", "q3", 2, ["C", "D"], ["X", "Y"], question_type="comparison"),
            _record("c", "q1", 5, ["A", "B"], ["A", "B", "X"]),
        ]

    def test_metrics_per_k(self):
        summary = summarize(self.records)
        self.assertAlmostEqual(summary.by_k[2].recall, (0.5 + 1.0 + 0.0) / 3)
        self.assertAlmostEqual(summary.by_k[2].hit, 2 / 3)
        self.assertAlmostEqual(summary.by_k[2].full, 1 / 3)
        self.assertAlmostEqual(summary.by_k[2].zero_gold_rate, 1 / 3)
        self.assertAlmostEqual(summary.by_k[5].recall, 1.0)

    def test_breakdown_by_type(self):
        """Der comparison-Einbruch war im Gesamtmittel nicht zu sehen."""
        by_type = summarize(self.records).by_k_and_type[2]
        self.assertAlmostEqual(by_type["bridge"].recall, 0.75)
        self.assertAlmostEqual(by_type["comparison"].recall, 0.0)

    def test_errors_are_counted_not_scored(self):
        """Eine gescheiterte Frage ist kein Recall 0 - das waere eine Aussage."""
        records = [
            _record("c", "q1", 2, ["A"], ["A"]),
            _record("c", "q2", 2, ["A"], [], error="TimeoutError: boom"),
        ]
        summary = summarize(records)
        self.assertEqual(summary.by_k[2].questions, 1)
        self.assertEqual(summary.by_k[2].errors, 1)
        self.assertAlmostEqual(summary.by_k[2].recall, 1.0)


class PairedBootstrapTest(unittest.TestCase):
    def test_identical_series_have_no_delta(self):
        values = [0.5, 1.0, 0.0, 0.5]
        delta, low, high = paired_bootstrap(values, values, resamples=200)
        self.assertEqual((delta, low, high), (0.0, 0.0, 0.0))

    def test_clear_improvement_excludes_zero(self):
        baseline = [0.0] * 40
        candidate = [1.0] * 40
        delta, low, high = paired_bootstrap(baseline, candidate, resamples=500)
        self.assertAlmostEqual(delta, 1.0)
        self.assertGreater(low, 0.0)

    def test_noise_keeps_zero_inside(self):
        baseline = [0.0, 1.0] * 20
        candidate = [1.0, 0.0] * 20
        _delta, low, high = paired_bootstrap(baseline, candidate, resamples=500)
        self.assertLessEqual(low, 0.0)
        self.assertGreaterEqual(high, 0.0)

    def test_mismatched_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([0.0], [0.0, 1.0])


class CompareCellsTest(unittest.TestCase):
    def _pair(self):
        baseline = [
            _record("base", "q1", 2, ["A", "B"], ["A"]),
            _record("base", "q2", 2, ["A", "B"], []),
            _record("base", "q3", 2, ["A", "B"], ["A", "B"]),
        ]
        candidate = [
            _record("cand", "q1", 2, ["A", "B"], ["A", "B"]),
            _record("cand", "q2", 2, ["A", "B"], ["A"]),
            _record("cand", "q3", 2, ["A", "B"], ["A", "B"]),
        ]
        return baseline, candidate

    def test_wins_losses_ties(self):
        report = compare_cells(*self._pair(), resamples=200)
        item = report.comparisons[0]
        self.assertEqual((item.wins, item.losses, item.ties), (2, 0, 1))
        self.assertAlmostEqual(item.delta, (0.5 + 0.5 + 0.0) / 3)

    def test_only_shared_questions_are_paired(self):
        """Faellt eine Frage in einer Zelle aus, darf sie den Vergleich nicht
        verzerren - gepaart heisst gepaart."""
        baseline, candidate = self._pair()
        candidate = candidate[:2]
        report = compare_cells(baseline, candidate, resamples=200)
        self.assertEqual(report.comparisons[0].questions, 2)

    def test_errored_records_drop_out_of_the_pairing(self):
        baseline, candidate = self._pair()
        candidate[0] = _record(
            "cand", "q1", 2, ["A", "B"], [], error="RuntimeError: x"
        )
        report = compare_cells(baseline, candidate, resamples=200)
        self.assertEqual(report.comparisons[0].questions, 2)

    def test_significance_follows_the_interval(self):
        baseline = [_record("base", f"q{i}", 2, ["A"], []) for i in range(30)]
        candidate = [_record("cand", f"q{i}", 2, ["A"], ["A"]) for i in range(30)]
        item = compare_cells(baseline, candidate, resamples=500).comparisons[0]
        self.assertTrue(item.significant)
        self.assertEqual(item.verdict(), "besser")

    def test_mrr_separates_pure_reordering(self):
        """Gleicher Recall, andere Reihenfolge: nur MRR zeigt es."""
        baseline = [_record("base", "q1", 5, ["B"], ["A", "B"])]
        candidate = [_record("cand", "q1", 5, ["B"], ["B", "A"])]
        recall = compare_cells(baseline, candidate, metric="recall", resamples=200)
        mrr = compare_cells(baseline, candidate, metric="mrr", resamples=200)
        self.assertAlmostEqual(recall.comparisons[0].delta, 0.0)
        self.assertAlmostEqual(mrr.comparisons[0].delta, 0.5)

    def test_detectable_delta_reports_the_resolution(self):
        baseline = [_record("base", f"q{i}", 2, ["A", "B"], ["A"]) for i in range(50)]
        candidate = [
            _record("cand", f"q{i}", 2, ["A", "B"], ["A", "B"] if i % 4 else ["A"])
            for i in range(50)
        ]
        resolution = detectable_delta(baseline, candidate)
        self.assertIn(2, resolution)
        self.assertGreater(resolution[2], 0.0)


if __name__ == "__main__":
    unittest.main()
