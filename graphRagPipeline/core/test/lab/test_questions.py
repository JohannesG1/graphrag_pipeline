from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from lab.questions import (
    Question,
    QuestionSet,
    load_question_set,
    restrict_to_snapshot,
    save_question_set,
    stratified_sample,
)
from lab.snapshot import build_snapshot
from lab.synthetic import build_synthetic_snapshot
from lightRag.models import LightRagChunk, LightRagDocument


def _question(index: int, question_type: str, titles: list[str]) -> Question:
    return Question(
        id=f"q{index}", question=f"Frage {index}", answer="a",
        gold_titles=titles, type=question_type, source_index=index,
    )


class StratifiedSampleTest(unittest.TestCase):
    def setUp(self):
        # 80/20 wie HotpotQA: 80 bridge, 20 comparison.
        self.items = [
            _question(index, "bridge" if index < 80 else "comparison", [])
            for index in range(100)
        ]

    def test_keeps_the_proportions(self):
        """Ein gleichverteiltes Set misst etwas anderes als der Vollauf."""
        sample = stratified_sample(self.items, 20, lambda item: item.type, seed=1)
        counts = Counter(item.type for item in sample)
        self.assertEqual(len(sample), 20)
        self.assertEqual(counts["bridge"], 16)
        self.assertEqual(counts["comparison"], 4)

    def test_same_seed_gives_the_same_set(self):
        first = stratified_sample(self.items, 25, lambda item: item.type, seed=7)
        second = stratified_sample(self.items, 25, lambda item: item.type, seed=7)
        self.assertEqual([item.id for item in first], [item.id for item in second])

    def test_other_seed_gives_another_set(self):
        first = stratified_sample(self.items, 25, lambda item: item.type, seed=7)
        second = stratified_sample(self.items, 25, lambda item: item.type, seed=8)
        self.assertNotEqual([item.id for item in first], [item.id for item in second])

    def test_remainder_is_distributed_deterministically(self):
        """7 aus 80/20 ergibt 5,6 und 1,4 - der Rest darf nicht wuerfeln."""
        counts = Counter(
            item.type
            for item in stratified_sample(self.items, 7, lambda i: i.type, seed=3)
        )
        self.assertEqual(counts["bridge"], 6)
        self.assertEqual(counts["comparison"], 1)

    def test_asking_for_everything_returns_everything(self):
        sample = stratified_sample(self.items, 500, lambda item: item.type, seed=1)
        self.assertEqual(len(sample), 100)

    def test_asking_for_nothing_returns_nothing(self):
        self.assertEqual(stratified_sample(self.items, 0, lambda i: i.type, 1), [])


class QuestionSetPersistenceTest(unittest.TestCase):
    def test_round_trip(self):
        question_set = QuestionSet(
            name="test", corpus_questions=1000, seed=42,
            questions=[_question(0, "bridge", ["A", "B"])],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "set.json"
            save_question_set(question_set, path)
            restored = load_question_set(path)
        self.assertEqual(restored.name, "test")
        self.assertEqual(restored.corpus_questions, 1000)
        self.assertEqual(restored.questions[0].gold_titles, ["A", "B"])

    def test_unknown_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "set.json"
            path.write_text('{"format_version": 99, "name": "x"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_question_set(path)

    def test_describe_reports_both_sizes(self):
        """K und N sind zwei Zahlen und muessen beide sichtbar sein."""
        question_set = QuestionSet(
            name="test", corpus_questions=1000,
            questions=[_question(0, "bridge", []), _question(1, "comparison", [])],
        )
        payload = question_set.describe()
        self.assertEqual(payload["corpus_questions"], 1000)
        self.assertEqual(payload["eval_questions"], 2)
        self.assertEqual(payload["by_type"], {"bridge": 1, "comparison": 1})


class RestrictToSnapshotTest(unittest.TestCase):
    def _snapshot(self, titles: list[str]):
        documents = [
            LightRagDocument(id=f"d{index}", name=title, content_hash="h")
            for index, title in enumerate(titles)
        ]
        chunks = [
            LightRagChunk(
                id=f"c{index}", document_id=f"d{index}", document_name=title,
                position=0, text="t", embedding=[1.0, 0.0],
            )
            for index, title in enumerate(titles)
        ]
        return build_snapshot(documents, chunks, [], [], embedding_dimensions=2)

    def test_questions_with_missing_gold_titles_are_dropped(self):
        """Ein fehlender Gold-Titel deckelt den Recall und verfaelscht den
        Vergleich - das darf nicht still passieren."""
        question_set = QuestionSet(
            name="test",
            questions=[
                _question(0, "bridge", ["A", "B"]),
                _question(1, "bridge", ["A", "Z"]),
            ],
        )
        report = restrict_to_snapshot(question_set, self._snapshot(["A", "B"]))
        self.assertEqual([item.id for item in report.kept.questions], ["q0"])
        self.assertEqual([item.id for item in report.dropped], ["q1"])
        self.assertEqual(report.missing_titles["q1"], ["Z"])
        self.assertAlmostEqual(report.dropped_share, 0.5)

    def test_full_coverage_drops_nothing(self):
        question_set = QuestionSet(
            name="test", questions=[_question(0, "bridge", ["A"])]
        )
        report = restrict_to_snapshot(question_set, self._snapshot(["A", "B"]))
        self.assertEqual(report.dropped, [])
        self.assertEqual(report.dropped_share, 0.0)

    def test_synthetic_set_is_fully_covered_by_its_own_corpus(self):
        snapshot, questions = build_synthetic_snapshot(dimensions=16)
        question_set = QuestionSet(
            name="synthetic",
            questions=[
                _question(index, item.type, list(item.gold_titles))
                for index, item in enumerate(questions)
            ],
        )
        self.assertEqual(restrict_to_snapshot(question_set, snapshot).dropped, [])

    def test_summary_is_json_friendly(self):
        question_set = QuestionSet(
            name="test", questions=[_question(0, "bridge", ["Z"])]
        )
        summary = restrict_to_snapshot(question_set, self._snapshot(["A"])).summary()
        self.assertEqual(summary["kept"], 0)
        self.assertEqual(summary["dropped"], 1)
        self.assertIn("q0", summary["example_missing"])


if __name__ == "__main__":
    unittest.main()
