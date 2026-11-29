from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab.cells import Cell, load_cells, save_cells, sweep
from lab.evaluation import summarize
from lab.questions import Question, QuestionSet
from lab.recording import (
    MissingRecording,
    RecordingEmbedder,
    ReplayEmbedder,
    TextVectorStore,
)
from lab.runner import (
    load_records,
    records_by_cell,
    run_cells,
    save_records,
)
from lab.snapshot import save_snapshot
from lab.statistics import compare_cells
from lab.synthetic import SyntheticQueryEmbedder, build_synthetic_snapshot


DIMENSIONS = 64


def _question_set(questions) -> QuestionSet:
    return QuestionSet(
        name="synthetic",
        corpus_questions=16,
        questions=[
            Question(
                id=f"synthetic-{index}",
                question=item.question,
                answer=item.answer,
                gold_titles=list(item.gold_titles),
                type=item.type,
                source_index=index,
            )
            for index, item in enumerate(questions)
        ],
    )


class CellTest(unittest.TestCase):
    def test_defaults_are_merged_into_every_cell(self):
        payload = {
            "defaults": {
                "snapshot": "/snap", "backend": "hippo2",
                "retrieve": {"enable_rerank": False},
            },
            "cells": [
                {"name": "base"},
                {"name": "pw", "retriever": {"passage_node_weight": 15.0}},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cells.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            cells = load_cells(path)
        self.assertEqual([cell.snapshot for cell in cells], ["/snap", "/snap"])
        self.assertEqual(cells[1].retrieve, {"enable_rerank": False})
        self.assertEqual(cells[1].retriever, {"passage_node_weight": 15.0})

    def test_duplicate_names_are_rejected(self):
        """Zwei Zellen gleichen Namens wuerden sich im Ergebnis ueberschreiben."""
        payload = {
            "defaults": {"snapshot": "/snap"},
            "cells": [{"name": "base"}, {"name": "base"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cells.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cells(path)

    def test_top_k_chunks_in_a_cell_is_rejected(self):
        """k kommt vom Runner - stuende es auch in der Zelle, waere unklar,
        welches k die Zeile im Ergebnis meint."""
        with self.assertRaises(ValueError):
            Cell(name="x", snapshot="/snap", retrieve={"top_k_chunks": 5})

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            Cell(name="x", snapshot="/snap", backend="doesnotexist")

    def test_uses_llm_flags_rerank_and_filter(self):
        offline = Cell(
            name="a", snapshot="/s",
            retrieve={"enable_rerank": False, "enable_triple_filter": False},
        )
        online = Cell(name="b", snapshot="/s", retrieve={"enable_rerank": True})
        self.assertFalse(offline.uses_llm)
        self.assertTrue(online.uses_llm)
        self.assertTrue(Cell(name="c", snapshot="/s", backend="light").uses_llm)

    def test_sweep_keeps_the_control_cell_first(self):
        base = Cell(name="hippo2", snapshot="/s")
        cells = sweep(base, "passage_node_weight", [0.5, 15.0])
        self.assertEqual(
            [cell.name for cell in cells],
            ["hippo2", "hippo2_passage_node_weight0p5", "hippo2_passage_node_weight15p0"],
        )
        self.assertEqual(cells[0].retriever, {})
        self.assertEqual(cells[2].retriever["passage_node_weight"], 15.0)

    def test_save_and_load_round_trip(self):
        cells = [Cell(name="a", snapshot="/s", retriever={"linking_top_k": 5})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cells.json"
            save_cells(cells, path)
            restored = load_cells(path)
        self.assertEqual(restored[0].retriever, {"linking_top_k": 5})


class RunnerTest(unittest.TestCase):
    """Der Durchstich: Zellen ueber ein Fragenset, ohne Netz und ohne LLM."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot, questions = build_synthetic_snapshot(dimensions=DIMENSIONS)
        cls.question_set = _question_set(questions)
        cls.directory = tempfile.TemporaryDirectory()
        cls.snapshot_path = Path(cls.directory.name) / "snap"
        save_snapshot(cls.snapshot, cls.snapshot_path)
        cls.cache = Path(cls.directory.name) / "cache"

        # Einmal aufzeichnen, danach laeuft alles aus dem Speicher.
        store = TextVectorStore()
        recorder = RecordingEmbedder(store, SyntheticQueryEmbedder(DIMENSIONS))
        run_cells(
            [cls._cell("record")], cls.question_set,
            cache_dir=cls.cache, ks=[2, 5], embedder=recorder,
            progress=lambda message: None,
        )
        store.save(cls.cache)
        cls.recorded = recorder.recorded

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def _cell(cls, name: str, **retriever) -> Cell:
        return Cell(
            name=name,
            snapshot=str(cls.snapshot_path),
            backend="hippo2",
            retriever=retriever,
            retrieve={"enable_rerank": False, "enable_triple_filter": False},
        )

    def _run(self, cells, ks=(2, 5)):
        return run_cells(
            cells, self.question_set, cache_dir=self.cache, ks=ks,
            progress=lambda message: None,
        )

    def test_recording_covers_both_instruction_variants(self):
        """HippoRAG 2 bettet je Anfrage zwei verschiedene Texte ein."""
        self.assertEqual(self.recorded, 2 * len(self.question_set))

    def test_replay_needs_no_network(self):
        records = self._run([self._cell("base")])
        self.assertEqual(records[0].error, None)
        self.assertEqual(len(records), len(self.question_set) * 2)

    def test_one_record_per_question_and_k(self):
        records = self._run([self._cell("base")], ks=(2, 3, 5))
        self.assertEqual(len(records), len(self.question_set) * 3)
        self.assertEqual({record.k for record in records}, {2, 3, 5})

    def test_k_limits_the_retrieved_titles(self):
        records = self._run([self._cell("base")], ks=(2, 5))
        for record in records:
            self.assertLessEqual(len(record.retrieved_titles), record.k)

    def test_gold_titles_are_actually_found(self):
        """Faende der Miniaturkorpus nichts, waere jeder Vergleich darauf leer."""
        summary = summarize(self._run([self._cell("base")]), "base")
        self.assertGreater(summary.by_k[5].recall, 0.5)

    def test_a_missing_recording_is_an_error_not_a_silent_zero(self):
        empty_cache = Path(self.directory.name) / "empty-cache"
        with self.assertRaises(MissingRecording):
            ReplayEmbedder(TextVectorStore.load_or_empty(empty_cache)).\
                batch_encode_queries(["unbekannt"])

    def test_retriever_overrides_reach_the_backend(self):
        records = self._run(
            [self._cell("base"), self._cell("pw15", passage_node_weight=15.0)]
        )
        grouped = records_by_cell(records)
        self.assertEqual(sorted(grouped), ["base", "pw15"])
        base_titles = [item.retrieved_titles for item in grouped["base"]]
        swept_titles = [item.retrieved_titles for item in grouped["pw15"]]
        self.assertNotEqual(base_titles, swept_titles)

    def test_comparison_across_two_snapshots_is_paired(self):
        """Der Indexierungsvergleich: gleiches Backend, gleiche Fragen, zwei Korpora.

        Der zweite Snapshot laesst zwei Gold-Artikel weg. Die Fragen, die sie
        brauchen, fallen dort aus der Abdeckung - und der gepaarte Vergleich
        laeuft nur ueber die Fragen, die beide Zellen beantwortet haben.
        """
        reduced_path = Path(self.directory.name) / "snap-reduced"
        reduced, _ = build_synthetic_snapshot(
            dimensions=DIMENSIONS,
            exclude_titles=("Titan (Mond)", "Rheinische Sinfonie"),
        )
        save_snapshot(reduced, reduced_path)

        cells = [
            self._cell("full"),
            Cell(
                name="reduced", snapshot=str(reduced_path), backend="hippo2",
                retrieve={"enable_rerank": False, "enable_triple_filter": False},
            ),
        ]
        records = run_cells(
            cells, self.question_set, cache_dir=self.cache, ks=[5],
            progress=lambda message: None,
        )
        grouped = records_by_cell(records)
        self.assertLess(len(grouped["reduced"]), len(grouped["full"]))

        report = compare_cells(grouped["full"], grouped["reduced"], resamples=200)
        self.assertEqual(report.comparisons[0].questions, len(grouped["reduced"]))
        self.assertLessEqual(report.comparisons[0].candidate_mean,
                             report.comparisons[0].baseline_mean)

    def test_records_survive_a_round_trip(self):
        records = self._run([self._cell("base")], ks=(5,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            save_records(records, path)
            restored = load_records(path)
        self.assertEqual(len(restored), len(records))
        self.assertEqual(restored[0].question_id, records[0].question_id)

    def test_questions_outside_the_corpus_are_dropped(self):
        extended = self.question_set.model_copy(deep=True)
        extended.questions.append(
            Question(
                id="fremd", question=extended.questions[0].question, answer="x",
                gold_titles=["Gibt es nicht"], type="bridge",
            )
        )
        records = run_cells(
            [self._cell("base")], extended, cache_dir=self.cache, ks=[5],
            progress=lambda message: None,
        )
        self.assertNotIn("fremd", {record.question_id for record in records})


if __name__ == "__main__":
    unittest.main()
