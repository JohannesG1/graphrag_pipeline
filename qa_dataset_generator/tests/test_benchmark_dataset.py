from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_dataset import (
    CanonicalPassage,
    EvidenceSelection,
    build_benchmark_records,
    build_canonical_passages,
    build_canonical_passages_from_evidence_units,
    compute_retrieval_metrics,
    split_sentences,
    write_jsonl,
)


@dataclass
class FakeDocument:
    text: str
    metadata: dict[str, str]


class AcceptingVerifier:
    """Nimmt jede Kandidatenmenge von 1 bis 4 Passagen ohne Rueckfrage an."""

    def verify(self, *, question, answer, passages):
        count = len(passages)
        return EvidenceSelection(
            valid=True,
            reason="Alle Passagen werden benötigt.",
            question_type="fact" if count == 1 else "bridge",
            bridge_entity="Zwischenbegriff" if count > 1 else None,
            supporting_sentence_ids=tuple((0,) for _ in range(count)),
            single_context_answerable=tuple(False for _ in range(count)),
            full_context_answerable=True,
            intermediate_answers=tuple(
                answer if index == count - 1 else "Zwischenbegriff"
                for index in range(count)
            ),
        )


def passage(identifier: str, text: str, document_id: str) -> CanonicalPassage:
    sentences = tuple(split_sentences(text))
    return CanonicalPassage(
        passage_id=identifier,
        document_id=document_id,
        source=f"/source/{document_id}.txt",
        relative_source=f"{document_id}.txt",
        source_title=f"{document_id}.txt",
        position=0,
        text=text,
        sentences=sentences,
        content_hash=identifier,
    )


class CanonicalPassageTests(unittest.TestCase):
    def test_chunking_is_deterministic_and_keeps_stable_metadata(self) -> None:
        document = FakeDocument(
            text=(
                "Erster Satz mit fünf Wörtern. "
                "Zweiter Satz hat weitere Wörter. "
                "Dritter Satz beendet den Text."
            ),
            metadata={
                "source": "/absolute/wissen.txt",
                "relative_source": "docs/wissen.txt",
                "filename": "wissen.txt",
            },
        )

        first = build_canonical_passages(
            [document], max_words=8, overlap_words=0
        )
        second = build_canonical_passages(
            [document], max_words=8, overlap_words=0
        )

        self.assertGreaterEqual(len(first), 2)
        self.assertEqual(
            [item.passage_id for item in first],
            [item.passage_id for item in second],
        )
        self.assertTrue(all(item.document_id == first[0].document_id for item in first))

    def test_writes_utf8_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "corpus.jsonl"
            write_jsonl([{"text": "Grünes Wissen"}], path)

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["text"],
                "Grünes Wissen",
            )

    def test_keeps_source_parser_provenance_and_evidence_units(self) -> None:
        passages = build_canonical_passages_from_evidence_units(
            [
                {
                    "text": "Tabelle mit Feldbeschreibung.",
                    "evidence_units": ["Feld: Kostenstelle."],
                    "source": "/source/MACH/KLR/feld.adoc",
                    "relative_source": "MACH/KLR/feld.adoc",
                    "source_title": "feld.adoc",
                    "position": 2,
                    "provenance": {"kind": "table_row", "table_row": 3},
                }
            ]
        )

        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0].sentences, ("Feld: Kostenstelle.",))
        self.assertEqual(passages[0].provenance["table_row"], 3)
        self.assertIn("mach-klr-feld-adoc", passages[0].passage_id)


class BenchmarkExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [
            passage("wissen::0001::a", "Alpha führt zum Zwischenbegriff.", "doc-a"),
            passage("wissen::0002::b", "Der Zwischenbegriff führt zu Omega.", "doc-b"),
            passage("wissen::0003::c", "Alpha hat weitere Eigenschaften.", "doc-c"),
        ]

    def test_records_supporting_facts_with_passage_ids(self) -> None:
        rows = [
            {
                "user_input": "Welche Folge ergibt sich aus Alpha?",
                "reference": "Omega",
                "reference_contexts": [
                    "<1-hop>\n\n" + self.passages[0].text,
                    "<2-hop>\n\n" + self.passages[1].text,
                ],
                "reference_context_ids": [
                    self.passages[0].passage_id,
                    self.passages[1].passage_id,
                ],
                "synthesizer_name": "multi_hop_specific_query_synthesizer",
            }
        ]

        questions, rejected = build_benchmark_records(
            rows,
            self.passages,
            AcceptingVerifier(),
            require_distinct_source_documents=True,
        )

        self.assertEqual(rejected, [])
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["scope"], "multi_document")
        self.assertEqual(
            [fact["title"] for fact in questions[0]["supporting_facts"]],
            [self.passages[0].passage_id, self.passages[1].passage_id],
        )

    def test_accepts_single_passage_candidate(self) -> None:
        rows = [
            {
                "user_input": "Was führt Alpha herbei?",
                "reference": "den Zwischenbegriff",
                "reference_context_ids": [self.passages[0].passage_id],
            }
        ]

        questions, rejected = build_benchmark_records(
            rows,
            self.passages,
            AcceptingVerifier(),
        )

        self.assertEqual(rejected, [])
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["hop_count"], 1)
        self.assertEqual(questions[0]["scope"], "single_passage")

    def test_accepts_four_passage_candidate(self) -> None:
        rows = [
            {
                "user_input": "Welche Kette verbindet alle vier Passagen?",
                "reference": "Omega",
                "reference_context_ids": [passage.passage_id for passage in self.passages]
                + ["wissen::0004::d"],
            }
        ]
        four_passages = self.passages + [
            passage("wissen::0004::d", "Omega schließt die Kette ab.", "doc-d")
        ]

        questions, rejected = build_benchmark_records(
            rows,
            four_passages,
            AcceptingVerifier(),
        )

        self.assertEqual(rejected, [])
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["hop_count"], 4)
        self.assertEqual(questions[0]["scope"], "multi_document")

    def test_rejects_candidate_outside_supported_hop_range(self) -> None:
        rows = [
            {
                "user_input": "Eine Frage ohne Beleg?",
                "reference": "Antwort",
                "reference_context_ids": [],
            }
        ]

        questions, rejected = build_benchmark_records(
            rows,
            self.passages,
            AcceptingVerifier(),
        )

        self.assertEqual(questions, [])
        self.assertIn("ein bis vier", rejected[0]["reason"])


    def test_shares_duplicate_and_pair_state_across_rounds(self) -> None:
        row = {
            "user_input": "Was führt Alpha herbei?",
            "reference": "den Zwischenbegriff",
            "reference_context_ids": [self.passages[0].passage_id],
        }
        seen_question_ids: set[str] = set()
        pair_counts: dict[tuple[str, ...], int] = {}

        first, _ = build_benchmark_records(
            [row],
            self.passages,
            AcceptingVerifier(),
            seen_question_ids=seen_question_ids,
            pair_counts=pair_counts,
        )
        second, rejected = build_benchmark_records(
            [row],
            self.passages,
            AcceptingVerifier(),
            seen_question_ids=seen_question_ids,
            pair_counts=pair_counts,
            row_offset=7,
        )

        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(rejected[0]["reason"], "Doppelte Frage.")
        self.assertEqual(rejected[0]["row_number"], 7)

    def test_pair_cap_applies_across_rounds(self) -> None:
        def row(question: str) -> dict[str, object]:
            return {
                "user_input": question,
                "reference": "den Zwischenbegriff",
                "reference_context_ids": [self.passages[0].passage_id],
            }

        pair_counts: dict[tuple[str, ...], int] = {}
        seen: set[str] = set()
        build_benchmark_records(
            [row("Frage eins?")],
            self.passages,
            AcceptingVerifier(),
            max_questions_per_passage_pair=1,
            seen_question_ids=seen,
            pair_counts=pair_counts,
        )
        questions, rejected = build_benchmark_records(
            [row("Frage zwei?")],
            self.passages,
            AcceptingVerifier(),
            max_questions_per_passage_pair=1,
            seen_question_ids=seen,
            pair_counts=pair_counts,
        )

        self.assertEqual(questions, [])
        self.assertIn("Maximale Anzahl", rejected[0]["reason"])

class RetrievalMetricTests(unittest.TestCase):
    def test_distinguishes_partial_recall_from_joint_success(self) -> None:
        metrics = compute_retrieval_metrics(
            ["hop-a", "hop-b"], ["noise", "hop-a"], k=2
        )

        self.assertEqual(metrics["recall_at_k"], 0.5)
        self.assertEqual(metrics["joint_success_at_k"], 0)
        self.assertEqual(metrics["hop_hits_at_k"], [1, 0])
        self.assertIsNone(metrics["last_gold_rank"])

    def test_reports_rank_when_both_hops_are_found(self) -> None:
        metrics = compute_retrieval_metrics(
            ["hop-a", "hop-b"], ["hop-b", "noise", "hop-a"], k=3
        )

        self.assertEqual(metrics["joint_success_at_k"], 1)
        self.assertEqual(metrics["last_gold_rank"], 3)
        self.assertEqual(metrics["gold_ranks"], [3, 1])


if __name__ == "__main__":
    unittest.main()
