from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_qa_dataset import (
    _openai_base_url,
    build_passages,
    create_query_distribution,
    discover_document_paths,
    extract_local_keyphrases,
    load_document,
    load_documents,
    save_dataframe,
    select_candidate_pairs,
)


class FakeDataFrame:
    def __init__(self) -> None:
        self.called: tuple[str, Path, dict[str, object]] | None = None

    def to_csv(self, path: Path, **kwargs: object) -> None:
        self.called = ("csv", path, kwargs)

    def to_json(self, path: Path, **kwargs: object) -> None:
        self.called = ("json", path, kwargs)


class FakeSingleHopSynthesizer:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class FakeMultiHopSynthesizer:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class FakeChainMultiHopSynthesizer:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


def _fake_settings(hop_weights: dict[int, float]) -> object:
    return type(
        "Settings",
        (),
        {
            "hop_weights": hop_weights,
            "max_candidate_chains": 100,
            "max_chains_per_start_node": 5,
        },
    )()


class DocumentLoaderTests(unittest.TestCase):
    def test_creates_two_hop_synthesizer_for_multi_hop_distribution(self) -> None:
        settings = _fake_settings({1: 0.0, 2: 1.0, 3: 0.0, 4: 0.0})
        dependencies = {
            "SingleHopSpecificQuerySynthesizer": FakeSingleHopSynthesizer,
            "IdAwareMultiHopSpecificQuerySynthesizer": FakeMultiHopSynthesizer,
            "IdAwareChainMultiHopQuerySynthesizer": FakeChainMultiHopSynthesizer,
        }

        distribution = create_query_distribution(dependencies, "llm", settings)

        self.assertEqual(len(distribution), 1)
        synthesizer, weight = distribution[0]
        self.assertIsInstance(synthesizer, FakeMultiHopSynthesizer)
        self.assertEqual(weight, 1.0)
        self.assertEqual(synthesizer.kwargs["property_name"], "keyphrases")
        self.assertEqual(synthesizer.kwargs["relation_type"], "keyphrases_overlap")

    def test_creates_all_four_hop_synthesizers_when_all_weights_set(self) -> None:
        settings = _fake_settings({1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
        dependencies = {
            "SingleHopSpecificQuerySynthesizer": FakeSingleHopSynthesizer,
            "IdAwareMultiHopSpecificQuerySynthesizer": FakeMultiHopSynthesizer,
            "IdAwareChainMultiHopQuerySynthesizer": FakeChainMultiHopSynthesizer,
        }

        distribution = create_query_distribution(dependencies, "llm", settings)

        kinds = [type(synth) for synth, _ in distribution]
        self.assertEqual(
            kinds,
            [
                FakeSingleHopSynthesizer,
                FakeMultiHopSynthesizer,
                FakeChainMultiHopSynthesizer,
                FakeChainMultiHopSynthesizer,
            ],
        )
        chain_hop_counts = [
            synth.kwargs["hop_count"]
            for synth, _ in distribution
            if isinstance(synth, FakeChainMultiHopSynthesizer)
        ]
        self.assertEqual(chain_hop_counts, [3, 4])

    def test_normalizes_full_embedding_endpoint_to_client_base_url(self) -> None:
        self.assertEqual(
            _openai_base_url("https://models.example/v1/embeddings/"),
            "https://models.example/v1",
        )

    def test_discovers_supported_files_recursively_and_ignores_others(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "nested").mkdir()
            (root / "b.txt").write_text("B", encoding="utf-8")
            (root / "nested" / "a.md").write_text("A", encoding="utf-8")
            (root / "ignored.bin").write_bytes(b"ignored")

            paths = discover_document_paths(root)

            self.assertEqual({path.name for path in paths}, {"a.md", "b.txt"})

    def test_builds_table_rows_as_provenance_preserving_bhb_passages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "MACH" / "Anlagen" / "afa-plan.adoc"
            source.parent.mkdir(parents=True)
            source.write_text(
                """:title: Anlagen

== AfA-Plan

.Übersicht Felder
[cols="10a,30a",options="header"]
|===
| Feld
| Beschreibung
| AfA-Prozent
| Positiver Prozentsatz für die jährliche Abschreibung.
|===
""",
                encoding="utf-8",
            )

            passages = build_passages(
                load_documents(root), max_words=100, overlap_words=0
            )

            self.assertEqual(len(passages), 1)
            passage = passages[0]
            self.assertEqual(passage.provenance["kind"], "table_row")
            self.assertEqual(passage.provenance["table_row"], 1)
            self.assertEqual(passage.relative_source, "MACH/Anlagen/afa-plan.adoc")
            self.assertIn("AfA-Prozent", passage.sentences[0])
            self.assertIn("Beschreibung", passage.sentences[0])

    def test_candidate_pairs_bound_generic_terms_and_node_degree(self) -> None:
        candidates = select_candidate_pairs(
            {
                "a": ["Abschreibung", "AfA-Prozent"],
                "b": ["Abschreibung", "AfA-Prozent"],
                "c": ["Abschreibung", "AfA-Prozent"],
                "d": ["Abschreibung"],
            },
            max_passages_per_keyphrase=3,
            max_candidate_neighbors=1,
            max_candidate_relationships=10,
        )

        self.assertEqual(candidates, [("a", "b", ("AfA-Prozent",))])

    def test_extracts_local_keyphrases_without_model_access(self) -> None:
        phrases = extract_local_keyphrases(
            [
                "Das Feld [[AfA-Prozent]] *AfA-Prozent* steuert die jährliche Abschreibung.",
            ]
        )

        self.assertIn("AfA-Prozent", phrases)
        self.assertIn("abschreibung", phrases)

    def test_loads_utf8_text_and_records_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "wissen.md"
            path.write_text("# Überschrift\n\nEin Inhalt.", encoding="utf-8")

            document = load_document(path)

            self.assertEqual(document.text, "# Überschrift\n\nEin Inhalt.")
            self.assertEqual(document.metadata["filename"], "wissen.md")
            self.assertEqual(document.metadata["file_type"], "md")
            self.assertEqual(document.metadata["source"], str(path.resolve()))

    def test_rejects_empty_document(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "empty.txt"
            path.write_text("   ", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "keinen extrahierbaren Text"):
                load_document(path)

    def test_jsonl_output_uses_line_oriented_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "nested" / "dataset.jsonl"
            dataframe = FakeDataFrame()

            save_dataframe(dataframe, output)

            self.assertEqual(
                dataframe.called,
                (
                    "json",
                    output,
                    {"orient": "records", "force_ascii": False, "lines": True},
                ),
            )
            self.assertTrue(output.parent.is_dir())


if __name__ == "__main__":
    unittest.main()
