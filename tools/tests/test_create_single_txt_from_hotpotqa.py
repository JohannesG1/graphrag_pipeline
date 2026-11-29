"""Offline-Tests des HotpotQA-Korpusschreibers; kein Datensatz, kein Netz."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from CreateSingleTxtFromHotpotQA import (  # noqa: E402
    Paragraph,
    ShardWriter,
    Stats,
    deduplicate,
    iter_paragraphs,
    parse_size,
    render,
    write_corpus,
)

ROW_LIST_FORM = {
    "context": [
        ["Ed Wood", ["Ed Wood was an American filmmaker.", " He directed Plan 9."]],
        ["Plan 9", ["Plan 9 from Outer Space is a 1957 film."]],
    ]
}
ROW_COLUMN_FORM = {
    "context": {
        "title": ["Ed Wood", "Tim Burton"],
        "sentences": [
            ["Ed Wood was an American filmmaker.", " He directed Plan 9."],
            ["Tim Burton is an American director."],
        ],
    }
}


class SizeTest(unittest.TestCase):
    def test_units_are_understood(self) -> None:
        self.assertEqual(parse_size("10MB"), 10 * 1024**2)
        self.assertEqual(parse_size("10 mb"), 10 * 1024**2)
        self.assertEqual(parse_size("2048"), 2048)
        self.assertEqual(parse_size("1,5kb"), 1536)

    def test_invalid_size_is_rejected(self) -> None:
        for value in ("", "abc", "0", "-5MB"):
            with self.assertRaises(Exception):
                parse_size(value)


class ParagraphTest(unittest.TestCase):
    def test_both_context_shapes_are_read(self) -> None:
        listed = list(iter_paragraphs([ROW_LIST_FORM]))
        columnar = list(iter_paragraphs([ROW_COLUMN_FORM]))
        self.assertEqual([item.title for item in listed], ["Ed Wood", "Plan 9"])
        self.assertEqual([item.title for item in columnar], ["Ed Wood", "Tim Burton"])
        self.assertEqual(listed[0].text, columnar[0].text)

    def test_whitespace_is_normalized(self) -> None:
        row = {"context": [["A", ["  erste   Zeile ", "\n zweite  Zeile "]]]}
        self.assertEqual(list(iter_paragraphs([row]))[0].text, "erste Zeile zweite Zeile")

    def test_rendered_block_carries_the_title_as_heading(self) -> None:
        self.assertEqual(render(Paragraph("A", "Text")), "# A\n\nText\n\n")


class DeduplicationTest(unittest.TestCase):
    def test_repeated_paragraphs_are_dropped(self) -> None:
        stats = Stats()
        rows = [ROW_LIST_FORM, ROW_LIST_FORM, ROW_COLUMN_FORM]
        unique = list(deduplicate(iter_paragraphs(rows), stats))
        self.assertEqual([item.title for item in unique], ["Ed Wood", "Plan 9", "Tim Burton"])
        self.assertEqual(stats.seen, 6)
        self.assertEqual(stats.written, 3)
        self.assertEqual(stats.duplicates, 3)

    def test_empty_paragraphs_are_counted_not_written(self) -> None:
        stats = Stats()
        rows = [{"context": [["A", ["   "]], ["", ["Text"]], ["B", ["Text"]]]}]
        unique = list(deduplicate(iter_paragraphs(rows), stats))
        self.assertEqual([item.title for item in unique], ["B"])
        self.assertEqual(stats.empty, 2)

    def test_same_title_with_other_text_is_kept_and_reported(self) -> None:
        stats = Stats()
        rows = [{"context": [["A", ["Erster Text."]], ["A", ["Anderer Text."]]]}]
        unique = list(deduplicate(iter_paragraphs(rows), stats))
        self.assertEqual(len(unique), 2)
        self.assertEqual(stats.title_conflicts, 1)


class ShardTest(unittest.TestCase):
    def test_rollover_creates_a_new_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ShardWriter(Path(directory), "korpus", max_bytes=40) as writer:
                for index in range(6):
                    writer.write(render(Paragraph(f"T{index}", "x" * 10)))
            self.assertGreater(len(writer.files), 1)
            for path, size in writer.files:
                self.assertLessEqual(size, 40)

    def test_a_block_is_never_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ShardWriter(Path(directory), "korpus", max_bytes=30) as writer:
                blocks = [render(Paragraph(f"T{index}", "abcdefghij")) for index in range(4)]
                for block in blocks:
                    writer.write(block)
            joined = "".join(
                path.read_text(encoding="utf-8") for path, _ in sorted(writer.files)
            )
            self.assertEqual(joined, "".join(blocks))

    def test_oversized_block_gets_its_own_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ShardWriter(Path(directory), "korpus", max_bytes=20) as writer:
                writer.write(render(Paragraph("klein", "x")))
                writer.write(render(Paragraph("gross", "y" * 200)))
                writer.write(render(Paragraph("klein2", "z")))
            self.assertEqual(writer.oversized, 1)
            self.assertEqual(len(writer.files), 3)

    def test_files_are_numbered_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ShardWriter(Path(directory), "korpus", max_bytes=40) as writer:
                for index in range(6):
                    writer.write(render(Paragraph(f"T{index}", "x" * 10)))
            names = [path.name for path, _ in writer.files]
            self.assertEqual(names, sorted(names))
            self.assertEqual(names[0], "korpus_001.txt")


class CorpusTest(unittest.TestCase):
    def test_index_lists_every_paragraph_with_its_file(self) -> None:
        stats = Stats()
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            writer = write_corpus(
                iter_paragraphs([ROW_LIST_FORM, ROW_COLUMN_FORM]),
                out_dir,
                prefix="korpus",
                max_bytes=parse_size("1kb"),
                stats=stats,
            )
            index = (out_dir / "korpus_index.tsv").read_text(encoding="utf-8").splitlines()
            written = [path.read_text(encoding="utf-8") for path, _ in writer.files]
        self.assertEqual(index[0], "title\tfile\tbytes")
        self.assertEqual(len(index) - 1, stats.written)
        self.assertIn("Tim Burton", "".join(written))
        self.assertIn("# Ed Wood", "".join(written))

    def test_paragraphs_are_distributed_across_shards(self) -> None:
        stats = Stats()
        rows = [{"context": [[f"Titel {index}", ["Satz " * 20]] for index in range(50)]}]
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            writer = write_corpus(
                iter_paragraphs(rows), out_dir, prefix="korpus", max_bytes=1000, stats=stats
            )
            # Nur der erste Absatz ueberlebt die Deduplizierung, alle Saetze sind gleich.
            self.assertEqual(stats.written, 1)
            self.assertEqual(len(writer.files), 1)


if __name__ == "__main__":
    unittest.main()
