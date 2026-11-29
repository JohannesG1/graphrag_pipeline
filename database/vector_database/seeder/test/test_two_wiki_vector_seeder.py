from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import vectordb_seeder.TwoWikiVectorDbSeeder as seeder

MODULE = "vectordb_seeder.TwoWikiVectorDbSeeder"


def _sample(**overrides) -> dict:
    sample = {
        "type": "compositional",
        "context": {
            "title": ["Gold", "Distractor"],
            "sentences": [["Gold sentence."], ["Distractor sentence."]],
        },
    }
    sample.update(overrides)
    return sample


class InstructionSideTests(unittest.TestCase):
    def test_query_carries_the_instruction(self) -> None:
        formatted = seeder.format_query("Who directed it?")

        self.assertTrue(formatted.startswith("Instruct: "))
        self.assertIn("\nQuery: Who directed it?", formatted)

    def test_documents_are_embedded_without_the_instruction(self) -> None:
        # Regression guard for the HotpotQA seeder's inverted usage: the
        # Qwen3-Embedding card says not to add an instruction to documents.
        with patch(f"{MODULE}.get_embedding", return_value=[0.1]) as embed:
            collection = Mock()
            ok, _ = seeder.process_paragraph("id", "Title", "Body text", collection)

        self.assertTrue(ok)
        embedded = embed.call_args.args[0]
        self.assertNotIn("Instruct:", embedded)
        self.assertNotIn("Query:", embedded)


class DocumentTextTests(unittest.TestCase):
    def test_title_is_prepended_when_indexing_titles(self) -> None:
        with patch(f"{MODULE}.INDEX_TITLE", True):
            self.assertEqual(
                seeder.build_document_text("Big Stone Gap", "A film."),
                "Big Stone Gap\nA film.",
            )

    def test_title_can_be_left_out(self) -> None:
        with patch(f"{MODULE}.INDEX_TITLE", False):
            self.assertEqual(
                seeder.build_document_text("Big Stone Gap", "A film."), "A film."
            )

    def test_stored_document_stays_the_bare_paragraph(self) -> None:
        # Only the *embedding* gets the title; the stored text must stay
        # comparable to what the graph backends return as chunk text.
        with patch(f"{MODULE}.get_embedding", return_value=[0.1]):
            collection = Mock()
            seeder.process_paragraph("id", "Title", "Body text", collection)

        self.assertEqual(collection.upsert.call_args.kwargs["documents"], ["Body text"])


class DatasetShapeTests(unittest.TestCase):
    def test_paragraphs_are_extracted_from_the_parquet_mirror_shape(self) -> None:
        self.assertEqual(
            seeder.extract_paragraphs(_sample()),
            [("Gold", ["Gold sentence."]), ("Distractor", ["Distractor sentence."])],
        )

    def test_paragraphs_are_extracted_from_the_official_script_shape(self) -> None:
        sample = _sample(
            context={"title": ["Gold"], "content": [["Gold sentence."]]}
        )

        self.assertEqual(
            seeder.extract_paragraphs(sample), [("Gold", ["Gold sentence."])]
        )

    def test_unknown_context_shape_fails_loudly(self) -> None:
        sample = _sample(context={"title": ["Gold"], "paragraphs": [["Text"]]})

        with self.assertRaisesRegex(KeyError, "context has none of"):
            seeder.extract_paragraphs(sample)

    def test_repeated_paragraphs_are_collected_once(self) -> None:
        unique, types = seeder.collect_unique_paragraphs([_sample(), _sample()])

        self.assertEqual(len(unique), 2)
        self.assertEqual(types, {"compositional": 2})

    def test_same_title_with_different_text_stays_separate(self) -> None:
        other = _sample(
            context={"title": ["Gold"], "sentences": [["A different sentence."]]}
        )

        unique, _ = seeder.collect_unique_paragraphs([_sample(), other])

        self.assertEqual(len(unique), 3)


class EmbeddingRetryTests(unittest.TestCase):
    @patch(f"{MODULE}.time.sleep")
    @patch(f"{MODULE}.requests.post")
    def test_transient_failure_is_retried(self, post: Mock, sleep: Mock) -> None:
        # The HotpotQA seeder returns from inside its except block, so its
        # retry loop never runs. This one must actually retry.
        good = Mock()
        good.raise_for_status.return_value = None
        good.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
        post.side_effect = [RuntimeError("boom"), good]

        self.assertEqual(seeder.get_embedding("text"), [0.1, 0.2])
        self.assertEqual(post.call_count, 2)

    @patch(f"{MODULE}.time.sleep")
    @patch(f"{MODULE}.requests.post")
    def test_exhausted_retries_raise_instead_of_returning_empty(
        self, post: Mock, sleep: Mock
    ) -> None:
        # Returning [] is what let empty embeddings reach ChromaDB.
        post.side_effect = RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "embedding failed after 3"):
            seeder.get_embedding("text")

    @patch(f"{MODULE}.time.sleep")
    @patch(f"{MODULE}.requests.post")
    def test_empty_embedding_is_treated_as_a_failure(
        self, post: Mock, sleep: Mock
    ) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": [{"embedding": []}]}
        post.return_value = response

        with self.assertRaises(RuntimeError):
            seeder.get_embedding("text")

    def test_failed_paragraph_is_reported_not_upserted(self) -> None:
        with patch(f"{MODULE}.get_embedding", side_effect=RuntimeError("nope")):
            collection = Mock()
            ok, message = seeder.process_paragraph("id", "Title", "Body", collection)

        self.assertFalse(ok)
        self.assertIn("Title", message)
        collection.upsert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
