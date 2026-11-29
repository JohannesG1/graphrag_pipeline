from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import vectordb_seeder.HotpotQqVectorDbSeederPooled_Validation_distractor as seeder

MODULE = "vectordb_seeder.HotpotQqVectorDbSeederPooled_Validation_distractor"


def _sample(titles=("Gold", "Distractor"), sentences=(["Gold s."], ["Distractor s."])):
    return {"context": {"title": list(titles), "sentences": [list(s) for s in sentences]}}


class InstructionSideTests(unittest.TestCase):
    def test_documents_are_embedded_without_the_instruction(self) -> None:
        # Regression guard: this seeder used to embed every paragraph as
        # `Instruct: ...\nQuery: <paragraph>`, which is the query-side format.
        with patch(f"{MODULE}.get_embedding", return_value=[0.1]) as embed:
            seeder.process_paragraph("id", "Title", "Body text", Mock())

        embedded = embed.call_args.args[0]
        self.assertNotIn("Instruct:", embedded)
        self.assertNotIn("Query:", embedded)

    def test_query_helper_matches_the_retriever_convention(self) -> None:
        formatted = seeder.format_query("Who directed it?")

        self.assertTrue(formatted.startswith("Instruct: "))
        self.assertTrue(formatted.endswith("\nQuery: Who directed it?"))


class DocumentTextTests(unittest.TestCase):
    def test_title_is_prepended_when_indexing_titles(self) -> None:
        with patch(f"{MODULE}.INDEX_TITLE", True):
            self.assertEqual(
                seeder.build_document_text("Ed Wood", "A director."),
                "Ed Wood\nA director.",
            )

    def test_title_can_be_left_out(self) -> None:
        with patch(f"{MODULE}.INDEX_TITLE", False):
            self.assertEqual(
                seeder.build_document_text("Ed Wood", "A director."), "A director."
            )

    def test_stored_document_stays_the_bare_paragraph(self) -> None:
        with patch(f"{MODULE}.get_embedding", return_value=[0.1]):
            collection = Mock()
            seeder.process_paragraph("id", "Title", "Body text", collection)

        self.assertEqual(
            collection.upsert.call_args.kwargs["documents"], ["Body text"]
        )
        self.assertEqual(
            collection.upsert.call_args.kwargs["metadatas"], [{"title": "Title"}]
        )


class DeduplicationTests(unittest.TestCase):
    def test_repeated_paragraphs_are_collected_once(self) -> None:
        self.assertEqual(len(seeder.collect_unique_paragraphs([_sample(), _sample()])), 2)

    def test_same_title_with_different_text_stays_separate(self) -> None:
        other = _sample(titles=("Gold",), sentences=(["Another sentence."],))

        self.assertEqual(len(seeder.collect_unique_paragraphs([_sample(), other])), 3)

    def test_empty_paragraphs_are_skipped(self) -> None:
        blank = _sample(titles=("Empty",), sentences=([" "],))

        self.assertEqual(seeder.collect_unique_paragraphs([blank]), {})


class EmbeddingRetryTests(unittest.TestCase):
    @patch(f"{MODULE}.time.sleep")
    @patch(f"{MODULE}.requests.post")
    def test_transient_failure_is_retried(self, post: Mock, sleep: Mock) -> None:
        # The old implementation returned from inside its except block, so the
        # retry loop never ran.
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
        # Returning [] is what let empty embeddings reach ChromaDB and is the
        # likely origin of missing_chroma_ids.txt.
        post.side_effect = RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "embedding failed after 3"):
            seeder.get_embedding("text")

    def test_failed_paragraph_is_reported_not_upserted(self) -> None:
        with patch(f"{MODULE}.get_embedding", side_effect=RuntimeError("nope")):
            collection = Mock()
            ok, message = seeder.process_paragraph("id", "Title", "Body", collection)

        self.assertFalse(ok)
        self.assertIn("Title", message)
        collection.upsert.assert_not_called()


class CollectionVersioningTests(unittest.TestCase):
    def test_collection_name_is_versioned_away_from_the_old_corpus(self) -> None:
        # The old corpus has the instruction baked into its document vectors;
        # querying it with the corrected query side would be a mismatch.
        self.assertTrue(seeder.COLLECTION_NAME.endswith("_v2"))


if __name__ == "__main__":
    unittest.main()
