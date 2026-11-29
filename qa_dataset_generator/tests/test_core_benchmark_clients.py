from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_retrieval import retrieve_passage_ids


def response(payload: dict) -> Mock:
    result = Mock()
    result.raise_for_status.return_value = None
    result.json.return_value = payload
    return result


class RetrievalClientTests(unittest.TestCase):
    @patch("benchmark_retrieval.requests.post")
    def test_extracts_lightrag_document_names(self, post: Mock) -> None:
        post.return_value = response(
            {
                "chunks": [
                    {"chunk": {"document_name": "passage-a"}},
                    {"chunk": {"document_name": "passage-b"}},
                ]
            }
        )

        passage_ids = retrieve_passage_ids(
            base_url="http://core",
            backend="light",
            question="Frage?",
            k=2,
            timeout_seconds=1,
        )

        self.assertEqual(passage_ids, ["passage-a", "passage-b"])
        self.assertEqual(post.call_args.kwargs["json"]["top_k_chunks"], 2)


if __name__ == "__main__":
    unittest.main()
