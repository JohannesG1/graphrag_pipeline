from __future__ import annotations

import unittest

import requests

from pathRagBenchmark.PathRagRetriever import PathRagRetriever


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _FakeHttpClient:
    def __init__(self, payload):
        self.response = _FakeResponse(payload)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


class _FailingHttpClient:
    """Raises `failures` times, then returns a working response."""

    def __init__(self, payload, failures, status_code=500):
        self.payload = payload
        self.failures = failures
        self.status_code = status_code
        self.calls = 0

    def post(self, url, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.exceptions.HTTPError(response=response)
        return _FakeResponse(self.payload)


def _payload(**overrides):
    payload = {
        "question": "Question",
        "chunks": [
            {
                "chunk": {
                    "id": "chunk-1",
                    "document_id": "doc-1",
                    "document_name": "Doc One",
                    "position": 0,
                    "text": "chunk text",
                },
                "score": 0.42,
            }
        ],
        "nodes": [{"entity_id": "e1"}, {"entity_id": "e3"}],
        # Two paths sharing e2: four distinct entities, three hops in total.
        "paths": [
            {"entity_ids": ["e1", "e2", "e3"], "reliability": 0.6},
            {"entity_ids": ["e2", "e4"], "reliability": 0.3},
        ],
        "context": "ctx",
    }
    payload.update(overrides)
    return payload


class PathRagRetrieverTests(unittest.TestCase):
    def test_posts_to_the_pathrag_endpoint(self):
        client = _FakeHttpClient(_payload())

        PathRagRetriever(http_client=client).retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/pathRag/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertEqual(kwargs["json"]["top_k_paths"], 15)
        self.assertEqual(kwargs["json"]["top_k_nodes"], 40)

    def test_path_budget_is_forwarded(self):
        client = _FakeHttpClient(_payload())

        PathRagRetriever(http_client=client, top_k_paths=30).retrieve("Question")

        self.assertEqual(client.calls[0][1]["json"]["top_k_paths"], 30)

    def test_chunks_are_mapped_with_document_title_and_score(self):
        client = _FakeHttpClient(_payload())

        result = PathRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(len(result.textchunks), 1)
        chunk = result.textchunks[0]
        self.assertEqual(chunk.document, "Doc One")
        self.assertEqual(chunk.text, "chunk text")
        self.assertEqual(chunk.meta["score"], 0.42)
        self.assertEqual(result.context, "ctx")

    def test_stats_count_linked_nodes_path_entities_and_hops(self):
        # Entities are deduplicated across paths, relations are hops - a
        # three-entity path used two relations.
        client = _FakeHttpClient(_payload())

        result = PathRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (2, 4, 3))

    def test_stats_default_to_zero_when_fields_missing(self):
        client = _FakeHttpClient({"chunks": []})

        result = PathRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 0, 0))

    def test_message_without_paths_is_passed_through(self):
        client = _FakeHttpClient(
            _payload(paths=[], message="No relational path between the linked nodes")
        )

        result = PathRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(
            result.message, "No relational path between the linked nodes"
        )
        self.assertEqual(result.getSomeStats()[1:], (0, 0))

    def test_missing_chunks_list_is_rejected(self):
        client = _FakeHttpClient({"nodes": []})

        with self.assertRaisesRegex(ValueError, "chunks list"):
            PathRagRetriever(http_client=client).retrieve("Question")

    def test_config_info_records_backend_and_switches(self):
        self.assertEqual(PathRagRetriever().getConfigInfo(), "path_reranking")
        self.assertEqual(
            PathRagRetriever(enable_rerank=False).getConfigInfo(), "path"
        )
        self.assertEqual(
            PathRagRetriever(enable_rerank=False, top_k_paths=30).getConfigInfo(),
            "path_paths30",
        )
        self.assertEqual(
            PathRagRetriever(top_k_nodes=80).getConfigInfo(),
            "path_reranking_nodes80",
        )

    def test_config_info_stays_unique_per_sweep_cell(self):
        # Two cells writing the same filename would silently lose a result.
        configs = {
            PathRagRetriever().getConfigInfo(),
            PathRagRetriever(enable_rerank=False).getConfigInfo(),
            PathRagRetriever(top_k_paths=30).getConfigInfo(),
            PathRagRetriever(top_k_nodes=80).getConfigInfo(),
        }
        self.assertEqual(len(configs), 4)

    def test_server_errors_are_retried(self):
        client = _FailingHttpClient(_payload(), failures=2)

        result = PathRagRetriever(
            http_client=client, sleep_fn=lambda _seconds: None
        ).retrieve("Question")

        self.assertEqual(client.calls, 3)
        self.assertEqual(len(result.textchunks), 1)

    def test_client_errors_are_not_retried(self):
        client = _FailingHttpClient(_payload(), failures=1, status_code=404)

        with self.assertRaises(requests.exceptions.HTTPError):
            PathRagRetriever(
                http_client=client, sleep_fn=lambda _seconds: None
            ).retrieve("Question")

        self.assertEqual(client.calls, 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            PathRagRetriever().retrieve("   ")


if __name__ == "__main__":
    unittest.main()
