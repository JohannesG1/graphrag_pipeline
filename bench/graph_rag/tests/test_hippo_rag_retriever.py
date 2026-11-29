import unittest

import requests

from hippoRagBenchmark.HippoRagRetriever import HippoRagRetriever


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.raise_for_status_called = False

    def raise_for_status(self):
        self.raise_for_status_called = True

    def json(self):
        return self.payload


class _FakeHttpClient:
    def __init__(self, payload):
        self.response = _FakeResponse(payload)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def _http_error(status_code):
    response = requests.Response()
    response.status_code = status_code
    return requests.exceptions.HTTPError(response=response)


class _FlakyHttpClient:
    """Raises `failures` times, then returns a working response."""

    def __init__(self, payload, failures, error_factory=None):
        self.payload = payload
        self.failures = failures
        self.error_factory = error_factory or (lambda: _http_error(500))
        self.calls = 0

    def post(self, url, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error_factory()
        return _FakeResponse(self.payload)


class HippoRagRetrieverTest(unittest.TestCase):
    def test_retrieve_calls_core_api_and_maps_ranked_chunks(self):
        client = _FakeHttpClient(
            {
                "question": "Where was Marie Curie born?",
                "context": "-----Sources-----\nMarie Curie was born in Warsaw.",
                "chunks": [
                    {
                        "chunk": {
                            "id": "chunk-1",
                            "document_id": "document-1",
                            "document_name": "Marie Curie",
                            "position": 3,
                            "text": "Marie Curie was born in Warsaw.",
                        },
                        "score": 0.42,
                        "supporting_entity_ids": ["entity-1"],
                    }
                ],
            }
        )
        retriever = HippoRagRetriever(
            base_url="http://core:8000/",
            timeout_seconds=15,
            http_client=client,
        )

        result = retriever.retrieve("Where was Marie Curie born?", topKDocuments=2)

        self.assertEqual(result.text, "Where was Marie Curie born?")
        self.assertEqual(len(result.textchunks), 1)
        self.assertEqual(result.textchunks[0].id, "chunk-1")
        self.assertEqual(result.textchunks[0].chunkNr, 3)
        self.assertEqual(result.textchunks[0].document, "Marie Curie")
        self.assertEqual(result.textchunks[0].meta["score"], 0.42)
        self.assertEqual(
            result.textchunks[0].meta["supporting_entity_ids"], ["entity-1"]
        )
        self.assertIsNone(result.message)

        self.assertEqual(len(client.calls), 1)
        url, kwargs = client.calls[0]
        self.assertEqual(url, "http://core:8000/hippoRag/retrieve")
        self.assertEqual(kwargs["json"]["top_k_chunks"], 2)
        self.assertEqual(kwargs["json"]["top_k_entities"], 60)
        self.assertIs(kwargs["json"]["enable_rerank"], True)
        self.assertEqual(kwargs["timeout"], 15)
        self.assertTrue(client.response.raise_for_status_called)

    def test_enable_rerank_defaults_to_true_and_is_overridable_via_constructor(self):
        client = _FakeHttpClient({"chunks": []})

        HippoRagRetriever(http_client=client).retrieve("Question")
        self.assertIs(client.calls[0][1]["json"]["enable_rerank"], True)

        HippoRagRetriever(http_client=client, enable_rerank=False).retrieve("Question")
        self.assertIs(client.calls[1][1]["json"]["enable_rerank"], False)

    def test_top_k_entities_defaults_and_is_overridable_via_constructor(self):
        client = _FakeHttpClient({"chunks": []})

        HippoRagRetriever(http_client=client).retrieve("Question")
        self.assertEqual(client.calls[0][1]["json"]["top_k_entities"], 60)

        HippoRagRetriever(http_client=client, top_k_entities=20).retrieve("Question")
        self.assertEqual(client.calls[1][1]["json"]["top_k_entities"], 20)

    def test_no_seed_entities_message_is_surfaced(self):
        client = _FakeHttpClient(
            {"chunks": [], "message": "No seed entities could be linked to the graph"}
        )

        result = HippoRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.textchunks, [])
        self.assertEqual(
            result.message, "No seed entities could be linked to the graph"
        )

    def test_invalid_request_is_rejected_before_http_call(self):
        client = _FakeHttpClient({"chunks": []})
        retriever = HippoRagRetriever(http_client=client)

        with self.assertRaises(ValueError):
            retriever.retrieve("   ")
        with self.assertRaises(ValueError):
            retriever.retrieve("Question", topKDocuments=0)

        self.assertEqual(client.calls, [])

    def test_missing_chunks_are_reported_as_invalid_response(self):
        client = _FakeHttpClient({"context": "No structured chunks"})

        with self.assertRaisesRegex(ValueError, "chunks list"):
            HippoRagRetriever(http_client=client).retrieve("Question")

    def test_retry_recovers_after_transient_server_errors(self):
        client = _FlakyHttpClient({"chunks": []}, failures=2)
        sleeps = []
        retriever = HippoRagRetriever(
            http_client=client, max_retries=3, sleep_fn=sleeps.append
        )

        retriever.retrieve("Question")

        self.assertEqual(client.calls, 3)
        self.assertEqual(len(sleeps), 2)

    def test_retry_raises_after_exhausting_max_attempts(self):
        client = _FlakyHttpClient({"chunks": []}, failures=99)
        retriever = HippoRagRetriever(
            http_client=client, max_retries=3, sleep_fn=lambda seconds: None
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            retriever.retrieve("Question")

        self.assertEqual(client.calls, 3)

    def test_getSomeStats_reflects_real_seed_entity_and_relation_counts(self):
        client = _FakeHttpClient(
            {
                "chunks": [],
                "seed_entities": [{"entity_id": "e1"}, {"entity_id": "e2"}],
                "entities": [{"entity_id": "e1"}, {"entity_id": "e2"}, {"entity_id": "e3"}],
                # Der gerenderte Faktenblock; frueher meldete der Adapter
                # hier fest 0, weil der Core gar keine Relationen lieferte.
                "relations": [{"relation_id": "r1"}, {"relation_id": "r2"}],
            }
        )

        result = HippoRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (2, 3, 2))

    def test_an_older_core_without_a_fact_block_still_reports_zero(self):
        client = _FakeHttpClient({"chunks": [], "entities": [{"entity_id": "e1"}]})

        result = HippoRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats()[2], 0)

    def test_getSomeStats_defaults_to_zero_when_fields_missing(self):
        client = _FakeHttpClient({"chunks": []})

        result = HippoRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 0, 0))

    def test_get_backend_name_returns_hippo(self):
        self.assertEqual(HippoRagRetriever().get_backend_name(), "hippo")

    def test_client_errors_are_not_retried(self):
        client = _FlakyHttpClient(
            {"chunks": []}, failures=99, error_factory=lambda: _http_error(400)
        )
        retriever = HippoRagRetriever(
            http_client=client, max_retries=3, sleep_fn=lambda seconds: None
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            retriever.retrieve("Question")

        self.assertEqual(client.calls, 1)



class HippoRagRetrieverRerankCandidatesTest(unittest.TestCase):
    def test_rerank_candidates_are_sent_when_configured(self):
        client = _FakeHttpClient({"chunks": []})
        HippoRagRetriever(http_client=client, rerank_candidates=25).retrieve(
            "Question"
        )
        self.assertEqual(client.calls[0][1]["json"]["top_k_rerank_candidates"], 25)

    def test_rerank_candidates_are_omitted_by_default(self):
        client = _FakeHttpClient({"chunks": []})
        HippoRagRetriever(http_client=client).retrieve("Question")
        self.assertNotIn("top_k_rerank_candidates", client.calls[0][1]["json"])

    def test_config_info_records_backend_rerank_and_candidate_pool(self):
        self.assertEqual(
            HippoRagRetriever(rerank_candidates=25).getConfigInfo(),
            "hippo_reranking_cand25_relexpanded40",
        )
        self.assertEqual(
            HippoRagRetriever().getConfigInfo(), "hippo_reranking_relexpanded40"
        )

    def test_config_info_keeps_the_backend_name_without_reranking(self):
        # Regression guard: the old expression evaluated to "" here, so
        # non-reranking runs wrote result files with an empty config slug.
        self.assertEqual(
            HippoRagRetriever(enable_rerank=False).getConfigInfo(),
            "hippo_relexpanded40",
        )

    def test_the_fact_block_is_always_named_and_reaches_the_core(self):
        # Immer im Namen, auch beim Default: Laeufe vor und nach dem
        # Faktenblock sind nicht vergleichbar und muessen sich am Dateinamen
        # unterscheiden lassen.
        self.assertEqual(
            HippoRagRetriever(
                enable_rerank=False, context_relations="none"
            ).getConfigInfo(),
            "hippo_relnone",
        )
        client = _FakeHttpClient({"chunks": []})
        HippoRagRetriever(
            http_client=client, context_relations="none",
            context_relation_limit=5,
        ).retrieve("Question")
        payload = client.calls[0][1]["json"]
        self.assertEqual(payload["context_relations"], "none")
        self.assertEqual(payload["context_relation_limit"], 5)

    def test_an_unknown_fact_block_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            HippoRagRetriever(context_relations="matched")
        with self.assertRaises(ValueError):
            HippoRagRetriever(context_relation_limit=-1)

if __name__ == "__main__":
    unittest.main()
