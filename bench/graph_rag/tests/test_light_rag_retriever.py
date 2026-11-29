import unittest

import requests

from lightRagOffTheShelveBenchmark.LightRagRetriever import (
    LightRagRetriever,
)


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
    """Raises `failures` times, then returns a working response - simulates
    a server that recovers after transient errors (5xx/timeouts/connection)."""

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


class LightRagRetrieverTest(unittest.TestCase):
    def test_retrieve_calls_core_api_and_maps_ranked_chunks(self):
        client = _FakeHttpClient(
            {
                "question": "Where was Marie Curie born?",
                "mode": "hybrid",
                "context": (
                    "-----Sources-----\nMarie Curie was born in Warsaw.\n"
                    "-----Entities-----\nMarie Curie: A physicist.\n"
                    "-----Relationships-----\n"
                    "Marie Curie <-> Warsaw: born in"
                ),
                "chunks": [
                    {
                        "chunk": {
                            "id": "chunk-1",
                            "document_id": "document-1",
                            "document_name": "Marie Curie",
                            "position": 3,
                            "text": "Marie Curie was born in Warsaw.",
                        },
                        "score": 0.93,
                        "supporting_item_ids": ["entity-1"],
                    }
                ],
            }
        )
        retriever = LightRagRetriever(
            base_url="http://core:8000/",
            timeout_seconds=15,
            http_client=client,
        )

        result = retriever.retrieve(
            "Where was Marie Curie born?", topKDocuments=2
        )

        self.assertEqual(result.text, "Where was Marie Curie born?")
        self.assertEqual(len(result.textchunks), 1)
        self.assertEqual(result.textchunks[0].id, "chunk-1")
        self.assertEqual(result.textchunks[0].chunkNr, 3)
        self.assertEqual(result.textchunks[0].document, "Marie Curie")
        self.assertEqual(
            result.textchunks[0].text,
            "Marie Curie was born in Warsaw.",
        )
        self.assertEqual(result.textchunks[0].meta["score"], 0.93)
        self.assertIn("-----Entities-----", result.toLlmContext())
        self.assertIn("Marie Curie <-> Warsaw", result.toLlmContext())

        self.assertEqual(len(client.calls), 1)
        url, kwargs = client.calls[0]
        self.assertEqual(url, "http://core:8000/lightRag/retrieve")
        self.assertEqual(kwargs["json"]["mode"], "mix")
        self.assertEqual(kwargs["json"]["top_k_chunks"], 2)
        self.assertTrue(kwargs["json"]["enable_rerank"])
        self.assertEqual(kwargs["timeout"], 15)
        self.assertTrue(client.response.raise_for_status_called)

    def test_mode_defaults_to_mix_and_is_overridable_via_constructor(self):
        client = _FakeHttpClient({"chunks": []})

        LightRagRetriever(http_client=client).retrieve("Question")
        self.assertEqual(client.calls[0][1]["json"]["mode"], "mix")

        LightRagRetriever(http_client=client, mode="hybrid").retrieve("Question")
        self.assertEqual(client.calls[1][1]["json"]["mode"], "hybrid")

    def test_specificity_weighting_defaults_to_false_and_is_overridable_via_constructor(
        self,
    ):
        client = _FakeHttpClient({"chunks": []})

        LightRagRetriever(http_client=client).retrieve("Question")
        self.assertIs(
            client.calls[0][1]["json"]["use_specificity_weighting"], False
        )

        LightRagRetriever(
            http_client=client, use_specificity_weighting=True
        ).retrieve("Question")
        self.assertIs(
            client.calls[1][1]["json"]["use_specificity_weighting"], True
        )

    def test_mode_and_specificity_weighting_are_mutable_for_sweeping_runs(self):
        # main.py sweeps both settings the same way it already sweeps
        # k/questions, by assigning these attributes directly between runs
        # instead of constructing a new retriever every time.
        client = _FakeHttpClient({"chunks": []})
        retriever = LightRagRetriever(http_client=client)

        retriever.mode = "local"
        retriever.use_specificity_weighting = True
        retriever.retrieve("Question")

        self.assertEqual(client.calls[0][1]["json"]["mode"], "local")
        self.assertIs(
            client.calls[0][1]["json"]["use_specificity_weighting"], True
        )

    def test_document_id_is_used_when_document_name_is_missing(self):
        client = _FakeHttpClient(
            {
                "chunks": [
                    {
                        "chunk": {
                            "id": "chunk-1",
                            "document_id": "document-1",
                            "position": 0,
                            "text": "Some text.",
                        },
                        "score": 0.5,
                    }
                ]
            }
        )

        result = LightRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.textchunks[0].document, "document-1")
        self.assertEqual(
            result.toLlmContext(),
            "Document [1]: Some text.\n",
        )

    def test_invalid_graph_context_is_rejected(self):
        client = _FakeHttpClient({"chunks": [], "context": {"invalid": True}})

        with self.assertRaisesRegex(ValueError, "invalid context"):
            LightRagRetriever(http_client=client).retrieve("Question")

    def test_invalid_request_is_rejected_before_http_call(self):
        client = _FakeHttpClient({"chunks": []})
        retriever = LightRagRetriever(http_client=client)

        with self.assertRaises(ValueError):
            retriever.retrieve("   ")
        with self.assertRaises(ValueError):
            retriever.retrieve("Question", topKDocuments=0)

        self.assertEqual(client.calls, [])

    def test_missing_chunks_are_reported_as_invalid_response(self):
        client = _FakeHttpClient({"context": "No structured chunks"})

        with self.assertRaisesRegex(ValueError, "chunks list"):
            LightRagRetriever(http_client=client).retrieve("Question")

    def test_retry_recovers_after_transient_server_errors(self):
        client = _FlakyHttpClient({"chunks": []}, failures=2)
        sleeps = []
        retriever = LightRagRetriever(
            http_client=client, max_retries=3, sleep_fn=sleeps.append
        )

        retriever.retrieve("Question")

        self.assertEqual(client.calls, 3)
        self.assertEqual(len(sleeps), 2)

    def test_retry_raises_after_exhausting_max_attempts(self):
        client = _FlakyHttpClient({"chunks": []}, failures=99)
        retriever = LightRagRetriever(
            http_client=client, max_retries=3, sleep_fn=lambda seconds: None
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            retriever.retrieve("Question")

        self.assertEqual(client.calls, 3)

    def test_client_errors_are_not_retried(self):
        client = _FlakyHttpClient(
            {"chunks": []}, failures=99, error_factory=lambda: _http_error(400)
        )
        retriever = LightRagRetriever(
            http_client=client, max_retries=3, sleep_fn=lambda seconds: None
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            retriever.retrieve("Question")

        self.assertEqual(client.calls, 1)

    def test_getSomeStats_reflects_real_entity_and_relation_counts(self):
        client = _FakeHttpClient(
            {
                "chunks": [],
                "entities": [{"entity": {}}, {"entity": {}}],
                "relations": [{"relation": {}}],
            }
        )

        result = LightRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 2, 1))

    def test_read_timeouts_and_gateway_timeouts_are_not_retried(self):
        for error in (requests.exceptions.ReadTimeout("still running"), _http_error(504)):
            with self.subTest(error=type(error).__name__):
                client = _FlakyHttpClient({"chunks": []}, failures=1, error_factory=lambda: error)
                sleeps = []
                retriever = LightRagRetriever(http_client=client, sleep_fn=sleeps.append)

                with self.assertRaises(type(error)):
                    retriever.retrieve("Question")

                self.assertEqual(client.calls, 1)
                self.assertEqual(sleeps, [])

    def test_connect_timeout_can_be_retried_before_the_request_reaches_core(self):
        client = _FlakyHttpClient(
            {"chunks": []}, failures=1,
            error_factory=lambda: requests.exceptions.ConnectTimeout("not connected"),
        )
        retriever = LightRagRetriever(http_client=client, sleep_fn=lambda seconds: None)

        retriever.retrieve("Question")

        self.assertEqual(client.calls, 2)

    def test_getSomeStats_defaults_to_zero_when_fields_missing(self):
        client = _FakeHttpClient({"chunks": []})

        result = LightRagRetriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 0, 0))

    def test_enable_rerank_defaults_to_true_and_is_overridable_via_constructor(self):
        client = _FakeHttpClient({"chunks": []})

        LightRagRetriever(http_client=client).retrieve("Question")
        self.assertIs(client.calls[0][1]["json"]["enable_rerank"], True)

        LightRagRetriever(http_client=client, enable_rerank=False).retrieve("Question")
        self.assertIs(client.calls[1][1]["json"]["enable_rerank"], False)

    def test_get_backend_name_returns_light(self):
        self.assertEqual(LightRagRetriever().get_backend_name(), "light")

    def test_connection_errors_are_retried(self):
        client = _FlakyHttpClient(
            {"chunks": []},
            failures=1,
            error_factory=lambda: requests.exceptions.ConnectionError("boom"),
        )
        retriever = LightRagRetriever(
            http_client=client, max_retries=3, sleep_fn=lambda seconds: None
        )

        retriever.retrieve("Question")

        self.assertEqual(client.calls, 2)


class ConfigInfoTests(unittest.TestCase):
    """Der Konfigurationsname muss jede Zelle eines Sweeps unterscheiden."""

    def test_the_control_cell_keeps_the_bare_backend_name(self) -> None:
        self.assertEqual(
            LightRagRetriever(enable_rerank=False).getConfigInfo(), "light"
        )

    def test_explicit_threshold_is_sent_and_distinguishes_result_files(self):
        client = _FakeHttpClient({"chunks": []})
        names = []
        for score in (0.0, 0.2, 0.6, 0.75, 1.0):
            retriever = LightRagRetriever(http_client=client, min_vector_score=score)
            retriever.retrieve("Question")
            self.assertEqual(client.calls[-1][1]["json"]["min_vector_score"], score)
            names.append(retriever.getConfigInfo())
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("minscore0p6", names[2])

    def test_invalid_threshold_is_rejected_by_the_adapter(self):
        for score in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                LightRagRetriever(min_vector_score=score)

    def test_mode_and_specificity_separate_two_otherwise_equal_cells(self) -> None:
        mix = LightRagRetriever(
            enable_rerank=False, use_specificity_weighting=True, mode="mix"
        )
        hybrid = LightRagRetriever(
            enable_rerank=False, use_specificity_weighting=True, mode="hybrid"
        )

        self.assertEqual(mix.getConfigInfo(), "light_specificity")
        self.assertEqual(hybrid.getConfigInfo(), "light_hybrid_specificity")

    def test_reranking_stays_the_first_slug(self) -> None:
        self.assertEqual(
            LightRagRetriever(mode="hybrid").getConfigInfo(), "light_reranking_hybrid"
        )


if __name__ == "__main__":
    unittest.main()
