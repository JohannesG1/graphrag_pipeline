from __future__ import annotations

import unittest

import requests

from lightRag2Benchmark.LightRag2Retriever import LightRag2Retriever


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
                "score": 0.62,
                "supporting_item_ids": ["e1", "e2"],
                "source": "graph",
            }
        ],
        "entities": [
            {"entity": {"id": "e1"}, "matched_by": ["low-level-vector"]},
            {"entity": {"id": "e2"}, "matched_by": ["relation-endpoint"]},
            {"entity": {"id": "e3"}, "matched_by": ["low-level-vector",
                                                    "convergence:2"]},
        ],
        "relations": [{"relation": {"id": "r1"}}],
        "context": "ctx",
    }
    payload.update(overrides)
    return payload


class LightRag2RetrieverTests(unittest.TestCase):
    def test_posts_to_the_lightrag2_endpoint(self):
        client = _FakeHttpClient(_payload())

        LightRag2Retriever(http_client=client).retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/lightRag2/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)

    def test_all_three_switches_are_forwarded(self):
        client = _FakeHttpClient(_payload())

        LightRag2Retriever(
            http_client=client,
            enable_seed_filtering=True,
            enable_convergence_bonus=False,
            enable_support_weighting=False,
        ).retrieve("Question")

        body = client.calls[0][1]["json"]
        self.assertTrue(body["enable_seed_filtering"])
        self.assertFalse(body["enable_convergence_bonus"])
        self.assertFalse(body["enable_support_weighting"])

    def test_chunks_carry_score_and_supporting_items(self):
        client = _FakeHttpClient(_payload())

        result = LightRag2Retriever(http_client=client).retrieve("Question")

        chunk = result.textchunks[0]
        self.assertEqual(chunk.document, "Doc One")
        self.assertEqual(chunk.meta["score"], 0.62)
        self.assertEqual(chunk.meta["supporting_item_ids"], ["e1", "e2"])
        self.assertEqual(result.context, "ctx")

    def test_seed_count_reflects_the_filtered_entry_entities(self):
        # Anders als beim Original ist das Seeding hier ein echter Schritt.
        client = _FakeHttpClient(_payload())

        result = LightRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (2, 3, 1))

    def test_stats_default_to_zero_when_fields_missing(self):
        client = _FakeHttpClient({"chunks": []})

        result = LightRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 0, 0))

    def test_missing_chunks_list_is_rejected(self):
        client = _FakeHttpClient({"entities": []})

        with self.assertRaisesRegex(ValueError, "chunks list"):
            LightRag2Retriever(http_client=client).retrieve("Question")

    def test_config_info_encodes_the_active_switches(self):
        # Vier Schalter: s = Seed lokal, r = Seed global, c = Konvergenz,
        # w = Support-Gewichtung.
        self.assertEqual(
            LightRag2Retriever().getConfigInfo(), "light2_reranking_srcw"
        )
        self.assertEqual(
            LightRag2Retriever(
                enable_rerank=False,
                enable_relation_seed_filtering=False,
                enable_convergence_bonus=False,
                enable_support_weighting=False,
            ).getConfigInfo(),
            "light2_s",
        )

    def test_control_condition_is_named_base(self):
        # Kontrollbedingung ist *jeder* Schalter aus; seit der globale Pfad
        # eigenstaendig schaltbar ist, gehoert er dazu. Waere er weiterhin an,
        # hiesse die Kontrollzelle still `light2_r` und waere keine Kontrolle.
        self.assertEqual(
            LightRag2Retriever(
                enable_rerank=False,
                enable_seed_filtering=False,
                enable_relation_seed_filtering=False,
                enable_convergence_bonus=False,
                enable_support_weighting=False,
            ).getConfigInfo(),
            "light2_base",
        )

    def test_every_ablation_cell_has_a_distinct_name(self):
        configs = {
            LightRag2Retriever(
                enable_seed_filtering=seed,
                enable_convergence_bonus=convergence,
                enable_support_weighting=support,
            ).getConfigInfo()
            for seed in (True, False)
            for convergence in (True, False)
            for support in (True, False)
        }

        self.assertEqual(len(configs), 8)

    def test_server_errors_are_retried(self):
        client = _FailingHttpClient(_payload(), failures=2)

        result = LightRag2Retriever(
            http_client=client, sleep_fn=lambda _seconds: None
        ).retrieve("Question")

        self.assertEqual(client.calls, 3)
        self.assertEqual(len(result.textchunks), 1)

    def test_client_errors_are_not_retried(self):
        client = _FailingHttpClient(_payload(), failures=1, status_code=404)

        with self.assertRaises(requests.exceptions.HTTPError):
            LightRag2Retriever(
                http_client=client, sleep_fn=lambda _seconds: None
            ).retrieve("Question")

        self.assertEqual(client.calls, 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            LightRag2Retriever().retrieve("   ")


if __name__ == "__main__":
    unittest.main()
