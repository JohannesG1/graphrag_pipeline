from __future__ import annotations

import unittest

import requests

from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever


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
        "seed_nodes": [{"node_id": "e1"}, {"node_id": "chunk-1"}],
        "entities": [{"entity_id": "e1"}, {"entity_id": "e2"}, {"entity_id": "e3"}],
        "triples": [{"relation_id": "r1", "kept": True},
                    {"relation_id": "r2", "kept": False}],
        # Der gerenderte Faktenblock. `triples` beschreibt den Abgleich vor
        # dem Filter, `relations` das, was tatsaechlich im Prompt steht - nur
        # das wird gezaehlt.
        "relations": [
            {"relation_id": "r1", "origin": "matched"},
            {"relation_id": "r7", "origin": "expanded"},
            {"relation_id": "r8", "origin": "expanded"},
        ],
        "context": "ctx",
    }
    payload.update(overrides)
    return payload


class HippoRag2RetrieverTests(unittest.TestCase):
    def test_posts_to_the_hipporag2_endpoint(self):
        client = _FakeHttpClient(_payload())

        HippoRag2Retriever(http_client=client).retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/hippoRag2/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertTrue(kwargs["json"]["enable_triple_filter"])

    def test_triple_filter_can_be_switched_off(self):
        client = _FakeHttpClient(_payload())

        HippoRag2Retriever(
            http_client=client, enable_triple_filter=False
        ).retrieve("Question")

        self.assertFalse(client.calls[0][1]["json"]["enable_triple_filter"])

    def test_chunks_are_mapped_with_document_title_and_score(self):
        client = _FakeHttpClient(_payload())

        result = HippoRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(len(result.textchunks), 1)
        chunk = result.textchunks[0]
        self.assertEqual(chunk.document, "Doc One")
        self.assertEqual(chunk.text, "chunk text")
        self.assertEqual(chunk.meta["score"], 0.42)
        self.assertEqual(result.context, "ctx")

    def test_stats_count_what_actually_reaches_the_prompt(self):
        # Gezaehlt wird der gerenderte Faktenblock, nicht die gefilterten
        # Tripel: die beschrieben den Walk und waren mit LightRAGs
        # Relationszahl deshalb nicht vergleichbar.
        client = _FakeHttpClient(_payload())

        result = HippoRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (2, 3, 3))

    def test_relation_count_is_zero_without_a_fact_block(self):
        client = _FakeHttpClient(_payload(relations=[]))

        result = HippoRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats()[2], 0)

    def test_stats_default_to_zero_when_fields_missing(self):
        client = _FakeHttpClient({"chunks": []})

        result = HippoRag2Retriever(http_client=client).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (0, 0, 0))

    def test_missing_chunks_list_is_rejected(self):
        client = _FakeHttpClient({"seed_nodes": []})

        with self.assertRaisesRegex(ValueError, "chunks list"):
            HippoRag2Retriever(http_client=client).retrieve("Question")

    def test_config_info_records_backend_and_switches(self):
        self.assertEqual(
            HippoRag2Retriever().getConfigInfo(), "hippo2_reranking_relexpanded40"
        )
        self.assertEqual(
            HippoRag2Retriever(enable_triple_filter=False).getConfigInfo(),
            "hippo2_reranking_nofilter_relexpanded40",
        )
        self.assertEqual(
            HippoRag2Retriever(enable_rerank=False).getConfigInfo(),
            "hippo2_relexpanded40",
        )

    def test_entity_limit_distinguishes_results_and_reaches_the_core(self):
        names = []
        for limit in (20, 40, 60):
            with self.subTest(limit=limit):
                client = _FakeHttpClient(_payload())
                retriever = HippoRag2Retriever(http_client=client, top_k_entities=limit)
                retriever.retrieve("Question")
                self.assertEqual(client.calls[0][1]["json"]["top_k_entities"], limit)
                names.append(retriever.getConfigInfo())
        self.assertEqual(len(set(names)), 3)
        self.assertIn("_ent20", names[0])
        self.assertIn("_ent40", names[1])
        self.assertEqual(names[2], "hippo2_reranking_relexpanded40")

    def test_the_fact_block_is_always_named(self):
        # Anders als die Seeding-Stellschrauben steht der Modus *immer* im
        # Namen, auch beim Default: die Zahlen aus Laeufen vor dem Faktenblock
        # sind mit denen danach nicht vergleichbar, und ein gleichlautender
        # Dateiname wuerde genau das verschleiern.
        self.assertEqual(
            HippoRag2Retriever(
                enable_rerank=False, context_relations="none"
            ).getConfigInfo(),
            "hippo2_relnone",
        )
        self.assertEqual(
            HippoRag2Retriever(
                enable_rerank=False, context_relations="matched"
            ).getConfigInfo(),
            "hippo2_relmatched40",
        )
        self.assertEqual(
            HippoRag2Retriever(
                enable_rerank=False, context_relation_limit=10
            ).getConfigInfo(),
            "hippo2_relexpanded10",
        )

    def test_the_fact_block_mode_reaches_the_core(self):
        client = _FakeHttpClient(_payload())
        HippoRag2Retriever(
            http_client=client, context_relations="matched",
            context_relation_limit=12,
        ).retrieve("q")

        payload = client.calls[0][1]["json"]
        self.assertEqual(payload["context_relations"], "matched")
        self.assertEqual(payload["context_relation_limit"], 12)

    def test_an_unknown_fact_block_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            HippoRag2Retriever(context_relations="everything")
        with self.assertRaises(ValueError):
            HippoRag2Retriever(context_relation_limit=-1)

    def test_seeding_knobs_only_appear_when_set(self):
        # Die Kontrollzelle muss ihren alten Namen behalten, sonst sind die
        # bestehenden Ergebnisdateien nicht mehr zuzuordnen.
        self.assertEqual(
            HippoRag2Retriever(enable_rerank=False).getConfigInfo(),
            "hippo2_relexpanded40",
        )
        retriever = HippoRag2Retriever(
            enable_rerank=False,
            passage_node_weight=15.0,
            top_k_seed_passages=2000,
            relation_edge_weight_mode="constant",
            specificity_exponent=0.5,
        )
        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2_relexpanded40_sp2000_pw15_edgeconstant_spec0p5",
        )

    def test_unset_seeding_knobs_stay_out_of_the_payload(self):
        client = _FakeHttpClient(_payload())
        HippoRag2Retriever(http_client=client).retrieve("q")

        payload = client.calls[0][1]["json"]
        for name in (
            "linking_top_k",
            "top_k_seed_passages",
            "passage_node_weight",
            "passage_score_normalization",
            "relation_edge_weight_mode",
            "specificity_exponent",
            "passage_instruction",
        ):
            self.assertNotIn(name, payload)

    def test_set_seeding_knobs_reach_the_core(self):
        client = _FakeHttpClient(_payload())
        HippoRag2Retriever(
            http_client=client,
            linking_top_k=20,
            passage_node_weight=5.0,
            passage_score_normalization="max",
            passage_instruction="baseline",
        ).retrieve("q")

        payload = client.calls[0][1]["json"]
        self.assertEqual(payload["linking_top_k"], 20)
        self.assertEqual(payload["passage_node_weight"], 5.0)
        self.assertEqual(payload["passage_score_normalization"], "max")
        self.assertEqual(payload["passage_instruction"], "baseline")

    def test_server_errors_are_retried(self):
        client = _FailingHttpClient(_payload(), failures=2)

        result = HippoRag2Retriever(
            http_client=client, sleep_fn=lambda _seconds: None
        ).retrieve("Question")

        self.assertEqual(client.calls, 3)
        self.assertEqual(len(result.textchunks), 1)

    def test_client_errors_are_not_retried(self):
        client = _FailingHttpClient(_payload(), failures=1, status_code=404)

        with self.assertRaises(requests.exceptions.HTTPError):
            HippoRag2Retriever(
                http_client=client, sleep_fn=lambda _seconds: None
            ).retrieve("Question")

        self.assertEqual(client.calls, 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            HippoRag2Retriever().retrieve("   ")


if __name__ == "__main__":
    unittest.main()
