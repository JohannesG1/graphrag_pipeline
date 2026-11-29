from __future__ import annotations

import unittest

import requests

from qasaBenchmark.QasaRetriever import QasaRetriever


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return FakeResponse(self.payload)


def _payload():
    return {
        "question": "Question",
        "seeds": [{"entity_id": "e-a"}],
        "entities": [{"entity": {"id": "e-a"}}],
        "paths": [{"relation_ids": ["r-ab", "r-bc"]}],
        # Der flache Relationsblock. `r-ab` steht schon in einem Pfad und darf
        # die Zahl nicht doppelt erhoehen, `r-cd` ist neu.
        "relations": [
            {"relation_id": "r-ab"},
            {"relation_id": "r-cd"},
        ],
        "chunks": [
            {
                "chunk": {
                    "id": "chunk-a",
                    "document_id": "doc-a",
                    "document_name": "Document A",
                    "position": 0,
                    "text": "Evidence",
                },
                "score": 0.8,
                "vector_score": 0.9,
                "supporting_entity_ids": ["e-a"],
                "supporting_relation_ids": ["r-ab"],
            }
        ],
        "context": "QASA context",
        "message": None,
    }


class TimingOutClient:
    def __init__(self):
        self.calls = 0

    def post(self, url, **kwargs):
        self.calls += 1
        raise requests.exceptions.ReadTimeout("read timed out")


class QasaRetryPolicyTest(unittest.TestCase):
    def test_read_timeout_is_not_retried_by_default(self):
        client = TimingOutClient()
        retriever = QasaRetriever(http_client=client, sleep_fn=lambda _: None)

        with self.assertRaises(requests.exceptions.ReadTimeout):
            retriever.retrieve("Wer ist aelter?")

        # Ein Read-Timeout heisst, dass der Server noch rechnet. Ein zweiter
        # Versuch legt eine weitere Anfrage obendrauf; bei n Workern werden
        # aus n blockierten Anfragen 2n und 3n.
        self.assertEqual(client.calls, 1)

    def test_read_timeout_is_retried_only_when_explicitly_enabled(self):
        client = TimingOutClient()
        retriever = QasaRetriever(
            http_client=client,
            retry_on_read_timeout=True,
            sleep_fn=lambda _: None,
        )

        with self.assertRaises(requests.exceptions.ReadTimeout):
            retriever.retrieve("Wer ist aelter?")

        self.assertEqual(client.calls, 3)


class QasaBenchmarkRetrieverTest(unittest.TestCase):
    def test_posts_qasa_configuration_and_maps_the_response(self):
        client = FakeClient(_payload())
        retriever = QasaRetriever(http_client=client, enable_rerank=True)

        result = retriever.retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/qasa/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertTrue(kwargs["json"]["enable_gate"])
        self.assertEqual(result.context, "QASA context")
        self.assertEqual(result.textchunks[0].document, "Document A")
        # Vereinigung aus Pfadkanten (r-ab, r-bc) und Relationsblock (r-cd).
        self.assertEqual(result.getSomeStats(), (1, 1, 3))

    def test_search_hint_ablation_is_sent_and_named(self):
        """Der Rueckfallvektor der Referenz nutzt name plus Kontextwoerter."""
        client = FakeClient(_payload())
        QasaRetriever(http_client=client, use_search_hints=False).retrieve(
            "Question", topKDocuments=2
        )

        self.assertFalse(client.calls[0][1]["json"]["use_search_hints"])
        self.assertEqual(
            QasaRetriever(use_search_hints=False).getConfigInfo(),
            "qasa_gate_nohint_relexpanded40",
        )

    def test_gate_ablation_has_a_distinct_configuration_name(self):
        self.assertEqual(
            QasaRetriever().getConfigInfo(), "qasa_gate_relexpanded40"
        )
        self.assertEqual(
            QasaRetriever(enable_gate=False).getConfigInfo(),
            "qasa_uniform_relexpanded40",
        )
        self.assertEqual(
            QasaRetriever(enable_rerank=True).getConfigInfo(),
            "qasa_gate_reranking_relexpanded40",
        )

    def test_the_relation_block_is_sent_and_named(self):
        # QASA trug Relationen bisher nur innerhalb der Pfade; Kanten
        # ausserhalb der top-k Pfade erreichten den Prompt nie.
        client = FakeClient(_payload())
        QasaRetriever(http_client=client, context_relation_limit=15).retrieve(
            "Question"
        )
        payload = client.calls[0][1]["json"]
        self.assertEqual(payload["context_relations"], "expanded")
        self.assertEqual(payload["context_relation_limit"], 15)

        self.assertEqual(
            QasaRetriever(context_relations="none").getConfigInfo(),
            "qasa_gate_relnone",
        )

    def test_the_relation_count_degrades_to_the_path_edges(self):
        # Kontrollzelle: ohne Relationsblock bleibt exakt die alte Zahl.
        payload = _payload()
        payload["relations"] = []
        client = FakeClient(payload)

        result = QasaRetriever(
            http_client=client, context_relations="none"
        ).retrieve("Question")

        self.assertEqual(result.getSomeStats(), (1, 1, 2))

    def test_an_unknown_relation_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            QasaRetriever(context_relations="matched")
        with self.assertRaises(ValueError):
            QasaRetriever(context_relation_limit=-1)

    def test_optional_rerank_budget_is_only_sent_when_set(self):
        first = FakeClient(_payload())
        QasaRetriever(http_client=first).retrieve("Question")
        self.assertNotIn("top_k_rerank_candidates", first.calls[0][1]["json"])

        second = FakeClient(_payload())
        QasaRetriever(
            http_client=second, top_k_rerank_candidates=20
        ).retrieve("Question")
        self.assertEqual(
            second.calls[0][1]["json"]["top_k_rerank_candidates"], 20
        )

    def test_invalid_input_is_rejected_before_http(self):
        client = FakeClient(_payload())
        retriever = QasaRetriever(http_client=client)
        with self.assertRaises(ValueError):
            retriever.retrieve("   ")
        with self.assertRaises(ValueError):
            retriever.retrieve("Question", topKDocuments=0)
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
