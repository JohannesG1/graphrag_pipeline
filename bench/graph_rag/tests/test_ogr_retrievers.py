from __future__ import annotations

import unittest

import requests

from hippoRag2OgrBenchmark.HippoRag2OgrRetriever import HippoRag2OgrRetriever
from lightRagOgrBenchmark.LightRagOgrRetriever import (
    LightRagOgrRetriever,
    gate_slug,
)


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


def _chunk(chunk_id="chunk-1", channels=("ppr",), assertion_ids=()):
    return {
        "chunk": {
            "id": chunk_id,
            "document_id": "doc-1",
            "document_name": "Doc One",
            "position": 0,
            "text": "chunk text",
        },
        "score": 0.5,
        "channels": list(channels),
        "assertion_ids": list(assertion_ids),
    }


def _diagnostics(**overrides):
    payload = {
        "enabled": True,
        "relation_ids_seen": 2,
        "assertions_loaded": 7,
        "assertions_admitted": 3,
        "rejected_unverified": 3,
        "rejected_validation": 1,
        "rejected_predicate": 0,
        "chunk_candidates": 2,
        "chunks_injected": 1,
        "fallback_reason": None,
    }
    payload.update(overrides)
    return payload


def _light_payload(**overrides):
    payload = {
        "question": "Question",
        "chunks": [_chunk(), _chunk("chunk-2", ("ontology",), ("a1",))],
        "context": "context",
        "entities": [
            {"matched_by": ["low-level-vector"]},
            {"matched_by": ["relation-endpoint"]},
        ],
        "relations": [{"id": "rel-1"}],
        "ontology": _diagnostics(),
    }
    payload.update(overrides)
    return payload


def _hippo_payload(**overrides):
    payload = {
        "question": "Question",
        "chunks": [_chunk(), _chunk("chunk-2", ("ontology",), ("a1",))],
        "context": "context",
        "seed_nodes": [{"node_id": "n1"}, {"node_id": "n2"}],
        "entities": [{"entity_id": "e1"}],
        "triples": [{"kept": True}, {"kept": False}],
        # Der gerenderte Faktenblock; er, nicht `triples`, wird als
        # Relationszahl gemeldet.
        "relations": [{"relation_id": "r1", "origin": "matched"}],
        "ontology": _diagnostics(),
    }
    payload.update(overrides)
    return payload


class GateSlugTests(unittest.TestCase):
    """Der Slug muss jede Zelle eindeutig benennen, sonst überschreiben sich
    zwei Läufe still gegenseitig."""

    def test_disabled_channel_is_the_control_cell(self) -> None:
        self.assertEqual(gate_slug(False, True, False, False), "off")

    def test_no_relaxation_is_strict(self) -> None:
        self.assertEqual(gate_slug(True, True, False, False), "strict")

    def test_each_relaxation_has_its_own_code(self) -> None:
        self.assertEqual(gate_slug(True, False, False, False), "u")
        self.assertEqual(gate_slug(True, True, True, False), "p")
        self.assertEqual(gate_slug(True, True, False, True), "d")

    def test_combined_relaxations_stay_distinguishable(self) -> None:
        self.assertEqual(gate_slug(True, False, True, True), "upd")

    def test_control_slug_ignores_gate_settings(self) -> None:
        self.assertEqual(gate_slug(False, False, True, True), "off")


class LightRagOgrRetrieverTests(unittest.TestCase):
    def _retriever(self, payload=None, **overrides):
        client = _FakeHttpClient(payload or _light_payload())
        defaults = dict(http_client=client, verbose=False)
        defaults.update(overrides)
        return LightRagOgrRetriever(**defaults), client

    def test_config_slug_contains_mode_and_gate(self) -> None:
        retriever, _ = self._retriever()

        self.assertEqual(
            retriever.getConfigInfo(), "lightOgr_reranking_strict_mix"
        )

    def test_control_cell_has_its_own_slug(self) -> None:
        retriever, _ = self._retriever(enable_ontology_channel=False)

        self.assertEqual(retriever.getConfigInfo(), "lightOgr_reranking_off_mix")

    def test_specificity_is_part_of_the_slug(self) -> None:
        retriever, _ = self._retriever(use_specificity_weighting=True)

        self.assertTrue(retriever.getConfigInfo().endswith("_mix_specificity"))

    def test_every_switch_reaches_the_endpoint(self) -> None:
        retriever, client = self._retriever(
            require_grounded=False, allow_fallback_predicate=True
        )

        retriever.retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/lightRagOgr/retrieve"))
        self.assertFalse(kwargs["json"]["require_grounded"])
        self.assertTrue(kwargs["json"]["allow_fallback_predicate"])
        self.assertTrue(kwargs["json"]["enable_ontology_channel"])
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)

    def test_diagnostics_are_carried_into_the_result(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.ontology["assertions_admitted"], 3)
        self.assertEqual(result.ontology["chunks_injected"], 1)

    def test_channel_membership_survives_per_chunk(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.textchunks[1].meta["channels"], ["ontology"])
        self.assertEqual(result.textchunks[1].meta["assertion_ids"], ["a1"])

    def test_counters_match_the_light_rag_adapter_semantics(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.getSomeStats(), (1, 2, 1))

    def test_missing_diagnostics_are_tolerated(self) -> None:
        retriever, _ = self._retriever(_light_payload(ontology=None))

        self.assertIsNone(retriever.retrieve("Question").ontology)

    def test_server_error_is_retried(self) -> None:
        client = _FailingHttpClient(_light_payload(), failures=2)
        retriever = LightRagOgrRetriever(
            http_client=client, sleep_fn=lambda _: None, verbose=False
        )

        retriever.retrieve("Question")

        self.assertEqual(client.calls, 3)

    def test_client_error_is_not_retried(self) -> None:
        client = _FailingHttpClient(
            _light_payload(), failures=1, status_code=422
        )
        retriever = LightRagOgrRetriever(
            http_client=client, sleep_fn=lambda _: None, verbose=False
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            retriever.retrieve("Question")
        self.assertEqual(client.calls, 1)

    def test_empty_question_is_rejected(self) -> None:
        retriever, _ = self._retriever()

        with self.assertRaises(ValueError):
            retriever.retrieve("   ")

    def test_missing_chunks_list_is_rejected(self) -> None:
        retriever, _ = self._retriever({"question": "Question"})

        with self.assertRaises(ValueError):
            retriever.retrieve("Question")


class HippoRag2OgrRetrieverTests(unittest.TestCase):
    def _retriever(self, payload=None, **overrides):
        client = _FakeHttpClient(payload or _hippo_payload())
        defaults = dict(http_client=client, verbose=False)
        defaults.update(overrides)
        return HippoRag2OgrRetriever(**defaults), client

    def test_config_slug(self) -> None:
        retriever, _ = self._retriever()

        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2Ogr_reranking_strict_relexpanded40",
        )

    def test_budget_normalization_is_its_own_cell(self) -> None:
        retriever, _ = self._retriever(normalize_candidate_budget=True)

        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2Ogr_reranking_strict_budget_relexpanded40",
        )

    def test_filter_ablation_stays_distinguishable(self) -> None:
        retriever, _ = self._retriever(enable_triple_filter=False)

        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2Ogr_reranking_nofilter_strict_relexpanded40",
        )

    def test_every_switch_reaches_the_endpoint(self) -> None:
        retriever, client = self._retriever(
            enable_ontology_channel=False, normalize_candidate_budget=True
        )

        retriever.retrieve("Question")

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/hippoRag2Ogr/retrieve"))
        self.assertFalse(kwargs["json"]["enable_ontology_channel"])
        self.assertTrue(kwargs["json"]["normalize_candidate_budget"])

    def test_only_kept_triples_are_counted(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.getSomeStats(), (2, 1, 1))

    def test_diagnostics_are_carried_into_the_result(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.ontology["rejected_unverified"], 3)

    def test_message_is_preserved(self) -> None:
        retriever, _ = self._retriever(
            _hippo_payload(message="No triples could be linked")
        )

        self.assertEqual(
            retriever.retrieve("Question").message,
            "No triples could be linked",
        )


if __name__ == "__main__":
    unittest.main()
