from __future__ import annotations

import os
import unittest
from unittest import mock

from lightRagOgr2Benchmark.LightRagOgr2Retriever import (
    LightRagOgr2Retriever,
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


def _payload():
    return {
        "question": "Question",
        "chunks": [
            {
                "chunk": {
                    "id": "chunk-ontology",
                    "document_id": "doc-1",
                    "document_name": "Document",
                    "position": 2,
                    "text": "Ontology evidence",
                },
                "score": 0.91,
                "supporting_item_ids": ["rel-1"],
                "source": "graph",
                "channels": ["ontology"],
                "assertion_ids": ["assertion-1"],
                "ontology_score": 0.73,
            }
        ],
        "context": "context",
        "entities": [{"matched_by": ["low-level-vector"]}],
        "relations": [{"id": "rel-1"}],
        "ontology": {
            "enabled": True,
            "native_candidates": 20,
            "ontology_overlap_candidates": 7,
            "ontology_novel_candidates": 3,
            "ontology_candidates_appended": 3,
            "chunks_injected": 1,
            "fallback_reason": None,
        },
    }


class LightRagOgr2RetrieverTests(unittest.TestCase):
    def _retriever(self, **overrides):
        client = _FakeHttpClient(_payload())
        defaults = {"http_client": client, "verbose": False}
        defaults.update(overrides)
        return LightRagOgr2Retriever(**defaults), client

    def test_config_slug_names_the_new_strategy_and_limits(self) -> None:
        retriever, _ = self._retriever()

        self.assertEqual(
            retriever.getConfigInfo(),
            "lightOgr2_reranking_strict_mix_oc12_os0p05",
        )

    def test_disabled_channel_omits_irrelevant_ontology_limits(self) -> None:
        retriever, _ = self._retriever(enable_ontology_channel=False)

        self.assertEqual(
            retriever.getConfigInfo(),
            "lightOgr2_reranking_off_mix",
        )

    def test_validation_gate_ablation_has_a_distinct_slug(self) -> None:
        retriever, _ = self._retriever(allow_validation_fallback=False)

        self.assertTrue(retriever.getConfigInfo().endswith("_validonly"))

    def test_every_ogr2_switch_reaches_the_new_endpoint(self) -> None:
        retriever, client = self._retriever(
            allow_validation_fallback=False,
            max_ontology_candidates=7,
            min_ontology_score=0.2,
        )

        retriever.retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/lightRagOgr2/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertFalse(kwargs["json"]["allow_validation_fallback"])
        self.assertEqual(kwargs["json"]["max_ontology_candidates"], 7)
        self.assertAlmostEqual(kwargs["json"]["min_ontology_score"], 0.2)

    def test_response_preserves_ogr2_metadata_and_diagnostics(self) -> None:
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.textchunks[0].meta["channels"], ["ontology"])
        self.assertEqual(
            result.textchunks[0].meta["assertion_ids"], ["assertion-1"]
        )
        self.assertAlmostEqual(
            result.textchunks[0].meta["ontology_score"], 0.73
        )
        self.assertEqual(result.ontology["ontology_candidates_appended"], 3)
        self.assertEqual(result.getSomeStats(), (1, 1, 1))

    def test_core_url_environment_variable_is_honored(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"GRAPHRAG_CORE_URL": "http://core.example:9000/"},
        ):
            retriever = LightRagOgr2Retriever(
                http_client=_FakeHttpClient(_payload()),
                verbose=False,
            )

        self.assertEqual(retriever.base_url, "http://core.example:9000")

    def test_invalid_ontology_limits_fail_before_the_http_call(self) -> None:
        with self.assertRaises(ValueError):
            self._retriever(max_ontology_candidates=-1)
        with self.assertRaises(ValueError):
            self._retriever(min_ontology_score=1.1)


if __name__ == "__main__":
    unittest.main()
