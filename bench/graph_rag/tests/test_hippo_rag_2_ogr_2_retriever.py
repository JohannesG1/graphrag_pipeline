from __future__ import annotations

import unittest

from hippoRag2Ogr2Benchmark.HippoRag2Ogr2Retriever import (
    HippoRag2Ogr2Retriever,
)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Client:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _Response(self.payload)


def _payload():
    return {
        "question": "Question",
        "chunks": [
            {
                "chunk": {
                    "id": "onto",
                    "document_id": "doc",
                    "document_name": "Document",
                    "position": 1,
                    "text": "Evidence",
                },
                "score": 0.9,
                "channels": ["ontology"],
                "assertion_ids": ["a-1"],
                "path_ids": ["path-0"],
                "coverage_keys": ["path-0:step-1:anchor-e"],
                "ontology_score": 0.7,
                "hop_count": 2,
            }
        ],
        "context": "Context",
        "seed_nodes": [{"node_id": "e"}],
        "entities": [{"entity_id": "e"}],
        "triples": [{"relation_id": "r", "kept": True}],
        "ontology": {
            "enabled": True,
            "paths_evaluated": 1,
            "anchor_entity_ids": ["e"],
            "ontology_novel_candidates": 2,
            "ontology_candidates_appended": 2,
            "final_ontology_selected": 1,
        },
    }


class HippoRag2Ogr2AdapterTests(unittest.TestCase):
    def _retriever(self, **overrides):
        client = _Client(_payload())
        values = {"http_client": client, "verbose": False}
        values.update(overrides)
        return HippoRag2Ogr2Retriever(**values), client

    def test_config_names_strategy_and_safety_limits(self):
        retriever, _ = self._retriever()

        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2Ogr2_reranking_strict_oc8_os0p03_fq0p333333",
        )

    def test_disabled_channel_omits_inactive_limits(self):
        retriever, _ = self._retriever(enable_ontology_channel=False)

        self.assertEqual(
            retriever.getConfigInfo(), "hippo2Ogr2_reranking_off"
        )

    def test_all_switches_reach_only_the_new_endpoint(self):
        retriever, client = self._retriever(
            allow_validation_fallback=False,
            max_ontology_candidates=5,
            min_ontology_score=0.2,
            max_final_ontology_fraction=0.25,
        )

        retriever.retrieve("Question", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertTrue(url.endswith("/hippoRag2Ogr2/retrieve"))
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertFalse(kwargs["json"]["allow_validation_fallback"])
        self.assertEqual(kwargs["json"]["max_ontology_candidates"], 5)
        self.assertAlmostEqual(
            kwargs["json"]["max_final_ontology_fraction"], 0.25
        )

    def test_chunk_path_metadata_and_diagnostics_are_preserved(self):
        retriever, _ = self._retriever()

        result = retriever.retrieve("Question")

        self.assertEqual(result.textchunks[0].meta["channels"], ["ontology"])
        self.assertEqual(result.textchunks[0].meta["assertion_ids"], ["a-1"])
        self.assertEqual(result.textchunks[0].meta["path_ids"], ["path-0"])
        self.assertEqual(result.textchunks[0].meta["hop_count"], 2)
        self.assertEqual(result.ontology["final_ontology_selected"], 1)
        self.assertEqual(result.getSomeStats(), (1, 1, 1))

    def test_invalid_limits_fail_before_http(self):
        with self.assertRaises(ValueError):
            self._retriever(max_ontology_candidates=-1)
        with self.assertRaises(ValueError):
            self._retriever(min_ontology_score=1.1)
        with self.assertRaises(ValueError):
            self._retriever(max_final_ontology_fraction=1.1)


if __name__ == "__main__":
    unittest.main()

