from __future__ import annotations

import unittest
from unittest.mock import Mock

from indexingTypedBenchmark import AnswerTypeConfig, LightRagUnifiedRetriever
import run_hotpotqa


class UnifiedAdapterTests(unittest.TestCase):
    def test_http_contract_preserves_context_and_all_three_diagnostics(self):
        payload = {
            "chunks": [{"chunk": {"id": "c1", "document_id": "d1", "document_name": "Doc",
                                     "position": 0, "text": "Evidence"}, "score": 0.8}],
            "entities": [], "relations": [], "context": "Annotated evidence",
            "prior": {"completed_path_count": 1},
            "ontology": {"enabled": True, "chunks_injected": 1},
            "answer_type": {"types_rendered": True},
        }
        http = Mock()
        http.post.return_value.json.return_value = payload
        retriever = LightRagUnifiedRetriever(
            base_url="http://core", http_client=http, enable_rerank=False,
            enable_typed_query=False, enable_prior=False, enable_ontology_channel=False,
            min_vector_score=0.7, context_blocks="none",
            answer_type_config=AnswerTypeConfig(enabled=False),
        )
        result = retriever.retrieve("Question", topKDocuments=3)
        self.assertEqual(http.post.call_args.args[0], "http://core/indexingTyped/unified/lightRag/retrieve")
        request = http.post.call_args.kwargs["json"]
        self.assertEqual(request["top_k_chunks"], 3)
        self.assertEqual(request["mode"], "mix")
        self.assertEqual(request["context_blocks"], "none")
        self.assertEqual(request["min_vector_score"], 0.7)
        for flag in ("enable_rerank", "enable_typed_query", "enable_prior", "enable_ontology_channel"):
            self.assertFalse(request[flag])
        self.assertFalse(request["answer_type"]["enabled"])
        self.assertEqual(result.context, payload["context"])
        for field in ("prior", "ontology", "answer_type"):
            self.assertEqual(result.model_dump()[field], payload[field])

    def test_each_stage_ablation_and_reranking_have_distinct_names(self):
        overrides = [
            {}, {"enable_rerank": False}, {"enable_typed_query": False},
            {"enable_prior": False}, {"enable_ontology_channel": False},
            {"answer_type_config": AnswerTypeConfig(enabled=False)},
            {"answer_type_config": AnswerTypeConfig(render_types=False)},
        ]
        names = [LightRagUnifiedRetriever(**options).getConfigInfo() for options in overrides]
        self.assertEqual(len(names), len(set(names)))

    def test_only_mix_is_accepted(self):
        with self.assertRaises(ValueError):
            LightRagUnifiedRetriever(mode="hybrid")

    def test_sweep_adds_both_variants_and_keeps_existing_light_variants(self):
        retrievers = [factory() for factory in run_hotpotqa.RETRIEVER_FACTORIES]
        unified = [item for item in retrievers if item.get_backend_name() == "lightUnified"]
        self.assertEqual({item.enable_rerank for item in unified}, {False, True})
        self.assertEqual(len(unified), 2)
        self.assertTrue({"light", "lightTyped", "lightAtfa", "lightOgr"}.issubset(
            {item.get_backend_name() for item in retrievers}
        ))


if __name__ == "__main__":
    unittest.main()
