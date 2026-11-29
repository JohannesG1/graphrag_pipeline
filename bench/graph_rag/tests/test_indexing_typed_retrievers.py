from __future__ import annotations

import unittest

from indexingTypedBenchmark import (
    AnswerTypeConfig,
    HippoRag2AnswerTypeRetriever,
    HippoRag2PriorRetriever,
    HippoRag2SignatureWeightRetriever,
    HippoRag2TypedRetriever,
    HippoRag2UnifiedRetriever,
    LightRagAnswerTypeRetriever,
    LightRagPriorRetriever,
    LightRagTypedRetriever,
    QasaAnswerTypeRetriever,
    SignatureWeightConfig,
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
        self.payload = payload
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _FakeResponse(self.payload)


def _chunk_payload():
    return {
        "chunks": [
            {
                "chunk": {
                    "id": "chunk-1",
                    "document_id": "doc-1",
                    "document_name": "Freddie Mercury",
                    "position": 0,
                    "text": "Freddie Mercury was born in Zanzibar.",
                },
                "score": 0.9,
                "supporting_item_ids": ["entity-1"],
                "source": "graph",
            }
        ],
        "context": "ctx",
    }


def _answer_type_diagnostics():
    return {
        "prediction": {
            "answer_form": "typed_entity",
            "target_type": "city",
            "status": "predicted",
        },
        "settings": AnswerTypeConfig().as_payload(),
        "gate_admitted": True,
        "selection_applied": True,
        "filter_applied": False,
        "types_rendered": True,
        "fallback_reason": None,
        "candidate_count": 5,
        "typed_candidate_count": 5,
        "compatible_candidate_count": 1,
        "typed_coverage": 1.0,
        "selectivity": 0.2,
        "information_bits": 2.3219,
        "prediction_latency_ms": 8.0,
        "type_lookup_latency_ms": 2.0,
        "prediction_tokens": {
            "calls": 1,
            "input_tokens": 80,
            "output_tokens": 12,
            "total_tokens": 92,
        },
        "promoted_entity_ids": ["city-1"],
        "promoted_relation_ids": ["relation-1"],
        "promoted_path_ids": [],
        "filtered_entity_ids": [],
        "filtered_relation_ids": [],
        "filtered_path_ids": [],
        "filter_reasons": {},
        "filter_warnings": [],
        "rendered_primary_types": {"city-1": "city"},
        "context_changed": True,
    }


class LightRagTypedRetrieverTests(unittest.TestCase):
    def test_posts_to_the_typed_light_rag_endpoint(self) -> None:
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "entities": [{"entity": {}}],
                "relations": [{"relation": {}}],
            }
        )

        result = LightRagTypedRetriever(
            base_url="http://core:8000/",
            http_client=client,
            mode="hybrid",
            enable_typed_query=True,
        ).retrieve("Where was Freddie Mercury born?", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertEqual(url, "http://core:8000/indexingTyped/lightRag/retrieve")
        self.assertTrue(kwargs["json"]["enable_typed_query"])
        self.assertEqual(kwargs["json"]["mode"], "hybrid")
        self.assertEqual(kwargs["json"]["top_k_chunks"], 3)
        self.assertEqual(result.getSomeStats(), (0, 1, 1))
        self.assertEqual(result.textchunks[0].document, "Freddie Mercury")

    def test_config_name_distinguishes_typed_channel_and_control(self) -> None:
        self.assertEqual(
            LightRagTypedRetriever().getConfigInfo(),
            "lightTyped_reranking",
        )
        self.assertEqual(
            LightRagTypedRetriever(
                enable_rerank=False,
                enable_typed_query=False,
            ).getConfigInfo(),
            "lightTyped_off",
        )


class LightRagPriorRetrieverTests(unittest.TestCase):
    def test_prior_endpoint_payload_and_graph_context(self) -> None:
        prior = {
            "question_type": "bridge",
            "anchors": [
                {
                    "requested_name": "Freddie Mercury",
                    "requested_type": "singer",
                    "entity_id": "entity-1",
                    "entity_name": "Freddie Mercury",
                    "entity_type": "singer",
                }
            ],
            "steps": [
                {
                    "predicate": "born_in",
                    "direction": "outgoing",
                    "target_type": "city",
                }
            ],
            "completed_path_count": 1,
        }
        client = _FakeHttpClient({
            **_chunk_payload(),
            "entities": [{"entity": {}}],
            "relations": [{"relation": {}}],
            "prior": prior,
        })
        retriever = LightRagPriorRetriever(
            base_url="http://core:8000/", http_client=client,
            mode="hybrid", enable_rerank=False,
            use_specificity_weighting=True, timeout_seconds=45,
        )

        result = retriever.retrieve("Where was Freddie Mercury born?", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertEqual(url, "http://core:8000/indexingTyped/prior/retrieve")
        self.assertEqual(kwargs["json"], {
            "question": "Where was Freddie Mercury born?",
            "mode": "hybrid",
            "top_k": 40,
            "top_k_chunks": 3,
            "max_context_characters": 30_000,
            "enable_rerank": False,
            "use_specificity_weighting": True,
            "context_blocks": "expanded",
        })
        self.assertEqual(kwargs["timeout"], 45)
        self.assertEqual(result.toLlmContext(), "ctx")
        self.assertEqual(result.getSomeStats(), (0, 1, 1))
        self.assertEqual(result.textchunks[0].document, "Freddie Mercury")
        self.assertEqual(result.textchunks[0].meta["score"], 0.9)
        self.assertEqual(result.prior, prior)

    def test_prior_results_have_distinct_config_names(self) -> None:
        self.assertEqual(LightRagPriorRetriever().getConfigInfo(), "lightPrior_reranking")
        self.assertEqual(
            LightRagPriorRetriever(enable_rerank=False).getConfigInfo(),
            "lightPrior",
        )
        # Genau dieses Paar trug vor der Erweiterung denselben Namen und liess
        # den Sweep an der Dateinamenspruefung scheitern.
        self.assertEqual(
            LightRagPriorRetriever(
                enable_rerank=False, use_specificity_weighting=True, mode="mix"
            ).getConfigInfo(),
            "lightPrior_specificity",
        )
        self.assertEqual(
            LightRagPriorRetriever(
                enable_rerank=False, use_specificity_weighting=True, mode="hybrid"
            ).getConfigInfo(),
            "lightPrior_hybrid_specificity",
        )
        self.assertNotEqual(
            LightRagPriorRetriever().getConfigInfo(),
            LightRagTypedRetriever().getConfigInfo(),
        )


class HippoRag2TypedRetrieverTests(unittest.TestCase):
    def test_posts_to_the_typed_hippo_rag_2_endpoint(self) -> None:
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "seed_nodes": [{"node_id": "entity-1"}],
                "entities": [{"entity_id": "entity-1"}],
                "triples": [{"relation_id": "relation-1", "kept": True}],
                # Der gerenderte Faktenblock - er, nicht `triples`, wird als
                # Relationszahl gemeldet.
                "relations": [{"relation_id": "relation-1", "origin": "matched"}],
            }
        )

        result = HippoRag2TypedRetriever(
            base_url="http://core:8000/",
            http_client=client,
            enable_typed_query=False,
            enable_triple_filter=False,
            linking_top_k=20,
        ).retrieve("Where was Freddie Mercury born?", topKDocuments=2)

        url, kwargs = client.calls[0]
        self.assertEqual(url, "http://core:8000/indexingTyped/retrieve")
        self.assertFalse(kwargs["json"]["enable_typed_query"])
        self.assertFalse(kwargs["json"]["enable_triple_filter"])
        self.assertEqual(kwargs["json"]["linking_top_k"], 20)
        self.assertEqual(result.getSomeStats(), (1, 1, 1))

    def test_config_name_keeps_hippo_switches_and_typed_control(self) -> None:
        self.assertEqual(
            HippoRag2TypedRetriever().getConfigInfo(),
            "hippo2Typed_reranking_relexpanded40",
        )
        self.assertEqual(
            HippoRag2TypedRetriever(
                enable_rerank=False,
                enable_triple_filter=False,
                enable_typed_query=False,
            ).getConfigInfo(),
            "hippo2Typed_nofilter_relexpanded40_off",
        )


class HippoRag2PriorRetrieverTests(unittest.TestCase):
    def test_prior_endpoint_payload_and_diagnostics(self) -> None:
        prior = {
            "question_type": "bridge",
            "requested_restart_weight": 0.25,
            "effective_restart_mass": 0.25,
            "completed_path_count": 1,
            "prior_seed_count": 2,
            "prior_seed_node_ids": ["director", "city"],
        }
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "seed_nodes": [{"node_id": "director"}],
                "entities": [{"entity_id": "director"}],
                "triples": [{"relation_id": "relation-1", "kept": True}],
                # Der gerenderte Faktenblock - er, nicht `triples`, wird als
                # Relationszahl gemeldet.
                "relations": [{"relation_id": "relation-1", "origin": "matched"}],
                "prior": prior,
            }
        )
        retriever = HippoRag2PriorRetriever(
            base_url="http://core:8000/",
            http_client=client,
            top_k_entities=7,
            enable_rerank=False,
            enable_triple_filter=False,
            linking_top_k=20,
            prior_restart_weight=0.25,
            timeout_seconds=45,
        )

        result = retriever.retrieve(
            "Where was the director of Elephant born?", topKDocuments=3
        )

        url, kwargs = client.calls[0]
        self.assertEqual(
            url,
            "http://core:8000/indexingTyped/prior/hipporag2/retrieve",
        )
        self.assertEqual(
            kwargs["json"],
            {
                "question": "Where was the director of Elephant born?",
                "top_k_entities": 7,
                "top_k_chunks": 3,
                "max_context_characters": 30_000,
                "enable_rerank": False,
                "enable_triple_filter": False,
                "context_relations": "expanded",
                "context_relation_limit": 40,
                "linking_top_k": 20,
                "prior_restart_weight": 0.25,
            },
        )
        self.assertEqual(kwargs["timeout"], 45)
        self.assertEqual(result.getSomeStats(), (1, 1, 1))
        self.assertEqual(result.prior, prior)

    def test_config_name_contains_restart_weight_and_hippo_switches(self) -> None:
        self.assertEqual(
            HippoRag2PriorRetriever().getConfigInfo(),
            "hippo2Prior_reranking_relexpanded40_restart0p1",
        )
        self.assertEqual(
            HippoRag2PriorRetriever(
                enable_rerank=False,
                enable_triple_filter=False,
                prior_restart_weight=0.25,
            ).getConfigInfo(),
            "hippo2Prior_nofilter_relexpanded40_restart0p25",
        )
        self.assertNotEqual(
            HippoRag2PriorRetriever().getConfigInfo(),
            HippoRag2TypedRetriever().getConfigInfo(),
        )

    def test_restart_weight_is_validated_before_the_request(self) -> None:
        with self.assertRaises(ValueError):
            HippoRag2PriorRetriever(prior_restart_weight=-0.1)
        with self.assertRaises(ValueError):
            HippoRag2PriorRetriever(prior_restart_weight=1.1)



def _signature_weight_diagnostics():
    return {
        "mode": "signature",
        "applied": True,
        "fallback_reason": None,
        "question_type": "bridge",
        "answer_type": "city",
        "answer_type_status": "predicted",
        "settings": SignatureWeightConfig().as_payload(),
        "typed_edge_entries": 12,
        "graph_edge_entries": 40,
        "signature_groups": 3,
        "boosted_entries": 6,
        "penalized_entries": 2,
        "neutral_entries": 32,
        "max_multiplier_applied": 1.6,
        "min_multiplier_applied": 0.7,
        "matrix_cache_key": "signature:...|bridge/city",
        "build_latency_ms": 12.5,
        "top_groups": ["x1.60 (6 Kanten): director-born_in->city"],
    }


class HippoRag2SignatureWeightRetrieverTests(unittest.TestCase):
    def test_endpoint_payload_and_diagnostics(self) -> None:
        payload = dict(_chunk_payload())
        payload["signature_weights"] = _signature_weight_diagnostics()
        client = _FakeHttpClient(payload)
        retriever = HippoRag2SignatureWeightRetriever(
            base_url="http://core",
            http_client=client,
            enable_rerank=False,
        )

        result = retriever.retrieve("Where was the director born?", 3)

        url, kwargs = client.calls[0]
        self.assertEqual(
            url, "http://core/indexingTyped/signatureWeights/hippoRag2/retrieve"
        )
        sent = kwargs["json"]
        self.assertTrue(sent["enable_typed_query"])
        self.assertEqual(sent["signature_weights"]["mode"], "signature")
        self.assertEqual(sent["signature_weights"]["answer_tail_boost"], 0.6)
        # Die Uebersteuerungen gehen nur mit, wenn sie gesetzt sind - sonst
        # sagt der Core beide Groessen selbst vorher.
        self.assertNotIn("question_type", sent)
        self.assertNotIn("answer_type", sent)
        self.assertEqual(result.signature_weights["applied"], True)
        self.assertEqual(result.signature_weights["boosted_entries"], 6)

    def test_overrides_are_sent_and_named(self) -> None:
        payload = dict(_chunk_payload())
        payload["signature_weights"] = _signature_weight_diagnostics()
        client = _FakeHttpClient(payload)
        retriever = HippoRag2SignatureWeightRetriever(
            base_url="http://core",
            http_client=client,
            enable_rerank=False,
            question_type="comparison",
            answer_type="city",
        )

        retriever.retrieve("Which film is older?", 3)

        sent = client.calls[0][1]["json"]
        self.assertEqual(sent["question_type"], "comparison")
        self.assertEqual(sent["answer_type"], "city")
        self.assertIn("qtcomparison", retriever.getConfigInfo())
        self.assertIn("atcity", retriever.getConfigInfo())

    def test_the_three_cells_get_distinct_config_names(self) -> None:
        names = {
            mode: HippoRag2SignatureWeightRetriever(
                base_url="http://core",
                http_client=_FakeHttpClient({}),
                enable_rerank=False,
                signature_weight_config=SignatureWeightConfig(mode=mode),
            ).getConfigInfo()
            for mode in ("off", "signature", "permuted")
        }
        self.assertEqual(len(set(names.values())), 3)
        self.assertIn("sigoff", names["off"])
        self.assertIn("sigperm", names["permuted"])
        self.assertTrue(
            all(name.startswith("hippo2SigW_") for name in names.values())
        )

    def test_changed_parameters_change_the_config_name(self) -> None:
        default = SignatureWeightConfig()
        stronger = SignatureWeightConfig(answer_tail_boost=1.2)
        self.assertNotEqual(default.config_slugs(), stronger.config_slugs())
        self.assertIn("t1p2", stronger.config_slugs())

    def test_invalid_settings_are_rejected_before_the_request(self) -> None:
        with self.assertRaises(ValueError):
            SignatureWeightConfig(mode="nonsense")
        with self.assertRaises(ValueError):
            SignatureWeightConfig(mismatch_penalty=1.5)
        with self.assertRaises(ValueError):
            SignatureWeightConfig(min_multiplier=2.0, max_multiplier=1.5)

    def test_a_response_without_diagnostics_is_an_error(self) -> None:
        retriever = HippoRag2SignatureWeightRetriever(
            base_url="http://core",
            http_client=_FakeHttpClient(_chunk_payload()),
            enable_rerank=False,
        )
        with self.assertRaises(ValueError):
            retriever.retrieve("Where was the director born?", 3)


class AnswerTypeRetrieverTests(unittest.TestCase):
    def test_light_rag_adapter_posts_settings_and_keeps_diagnostics(self) -> None:
        diagnostics = _answer_type_diagnostics()
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "entities": [{"entity": {}}],
                "relations": [{"relation": {}}],
                "answer_type": diagnostics,
            }
        )
        config = AnswerTypeConfig(render_types=False)
        retriever = LightRagAnswerTypeRetriever(
            base_url="http://core:8000/",
            http_client=client,
            enable_rerank=False,
            answer_type_config=config,
        )

        result = retriever.retrieve("Which city?", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertEqual(
            url,
            "http://core:8000/indexingTyped/answerType/lightRag/retrieve",
        )
        self.assertEqual(kwargs["json"]["answer_type"], config.as_payload())
        self.assertTrue(kwargs["json"]["enable_typed_query"])
        self.assertEqual(result.answer_type, diagnostics)
        self.assertEqual(retriever.getConfigInfo(), "lightAtfa_norender")

    def test_hippo_rag_2_adapter_posts_settings_and_keeps_diagnostics(self) -> None:
        diagnostics = _answer_type_diagnostics()
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "seed_nodes": [{"node_id": "entity-1"}],
                "entities": [{"entity_id": "entity-1"}],
                "triples": [{"relation_id": "relation-1", "kept": True}],
                "relations": [
                    {"relation_id": "relation-1", "origin": "matched"}
                ],
                "answer_type": diagnostics,
            }
        )
        config = AnswerTypeConfig(enable_selection=False)
        retriever = HippoRag2AnswerTypeRetriever(
            base_url="http://core:8000/",
            http_client=client,
            enable_rerank=False,
            answer_type_config=config,
        )

        result = retriever.retrieve("Which city?", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertEqual(
            url,
            "http://core:8000/indexingTyped/answerType/hippoRag2/retrieve",
        )
        self.assertEqual(kwargs["json"]["answer_type"], config.as_payload())
        self.assertTrue(kwargs["json"]["enable_typed_query"])
        self.assertEqual(result.answer_type, diagnostics)
        self.assertEqual(
            retriever.getConfigInfo(),
            "hippo2Atfa_relexpanded40_noselection",
        )

    def test_qasa_adapter_posts_settings_and_keeps_diagnostics(self) -> None:
        diagnostics = _answer_type_diagnostics()
        client = _FakeHttpClient(
            {
                **_chunk_payload(),
                "seeds": [{"entity_id": "entity-1"}],
                "entities": [{"entity": {}}],
                "paths": [{"relation_ids": ["relation-1"]}],
                "relations": [],
                "answer_type": diagnostics,
            }
        )
        config = AnswerTypeConfig(enabled=False)
        retriever = QasaAnswerTypeRetriever(
            base_url="http://core:8000/",
            http_client=client,
            answer_type_config=config,
        )

        result = retriever.retrieve("Which city?", topKDocuments=3)

        url, kwargs = client.calls[0]
        self.assertEqual(
            url,
            "http://core:8000/indexingTyped/answerType/qasa/retrieve",
        )
        self.assertEqual(kwargs["json"]["answer_type"], config.as_payload())
        self.assertEqual(result.answer_type, diagnostics)
        self.assertEqual(
            retriever.getConfigInfo(),
            "qasaAtfa_gate_relexpanded40_off",
        )

    def test_answer_type_settings_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            AnswerTypeConfig(min_typed_coverage=1.1)
        with self.assertRaises(ValueError):
            AnswerTypeConfig(max_selectivity=0.0)
        with self.assertRaises(ValueError):
            AnswerTypeConfig(max_filtered_fraction=1.1)
        with self.assertRaises(ValueError):
            AnswerTypeConfig(filter_bridge_hops=11)

    def test_filter_can_be_combined_with_existing_answer_type_channels(self) -> None:
        config = AnswerTypeConfig(
            enable_filtering=True,
            max_filtered_fraction=0.4,
            filter_bridge_hops=3,
        )

        self.assertTrue(config.as_payload()["enable_selection"])
        self.assertTrue(config.as_payload()["enable_filtering"])
        self.assertTrue(config.as_payload()["render_types"])
        self.assertEqual(
            config.config_slugs(), ["filter", "filtermax0p4", "bridge3"]
        )


if __name__ == "__main__":
    unittest.main()


def _prior_diagnostics():
    return {
        "question_type": "bridge",
        "requested_restart_weight": 0.1,
        "effective_restart_mass": 0.1,
        "prior_seed_count": 3,
    }


class HippoRag2UnifiedRetrieverTests(unittest.TestCase):
    def test_payload_carries_all_three_stages(self) -> None:
        payload = _chunk_payload()
        payload["prior"] = _prior_diagnostics()
        payload["signature_weights"] = _signature_weight_diagnostics()
        payload["answer_type"] = _answer_type_diagnostics()
        client = _FakeHttpClient(payload)
        retriever = HippoRag2UnifiedRetriever(
            base_url="http://core",
            http_client=client,
            prior_restart_weight=0.2,
            signature_weight_config=SignatureWeightConfig(mode="permuted"),
            answer_type_config=AnswerTypeConfig(enable_filtering=True),
        )

        result = retriever.retrieve("Where was the director born?", 2)

        url, kwargs = client.calls[0]
        self.assertEqual(
            url, "http://core/indexingTyped/unified/hippoRag2/retrieve"
        )
        sent = kwargs["json"]
        self.assertEqual(sent["prior_restart_weight"], 0.2)
        self.assertEqual(sent["signature_weights"]["mode"], "permuted")
        self.assertTrue(sent["answer_type"]["enable_filtering"])
        self.assertEqual(result.prior["prior_seed_count"], 3)
        self.assertEqual(result.signature_weights["signature_groups"], 3)
        self.assertTrue(result.answer_type["gate_admitted"])

    def test_control_and_effect_cells_never_share_a_config_name(self) -> None:
        effect = HippoRag2UnifiedRetriever(base_url="http://core")
        control = HippoRag2UnifiedRetriever(
            base_url="http://core",
            prior_restart_weight=0.0,
            signature_weight_config=SignatureWeightConfig(mode="off"),
            answer_type_config=AnswerTypeConfig(enabled=False),
        )

        self.assertNotEqual(effect.getConfigInfo(), control.getConfigInfo())
        self.assertIn("restart0_sigoff_atoff", control.getConfigInfo())
        self.assertEqual(effect.get_backend_name(), "hippo2Unified")
