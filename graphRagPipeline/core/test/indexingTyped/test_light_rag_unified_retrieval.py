from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from indexingTyped.api import _light_rag_unified_factory, indexingTypedRouter
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from indexingTyped.LightRagTypedRetriever import LightRagTypedRetriever
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetriever
from indexingTyped.models import AnswerTypeHint, AnswerTypeSelectionSettings, TypedQueryTerms
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation, QueryKeywords, VectorHit
from lightragOntPriorRetrieval import OntologyPathPrior, QuestionTypePrediction
from lightragOntPriorRetrieval.ontologyPathPrior import Anchor, PathStep
from ontologyRetrieval.models import RetrievalAssertion
from ontologyRetrieval.storage import InMemoryOntologyRetrievalStore
from test_support import InMemoryLightRagStorage
from utils.retrieval_budget import RetrievalTimeout


class _Storage(InMemoryLightRagStorage):
    def search_chunks_by_vector(self, embedding, top_k, min_score=0.0):
        return [VectorHit(id=f"v{i}", score=1.0) for i in range(top_k)]


def _retriever():
    storage = _Storage()
    for chunk_id in ["entity", "relation", "prior", "ontology", *[f"v{i}" for i in range(20)]]:
        storage.chunks[chunk_id] = LightRagChunk(
            id=chunk_id, document_id=chunk_id, document_name=chunk_id,
            position=0, text=f"Evidence from {chunk_id}", embedding=[1.0, 0.0],
        )
    types = ["person", "film", "organization", "country", "person", "city"]
    for index, entity_type in enumerate(types, start=1):
        entity_id = f"e{index}"
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id, name=entity_id, description=entity_id,
            entity_type=entity_type,
            embedding=[1.0, 0.0] if index < 5 else [0.0, 1.0],
            source_chunk_ids=["entity"] if index == 1 else [],
        )
    for relation_id, source, target, chunk, embedding in (
        ("r1", "e1", "e2", "relation", [1.0, 0.0]),
        ("r2", "e5", "e6", "prior", [0.0, 1.0]),
    ):
        storage.relations[relation_id] = LightRagRelation(
            id=relation_id, source_entity_id=source, target_entity_id=target,
            source_name=source, target_name=target, description=relation_id,
            keywords=["born_in"], native_type="born_in",
            source_chunk_ids=[chunk], embedding=embedding,
        )
    reader = InMemoryTypedGraphReader(
        adjacency={"e5": [TypedGraphEdge("r2", "e5", "e6", "born_in", "valid")]},
        entity_types={f"e{i}": [kind] for i, kind in enumerate(types, start=1)},
    )
    base = LightRagTypedRetriever(
        storage=storage,
        query_analyzer=Mock(analyze=Mock(return_value=QueryKeywords(
            low_level_keywords=["e1"], high_level_keywords=["birth"],
        ))),
        embedder=Mock(batch_encode_queries=Mock(side_effect=lambda queries: [[1.0, 0.0] for _ in queries])),
        typed_query_analyzer=Mock(analyze=Mock(return_value=TypedQueryTerms(
            entity_types=["person", "city"], relation_predicates=["born_in"],
        ))),
        typed_graph_reader=reader,
    )
    assertions = [RetrievalAssertion(
        assertion_id=f"a{i}", relation_id=relation_id,
        source_entity_id="e5", target_entity_id="e6", source_name="e5", target_name="e6",
        predicate="born_in", validation_status="valid", evidence_status="grounded",
        source_chunk_ids=["ontology"], ontology_version=base.ontology.version,
    ) for i, relation_id in enumerate(("r1", "r2"))]
    return LightRagUnifiedRetriever(
        base=base, ontology_store=InMemoryOntologyRetrievalStore(assertions),
        prior_predictor=Mock(predict=Mock(return_value=OntologyPathPrior(
            question_type="bridge", anchors=[Anchor(name="e5", entity_type="person")],
            steps=[PathStep(predicate="born_in", direction="outgoing", target_type="city")],
        ))),
        question_type_predictor=Mock(predict=Mock(return_value=QuestionTypePrediction(question_type="bridge"))),
        answer_type_predictor=Mock(predict=Mock(return_value=AnswerTypeHint(
            answer_form="typed_entity", target_type="city", status="predicted",
        ))),
    )


OFF = AnswerTypeSelectionSettings(enabled=False)


class UnifiedLightRagTests(unittest.TestCase):
    def test_four_channels_share_round_robin_and_deduplication(self):
        retriever = _retriever()
        result = retriever.retrieve("Where?", enable_prior=False, enable_rerank=False,
                                    top_k_chunks=5, answer_type_settings=OFF)
        self.assertEqual([c.chunk.id for c in result.chunks], ["v0", "entity", "relation", "ontology", "v1"])
        self.assertEqual(result.ontology.chunks_injected, 1)
        self.assertEqual(result.ontology.assertions_admitted, 1)

    def test_typed_search_and_prior_expansion_feed_ogr_and_atfa(self):
        retriever = _retriever()
        result = retriever.retrieve("Where?", enable_rerank=False)
        queries = retriever.base.embedder.batch_encode_queries.call_args.args[0]
        self.assertEqual(len(queries), 5)
        self.assertIn("Ontology types:", queries[1])
        self.assertIn("Ontology predicates:", queries[3])
        self.assertEqual(queries[-1], "Where?")
        self.assertEqual(result.prior.completed_path_count, 1)
        self.assertIn("e6", [e.entity.id for e in result.entities])
        self.assertEqual(result.ontology.assertions_admitted, 2)
        self.assertTrue(result.answer_type.gate_admitted)
        self.assertTrue(result.answer_type.types_rendered)
        self.assertIn("e6 [city]", result.context)

    def test_ogr_gate_rejects_unverified_invalid_and_fallback_assertions(self):
        retriever = _retriever()
        template = retriever.ontology_store.assertions[0]
        retriever.ontology_store = InMemoryOntologyRetrievalStore([
            template.model_copy(update={"assertion_id": "a", "evidence_status": "unverified"}),
            template.model_copy(update={"assertion_id": "b", "validation_status": "domain_range_violation"}),
            template.model_copy(update={"assertion_id": "c", "validation_status": "fallback"}),
            template.model_copy(update={"assertion_id": "d", "predicate": "related_to"}),
        ])
        result = retriever.retrieve("Where?", enable_prior=False, enable_rerank=False, answer_type_settings=OFF)
        self.assertNotIn("ontology", [c.chunk.id for c in result.chunks])
        self.assertEqual(result.ontology.assertions_admitted, 0)
        self.assertEqual(result.ontology.rejected_unverified, 1)
        self.assertEqual(result.ontology.rejected_validation, 2)
        self.assertEqual(result.ontology.rejected_predicate, 1)

    def test_one_joint_reranker_sees_ogr_before_top_k_and_atfa_runs_after(self):
        retriever = _retriever()
        events = []

        def rerank(question, candidates, top_k):
            events.append("rerank")
            self.assertIn("ontology", [c.chunk.id for c in candidates])
            self.assertEqual(len(candidates), 8)
            return sorted(candidates, key=lambda c: c.chunk.id != "ontology")[:top_k]

        hint = retriever.answer_type_predictor.predict.return_value
        retriever.answer_type_predictor.predict.side_effect = lambda question: events.append("atfa") or hint
        retriever.base.reranker = Mock(rerank=Mock(side_effect=rerank))
        result = retriever.retrieve("Where?", top_k_chunks=2)
        self.assertEqual(events, ["rerank", "atfa"])
        self.assertEqual(result.chunks[0].chunk.id, "ontology")
        self.assertEqual(len(result.chunks), 2)
        self.assertEqual(result.ontology.candidate_limit, 8)
        retriever.base.reranker.rerank.assert_called_once()

    def test_atfa_does_not_change_selected_chunks_or_scores(self):
        retriever = _retriever()
        plain = retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        annotated = retriever.retrieve("Where?", enable_rerank=False)
        self.assertEqual(plain.chunks, annotated.chunks)
        self.assertNotEqual(plain.context, annotated.context)

    def test_all_extensions_off_reproduces_native_mix(self):
        retriever = _retriever()
        native = replace(retriever.base, enable_typed_query=False).retrieve("Where?", mode="mix", enable_rerank=False)
        result = retriever.retrieve("Where?", enable_rerank=False, enable_typed_query=False,
                                    enable_prior=False, enable_ontology_channel=False, answer_type_settings=OFF)
        self.assertEqual(result.chunks, native.chunks)
        self.assertEqual(result.entities, native.entities)
        self.assertEqual(result.relations, native.relations)
        self.assertEqual(result.context, native.context)
        retriever.base.typed_query_analyzer.analyze.assert_not_called()
        retriever.prior_predictor.predict.assert_not_called()
        retriever.question_type_predictor.predict.assert_not_called()
        retriever.answer_type_predictor.predict.assert_not_called()
        self.assertEqual(retriever.ontology_store.index_calls, 0)

    def test_empty_ogr_channel_reproduces_disabled_channel(self):
        retriever = _retriever()
        retriever.ontology_store = InMemoryOntologyRetrievalStore([])
        enabled = retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        disabled = retriever.retrieve("Where?", enable_rerank=False, enable_ontology_channel=False, answer_type_settings=OFF)
        self.assertEqual(enabled.chunks, disabled.chunks)
        self.assertEqual(enabled.context, disabled.context)
        self.assertEqual(enabled.ontology.fallback_reason, "no_assertions_for_relations")

    def test_failed_prior_prediction_keeps_typed_retrieval(self):
        retriever = _retriever()
        retriever.prior_predictor.predict.side_effect = RuntimeError("offline")
        result = retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        control = retriever.retrieve("Where?", enable_prior=False, enable_rerank=False, answer_type_settings=OFF)
        self.assertEqual(result.chunks, control.chunks)
        self.assertIn("prior_prediction", result.prior.expansion_error)

    def test_request_deadline_is_not_swallowed_by_prior_fallback(self):
        retriever = _retriever()
        retriever.prior_predictor.predict.side_effect = RetrievalTimeout("expired")
        with self.assertRaises(RetrievalTimeout):
            retriever.retrieve("Where?")

    def test_context_blocks_and_character_limit_survive_atfa(self):
        for blocks in ("none", "entities"):
            with self.subTest(blocks=blocks):
                result = _retriever().retrieve("Where?", enable_rerank=False, context_blocks=blocks, max_context_characters=500)
                self.assertNotIn("-----Relationships-----", result.context)
                if blocks == "none":
                    self.assertNotIn("-----Entities-----", result.context)
                    self.assertFalse(result.answer_type.types_rendered)
                self.assertLessEqual(len(result.context), 500)

    def test_parallel_requests_keep_settings_and_diagnostics_separate(self):
        retriever = _retriever()

        def run(enabled):
            return retriever.retrieve("Where?", enable_ontology_channel=enabled,
                                      context_blocks="expanded" if enabled else "none",
                                      min_vector_score=0.7 if enabled else 0.9,
                                      enable_rerank=False, answer_type_settings=OFF)

        with ThreadPoolExecutor(max_workers=2) as executor:
            enabled, disabled = list(executor.map(run, [True, False]))
        self.assertTrue(enabled.ontology.enabled)
        self.assertFalse(disabled.ontology.enabled)
        self.assertEqual(disabled.ontology.selected_chunk_ids, [])
        self.assertEqual(retriever.base.min_vector_score, 0.6)
        self.assertEqual(retriever.base.context_blocks, "expanded")


class UnifiedLightRagApiTests(unittest.TestCase):
    def setUp(self):
        self.retriever = _retriever()
        app = FastAPI()
        app.include_router(indexingTypedRouter)
        app.dependency_overrides[_light_rag_unified_factory] = lambda: lambda ontology: self.retriever
        self.client = TestClient(app)

    def test_endpoint_returns_all_diagnostics_and_honors_controls(self):
        response = self.client.post("/indexingTyped/unified/lightRag/retrieve", json={
            "question": "Where?", "top_k_chunks": 2, "enable_rerank": False,
            "enable_typed_query": False, "enable_prior": False,
            "enable_ontology_channel": False, "answer_type": {"enabled": False},
            "context_blocks": "none", "min_vector_score": 0.9,
        })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(result["chunks"]), 2)
        self.assertIsNone(result["prior"])
        self.assertFalse(result["ontology"]["enabled"])
        self.assertFalse(result["answer_type"]["settings"]["enabled"])
        self.assertNotIn("-----Entities-----", result["context"])

    def test_invalid_mode_or_budget_is_rejected_before_retrieval(self):
        for override in ({"mode": "hybrid"}, {"top_k_chunks": 0}, {"min_vector_score": 1.1}):
            response = self.client.post("/indexingTyped/unified/lightRag/retrieve", json={"question": "Where?", **override})
            self.assertEqual(response.status_code, 422)
        self.retriever.base.query_analyzer.analyze.assert_not_called()


if __name__ == "__main__":
    unittest.main()
