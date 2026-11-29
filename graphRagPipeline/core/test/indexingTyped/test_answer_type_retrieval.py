from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import indexingTyped.api as typed_api
from hippoRag2Retrieval.models import (
    HippoRag2ContextRelation,
    HippoRag2RankedChunk,
    HippoRag2RankedEntity,
    HippoRag2Retrieval,
    HippoRag2Triple,
)
from indexingTyped.AnswerTypeRetrievers import (
    HippoRag2AnswerTypeRetriever,
    LightRagAnswerTypeRetriever,
    QasaAnswerTypeRetriever,
)
from indexingTyped.answer_type import (
    evaluate_answer_type_gate,
    filter_incompatible,
    incompatible_entity_ids,
    parse_answer_type_output,
    promote_compatible,
)
from indexingTyped.api import indexingTypedRouter
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from indexingTyped.models import (
    AnswerTypeHint,
    AnswerTypeSelectionSettings,
    HippoRag2AnswerTypeRetrieval,
    LightRagAnswerTypeRetrieval,
    QasaAnswerTypeRetrieval,
)
from lightRag.models import (
    LightRagChunk,
    LightRagEntity,
    LightRagRelation,
    LightRagRetrieval,
    QueryKeywords,
    RankedChunk,
    RankedEntity,
    RankedRelation,
)
from qasaRetrieval.models import (
    QasaContextRelation,
    QasaPath,
    QasaRankedChunk,
    QasaRankedEntity,
    QasaRetrieval,
)


ENTITY_IDS = [f"e{index}" for index in range(1, 7)]
TYPE_MAP = {
    "e1": ["person", "agent", "entity"],
    "e2": ["film", "creative_work", "work", "entity"],
    "e3": ["organization", "agent", "entity"],
    "e4": ["country", "place", "entity"],
    "e5": ["city", "place", "entity"],
    "e6": ["language", "concept", "entity"],
}


class _Predictor:
    def __init__(self, hint: AnswerTypeHint | None = None) -> None:
        self.hint = hint or AnswerTypeHint(
            answer_form="typed_entity", target_type="city", status="predicted"
        )
        self.calls = 0

    def predict(self, question: str) -> AnswerTypeHint:
        self.calls += 1
        return self.hint


class _FailingPredictor:
    def predict(self, question: str) -> AnswerTypeHint:
        raise RuntimeError("prediction unavailable")


class _FailingReader:
    def get_entity_types(self):
        raise RuntimeError("typed graph unavailable")


class _Base:
    def __init__(self, result, storage=None) -> None:
        self.result = result
        self.storage = storage or _Storage()
        self.calls = []

    def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        return self.result

    def settings_for(self, overrides=None):
        mode = getattr(overrides, "context_relations", None) or "expanded"
        return SimpleNamespace(context_relations=mode)


class _Storage:
    def __init__(self, relations=None) -> None:
        self.relations = relations or []

    def get_relations(self, relation_ids):
        selected = set(relation_ids)
        return [item for item in self.relations if item.id in selected]


def _chunk() -> LightRagChunk:
    return LightRagChunk(
        id="chunk-1",
        document_id="doc-1",
        document_name="Document",
        position=0,
        text="Evidence",
    )


def _entity(entity_id: str) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id,
        name=entity_id.upper(),
        description=f"Description {entity_id}",
    )


def _relation(index: int) -> LightRagRelation:
    target = "e5" if index == 5 else f"e{index}"
    return LightRagRelation(
        id=f"r{index}",
        source_entity_id="e1",
        target_entity_id=target,
        source_name="E1",
        target_name=target.upper(),
        description=f"Relation {index}",
        keywords=["related"],
    )


class AnswerTypeParsingTests(unittest.TestCase):
    def test_typed_alias_is_resolved(self) -> None:
        hint = parse_answer_type_output(
            '{"answer_form":"typed_entity","target_type":"town"}'
        )

        self.assertEqual(hint.target_type, "city")
        self.assertEqual(hint.status, "predicted")

    def test_boolean_explicitly_abstains(self) -> None:
        hint = parse_answer_type_output(
            '{"answer_form":"boolean","target_type":null}'
        )

        self.assertEqual(hint, AnswerTypeHint(answer_form="boolean"))

    def test_fallback_class_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_answer_type_output(
                '{"answer_form":"typed_entity","target_type":"entity"}'
            )


class AnswerTypePolicyTests(unittest.TestCase):
    def test_gate_uses_candidate_selectivity(self) -> None:
        diagnostics, compatible = evaluate_answer_type_gate(
            AnswerTypeHint(
                answer_form="typed_entity",
                target_type="city",
                status="predicted",
            ),
            ENTITY_IDS,
            TYPE_MAP,
            AnswerTypeSelectionSettings(),
        )

        self.assertTrue(diagnostics.gate_admitted)
        self.assertEqual(compatible, {"e5"})
        self.assertAlmostEqual(diagnostics.typed_coverage, 1.0)
        self.assertAlmostEqual(diagnostics.selectivity, 1.0 / 6.0)

    def test_generic_candidate_pool_abstains(self) -> None:
        diagnostics, compatible = evaluate_answer_type_gate(
            AnswerTypeHint(
                answer_form="typed_entity",
                target_type="person",
                status="predicted",
            ),
            ["e1", "e2"],
            {"e1": ["person"], "e2": ["actor", "person"]},
            AnswerTypeSelectionSettings(max_selectivity=0.5),
        )

        self.assertFalse(diagnostics.gate_admitted)
        self.assertEqual(diagnostics.fallback_reason, "target_type_not_selective")
        self.assertEqual(compatible, set())

    def test_bounded_promotion_preserves_head_and_membership(self) -> None:
        settings = AnswerTypeSelectionSettings(
            protected_head_fraction=0.2,
            max_promoted_fraction=0.2,
        )

        result, promoted = promote_compatible(
            ENTITY_IDS,
            lambda item: item == "e5",
            lambda item: item,
            settings,
        )

        self.assertEqual(result[:3], ["e1", "e2", "e5"])
        self.assertEqual(set(result), set(ENTITY_IDS))
        self.assertEqual(promoted, ["e5"])

    def test_incompatibility_requires_a_specific_ontology_conflict(self) -> None:
        types = {
            **TYPE_MAP,
            "broad": ["place", "entity"],
            "unknown": [],
        }

        incompatible = incompatible_entity_ids(
            [*ENTITY_IDS, "broad", "unknown"], types, "city"
        )

        self.assertEqual(incompatible, {"e1", "e2", "e3", "e4", "e6"})

    def test_bounded_filter_preserves_the_native_head(self) -> None:
        settings = AnswerTypeSelectionSettings(
            enable_filtering=True,
            protected_head_fraction=0.2,
            max_filtered_fraction=0.2,
        )

        result, filtered, reasons = filter_incompatible(
            ENTITY_IDS,
            lambda item: "ontology_conflict",
            lambda item: item,
            settings,
        )

        self.assertEqual(result, ["e1", "e2", "e4", "e5", "e6"])
        self.assertEqual(filtered, ["e3"])
        self.assertEqual(reasons, {"ontology_conflict": 1})


class AnswerTypeRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = InMemoryTypedGraphReader(entity_types=TYPE_MAP)
        self.settings = AnswerTypeSelectionSettings()

    def test_light_rag_reorders_only_facts_and_keeps_chunks(self) -> None:
        relations = [_relation(index) for index in range(1, 7)]
        base_result = LightRagRetrieval(
            question="Which city?",
            mode="hybrid",
            keywords=QueryKeywords(),
            entities=[
                RankedEntity(entity=_entity(entity_id), score=1.0 / index)
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            relations=[
                RankedRelation(relation=item, score=1.0 / index)
                for index, item in enumerate(relations, start=1)
            ],
            chunks=[RankedChunk(chunk=_chunk(), score=0.9)],
            context="BASE",
        )
        base = _Base(base_result, _Storage(relations))
        retriever = LightRagAnswerTypeRetriever(
            base=base,
            predictor=_Predictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Which city?", enable_rerank=False,
            answer_type_settings=self.settings,
        )

        self.assertEqual([item.entity.id for item in result.entities[:3]], ["e1", "e2", "e5"])
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])
        self.assertIn("E5 [city]", result.context)
        self.assertEqual(result.answer_type.promoted_entity_ids, ["e5"])

    def test_light_rag_combines_filtering_selection_and_rendering(self) -> None:
        relations = [_relation(index) for index in range(1, 7)]
        reader = InMemoryTypedGraphReader(
            entity_types=TYPE_MAP,
            adjacency={
                "e1": [
                    TypedGraphEdge(
                        relation_id="typed-r4",
                        source_entity_id="e1",
                        target_entity_id="e4",
                        predicate="capital_of",
                        validation_status="domain_range_violation",
                    )
                ]
            },
        )
        base_result = LightRagRetrieval(
            question="Which city?",
            mode="hybrid",
            keywords=QueryKeywords(),
            entities=[
                RankedEntity(entity=_entity(entity_id), score=1.0 / index)
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            relations=[
                RankedRelation(relation=item, score=1.0 / index)
                for index, item in enumerate(relations, start=1)
            ],
            chunks=[RankedChunk(chunk=_chunk(), score=0.9)],
            context="BASE",
        )
        retriever = LightRagAnswerTypeRetriever(
            base=_Base(base_result, _Storage(relations)),
            predictor=_Predictor(),
            typed_graph_reader=reader,
        )

        result = retriever.retrieve(
            "Which city?",
            enable_rerank=False,
            answer_type_settings=AnswerTypeSelectionSettings(
                enable_filtering=True,
                max_filtered_fraction=0.5,
                max_promoted_fraction=0.5,
            ),
        )

        self.assertEqual(
            [item.entity.id for item in result.entities], ["e1", "e5", "e2"]
        )
        self.assertEqual(
            [item.relation.id for item in result.relations], ["r1", "r5", "r2"]
        )
        self.assertEqual(
            result.answer_type.filtered_entity_ids, ["e3", "e4", "e6"]
        )
        self.assertEqual(
            result.answer_type.filtered_relation_ids, ["r3", "r4", "r6"]
        )
        self.assertEqual(
            result.answer_type.filter_reasons["domain_range_violation"], 1
        )
        self.assertTrue(result.answer_type.selection_applied)
        self.assertTrue(result.answer_type.filter_applied)
        self.assertTrue(result.answer_type.types_rendered)
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])

    def test_hippo_rag_2_reorders_only_context_readout(self) -> None:
        triples = [
            HippoRag2Triple(
                relation_id=f"r{index}",
                source_entity_id="e1",
                target_entity_id="e5" if index == 5 else f"e{index}",
                source_name="E1",
                target_name="E5" if index == 5 else f"E{index}",
                description=f"Relation {index}",
                similarity=1.0 / index,
            )
            for index in range(1, 7)
        ]
        base_result = HippoRag2Retrieval(
            question="Which city?",
            triples=triples,
            entities=[
                HippoRag2RankedEntity(
                    entity_id=entity_id,
                    name=entity_id.upper(),
                    ppr_score=1.0 / index,
                    description=f"Description {entity_id}",
                )
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            relations=[
                HippoRag2ContextRelation(
                    relation_id=item.relation_id,
                    source_name=item.source_name,
                    target_name=item.target_name,
                    description=item.description,
                    score=item.similarity,
                    origin="matched" if index <= 2 else "expanded",
                )
                for index, item in enumerate(triples, start=1)
            ],
            chunks=[HippoRag2RankedChunk(chunk=_chunk(), score=0.8)],
            context="BASE",
        )
        retriever = HippoRag2AnswerTypeRetriever(
            base=_Base(base_result),
            predictor=_Predictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Which city?", enable_rerank=False,
            answer_type_settings=AnswerTypeSelectionSettings(
                protected_head_fraction=0.2,
                max_promoted_fraction=0.5,
            ),
        )

        self.assertEqual([item.entity_id for item in result.entities[:3]], ["e1", "e2", "e5"])
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])
        self.assertEqual([item.origin for item in result.relations[:2]], ["matched", "matched"])
        self.assertEqual(result.relations[3].relation_id, "r5")
        self.assertIn("E5 [city]", result.context)
        self.assertEqual(result.answer_type.promoted_relation_ids, ["r5"])

    def test_hippo_filter_keeps_matched_relations_and_chunks(self) -> None:
        triples = [
            HippoRag2Triple(
                relation_id=f"r{index}",
                source_entity_id="e1",
                target_entity_id="e5" if index == 5 else f"e{index}",
                source_name="E1",
                target_name="E5" if index == 5 else f"E{index}",
                description=f"Relation {index}",
                similarity=1.0 / index,
            )
            for index in range(1, 7)
        ]
        base_result = HippoRag2Retrieval(
            question="Which city?",
            triples=triples,
            entities=[
                HippoRag2RankedEntity(
                    entity_id=entity_id,
                    name=entity_id.upper(),
                    ppr_score=1.0 / index,
                )
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            relations=[
                HippoRag2ContextRelation(
                    relation_id=item.relation_id,
                    source_name=item.source_name,
                    target_name=item.target_name,
                    description=item.description,
                    score=item.similarity,
                    origin="matched" if index <= 2 else "expanded",
                )
                for index, item in enumerate(triples, start=1)
            ],
            chunks=[HippoRag2RankedChunk(chunk=_chunk(), score=0.8)],
            context="BASE",
        )
        retriever = HippoRag2AnswerTypeRetriever(
            base=_Base(base_result),
            predictor=_Predictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Which city?",
            enable_rerank=False,
            answer_type_settings=AnswerTypeSelectionSettings(
                enable_filtering=True,
                max_filtered_fraction=0.5,
                max_promoted_fraction=0.5,
            ),
        )

        self.assertEqual(
            [item.relation_id for item in result.relations], ["r1", "r2", "r5"]
        )
        self.assertEqual(
            [item.origin for item in result.relations[:2]], ["matched", "matched"]
        )
        self.assertEqual(
            result.answer_type.filtered_relation_ids, ["r3", "r4", "r6"]
        )
        self.assertEqual([item.relation_id for item in result.triples], [
            "r1", "r2", "r3", "r4", "r5", "r6"
        ])
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])

    def test_qasa_reorders_paths_after_native_chunk_selection(self) -> None:
        relations = [_relation(index) for index in range(1, 7)]
        paths = [
            QasaPath(
                entity_ids=["e1", "e5" if index == 5 else f"e{index}"],
                names=["E1", "E5" if index == 5 else f"E{index}"],
                relation_ids=[f"r{index}"],
                edge_descriptions=[f"Relation {index}"],
                mean_activation=1.0 / index,
            )
            for index in range(1, 7)
        ]
        base_result = QasaRetrieval(
            question="Which city?",
            entities=[
                QasaRankedEntity(
                    entity=_entity(entity_id), activation=1.0 / index
                )
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            paths=paths,
            relations=[
                QasaContextRelation(
                    relation_id=item.id,
                    source_name=item.source_name,
                    target_name=item.target_name,
                    description=item.description,
                    score=1.0 / index,
                )
                for index, item in enumerate(relations, start=1)
            ],
            chunks=[QasaRankedChunk(chunk=_chunk(), score=0.7)],
            context="BASE",
        )
        retriever = QasaAnswerTypeRetriever(
            base=_Base(base_result, _Storage(relations)),
            predictor=_Predictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Which city?", enable_rerank=False,
            answer_type_settings=self.settings,
        )

        self.assertEqual(result.paths[2].entity_ids[-1], "e5")
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])
        self.assertIn("E5 [city]", result.context)
        self.assertEqual(result.answer_type.promoted_relation_ids, ["r5"])

    def test_qasa_filters_incompatible_paths_but_keeps_chunks(self) -> None:
        relations = [_relation(index) for index in range(1, 7)]
        paths = [
            QasaPath(
                entity_ids=["e1", "e5" if index == 5 else f"e{index}"],
                names=["E1", "E5" if index == 5 else f"E{index}"],
                relation_ids=[f"r{index}"],
                edge_descriptions=[f"Relation {index}"],
                mean_activation=1.0 / index,
            )
            for index in range(1, 7)
        ]
        base_result = QasaRetrieval(
            question="Which city?",
            entities=[
                QasaRankedEntity(
                    entity=_entity(entity_id), activation=1.0 / index
                )
                for index, entity_id in enumerate(ENTITY_IDS, start=1)
            ],
            paths=paths,
            relations=[
                QasaContextRelation(
                    relation_id=item.id,
                    source_name=item.source_name,
                    target_name=item.target_name,
                    description=item.description,
                    score=1.0 / index,
                )
                for index, item in enumerate(relations, start=1)
            ],
            chunks=[QasaRankedChunk(chunk=_chunk(), score=0.7)],
            context="BASE",
        )
        retriever = QasaAnswerTypeRetriever(
            base=_Base(base_result, _Storage(relations)),
            predictor=_Predictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Which city?",
            enable_rerank=False,
            answer_type_settings=AnswerTypeSelectionSettings(
                enable_filtering=True,
                max_filtered_fraction=0.5,
                max_promoted_fraction=0.5,
            ),
        )

        self.assertEqual(
            [path.relation_ids[0] for path in result.paths],
            ["r1", "r5", "r2"],
        )
        self.assertEqual(
            result.answer_type.filtered_path_ids,
            ["e1|e3|r3", "e1|e4|r4", "e1|e6|r6"],
        )
        self.assertEqual(
            result.answer_type.filtered_entity_ids, ["e3", "e4", "e6"]
        )
        self.assertEqual(
            result.answer_type.filtered_relation_ids, ["r3", "r4", "r6"]
        )
        self.assertEqual([item.chunk.id for item in result.chunks], ["chunk-1"])

    def test_disabled_endpoint_is_an_exact_base_fallback(self) -> None:
        predictor = _Predictor()
        base_result = LightRagRetrieval(
            question="Question?",
            mode="hybrid",
            keywords=QueryKeywords(),
            context="BASE",
        )
        retriever = LightRagAnswerTypeRetriever(
            base=_Base(base_result),
            predictor=predictor,
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve(
            "Question?",
            answer_type_settings=AnswerTypeSelectionSettings(enabled=False),
        )

        self.assertEqual(predictor.calls, 0)
        self.assertEqual(
            result.model_dump(exclude={"answer_type"}), base_result.model_dump()
        )
        self.assertEqual(result.answer_type.fallback_reason, "disabled")

    def test_prediction_failure_preserves_the_base_result(self) -> None:
        base_result = LightRagRetrieval(
            question="Question?",
            mode="hybrid",
            keywords=QueryKeywords(),
            entities=[RankedEntity(entity=_entity("e1"), score=1.0)],
            chunks=[RankedChunk(chunk=_chunk(), score=0.9)],
            context="BASE",
        )
        retriever = LightRagAnswerTypeRetriever(
            base=_Base(base_result),
            predictor=_FailingPredictor(),
            typed_graph_reader=self.reader,
        )

        result = retriever.retrieve("Question?")

        self.assertEqual(
            result.model_dump(exclude={"answer_type"}), base_result.model_dump()
        )
        self.assertEqual(result.answer_type.fallback_reason, "prediction_invalid")
        self.assertEqual(result.answer_type.prediction.status, "invalid")

    def test_type_lookup_failure_preserves_the_base_result(self) -> None:
        base_result = LightRagRetrieval(
            question="Which city?",
            mode="hybrid",
            keywords=QueryKeywords(),
            entities=[RankedEntity(entity=_entity("e1"), score=1.0)],
            chunks=[RankedChunk(chunk=_chunk(), score=0.9)],
            context="BASE",
        )
        retriever = LightRagAnswerTypeRetriever(
            base=_Base(base_result),
            predictor=_Predictor(),
            typed_graph_reader=_FailingReader(),
        )

        result = retriever.retrieve("Which city?")

        self.assertEqual(
            result.model_dump(exclude={"answer_type"}), base_result.model_dump()
        )
        self.assertEqual(result.answer_type.fallback_reason, "type_lookup_error")


class AnswerTypeApiTests(unittest.TestCase):
    def test_router_exposes_all_three_endpoints(self) -> None:
        routes = {
            (route.path, frozenset(route.methods or set()))
            for route in indexingTypedRouter.routes
        }

        for path in (
            "/indexingTyped/answerType/lightRag/retrieve",
            "/indexingTyped/answerType/hippoRag2/retrieve",
            "/indexingTyped/answerType/qasa/retrieve",
        ):
            self.assertIn((path, frozenset({"POST"})), routes)

    def test_endpoints_forward_the_nested_settings(self) -> None:
        app = FastAPI()
        app.include_router(indexingTypedRouter)
        light = Mock()
        light.retrieve.return_value = LightRagAnswerTypeRetrieval(
            question="Question?", mode="hybrid", keywords=QueryKeywords()
        )
        hippo = Mock()
        hippo.retrieve.return_value = HippoRag2AnswerTypeRetrieval(
            question="Question?"
        )
        qasa = Mock()
        qasa.retrieve.return_value = QasaAnswerTypeRetrieval(
            question="Question?"
        )

        with (
            patch.object(
                typed_api,
                "get_answer_type_light_rag_retriever",
                return_value=light,
            ),
            patch.object(
                typed_api,
                "get_answer_type_hippo_rag_2_retriever",
                return_value=hippo,
            ),
            patch.object(
                typed_api,
                "get_answer_type_qasa_retriever",
                return_value=qasa,
            ),
            TestClient(app) as client,
        ):
            payload = {
                "question": "Question?",
                "answer_type": {
                    "render_types": False,
                    "enable_filtering": True,
                    "max_filtered_fraction": 0.4,
                    "filter_bridge_hops": 3,
                },
            }
            responses = [
                client.post(
                    "/indexingTyped/answerType/lightRag/retrieve", json=payload
                ),
                client.post(
                    "/indexingTyped/answerType/hippoRag2/retrieve", json=payload
                ),
                client.post(
                    "/indexingTyped/answerType/qasa/retrieve", json=payload
                ),
            ]

        self.assertTrue(all(response.status_code == 200 for response in responses))
        self.assertFalse(
            light.retrieve.call_args.kwargs["answer_type_settings"].render_types
        )
        self.assertFalse(
            hippo.retrieve.call_args.kwargs["answer_type_settings"].render_types
        )
        self.assertFalse(
            qasa.retrieve.call_args.kwargs["answer_type_settings"].render_types
        )
        for retriever in (light, hippo, qasa):
            forwarded = retriever.retrieve.call_args.kwargs[
                "answer_type_settings"
            ]
            self.assertTrue(forwarded.enable_filtering)
            self.assertEqual(forwarded.max_filtered_fraction, 0.4)
            self.assertEqual(forwarded.filter_bridge_hops, 3)


if __name__ == "__main__":
    unittest.main()
