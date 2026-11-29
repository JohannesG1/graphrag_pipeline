from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lightRag"))

import indexingTyped.api as typed_api
from hippoRag2Retrieval.graph_cache import clear_ppr_graph
from hippoRag2Retrieval.models import HippoRag2SeedNode
from indexingTyped.HippoRag2TypedRetriever import (
    HippoRag2PriorDiagnostics,
    HippoRag2PriorRetrieval,
    HippoRag2PriorRetriever,
    _mix_seed_nodes,
)
from indexingTyped.api import indexingTypedRouter
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from lightragOntPriorRetrieval import BRIDGE, COMPARISON, OUTGOING
from lightragOntPriorRetrieval.ontologyPathPrior import (
    Anchor,
    OntologyPathPrior,
    PathStep,
)
from lightragOntPriorRetrieval.questionTypePredictor import QuestionTypePrediction
from test_support import InMemoryLightRagStorage


class _GraphReader:
    def __init__(self, edges, chunk_sources) -> None:
        self.edges = list(edges)
        self.chunk_sources = dict(chunk_sources)

    def get_entity_relation_edges(self):
        return list(self.edges)

    def get_entity_chunk_sources(self):
        return dict(self.chunk_sources)


class _Embedder:
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]


def _entity(
    entity_id: str,
    name: str,
    entity_type: str,
    chunk_id: str,
) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id,
        name=name,
        description="",
        entity_type=entity_type,
        source_chunk_ids=[chunk_id],
        embedding=[1.0, 0.0],
    )


def _chunk(chunk_id: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id=f"doc-{chunk_id}",
        document_name=f"Document {chunk_id}",
        position=0,
        text=f"Text {chunk_id}",
        embedding=[1.0, 0.0],
    )


def _relation() -> LightRagRelation:
    return LightRagRelation(
        id="r-directed",
        source_entity_id="film",
        target_entity_id="director",
        source_name="Elephant",
        target_name="Gus Van Sant",
        description="Elephant was directed by Gus Van Sant",
        triple_embedding=[1.0, 0.0],
    )


def _prior(question_type: str = BRIDGE) -> OntologyPathPrior:
    return OntologyPathPrior(
        question_type=question_type,
        question="Where was the director of Elephant born?",
        anchors=[Anchor(name="Elephant", entity_type="film")],
        steps=[
            PathStep(
                predicate="directed_by",
                direction=OUTGOING,
                target_type="director",
            ),
            PathStep(
                predicate="born_in",
                direction=OUTGOING,
                target_type="city",
            ),
        ],
        answer_type="city",
    )


class HippoRag2PriorTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_ppr_graph()

    def _storage(self, include_relation: bool = True):
        storage = InMemoryLightRagStorage()
        entities = [
            _entity("film", "Elephant", "film", "chunk-film"),
            _entity("director", "Gus Van Sant", "director", "chunk-director"),
            _entity("city", "Louisville", "city", "chunk-city"),
        ]
        for entity in entities:
            storage.upsert_entity(entity)
            storage.chunks[entity.source_chunk_ids[0]] = _chunk(
                entity.source_chunk_ids[0]
            )
        if include_relation:
            storage.upsert_relation(_relation())
        return storage

    def _retriever(
        self,
        storage: InMemoryLightRagStorage | None = None,
        typed_reader: InMemoryTypedGraphReader | None = None,
        graph_reader: _GraphReader | None = None,
    ) -> HippoRag2PriorRetriever:
        storage = storage or self._storage()
        typed_reader = typed_reader or InMemoryTypedGraphReader(
            adjacency={
                "film": [
                    TypedGraphEdge(
                        relation_id="r-directed",
                        source_entity_id="film",
                        target_entity_id="director",
                        predicate="directed_by",
                        validation_status="valid",
                    )
                ],
                "director": [
                    TypedGraphEdge(
                        relation_id="r-born",
                        source_entity_id="director",
                        target_entity_id="city",
                        predicate="born_in",
                        validation_status="valid",
                    )
                ],
            },
            entity_types={
                "film": ["film"],
                "director": ["director"],
                "city": ["city"],
            },
        )
        return HippoRag2PriorRetriever(
            storage=storage,
            graph_reader=graph_reader
            or _GraphReader(
                [
                    ("film", "director", 1.0),
                    ("director", "city", 1.0),
                ],
                {
                    "film": ["chunk-film"],
                    "director": ["chunk-director"],
                    "city": ["chunk-city"],
                },
            ),
            embedder=_Embedder(),
            typed_graph_reader=typed_reader,
            enable_typed_query=False,
            top_k_seed_passages=3,
        )

    def test_restart_distributions_are_normalized_before_mixing(self) -> None:
        base = [
            HippoRag2SeedNode(
                node_id="a",
                node_type="phrase",
                name="A",
                similarity=3.0,
                reset_probability=3.0,
            ),
            HippoRag2SeedNode(
                node_id="b",
                node_type="phrase",
                name="B",
                similarity=1.0,
                reset_probability=1.0,
            ),
        ]

        seeds, mass, overlap, active_ids = _mix_seed_nodes(
            base,
            {"b": 0.25, "c": 0.75},
            0.2,
            {"a", "b", "c"},
            {"c": "C"},
        )

        weights = {seed.node_id: seed.reset_probability for seed in seeds}
        self.assertAlmostEqual(weights["a"], 0.6)
        self.assertAlmostEqual(weights["b"], 0.25)
        self.assertAlmostEqual(weights["c"], 0.15)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(mass, 0.2)
        self.assertEqual(overlap, 1)
        self.assertEqual(active_ids, {"b", "c"})

    def test_zero_weight_preserves_native_seeds_exactly(self) -> None:
        base = [
            HippoRag2SeedNode(
                node_id="a",
                node_type="phrase",
                name="A",
                similarity=2.0,
                reset_probability=2.0,
            )
        ]

        seeds, mass, overlap, active_ids = _mix_seed_nodes(
            base, {"b": 1.0}, 0.0, {"a", "b"}, {"b": "B"}
        )

        self.assertEqual(seeds, base)
        self.assertEqual((mass, overlap, active_ids), (0.0, 0, set()))

    def test_complete_paths_add_entity_restart_mass(self) -> None:
        result = self._retriever().retrieve_with_prior(
            question="Where was the director of Elephant born?",
            prior_prediction=_prior(),
            top_k_entities=10,
            top_k_chunks=3,
            enable_rerank=False,
            enable_triple_filter=False,
            prior_restart_weight=0.2,
        )

        self.assertEqual(result.prior.completed_path_count, 1)
        self.assertEqual(
            result.prior.prior_seed_node_ids, ["city", "director"]
        )
        self.assertAlmostEqual(result.prior.effective_restart_mass, 0.2)
        self.assertAlmostEqual(
            sum(seed.reset_probability for seed in result.seed_nodes), 1.0
        )
        self.assertGreaterEqual(result.prior.prior_entities_in_ranked_count, 1)

    def test_empty_prior_is_a_native_no_op(self) -> None:
        retriever = self._retriever()
        native = retriever.retrieve(
            "question", enable_rerank=False, enable_triple_filter=False
        )
        result = retriever.retrieve_with_prior(
            question="question",
            prior_prediction=OntologyPathPrior(question="question"),
            enable_rerank=False,
            enable_triple_filter=False,
        )

        self.assertEqual(
            result.model_dump(exclude={"prior"}), native.model_dump()
        )
        self.assertEqual(result.prior.effective_restart_mass, 0.0)
        self.assertEqual(result.prior.fallback_reason, "no_prior_anchors")

    def test_prior_nodes_outside_ppr_graph_use_native_dense_fallback(self) -> None:
        result = self._retriever(
            storage=self._storage(include_relation=False),
            graph_reader=_GraphReader([], {"film": ["chunk-film"]}),
        ).retrieve_with_prior(
            question="Where was the director of Elephant born?",
            prior_prediction=_prior(),
            enable_rerank=False,
            enable_triple_filter=False,
        )

        self.assertEqual(
            result.message,
            "No facts survived the filter; returning dense passage retrieval",
        )
        self.assertEqual(
            result.prior.fallback_reason,
            "prior_nodes_missing_from_ppr_graph",
        )
        self.assertEqual(result.prior.effective_restart_mass, 0.0)

    def test_complete_prior_can_start_the_walk_without_native_facts(self) -> None:
        result = self._retriever(
            storage=self._storage(include_relation=False)
        ).retrieve_with_prior(
            question="Where was the director of Elephant born?",
            prior_prediction=_prior(),
            top_k_entities=10,
            enable_rerank=False,
            enable_triple_filter=False,
            prior_restart_weight=0.2,
        )

        self.assertEqual(result.triples, [])
        self.assertNotEqual(
            result.message,
            "No facts survived the filter; returning dense passage retrieval",
        )
        self.assertTrue(result.seed_nodes)
        self.assertEqual(result.prior.completed_path_count, 1)
        self.assertGreater(result.prior.effective_restart_mass, 0.0)

    def test_comparison_assigns_equal_mass_to_each_complete_anchor(self) -> None:
        storage = self._storage()
        storage.upsert_entity(
            _entity("film-2", "Psycho", "film", "chunk-film-2")
        )
        storage.upsert_entity(
            _entity(
                "director-2",
                "Alfred Hitchcock",
                "director",
                "chunk-director-2",
            )
        )
        typed_reader = InMemoryTypedGraphReader(
            adjacency={
                "film": [
                    TypedGraphEdge(
                        relation_id="r-1",
                        source_entity_id="film",
                        target_entity_id="director",
                        predicate="directed_by",
                        validation_status="fallback",
                    )
                ],
                "film-2": [
                    TypedGraphEdge(
                        relation_id="r-2",
                        source_entity_id="film-2",
                        target_entity_id="director-2",
                        predicate="directed_by",
                        validation_status="valid",
                    )
                ],
            },
            entity_types={
                "film": ["film"],
                "director": ["director"],
                "film-2": ["film"],
                "director-2": ["director"],
            },
        )
        retriever = self._retriever(storage=storage, typed_reader=typed_reader)
        prior = OntologyPathPrior(
            question_type=COMPARISON,
            anchors=[
                Anchor(name="Elephant", entity_type="film"),
                Anchor(name="Psycho", entity_type="film"),
            ],
            steps=[
                PathStep(
                    predicate="directed_by",
                    direction=OUTGOING,
                    target_type="director",
                )
            ],
        )

        expansion = retriever._expand_prior(prior)
        distribution, fallback = retriever._prior_distribution(prior, expansion)

        self.assertIsNone(fallback)
        self.assertAlmostEqual(distribution["director"], 0.5)
        self.assertAlmostEqual(distribution["director-2"], 0.5)

    def test_incomplete_comparison_disables_the_prior(self) -> None:
        retriever = self._retriever()
        prior = OntologyPathPrior(
            question_type=COMPARISON,
            anchors=[
                Anchor(name="Elephant", entity_type="film"),
                Anchor(name="Unknown", entity_type="film"),
            ],
            steps=[
                PathStep(
                    predicate="directed_by",
                    direction=OUTGOING,
                    target_type="director",
                )
            ],
        )

        expansion = retriever._expand_prior(prior)
        distribution, fallback = retriever._prior_distribution(prior, expansion)

        self.assertEqual(distribution, {})
        self.assertEqual(fallback, "incomplete_comparison_paths")


class HippoRag2PriorApiTests(unittest.TestCase):
    def test_endpoint_uses_hippo_contract_and_forwards_restart_weight(self) -> None:
        app = FastAPI()
        app.include_router(indexingTypedRouter)
        type_predictor = Mock()
        type_predictor.predict.return_value = QuestionTypePrediction(
            question_type=BRIDGE
        )
        prior_predictor = Mock()
        prior_predictor.predict.return_value = _prior()
        app.dependency_overrides[
            typed_api.getPromptQuestionTypePredictor
        ] = lambda: type_predictor
        app.dependency_overrides[
            typed_api.getPromptOntologyPathPrior
        ] = lambda: prior_predictor
        retriever = Mock()
        retriever.retrieve_with_prior.return_value = HippoRag2PriorRetrieval(
            question="question",
            prior=HippoRag2PriorDiagnostics(question_type=BRIDGE),
        )

        with patch.object(
            typed_api,
            "get_indexing_typed_prior_retriever",
            return_value=retriever,
        ) as factory:
            response = TestClient(app).post(
                "/indexingTyped/prior/hipporag2/retrieve",
                json={
                    "question": "question",
                    "top_k_entities": 7,
                    "top_k_chunks": 2,
                    "prior_restart_weight": 0.25,
                    "enable_rerank": False,
                    "enable_triple_filter": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        factory.assert_called_once_with(True)
        kwargs = retriever.retrieve_with_prior.call_args.kwargs
        self.assertEqual(kwargs["top_k_entities"], 7)
        self.assertEqual(kwargs["top_k_chunks"], 2)
        self.assertEqual(kwargs["prior_restart_weight"], 0.25)
        self.assertEqual(
            kwargs["prior_prediction"], prior_predictor.predict.return_value
        )
        self.assertNotIn("mode", kwargs)
        self.assertNotIn("top_k", kwargs)


if __name__ == "__main__":
    unittest.main()
