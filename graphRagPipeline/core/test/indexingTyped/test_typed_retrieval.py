from __future__ import annotations

import math
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import indexingTyped.api as typed_api

from hippoRag2Retrieval.models import HippoRag2Triple
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from indexingTyped.api import TypedLightRagRetrieveRequest, indexingTypedRouter
from indexingTyped.graph_reader import InMemoryTypedGraphReader, TypedGraphEdge
from indexingTyped.models import TypedQueryTerms
from indexingTyped.query_analysis import _parse_typed_query_output
from indexingTyped.HippoRag2TypedRetriever import (
    QUERY_TO_TYPED_FACT_INSTRUCTION,
    HippoRag2TypedRetriever,
    _merged_by_max,
)
from indexingTyped.LightRagTypedRetriever import (
    QUERY_TO_TYPED_ENTITY_INSTRUCTION,
    QUERY_TO_TYPED_RELATION_INSTRUCTION,
    LightRagTypedRetriever,
)
from lightRag.models import (
    LightRagChunk, LightRagEntity, LightRagRelation, LightRagRetrieval, QueryKeywords,
)
from lightRag.retrieval import _GraphSearchState, _QueryAnalysis, _specificity
from lightragOntPriorRetrieval import OntologyPathPrior, QuestionTypePrediction
from lightragOntPriorRetrieval.ontologyPathPrior import Anchor, PathStep
from test_support import InMemoryLightRagStorage


def _triple(relation_id: str, similarity: float) -> HippoRag2Triple:
    return HippoRag2Triple(
        relation_id=relation_id,
        source_entity_id="a",
        target_entity_id="b",
        source_name="A",
        target_name="B",
        description="",
        similarity=similarity,
    )


class _RecordingEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.batches: list[list[str]] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.queries.extend(queries)
        self.batches.append(list(queries))
        return [
            [1.0 if index % 2 == 0 else 0.0, 1.0 if index % 2 else 0.0]
            for index, _ in enumerate(queries)
        ]


class _TypedKeywordAnalyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=["Freddie Mercury"],
            high_level_keywords=["place of birth"],
        )


class _TypedTermAnalyzer:
    def analyze(self, question: str) -> TypedQueryTerms:
        return TypedQueryTerms(
            entity_types=["singer", "city"],
            relation_predicates=["born_in"],
        )


class _FailingTypedTermAnalyzer:
    def analyze(self, question: str) -> TypedQueryTerms:
        raise RuntimeError("typed analysis unavailable")


class _SearchRecordingStorage:
    def __init__(self) -> None:
        self.entity_queries: list[list[list[float]]] = []
        self.relation_queries: list[list[list[float]]] = []

    def search_entities(self, query_embeddings, top_k, min_score):
        self.entity_queries.append(query_embeddings)
        return []

    def search_relations(self, query_embeddings, top_k, min_score):
        self.relation_queries.append(query_embeddings)
        return []

    def get_relations_for_entities(self, entity_ids, limit, use_specificity=False):
        return []

    def get_relations(self, relation_ids):
        return []

    def get_entities(self, entity_ids):
        return []

    def get_chunks(self, chunk_ids):
        return []


class MergeTests(unittest.TestCase):
    """Max statt Ersetzen: die typisierte Query darf nur zusaetzlich finden."""

    def test_higher_similarity_wins_per_relation(self) -> None:
        merged = _merged_by_max(
            [_triple("r1", 0.9), _triple("r2", 0.4)],
            [_triple("r1", 0.5), _triple("r3", 0.7)],
        )

        by_id = {item.relation_id: item.similarity for item in merged}
        self.assertEqual(by_id, {"r1": 0.9, "r2": 0.4, "r3": 0.7})

    def test_result_is_sorted_by_similarity(self) -> None:
        merged = _merged_by_max([_triple("r2", 0.4)], [_triple("r1", 0.8)])

        self.assertEqual([item.relation_id for item in merged], ["r1", "r2"])

    def test_a_typed_only_hit_survives(self) -> None:
        merged = _merged_by_max([], [_triple("r9", 0.3)])

        self.assertEqual(len(merged), 1)

    def test_nothing_is_lost_from_the_plain_list(self) -> None:
        plain = [_triple("r1", 0.9), _triple("r2", 0.8)]
        merged = _merged_by_max(plain, [])

        self.assertEqual(len(merged), 2)


class TypedQueryTests(unittest.TestCase):
    def _retriever(self, enable: bool) -> HippoRag2TypedRetriever:
        retriever = HippoRag2TypedRetriever.__new__(HippoRag2TypedRetriever)
        retriever.embedder = _RecordingEmbedder()
        retriever.enable_typed_query = enable
        return retriever

    def test_instruction_mirrors_the_indexed_triple_form(self) -> None:
        self.assertIn("[Type]", QUERY_TO_TYPED_FACT_INSTRUCTION)
        self.assertIn("Subject", QUERY_TO_TYPED_FACT_INSTRUCTION)

    def test_typed_query_is_embedded_with_its_own_instruction(self) -> None:
        retriever = self._retriever(True)

        retriever._encode_typed_fact_query("Wo wurde Freddie Mercury geboren?")

        self.assertEqual(len(retriever.embedder.queries), 1)
        self.assertIn(
            QUERY_TO_TYPED_FACT_INSTRUCTION, retriever.embedder.queries[0]
        )
        self.assertIn("Freddie Mercury", retriever.embedder.queries[0])

    def test_switch_off_falls_back_to_the_base_path(self) -> None:
        retriever = self._retriever(False)

        with patch.object(
            HippoRag2Retriever,
            "_match_triples",
            autospec=True,
            return_value=[_triple("r1", 0.5)],
        ) as base:
            result = retriever._match_triples("frage", [0.1], False, None)

        self.assertEqual(base.call_count, 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(retriever.embedder.queries, [])

    def test_switch_on_runs_both_queries(self) -> None:
        retriever = self._retriever(True)
        retriever.triple_filter = None

        with patch.object(
            HippoRag2Retriever,
            "_match_triples",
            autospec=True,
            return_value=[_triple("r1", 0.5)],
        ) as base:
            retriever._match_triples("frage", [0.1], False, None)

        self.assertEqual(base.call_count, 2)
        self.assertEqual(len(retriever.embedder.queries), 1)


class LightRagTypedQueryTests(unittest.TestCase):
    def _retriever(
        self, enable: bool
    ) -> tuple[LightRagTypedRetriever, _SearchRecordingStorage, _RecordingEmbedder]:
        storage = _SearchRecordingStorage()
        embedder = _RecordingEmbedder()
        retriever = LightRagTypedRetriever(
            storage=storage,
            query_analyzer=_TypedKeywordAnalyzer(),
            embedder=embedder,
            enable_typed_query=enable,
            typed_query_analyzer=_TypedTermAnalyzer(),
        )
        return retriever, storage, embedder

    def _retriever_with_graph(self, enable: bool):
        retriever, _, embedder = self._retriever(enable)
        storage = InMemoryLightRagStorage()
        storage.entities = {
            key: LightRagEntity(
                id=key, name=key, description=key, entity_type=entity_type,
                embedding=embedding, source_chunk_ids=[f"chunk-{key}"],
            )
            for key, entity_type, embedding in (
                ("person", "singer", [1.0, 0.0]),
                ("city", "city", [0.6, 0.8]),
            )
        }
        storage.chunks = {
            f"chunk-{key}": LightRagChunk(
                id=f"chunk-{key}", document_id=key, document_name=key,
                position=0, text=f"Evidence about {key}", embedding=entity.embedding,
            )
            for key, entity in storage.entities.items()
        }
        storage.relations = {
            key: LightRagRelation(
                id=key, source_entity_id="person", target_entity_id="city",
                source_name="person", target_name="city", description=key,
                native_type=native_type, embedding=embedding,
                source_chunk_ids=["chunk-person", "chunk-city"],
            )
            for key, native_type, embedding in (
                ("a", "RELATED", [0.7, 0.7]),
                ("z", "BORN_IN", [1.0, 0.0]),
            )
        }
        retriever.storage = storage
        return retriever, storage, embedder

    def test_empty_prior_preserves_results_and_searches_in_all_modes(self) -> None:
        prior = OntologyPathPrior()
        for mode in ("local", "global", "hybrid", "mix"):
            for enable in (False, True):
                with self.subTest(mode=mode, typed=enable):
                    retriever, storage, _ = self._retriever_with_graph(enable)
                    kwargs = dict(
                        question="Where was Freddie Mercury born?", mode=mode,
                        top_k=4, top_k_chunks=2, enable_rerank=False,
                    )
                    with (
                        patch.object(storage, "search_entities", wraps=storage.search_entities) as entities,
                        patch.object(storage, "search_relations", wraps=storage.search_relations) as relations,
                    ):
                        expected = retriever.retrieve(**kwargs)
                        entity_calls = list(entities.call_args_list)
                        relation_calls = list(relations.call_args_list)
                        entities.reset_mock()
                        relations.reset_mock()
                        actual = retriever.retrieve_with_prior(
                            priorPrediction=prior, **kwargs
                        )

                    self.assertTrue(expected.entities)
                    self.assertTrue(expected.chunks)
                    self.assertEqual(
                        actual.model_dump(exclude={"prior"}),
                        expected.model_dump(exclude={"prior"}),
                    )
                    self.assertEqual(actual.prior.anchors, [])
                    self.assertEqual(actual.prior.steps, [])
                    self.assertEqual(actual.prior.completed_path_count, 0)
                    self.assertEqual(entities.call_args_list, entity_calls)
                    self.assertEqual(relations.call_args_list, relation_calls)

    def test_prior_terms_apply_without_applies_gate(self) -> None:
        step = PathStep(
            predicate="born_in", direction="outgoing", target_type="place"
        )
        priors = [
            OntologyPathPrior(question_type="bridge", steps=[step]),
            OntologyPathPrior(
                question_type="unclear", steps=[step],
                anchors=[Anchor(name="person", entity_type="singer")],
            ),
        ]
        for prior in priors:
            with self.subTest(prior=prior.question_type, anchors=bool(prior.anchors)):
                retriever, storage, _ = self._retriever_with_graph(True)
                kwargs = dict(
                    question="Where was Freddie Mercury born?",
                    enable_rerank=False,
                )
                plain = retriever.retrieve(**kwargs)
                boosted = retriever.retrieve_with_prior(
                    priorPrediction=prior, **kwargs
                )

                self.assertEqual(
                    [item.relation.id for item in plain.relations], ["a", "z"]
                )
                self.assertEqual(
                    [item.relation.id for item in boosted.relations], ["z", "a"]
                )

    def test_active_prior_uses_same_searches_but_changes_ranking(self) -> None:
        retriever, storage, _ = self._retriever_with_graph(True)
        prior = OntologyPathPrior(
            question_type="bridge",
            anchors=[Anchor(name="person", entity_type="singer")],
            steps=[PathStep(predicate="born_in", direction="outgoing", target_type="place")],
        )
        kwargs = dict(question="Where was Freddie Mercury born?", enable_rerank=False)
        with (
            patch.object(storage, "search_entities", wraps=storage.search_entities) as entities,
            patch.object(storage, "search_relations", wraps=storage.search_relations) as relations,
        ):
            plain = retriever.retrieve(**kwargs)
            boosted = retriever.retrieve_with_prior(priorPrediction=prior, **kwargs)

        self.assertEqual(entities.call_args_list[0], entities.call_args_list[1])
        self.assertEqual(relations.call_args_list[0], relations.call_args_list[1])
        self.assertEqual([item.relation.id for item in plain.relations], ["a", "z"])
        self.assertEqual([item.relation.id for item in boosted.relations], ["z", "a"])
        self.assertAlmostEqual(
            boosted.relations[0].score, retriever.PRIO_BONI
        )

    def test_typed_queries_mirror_entity_and_relation_vector_formats(self) -> None:
        retriever, storage, embedder = self._retriever(True)

        result = retriever.retrieve(
            "Wo wurde Freddie Mercury geboren?",
            mode="hybrid",
            top_k=4,
            top_k_chunks=2,
            enable_rerank=False,
        )

        self.assertEqual(result.entities, [])
        self.assertEqual(result.relations, [])
        self.assertEqual(len(embedder.batches), 1)
        self.assertEqual(len(embedder.batches[0]), 5)
        self.assertEqual(embedder.batches[0][0], "Freddie Mercury")
        self.assertIn(QUERY_TO_TYPED_ENTITY_INSTRUCTION, embedder.batches[0][1])
        self.assertIn("Ontology types: Singer, City", embedder.batches[0][1])
        self.assertEqual(embedder.batches[0][2], "place of birth")
        self.assertIn(
            QUERY_TO_TYPED_RELATION_INSTRUCTION, embedder.batches[0][3]
        )
        self.assertIn("Ontology predicates: born_in", embedder.batches[0][3])
        self.assertIn(
            "Ontology endpoint types: Singer, City", embedder.batches[0][3]
        )
        self.assertEqual(
            embedder.batches[0][4], "Wo wurde Freddie Mercury geboren?"
        )
        self.assertEqual(len(storage.entity_queries[0]), 2)
        self.assertEqual(len(storage.relation_queries[0]), 2)

    def test_switch_off_uses_exact_native_embedding_path(self) -> None:
        retriever, storage, embedder = self._retriever(False)

        retriever.retrieve(
            "Wo wurde Freddie Mercury geboren?",
            mode="hybrid",
            top_k=4,
            top_k_chunks=2,
            enable_rerank=False,
        )

        self.assertEqual(
            embedder.batches,
            [[
                "Freddie Mercury",
                "place of birth",
                "Wo wurde Freddie Mercury geboren?",
            ]],
        )
        self.assertEqual(len(storage.entity_queries[0]), 1)
        self.assertEqual(len(storage.relation_queries[0]), 1)

    def test_chunk_query_is_never_typed(self) -> None:
        retriever, _, embedder = self._retriever(True)

        embeddings = retriever._typed_query_embeddings(
            "Wer ist Freddie Mercury?",
            _TypedKeywordAnalyzer().analyze("unused"),
            "local",
            _TypedTermAnalyzer().analyze("unused"),
        )

        self.assertEqual(set(embeddings), {"local", "typed_local", "chunk"})
        self.assertEqual(embedder.batches[0][-1], "Wer ist Freddie Mercury?")

    def test_typed_analysis_failure_keeps_the_native_retrieval_available(self) -> None:
        retriever, storage, embedder = self._retriever(True)
        retriever.typed_query_analyzer = _FailingTypedTermAnalyzer()

        retriever.retrieve(
            "Wo wurde Freddie Mercury geboren?",
            mode="hybrid",
            top_k=4,
            top_k_chunks=2,
            enable_rerank=False,
        )

        self.assertEqual(len(embedder.batches[0]), 5)
        self.assertEqual(len(storage.entity_queries[0]), 2)
        self.assertEqual(len(storage.relation_queries[0]), 2)


class SpecificityDampingTests(unittest.TestCase):
    """Die Form der Spezifitaet, nicht nur ihre Richtung.

    Die reine Inversion `1/n` spannte ueber zwei Groessenordnungen und hat
    damit den auf [0,1] normalisierten Aehnlichkeitsscore ueberstimmt, dessen
    Kandidaten in einem schmalen Band liegen."""

    def test_a_single_source_stays_neutral(self) -> None:
        for count in (0, 1):
            with self.subTest(count=count):
                self.assertEqual(_specificity(count), 1.0)

    def test_damping_is_monotone_and_bounded(self) -> None:
        values = [_specificity(count) for count in (1, 2, 5, 10, 100, 300)]

        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(0.0 < value <= 1.0 for value in values))

    def test_damping_shrinks_the_penalty_by_an_order_of_magnitude(self) -> None:
        """Wie viel aehnlicher ein haeufiger Treffer sein muss, um einen
        seltenen zu ueberholen.

        Mit `1/n` waren das bei 100 Quellchunks Faktor 100 - unerreichbar,
        wenn die Kandidatenscores in einem Band von etwa 1,5 liegen. Der
        Grenzwert faellt auf 5,6."""
        crossover = _specificity(1) / _specificity(100)

        self.assertAlmostEqual(crossover, 1.0 + math.log(100))
        self.assertLess(crossover, 6.0)

    def test_small_source_counts_move_closest_to_the_similarity(self) -> None:
        """Dort, wo die meisten Kandidaten liegen, schrumpft der Grenzwert am
        staerksten - von 5 auf 2,6."""
        crossover = _specificity(1) / _specificity(5)

        self.assertLess(crossover, 3.0)
        # Ehrlich zur Restwirkung: 2,6 liegt weiterhin ueber der Spannweite,
        # die die Aehnlichkeitsscores realistisch abdecken. Die Daempfung
        # verkleinert das Uebergewicht deutlich, sie hebt es nicht auf.
        self.assertGreater(crossover, 1.5)


class LightRagPriorRankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = LightRagTypedRetriever(
            storage=_SearchRecordingStorage(),
            query_analyzer=_TypedKeywordAnalyzer(),
            embedder=_RecordingEmbedder(),
            enable_typed_query=False,
        )

    @staticmethod
    def _relation(relation_id: str, native_type: str) -> LightRagRelation:
        return LightRagRelation(
            id=relation_id,
            source_entity_id="person",
            target_entity_id="place",
            source_name="Person",
            target_name="Place",
            description="",
            native_type=native_type,
        )

    def test_relation_bonus_changes_top_k_across_search_channels(self) -> None:
        relations = [
            self._relation("first", "LOCATED_IN"),
            self._relation("birth", "BORN_IN"),
        ]
        state = _GraphSearchState(
            relation_scores={"first": 0.6, "birth": 0.55},
            local_relation_ids=["first"],
            global_relation_ids=["birth"],
        )

        ranked = self.retriever._rank_relations_prior(
            relations, state, 1, False, {"born_in"}
        )

        self.assertEqual([item.relation.id for item in ranked], ["birth"])
        self.assertAlmostEqual(
            ranked[0].score, 0.55 * self.retriever.PRIO_BONI
        )

    def test_relation_ties_keep_channel_order_without_duplicates(self) -> None:
        relations = [self._relation(key, "RELATED") for key in ("z", "a", "b")]
        state = _GraphSearchState(
            relation_scores={"z": 0.6, "a": 0.6, "b": 0.6},
            local_relation_ids=["z", "a"],
            global_relation_ids=["b", "z"],
        )

        ranked = self.retriever._rank_relations_prior(
            relations, state, 3, False, {"born_in"}
        )

        self.assertEqual([item.relation.id for item in ranked], ["z", "b", "a"])
        self.assertEqual([item.score for item in ranked], [0.6, 0.6, 0.6])

    def test_relation_sorting_respects_specificity_after_bonus(self) -> None:
        birth = self._relation("birth", "BORN_IN")
        birth.mention_count = 2
        relations = [birth, self._relation("specific", "LOCATED_IN")]
        state = _GraphSearchState(
            relation_scores={"birth": 0.9, "specific": 0.6},
            local_relation_ids=["birth", "specific"],
        )

        ranked = self.retriever._rank_relations_prior(
            relations, state, 2, True, {"born_in"}
        )

        self.assertEqual([item.relation.id for item in ranked], ["birth", "specific"])
        self.assertAlmostEqual(
            ranked[0].score,
            0.9 * _specificity(2) * self.retriever.PRIO_BONI,
        )

    def test_entity_subclass_bonus_changes_top_k(self) -> None:
        entities = [
            LightRagEntity(id="person", name="Person", description="", entity_type="person"),
            LightRagEntity(id="city", name="City", description="", entity_type="city"),
        ]
        state = _GraphSearchState(entity_scores={"person": 0.6, "city": 0.55})

        ranked = self.retriever._rank_entities_prior(
            entities, state, 1, False, {"place"}
        )

        self.assertEqual([item.entity.id for item in ranked], ["city"])
        self.assertAlmostEqual(
            ranked[0].score, 0.55 * self.retriever.PRIO_BONI
        )

    def test_type_bonus_marks_the_entities_it_touched(self) -> None:
        entities = [
            LightRagEntity(id="person", name="Person", description="", entity_type="person"),
            LightRagEntity(id="city", name="City", description="", entity_type="city"),
        ]
        state = _GraphSearchState(entity_scores={"person": 0.6, "city": 0.55})

        ranked = self.retriever._rank_entities_prior(
            entities, state, 2, False, {"place"}
        )

        marks = {item.entity.id: item.matched_by for item in ranked}
        self.assertIn("prior-type", marks["city"])
        self.assertNotIn("prior-type", marks["person"])

    def test_type_bonus_marks_the_relations_it_touched(self) -> None:
        relations = [
            self._relation("first", "LOCATED_IN"),
            self._relation("birth", "BORN_IN"),
        ]
        state = _GraphSearchState(
            relation_scores={"first": 0.6, "birth": 0.55},
            local_relation_ids=["first", "birth"],
        )

        ranked = self.retriever._rank_relations_prior(
            relations, state, 2, False, {"born_in"}
        )

        marks = {item.relation.id: item.matched_by for item in ranked}
        self.assertIn("prior-type", marks["birth"])
        self.assertNotIn("prior-type", marks["first"])

    def test_nonmatching_entity_types_remain_neutral(self) -> None:
        for entity_type in (None, "", "unknown", "person", "place"):
            with self.subTest(entity_type=entity_type):
                entity = LightRagEntity(
                    id="entity", name="Entity", description="", entity_type=entity_type
                )
                ranked = self.retriever._rank_entities_prior(
                    [entity], _GraphSearchState(entity_scores={"entity": 0.5}),
                    1, False, {"city"},
                )

                self.assertEqual(ranked[0].score, 0.5)

    def test_multiple_matching_ancestors_apply_bonus_only_once(self) -> None:
        entity = LightRagEntity(
            id="city", name="City", description="", entity_type="city",
            source_chunk_ids=["chunk-1", "chunk-2", "chunk-3"],
        )

        ranked = self.retriever._rank_entities_prior(
            [entity], _GraphSearchState(entity_scores={"city": 0.9}),
            1, True, {"place", "entity"},
        )

        self.assertAlmostEqual(
            ranked[0].score,
            0.9 * _specificity(3) * self.retriever.PRIO_BONI,
        )


class LightRagPriorPathExpansionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = InMemoryLightRagStorage()
        self.storage.entities = {
            entity.id: entity
            for entity in (
                LightRagEntity(
                    id="film", name="Elephant", description="",
                    entity_type="film",
                ),
                LightRagEntity(
                    id="director", name="Gus Van Sant", description="",
                    entity_type="director",
                ),
                LightRagEntity(
                    id="city", name="Louisville", description="",
                    entity_type="city",
                ),
            )
        }
        self.storage.relations = {
            relation.id: relation
            for relation in (
                LightRagRelation(
                    id="directed", source_entity_id="film",
                    target_entity_id="director", source_name="Elephant",
                    target_name="Gus Van Sant", description="",
                    native_type="DIRECTED_BY",
                ),
                LightRagRelation(
                    id="birth", source_entity_id="director",
                    target_entity_id="city", source_name="Gus Van Sant",
                    target_name="Louisville", description="",
                    native_type="BORN_IN",
                ),
            )
        }
        self.reader = InMemoryTypedGraphReader(
            adjacency={
                "film": [self._edge("directed", "film", "director", "directed_by")],
                "director": [self._edge("birth", "director", "city", "born_in")],
            },
            entity_types={
                "film": ["film"],
                "director": ["director", "person"],
                "city": ["city", "place"],
            },
        )
        self.retriever = LightRagTypedRetriever(
            storage=self.storage,
            query_analyzer=_TypedKeywordAnalyzer(),
            embedder=_RecordingEmbedder(),
            enable_typed_query=False,
            typed_graph_reader=self.reader,
        )

    @staticmethod
    def _edge(
            relation_id: str,
            source: str,
            target: str,
            predicate: str,
            status: str = "valid",
    ) -> TypedGraphEdge:
        return TypedGraphEdge(
            relation_id=relation_id,
            source_entity_id=source,
            target_entity_id=target,
            predicate=predicate,
            validation_status=status,
        )

    @staticmethod
    def _bridge_prior() -> OntologyPathPrior:
        return OntologyPathPrior(
            question_type="unclear",
            anchors=[Anchor(name="Elephant", entity_type="film")],
            steps=[
                PathStep(
                    predicate="directed_by", direction="outgoing",
                    target_type="director",
                ),
                PathStep(
                    predicate="born_in", direction="outgoing",
                    target_type="city",
                ),
            ],
        )

    def test_response_reports_grounded_anchors_and_prior_steps(self) -> None:
        result = self.retriever.retrieve_with_prior(
            question="Where was the director of Elephant born?",
            priorPrediction=self._bridge_prior(),
            enable_rerank=False,
        )

        self.assertIsNotNone(result.prior)
        self.assertEqual(
            result.prior.model_dump(
                exclude={
                    "type_boosted_entity_count",
                    "type_boosted_relation_count",
                }
            ),
            {
                "question_type": "unclear",
                "anchors": [
                    {
                        "requested_name": "Elephant",
                        "requested_type": "film",
                        "entity_id": "film",
                        "entity_name": "Elephant",
                        "entity_type": "film",
                    }
                ],
                "steps": [
                    {
                        "predicate": "directed_by",
                        "direction": "outgoing",
                        "target_type": "director",
                    },
                    {
                        "predicate": "born_in",
                        "direction": "outgoing",
                        "target_type": "city",
                    },
                ],
                "completed_path_count": 1,
                "proposed_anchor_count": 1,
                "anchors_dropped_unknown_name": 0,
                "anchors_dropped_type_mismatch": 0,
                "expansion_error": None,
                "paths": [
                    {
                        "entity_ids": ["film", "director", "city"],
                        "entity_names": [
                            "Elephant", "Gus Van Sant", "Louisville",
                        ],
                        "relation_ids": ["directed", "birth"],
                        "predicates": ["directed_by", "born_in"],
                        "validation_statuses": ["valid", "valid"],
                        "confidence": 1.0,
                    }
                ],
                "deepest_step_reached": 2,
                "rejected_predicate": 0,
                "rejected_target_type": 0,
                "rejected_cycle": 0,
                "dropped_by_beam": 0,
                "reachable_if_flipped": 0,
            },
        )

    def test_reported_path_names_the_entities_it_reached(self) -> None:
        result = self.retriever.retrieve_with_prior(
            question="Where was the director of Elephant born?",
            priorPrediction=self._bridge_prior(),
            enable_rerank=False,
        )

        path = result.prior.paths[0]
        self.assertEqual(
            path.entity_names, ["Elephant", "Gus Van Sant", "Louisville"]
        )
        self.assertEqual(path.predicates, ["directed_by", "born_in"])
        self.assertEqual(
            {item.entity.id for item in result.entities
             if "prior-path" in item.matched_by},
            {"film", "director", "city"},
        )

    def test_gate_counters_name_the_step_that_stops_the_chain(self) -> None:
        """Zweiter Hop fehlt: die Kette kommt bis Tiefe 1 und stirbt am
        Praedikat, nicht an der Zielklasse."""
        self.retriever.typed_graph_reader = InMemoryTypedGraphReader(
            adjacency={
                "film": [
                    self._edge("directed", "film", "director", "directed_by")
                ],
                "director": [
                    self._edge("other", "director", "city", "located_in")
                ],
            },
            entity_types=self.reader.get_entity_types(),
        )

        result = self.retriever.retrieve_with_prior(
            question="Where was the director of Elephant born?",
            priorPrediction=self._bridge_prior(),
            enable_rerank=False,
        )

        self.assertEqual(result.prior.completed_path_count, 0)
        self.assertEqual(result.prior.deepest_step_reached, 1)
        self.assertEqual(result.prior.rejected_predicate, 1)
        self.assertEqual(result.prior.rejected_target_type, 0)

    def test_wrong_target_type_is_counted_apart_from_a_wrong_predicate(
            self,
    ) -> None:
        self.retriever.typed_graph_reader = InMemoryTypedGraphReader(
            adjacency={
                "film": [
                    self._edge("directed", "film", "director", "directed_by")
                ],
                "director": [self._edge("birth", "director", "city", "born_in")],
            },
            entity_types={
                "film": ["film"],
                "director": ["director"],
                "city": ["person"],
            },
        )

        result = self.retriever.retrieve_with_prior(
            question="Where was the director of Elephant born?",
            priorPrediction=self._bridge_prior(),
            enable_rerank=False,
        )

        self.assertEqual(result.prior.completed_path_count, 0)
        self.assertEqual(result.prior.deepest_step_reached, 1)
        self.assertEqual(result.prior.rejected_target_type, 1)
        self.assertEqual(result.prior.rejected_predicate, 0)

    def test_edges_that_only_fit_reversed_are_counted_not_walked(self) -> None:
        """Die Kante steht andersherum im Graphen. Der Walk nimmt sie nicht -
        aber der Zaehler sagt, dass eine Richtungslockerung hier greifen
        wuerde."""
        self.retriever.typed_graph_reader = InMemoryTypedGraphReader(
            adjacency={
                "director": [
                    self._edge("directed", "director", "film", "directed_by")
                ]
            },
            entity_types={"director": ["director"], "film": ["film"]},
        )

        result = self.retriever.retrieve_with_prior(
            question="Which film did Gus Van Sant direct?",
            priorPrediction=OntologyPathPrior(
                anchors=[Anchor(name="Gus Van Sant", entity_type="director")],
                steps=[
                    PathStep(
                        predicate="directed_by", direction="incoming",
                        target_type="film",
                    )
                ],
            ),
            enable_rerank=False,
        )

        self.assertEqual(result.prior.completed_path_count, 0)
        self.assertEqual(result.prior.deepest_step_reached, 0)
        self.assertEqual(result.prior.reachable_if_flipped, 1)

    def test_unknown_anchor_name_is_reported_apart_from_a_type_mismatch(
            self,
    ) -> None:
        cases = {
            "Nosferatu": ("anchors_dropped_unknown_name", "film"),
            "Elephant": ("anchors_dropped_type_mismatch", "city"),
        }
        for name, (counter, requested_type) in cases.items():
            with self.subTest(anchor=name):
                result = self.retriever.retrieve_with_prior(
                    question="Where was the director of Elephant born?",
                    priorPrediction=OntologyPathPrior(
                        anchors=[
                            Anchor(name=name, entity_type=requested_type)
                        ],
                        steps=self._bridge_prior().steps,
                    ),
                    enable_rerank=False,
                )

                self.assertEqual(result.prior.anchors, [])
                self.assertEqual(result.prior.proposed_anchor_count, 1)
                self.assertEqual(getattr(result.prior, counter), 1)
                self.assertEqual(result.prior.completed_path_count, 0)
                self.assertIsNone(result.prior.expansion_error)

    def test_a_broken_expansion_is_reported_instead_of_looking_empty(
            self,
    ) -> None:
        class _BrokenReader:
            def get_entity_types(self):
                raise RuntimeError("neo4j is down")

            def get_typed_adjacency(self):
                raise RuntimeError("neo4j is down")

        self.retriever.typed_graph_reader = _BrokenReader()

        result = self.retriever.retrieve_with_prior(
            question="Where was the director of Elephant born?",
            priorPrediction=self._bridge_prior(),
            enable_rerank=False,
        )

        self.assertEqual(result.prior.anchors, [])
        self.assertEqual(result.prior.proposed_anchor_count, 1)
        self.assertEqual(
            result.prior.expansion_error, "RuntimeError: neo4j is down"
        )

    def test_response_reports_grounded_anchor_without_steps(self) -> None:
        result = self.retriever.retrieve_with_prior(
            question="Is Elephant a film?",
            priorPrediction=OntologyPathPrior(
                question_type="comparison",
                anchors=[Anchor(name="Elephant", entity_type="film")],
            ),
            enable_rerank=False,
        )

        self.assertEqual(
            [anchor.entity_id for anchor in result.prior.anchors], ["film"]
        )
        self.assertEqual(result.prior.steps, [])
        self.assertEqual(result.prior.completed_path_count, 0)

    def test_incoming_step_uses_the_real_edge_direction(self) -> None:
        prior = OntologyPathPrior(
            anchors=[Anchor(name="Gus Van Sant", entity_type="director")],
            steps=[
                PathStep(
                    predicate="directed_by", direction="incoming",
                    target_type="film",
                )
            ],
        )

        state = _GraphSearchState()
        entity_scores, relation_scores = (
            self.retriever._expand_candidates_from_prior(state, prior)
        )

        self.assertEqual(set(entity_scores), {"director", "film"})
        self.assertEqual(set(relation_scores), {"directed"})
        self.assertNotIn("city", state.entity_scores)

    def test_partial_path_does_not_add_candidates(self) -> None:
        self.reader = InMemoryTypedGraphReader(
            adjacency={
                "film": [self._edge("directed", "film", "director", "directed_by")]
            },
            entity_types=self.reader.get_entity_types(),
        )
        self.retriever.typed_graph_reader = self.reader
        state = _GraphSearchState(entity_scores={"ann": 0.8})

        entity_scores, relation_scores = (
            self.retriever._expand_candidates_from_prior(
                state, self._bridge_prior()
            )
        )

        self.assertEqual(entity_scores, {})
        self.assertEqual(relation_scores, {})
        self.assertEqual(state.entity_scores, {"ann": 0.8})
        self.assertEqual(state.relation_scores, {})

    def test_wrong_target_type_blocks_the_path(self) -> None:
        self.retriever.typed_graph_reader = InMemoryTypedGraphReader(
            adjacency={
                "director": [
                    self._edge("birth", "director", "city", "born_in")
                ]
            },
            entity_types={"director": ["director"], "city": ["person"]},
        )
        prior = OntologyPathPrior(
            anchors=[Anchor(name="Gus Van Sant", entity_type="person")],
            steps=[
                PathStep(
                    predicate="born_in", direction="outgoing",
                    target_type="city",
                )
            ],
        )

        entity_scores, relation_scores = (
            self.retriever._expand_candidates_from_prior(
                _GraphSearchState(), prior
            )
        )

        self.assertEqual(entity_scores, {})
        self.assertEqual(relation_scores, {})

    def test_domain_range_violation_reduces_path_confidence(self) -> None:
        self.retriever.typed_graph_reader = InMemoryTypedGraphReader(
            adjacency={
                "director": [
                    self._edge(
                        "birth", "director", "city", "born_in",
                        "domain_range_violation",
                    )
                ]
            },
            entity_types=self.reader.get_entity_types(),
        )
        prior = OntologyPathPrior(
            anchors=[Anchor(name="Gus Van Sant", entity_type="director")],
            steps=[
                PathStep(
                    predicate="born_in", direction="outgoing",
                    target_type="place",
                )
            ],
        )

        entity_scores, relation_scores = (
            self.retriever._expand_candidates_from_prior(
                _GraphSearchState(), prior
            )
        )

        self.assertEqual(set(entity_scores), {"director", "city"})
        self.assertAlmostEqual(entity_scores["city"], 0.5 * 0.85)
        self.assertAlmostEqual(relation_scores["birth"], 0.5 * 0.85)


class TypedTermParsingTests(unittest.TestCase):
    def test_aliases_are_resolved_to_controlled_keys(self) -> None:
        terms = _parse_typed_query_output(
            '{"entity_types":["vocalist","town"],'
            '"relation_predicates":["birth place"]}'
        )

        self.assertEqual(terms.entity_types, ["singer", "city"])
        self.assertEqual(terms.relation_predicates, ["born_in"])

    def test_unknown_and_fallback_terms_are_removed(self) -> None:
        terms = _parse_typed_query_output(
            '{"entity_types":["entity","unknown"],'
            '"relation_predicates":["related_to","unknown"]}'
        )

        self.assertEqual(terms, TypedQueryTerms())


class LightRagTypedApiTests(unittest.TestCase):
    def test_prior_endpoint_needs_no_typed_query_flag(self) -> None:
        app = FastAPI()
        app.include_router(indexingTypedRouter)
        prior = OntologyPathPrior()
        predictor = Mock()
        predictor.predict.return_value = prior
        classifier = Mock()
        classifier.predict.return_value = QuestionTypePrediction(question_type="unclear")
        app.dependency_overrides[typed_api.getPromptOntologyPathPrior] = lambda: predictor
        app.dependency_overrides[typed_api.getPromptQuestionTypePredictor] = lambda: classifier
        retriever = Mock()
        retriever.retrieve_with_prior.return_value = LightRagRetrieval(
            question="Question?", mode="hybrid", keywords=QueryKeywords(),
        )

        with patch.object(typed_api, "get_indexing_typed_light_rag_retriever", return_value=retriever) as factory:
            with TestClient(app) as client:
                response = client.post("/indexingTyped/prior/retrieve", json={"question": "Question?"})
                schema = client.get("/openapi.json").json()

        self.assertEqual(response.status_code, 200)
        factory.assert_called_once_with(True)
        self.assertIs(retriever.retrieve_with_prior.call_args.kwargs["priorPrediction"], prior)
        request_schema = schema["paths"]["/indexingTyped/prior/retrieve"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        model = schema["components"]["schemas"][request_schema["$ref"].split("/")[-1]]
        self.assertNotIn("enable_typed_query", model["properties"])

    def test_router_exposes_a_separate_light_rag_endpoint(self) -> None:
        routes = {
            (route.path, frozenset(route.methods or set()))
            for route in indexingTypedRouter.routes
        }

        self.assertIn(
            ("/indexingTyped/lightRag/retrieve", frozenset({"POST"})),
            routes,
        )

    def test_request_can_disable_only_the_typed_embedding_channel(self) -> None:
        request = TypedLightRagRetrieveRequest(
            question="Frage", enable_typed_query=False
        )

        self.assertFalse(request.enable_typed_query)
        self.assertEqual(request.mode, "hybrid")


if __name__ == "__main__":
    unittest.main()
