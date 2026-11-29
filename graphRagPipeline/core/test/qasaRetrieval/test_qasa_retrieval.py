from __future__ import annotations

import sys
import unittest
from unittest.mock import Mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "lightRag"))

from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from qasaRetrieval.question_entities import (
    PromptQuestionEntityExtractor,
    QasaQuestionEntity,
    _parse_question_entities,
)
from qasaRetrieval.retrieval import QasaRetriever
from qasaRetrieval.storage import (
    Neo4jQasaGraphReader,
    QasaExpansionEdge,
    QasaGraphEdge,
    normalized_cosine_to_raw_gate,
)
from test_support import InMemoryLightRagStorage


class FakeExtractor:
    def __init__(self, entities: list[str]) -> None:
        self.entities = entities

    def extract(self, question: str) -> list[str]:
        return list(self.entities)


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}
        self.queries: list[str] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.queries.extend(queries)
        return [self.vectors.get(query, [1.0, 0.0]) for query in queries]


class FakeGraphReader:
    def __init__(
        self,
        edges: list[QasaGraphEdge],
        gates: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.edges = edges
        self.gates = gates or {}
        self.frontiers: list[list[tuple[str, float]]] = []

    def expand(
        self,
        frontier,
        query_embedding,
        enable_gate,
        max_neighbours_per_node,
        *, similarity_cache=None, include_descriptions=True, neighbour_cap=None,
    ):
        self.frontiers.append(list(frontier))
        result = []
        for source_id, _ in frontier:
            candidates = []
            for edge in self.edges:
                if source_id == edge.source_id:
                    target_id = edge.target_id
                elif source_id == edge.target_id:
                    target_id = edge.source_id
                else:
                    continue
                candidates.append(
                    QasaExpansionEdge(
                        source_id=source_id,
                        target_id=target_id,
                        relation_id=edge.relation_id,
                        gate=(
                            self.gates.get((source_id, target_id), 1.0)
                            if enable_gate
                            else 1.0
                        ),
                        relation_description=edge.relation_description,
                    )
                )
            candidates.sort(key=lambda item: (-item.gate, item.target_id))
            result.extend(candidates[:max_neighbours_per_node])
        return result

    def get_active_edges(self, activations, max_edges):
        active = set(activations)
        edges = [
            edge
            for edge in self.edges
            if edge.source_id in active and edge.target_id in active
        ]
        return edges[:max_edges], len(edges) > max_edges


class FakeReranker:
    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.calls = []

    def rerank(self, question, chunks, top_k):
        self.calls.append((question, [item.chunk.id for item in chunks], top_k))
        by_id = {item.chunk.id: item for item in chunks}
        return [by_id[item] for item in self.order if item in by_id][:top_k]


class FakeClient:
    def __init__(self, output: str) -> None:
        self.output = output

    def complete(self, messages, *, temperature=0.0, max_tokens=None):
        return self.output


class FakeConnection:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.calls = []
        self.timeouts = []

    def execute_query(self, query, params=None, *, timeout_seconds=None):
        self.calls.append((query, params or {}))
        self.timeouts.append(timeout_seconds)
        return list(self.rows)


def _entity(name: str, embedding: list[float]) -> LightRagEntity:
    return LightRagEntity(
        id=f"e-{name}",
        name=name,
        description=f"Description of {name}",
        source_chunk_ids=[f"chunk-{name.lower()}"],
        embedding=embedding,
    )


def _chunk(name: str) -> LightRagChunk:
    return LightRagChunk(
        id=f"chunk-{name.lower()}",
        document_id=f"doc-{name.lower()}",
        document_name=f"Document {name}",
        position=0,
        text=f"Evidence about {name}",
        embedding=[1.0, 0.0],
    )


def _relation(source: str, target: str, relation_id: str) -> LightRagRelation:
    return LightRagRelation(
        id=relation_id,
        source_entity_id=f"e-{source}",
        target_entity_id=f"e-{target}",
        source_name=source,
        target_name=target,
        description=f"{source} relates to {target}",
        keywords=["related"],
        source_chunk_ids=[f"chunk-{target.lower()}"],
    )


class QasaRetrieverTest(unittest.TestCase):
    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for name, embedding in (
            ("Alice", [1.0, 0.0]),
            ("Bob", [0.7, 0.7]),
            ("Carol", [0.0, 1.0]),
            ("Dave", [0.6, 0.8]),
        ):
            storage.upsert_entity(_entity(name, embedding))
            storage.chunks[f"chunk-{name.lower()}"] = _chunk(name)
        storage.upsert_relation(_relation("Alice", "Bob", "r-ab"))
        storage.upsert_relation(_relation("Bob", "Carol", "r-bc"))
        storage.upsert_relation(_relation("Alice", "Dave", "r-ad"))
        return storage

    def _edges(self) -> list[QasaGraphEdge]:
        return [
            QasaGraphEdge("e-Alice", "e-Bob", "r-ab", "related"),
            QasaGraphEdge("e-Bob", "e-Carol", "r-bc", "related"),
            QasaGraphEdge("e-Alice", "e-Dave", "r-ad", "related"),
        ]

    def _retriever(self, storage=None, **overrides) -> QasaRetriever:
        defaults = dict(
            storage=storage or self._storage(),
            graph_reader=FakeGraphReader(self._edges()),
            entity_extractor=FakeExtractor(["Alice"]),
            embedder=FakeEmbedder(),
            max_path_candidates_per_seed=100,
        )
        defaults.update(overrides)
        return QasaRetriever(**defaults)

    def test_spreads_activation_across_two_hops(self):
        result = self._retriever().retrieve("Question", max_steps=2)

        activations = {
            item.entity.name: item.activation for item in result.entities
        }
        self.assertAlmostEqual(activations["Alice"], 1.0)
        self.assertAlmostEqual(activations["Bob"], 1.4)
        self.assertAlmostEqual(activations["Carol"], 0.49)
        self.assertIn(
            ["Alice", "Bob", "Carol"],
            [path.names for path in result.paths],
        )
        self.assertIn("<-[related]->", result.context)

    def test_gate_prunes_a_semantically_irrelevant_branch(self):
        graph_reader = FakeGraphReader(
            self._edges(), {("e-Alice", "e-Dave"): 0.0}
        )
        retriever = self._retriever(graph_reader=graph_reader)

        gated = retriever.retrieve("Question", max_steps=1, enable_gate=True)
        uniform = retriever.retrieve("Question", max_steps=1, enable_gate=False)

        self.assertNotIn("Dave", [item.entity.name for item in gated.entities])
        self.assertIn("Dave", [item.entity.name for item in uniform.entities])
        self.assertEqual(gated.diagnostics.steps[0].gate_pruned_edges, 1)

    def test_exact_match_precedes_vector_fallback_and_seeds_are_normalized(self):
        storage = self._storage()
        retriever = self._retriever(
            storage=storage,
            entity_extractor=FakeExtractor(["Alice", "Unknown"]),
            embedder=FakeEmbedder({"Unknown": [0.0, 1.0]}),
            max_steps=1,
        )

        result = retriever.retrieve("Question")

        by_query = {seed.query_entity: seed for seed in result.seeds}
        self.assertEqual(by_query["Alice"].match_source, "name")
        self.assertEqual(by_query["Unknown"].match_source, "vector")
        self.assertAlmostEqual(by_query["Alice"].initial_activation, 1.0)
        self.assertLessEqual(by_query["Unknown"].initial_activation, 1.0)

    def test_search_hint_is_embedded_while_the_name_matches_exactly(self):
        """Die Referenz bettet `search_hint` ein, trifft aber ueber `name`.

        Ein blosser Name ist als Suchvektor mehrdeutig; der Exact-Match darf
        davon nicht beruehrt werden.
        """
        embedder = FakeEmbedder()
        retriever = self._retriever(
            entity_extractor=FakeExtractor(
                [QasaQuestionEntity(name="Alice", search_hint="Alice engineer")]
            ),
            embedder=embedder,
            max_steps=1,
        )

        result = retriever.retrieve("Question")

        self.assertIn("Alice engineer", embedder.queries)
        self.assertNotIn("Alice", embedder.queries)
        self.assertEqual(result.extracted_entities, ["Alice"])
        self.assertEqual(result.seeds[0].query_entity, "Alice")
        self.assertEqual(result.seeds[0].match_source, "name")

    def test_search_hints_can_be_switched_off_for_the_ablation(self):
        embedder = FakeEmbedder()
        retriever = self._retriever(
            entity_extractor=FakeExtractor(
                [QasaQuestionEntity(name="Alice", search_hint="Alice engineer")]
            ),
            embedder=embedder,
            max_steps=1,
        )

        retriever.retrieve("Question", use_search_hints=False)

        self.assertIn("Alice", embedder.queries)
        self.assertNotIn("Alice engineer", embedder.queries)

    def test_plain_string_entities_remain_valid(self):
        """Aeltere Aufzeichnungen und Testdoubles liefern blosse Namen."""
        embedder = FakeEmbedder()
        retriever = self._retriever(
            entity_extractor=FakeExtractor(["Alice"]),
            embedder=embedder,
            max_steps=1,
        )

        result = retriever.retrieve("Question")

        self.assertIn("Alice", embedder.queries)
        self.assertEqual(result.extracted_entities, ["Alice"])

    def test_recorded_dicts_are_accepted(self):
        retriever = self._retriever(
            entity_extractor=FakeExtractor(
                [{"name": "Alice", "search_hint": "Alice engineer"}]
            ),
            max_steps=1,
        )
        self.assertEqual(
            retriever.retrieve("Question").extracted_entities, ["Alice"]
        )

    def test_chunks_include_entities_reached_only_through_a_path(self):
        result = self._retriever().retrieve(
            "Question", max_steps=2, top_k_chunks=10
        )

        chunk_ids = {item.chunk.id for item in result.chunks}
        self.assertIn("chunk-carol", chunk_ids)
        carol = next(item for item in result.chunks if item.chunk.id == "chunk-carol")
        self.assertIn("e-Carol", carol.supporting_entity_ids)

    def test_shared_reranker_can_reorder_qasa_candidates(self):
        reranker = FakeReranker(["chunk-carol", "chunk-alice"])
        result = self._retriever(reranker=reranker).retrieve(
            "Question",
            max_steps=2,
            top_k_chunks=1,
            enable_rerank=True,
        )

        self.assertEqual(result.chunks[0].chunk.id, "chunk-carol")
        self.assertTrue(reranker.calls)

    def test_active_node_cap_is_reported_and_preserves_the_seed(self):
        result = self._retriever().retrieve(
            "Question", max_steps=1, max_active_nodes=2, enable_gate=False
        )

        self.assertTrue(result.diagnostics.active_nodes_truncated)
        self.assertIn("Alice", [item.entity.name for item in result.entities])
        self.assertLessEqual(result.diagnostics.active_node_count, 2)

    def test_empty_graph_returns_a_valid_empty_result(self):
        storage = InMemoryLightRagStorage()
        result = self._retriever(storage=storage).retrieve("Question")

        self.assertEqual(result.seeds, [])
        self.assertEqual(result.chunks, [])
        self.assertIsNotNone(result.message)

    def test_invalid_settings_and_request_are_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(decay=0.0)
        with self.assertRaises(ValueError):
            self._retriever().retrieve("   ")
        with self.assertRaises(ValueError):
            self._retriever().retrieve("Question", top_k_chunks=0)


class QasaSupportTest(unittest.TestCase):
    def test_neo4j_cosine_score_is_converted_to_the_raw_positive_gate(self):
        self.assertEqual(normalized_cosine_to_raw_gate(None), 0.0)
        self.assertEqual(normalized_cosine_to_raw_gate(0.5), 0.0)
        self.assertAlmostEqual(normalized_cosine_to_raw_gate(0.75), 0.5)
        self.assertEqual(normalized_cosine_to_raw_gate(1.0), 1.0)

    def test_neo4j_frontier_reader_computes_only_similarity_in_the_database(self):
        connection = Mock()
        connection.execute_query.side_effect = [
            [{"source_position": 0, "source_id": "e-a", "target_id": "e-b", "relation_id": "r-ab",
              "target_element_id": "4:b", "relation_element_id": "5:ab", "weight": 1}],
            [{"target_element_id": "4:b", "normalized_similarity": 0.75}],
            [{"relation_element_id": "5:ab", "relation_id": "r-ab", "weight": 1,
              "source_element_id": "4:a", "source_id": "e-a", "target_element_id": "4:b", "target_id": "e-b"}],
            [{"relation_element_id": "5:ab", "description": "knows", "keywords": []}],
        ]
        reader = Neo4jQasaGraphReader(connection)

        edges = reader.expand([("e-a", 1.0)], [1.0, 0.0], True, 12)

        self.assertAlmostEqual(edges[0].gate, 0.5)
        query, params = connection.execute_query.call_args_list[1].args
        self.assertIn("vector.similarity.cosine", query)
        self.assertIn("embedding IS NOT NULL", query)
        self.assertEqual(params["target_ids"], ["4:b"])
        self.assertEqual(edges[0].relation_description, "knows")

    def test_active_edge_reader_reports_its_safety_truncation(self):
        rows = [
            {
                "source_id": "e-a",
                "target_id": f"e-{index}",
                "relation_id": f"r-{index}",
                "description": "",
                "keywords": ["related"],
            }
            for index in range(3)
        ]
        activations = {"e-a": 1.0, "e-0": 0.5, "e-1": 0.4, "e-2": 0.3}
        connection = Mock()
        connection.execute_query.side_effect = [
            [{"input_id": entity_id, "entity_id": entity_id, "element_id": f"physical-{entity_id}"} for entity_id in activations],
            rows,
        ]

        edges, truncated = Neo4jQasaGraphReader(connection).get_active_edges(
            activations,
            max_edges=2,
        )

        self.assertEqual(len(edges), 2)
        self.assertTrue(truncated)
        params = connection.execute_query.call_args.args[1]
        self.assertEqual(params["query_limit"], 3)
        self.assertEqual(params["target_by_element"]["physical-e-a"], {"id": "e-a", "activation": 1.0})

    def test_question_entity_parser_reads_names_and_hints(self):
        parsed = _parse_question_entities(
            '{"entities":[{"name":"Titan","search_hint":"Titan moon"},'
            '{"name":" titan ","search_hint":"x"},{"name":"Saturn"}]}'
        )
        self.assertEqual([item.name for item in parsed], ["Titan", "Saturn"])
        self.assertEqual(parsed[0].search_hint, "Titan moon")
        self.assertEqual(parsed[1].query_text, "Saturn")

    def test_question_entity_parser_deduplicates_names(self):
        parsed = _parse_question_entities(
            'prefix {"entities":["Alice", " alice ", "Bob", 3]}'
        )
        self.assertEqual([item.name for item in parsed], ["Alice", "Bob"])

    def test_question_entity_extractor_falls_back_to_the_question(self):
        extractor = PromptQuestionEntityExtractor(FakeClient("not json"))
        fallback = extractor.extract("Who is Alice?")
        self.assertEqual([item.name for item in fallback], ["Who is Alice?"])
        self.assertEqual(fallback[0].query_text, "Who is Alice?")


    def test_graph_reader_passes_its_transaction_timeout_to_every_query(self):
        connection = FakeConnection([])
        reader = Neo4jQasaGraphReader(connection, query_timeout_seconds=45.0)

        reader.expand([("e-a", 1.0)], [1.0, 0.0], True, 12)
        reader.get_active_edges({"e-a": 1.0, "e-b": 0.5}, max_edges=2)

        # Ohne serverseitiges Limit rechnet Neo4j weiter, nachdem der Client
        # aufgegeben hat; die aufgegebene Arbeit ueberlagert sich dann mit den
        # naechsten Anfragen des Benchmarks.
        self.assertEqual(connection.timeouts, [45.0, 45.0])

    def test_graph_reader_without_timeout_keeps_the_previous_behaviour(self):
        connection = FakeConnection([])

        Neo4jQasaGraphReader(connection).expand([("e-a", 1.0)], [1.0], True, 5)

        self.assertEqual(connection.timeouts, [None])


class QasaContextRelationsTest(QasaRetrieverTest):
    """Der flache Relationsblock im Kontext.

    QASA trug Relationen bisher nur *innerhalb* der gerenderten Pfade; eine
    aktivierte Kante ausserhalb der top-k Pfade erreichte den Prompt nie.
    LightRAG und (seit 2026-09-03) HippoRAG liefern eine flache Relationsliste
    - QASA jetzt auch, damit die drei Systeme bei einem Vergleich dieselbe
    Kontextstruktur haben."""

    def test_expanded_is_the_default_and_fills_a_relationship_block(self):
        result = self._retriever().retrieve("Question", max_steps=2)

        self.assertTrue(result.relations)
        self.assertIn("-----Relationships-----", result.context)
        for relation in result.relations:
            self.assertIn(relation.description, result.context)
            self.assertTrue(relation.source_name)
            self.assertTrue(relation.target_name)

    def test_none_restores_the_previous_context(self):
        result = self._retriever(context_relations="none").retrieve(
            "Question", max_steps=2
        )

        self.assertEqual(result.relations, [])
        self.assertNotIn("-----Relationships-----", result.context)
        # Die Pfade bleiben - dort standen die Relationen schon immer.
        self.assertIn("-----Activated Paths-----", result.context)

    def test_relations_are_ranked_by_mean_endpoint_activation(self):
        result = self._retriever().retrieve("Question", max_steps=2)

        scores = [item.score for item in result.relations]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_each_relation_appears_once(self):
        result = self._retriever().retrieve("Question", max_steps=2)

        ids = [item.relation_id for item in result.relations]
        self.assertEqual(len(ids), len(set(ids)))

    def test_the_limit_caps_the_block(self):
        result = self._retriever(context_relation_limit=1).retrieve(
            "Question", max_steps=2
        )

        self.assertEqual(len(result.relations), 1)

    def test_a_zero_limit_switches_the_block_off(self):
        result = self._retriever(context_relation_limit=0).retrieve(
            "Question", max_steps=2
        )

        self.assertEqual(result.relations, [])
        self.assertNotIn("-----Relationships-----", result.context)

    def test_the_request_beats_the_retriever_field(self):
        # Ablation ueber die Konfiguration des Laufs, ohne den Core neu zu
        # starten - dieselbe Konvention wie bei den uebrigen Stellschrauben.
        result = self._retriever().retrieve(
            "Question", max_steps=2, context_relations="none"
        )

        self.assertEqual(result.relations, [])

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(context_relations="matched")
        with self.assertRaises(ValueError):
            self._retriever().retrieve("Question", context_relations="matched")

    def test_sources_stay_ahead_of_the_facts(self):
        result = self._retriever().retrieve("Question", max_steps=2)

        self.assertLess(
            result.context.index("-----Sources-----"),
            result.context.index("-----Relationships-----"),
        )


if __name__ == "__main__":
    unittest.main()
