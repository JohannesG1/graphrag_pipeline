from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "lightRag"))

from hippoRag2Retrieval.graph_cache import clear_ppr_graph, get_ppr_graph
from hippoRag2Retrieval.models import HippoRag2Overrides, HippoRag2Triple
from hippoRag2Retrieval.recognition_memory import PromptTripleFilter
from hippoRag2Retrieval.retrieval import HippoRag2Retriever
from lightRag.models import LightRagChunk, LightRagEntity, LightRagRelation
from test_support import InMemoryLightRagStorage


class FakeGraphReader:
    def __init__(self, edges, chunk_sources) -> None:
        self.edges = edges
        self.chunk_sources = chunk_sources

    def get_entity_relation_edges(self):
        return list(self.edges)

    def get_entity_chunk_sources(self):
        return dict(self.chunk_sources)


class FakeEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[list[str]] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.append(list(queries))
        return [self.vector for _ in queries]


class FakeFilter:
    def __init__(self, keep_names: set[str] | None) -> None:
        self.keep_names = keep_names
        self.calls: list[str] = []

    def filter(self, question, triples):
        self.calls.append(question)
        if self.keep_names is None:
            return triples
        return [t for t in triples if t.source_name in self.keep_names]


class FakeReranker:
    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, question, chunks, top_k):
        self.calls.append((question, [c.chunk.id for c in chunks], top_k))
        by_id = {c.chunk.id: c for c in chunks}
        return [by_id[i] for i in self.order if i in by_id][:top_k]


def _entity(entity_id: str, name: str, chunk_id: str) -> LightRagEntity:
    return LightRagEntity(
        id=entity_id, name=name, description="",
        source_chunk_ids=[chunk_id], embedding=[0.0, 0.0, 1.0],
    )


def _chunk(chunk_id: str, embedding: list[float]) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id, document_id=f"doc-{chunk_id}", document_name=f"Doc {chunk_id}",
        position=0, text=f"text of {chunk_id}", embedding=embedding,
    )


def _relation(relation_id, source, target, embedding) -> LightRagRelation:
    return LightRagRelation(
        id=relation_id,
        source_entity_id=f"e-{source}", target_entity_id=f"e-{target}",
        source_name=source, target_name=target,
        description=f"{source} relates to {target}", embedding=embedding,
    )


class HippoRag2RetrieverTest(unittest.TestCase):
    def setUp(self):
        # The PPR graph is cached process-wide; each test builds its own.
        clear_ppr_graph()

    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for name, chunk in (("Alice", "chunk-alice"), ("Bob", "chunk-bob"),
                            ("Carol", "chunk-carol")):
            storage.upsert_entity(_entity(f"e-{name}", name, chunk))
        storage.chunks["chunk-alice"] = _chunk("chunk-alice", [1.0, 0.0, 0.0])
        storage.chunks["chunk-bob"] = _chunk("chunk-bob", [0.0, 1.0, 0.0])
        storage.chunks["chunk-carol"] = _chunk("chunk-carol", [0.0, 0.0, 1.0])
        storage.upsert_relation(_relation("r-ab", "Alice", "Bob", [1.0, 0.0, 0.0]))
        storage.upsert_relation(_relation("r-bc", "Bob", "Carol", [0.0, 0.0, 1.0]))
        # Matches the query too, but less well than r-ab - gives the
        # recognition-memory filter something to actually choose between.
        storage.upsert_relation(_relation("r-ca", "Carol", "Alice", [0.8, 0.6, 0.0]))
        return storage

    def _retriever(self, storage, **overrides) -> HippoRag2Retriever:
        defaults = dict(
            storage=storage,
            graph_reader=FakeGraphReader(
                [("e-Alice", "e-Bob", 1.0), ("e-Bob", "e-Carol", 1.0)],
                {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"],
                 "e-Carol": ["chunk-carol"]},
            ),
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        )
        defaults.update(overrides)
        return HippoRag2Retriever(**defaults)

    def test_query_is_embedded_once_per_target_with_its_own_instruction(self):
        # The HippoRAG 1 module embeds each extracted keyword separately and
        # needs an LLM call to get those keywords. HippoRAG 2 embeds the whole
        # question twice, with the fact and passage instructions the official
        # prompts/linking.py defines.
        storage = self._storage()
        embedder = FakeEmbedder([1.0, 0.0, 0.0])
        retriever = self._retriever(storage, embedder=embedder)

        retriever.retrieve("Who does Alice know?")

        self.assertEqual(len(embedder.calls), 1)
        fact_query, passage_query = embedder.calls[0]
        self.assertIn("triplet facts", fact_query)
        self.assertIn("relevant documents", passage_query)
        self.assertTrue(fact_query.endswith("\nQuery: Who does Alice know?"))

    def test_phrase_weight_divides_by_the_number_of_source_chunks(self):
        # Node specificity is kept in HippoRAG 2 - the official
        # graph_search_with_fact_entities divides the fact score by
        # len(ent_node_to_chunk_ids[phrase]).
        storage = self._storage()
        edges = [("e-Alice", "e-Bob", 1.0)]

        def weight_of_bob(bob_chunks):
            result = self._retriever(
                storage,
                graph_reader=FakeGraphReader(
                    edges,
                    {"e-Alice": ["chunk-alice"], "e-Bob": bob_chunks,
                     "e-Carol": ["chunk-carol"]},
                ),
            ).retrieve("q")
            return next(
                seed.reset_probability for seed in result.seed_nodes
                if seed.node_id == "e-Bob"
            )

        rare = weight_of_bob(["chunk-bob"])
        common = weight_of_bob(
            ["chunk-bob", "chunk-alice", "chunk-carol", "chunk-x"]
        )

        self.assertAlmostEqual(common, rare / 4)

    def test_seeding_prefers_the_terse_triple_vector(self):
        # The description vector points away from the query, the triple vector
        # at it - if seeding still read r.embedding, r-x would not be picked.
        storage = self._storage()
        relation = _relation("r-x", "Alice", "Carol", [0.0, 1.0, 0.0])
        relation.triple_embedding = [1.0, 0.0, 0.0]
        storage.upsert_relation(relation)

        result = self._retriever(storage, linking_top_k=1).retrieve("q")

        self.assertEqual([t.relation_id for t in result.triples], ["r-x"])

    def test_seeding_falls_back_when_no_triple_vectors_exist(self):
        # Relations indexed before tripleEmbedding must stay reachable.
        storage = self._storage()

        result = self._retriever(storage, linking_top_k=1).retrieve("q")

        self.assertEqual([t.relation_id for t in result.triples], ["r-ab"])

    def test_only_linking_top_k_phrases_survive(self):
        storage = self._storage()
        retriever = self._retriever(storage, linking_top_k=1)

        result = retriever.retrieve("q")

        phrases = [s for s in result.seed_nodes if s.node_type == "phrase"]
        self.assertEqual(len(phrases), 1)

    def test_damping_defaults_to_the_official_value(self):
        # networkx defaults to 0.85; the official HippoRAG config uses 0.5,
        # which keeps the walk closer to its seeds.
        storage = self._storage()

        self.assertEqual(self._retriever(storage).damping_factor, 0.5)

    def test_triples_seed_both_of_their_endpoint_entities(self):
        storage = self._storage()
        result = self._retriever(storage).retrieve("q")

        phrase_seeds = {
            seed.node_id for seed in result.seed_nodes
            if seed.node_type == "phrase"
        }
        # r-ab contributes Alice+Bob, r-ca contributes Carol+Alice.
        self.assertEqual(phrase_seeds, {"e-Alice", "e-Bob", "e-Carol"})
        self.assertEqual([t.relation_id for t in result.triples][:1], ["r-ab"])

    def test_passage_nodes_are_seeded_and_scored_by_the_walk(self):
        storage = self._storage()
        result = self._retriever(storage).retrieve("q", top_k_chunks=3)

        passage_seeds = [s for s in result.seed_nodes if s.node_type == "passage"]
        self.assertTrue(passage_seeds)
        # Chunk scores come straight off the PPR vector, so every returned
        # chunk carries a positive walk score.
        self.assertTrue(result.chunks)
        self.assertTrue(all(item.score > 0.0 for item in result.chunks))

    def test_passage_weights_scale_with_passage_node_weight(self):
        # Not a share of the restart mass: the official code multiplies the
        # min-max-normalized passage score by this factor and adds it to the
        # phrase weights, letting PPR do the normalizing.
        storage = self._storage()

        small = self._retriever(storage, passage_node_weight=0.05).retrieve("q")
        large = self._retriever(storage, passage_node_weight=0.5).retrieve("q")

        def passage_mass(result):
            return sum(
                s.reset_probability
                for s in result.seed_nodes if s.node_type == "passage"
            )

        def phrase_mass(result):
            return sum(
                s.reset_probability
                for s in result.seed_nodes if s.node_type == "phrase"
            )

        self.assertAlmostEqual(passage_mass(large), passage_mass(small) * 10)
        # The phrase side is untouched by the factor.
        self.assertAlmostEqual(phrase_mass(large), phrase_mass(small))

    def test_no_matching_fact_falls_back_to_dense_passage_retrieval(self):
        # Query orthogonal to every relation embedding but landing on
        # chunk-bob. Official behaviour is to skip the graph entirely.
        storage = self._storage()
        retriever = self._retriever(
            storage,
            embedder=FakeEmbedder([0.0, 1.0, 0.0]),
            min_triple_score=0.8,
        )

        result = retriever.retrieve("q", top_k_chunks=2)

        self.assertEqual(result.triples, [])
        self.assertEqual(result.seed_nodes, [])
        self.assertIn("dense passage retrieval", result.message or "")
        self.assertEqual(result.chunks[0].chunk.id, "chunk-bob")

    def test_message_when_nothing_links_at_all(self):
        storage = InMemoryLightRagStorage()
        retriever = self._retriever(storage)

        result = retriever.retrieve("q")

        self.assertIsNotNone(result.message)
        self.assertEqual(result.chunks, [])

    def test_recognition_memory_filter_narrows_the_seeds(self):
        storage = self._storage()
        triple_filter = FakeFilter(keep_names={"Carol"})
        retriever = self._retriever(storage, triple_filter=triple_filter)

        unfiltered = self._retriever(storage).retrieve("q")
        result = retriever.retrieve("q")

        self.assertEqual(triple_filter.calls, ["q"])
        phrase_seeds = {
            s.node_id for s in result.seed_nodes if s.node_type == "phrase"
        }
        # Only r-ca (Carol -> Alice) survives, so e-Bob loses its restart mass.
        self.assertEqual(phrase_seeds, {"e-Carol", "e-Alice"})
        self.assertIn(
            "e-Bob",
            {s.node_id for s in unfiltered.seed_nodes if s.node_type == "phrase"},
        )

    def test_empty_filter_result_falls_back_to_dense_passage_retrieval(self):
        # Official behaviour: no facts after reranking -> return the DPR
        # ranking instead of running a graph walk with no phrase seeds.
        storage = self._storage()
        retriever = self._retriever(
            storage, triple_filter=FakeFilter(keep_names=set())
        )

        result = retriever.retrieve("q", top_k_chunks=2)

        self.assertEqual(result.seed_nodes, [])
        self.assertIn("dense passage retrieval", result.message or "")
        self.assertEqual(result.chunks[0].chunk.id, "chunk-alice")

    def test_triple_filter_can_be_disabled_per_request(self):
        storage = self._storage()
        triple_filter = FakeFilter(keep_names=set())
        retriever = self._retriever(storage, triple_filter=triple_filter)

        result = retriever.retrieve("q", enable_triple_filter=False)

        self.assertEqual(triple_filter.calls, [])
        self.assertTrue(result.triples)

    def test_reranker_decides_the_final_chunk_order(self):
        storage = self._storage()
        # PPR alone puts chunk-alice first; the reranker flips that.
        reranker = FakeReranker(order=["chunk-bob", "chunk-alice"])
        retriever = self._retriever(
            storage, reranker=reranker, rerank_candidate_multiplier=1
        )

        without_rerank = self._retriever(storage).retrieve("q", top_k_chunks=2)
        result = retriever.retrieve("q", top_k_chunks=2)

        self.assertEqual(without_rerank.chunks[0].chunk.id, "chunk-alice")
        self.assertEqual(result.chunks[0].chunk.id, "chunk-bob")
        self.assertEqual(len(reranker.calls), 1)

    def test_constructor_validates_its_parameters(self):
        storage = self._storage()
        for override in (
            {"damping_factor": 1.5},
            {"linking_top_k": 0},
            {"top_k_seed_passages": 0},
            # Kein Deckel mehr bei 1,0 - wir seeden nur die Top-k statt des
            # ganzen Korpus, der Faktor muss die fehlende Summe ausgleichen.
            {"passage_node_weight": -0.1},
            {"passage_edge_weight": 0.0},
            {"rerank_candidate_multiplier": 0},
            {"passage_score_normalization": "zscore"},
            {"relation_edge_weight_mode": "degree"},
            {"specificity_exponent": -0.5},
            {"passage_instruction": "unknown"},
        ):
            with self.assertRaises(ValueError):
                self._retriever(storage, **override)

    def test_passage_node_weight_above_one_is_allowed(self):
        # Der offizielle Faktor 0,05 gilt fuer einen vollstaendig geseedeten
        # Korpus; ueber 200 Seeds ist er zwei Groessenordnungen zu klein.
        storage = self._storage()
        retriever = self._retriever(storage, passage_node_weight=15.0)

        self.assertEqual(retriever.passage_node_weight, 15.0)

    def test_request_overrides_beat_the_retriever_fields(self):
        # Ohne das muesste ein Sweep ueber diese Werte den Core je Zelle neu
        # starten, weil sie sonst nur aus Env-Variablen kommen.
        storage = self._storage()
        retriever = self._retriever(storage, linking_top_k=5)

        result = retriever.retrieve(
            "q", overrides=HippoRag2Overrides(linking_top_k=1)
        )

        phrases = [s for s in result.seed_nodes if s.node_type == "phrase"]
        self.assertEqual(len(phrases), 1)
        # Das Feld selbst bleibt unberuehrt, die naechste Anfrage sieht wieder 5.
        self.assertEqual(retriever.linking_top_k, 5)

    def test_override_scales_the_passage_mass(self):
        storage = self._storage()
        retriever = self._retriever(storage, passage_node_weight=0.05)

        def passage_mass(result):
            return sum(
                seed.reset_probability
                for seed in result.seed_nodes
                if seed.node_type == "passage"
            )

        base = retriever.retrieve("q")
        raised = retriever.retrieve(
            "q", overrides=HippoRag2Overrides(passage_node_weight=5.0)
        )

        self.assertAlmostEqual(passage_mass(raised), passage_mass(base) * 100)

    def _storage_with_graded_chunks(self) -> InMemoryLightRagStorage:
        """Drei Passagen mit Cosinus 1,0 / 0,8 / 0,6 zur Anfrage."""
        storage = self._storage()
        storage.chunks["chunk-alice"] = _chunk("chunk-alice", [1.0, 0.0, 0.0])
        storage.chunks["chunk-bob"] = _chunk("chunk-bob", [0.8, 0.6, 0.0])
        storage.chunks["chunk-carol"] = _chunk("chunk-carol", [0.6, 0.8, 0.0])
        return storage

    def test_min_max_normalization_drops_the_weakest_passage_seed(self):
        # Die Formel des Originals normiert ueber den ganzen Korpus; ueber einer
        # Top-k-Liste setzt sie die schlechteste Passage auf exakt null.
        storage = self._storage_with_graded_chunks()

        result = self._retriever(
            storage, passage_score_normalization="min_max"
        ).retrieve("q")

        passages = {
            seed.node_id
            for seed in result.seed_nodes
            if seed.node_type == "passage"
        }
        self.assertEqual(passages, {"chunk-alice", "chunk-bob"})

    def test_max_normalization_keeps_every_passage_seed(self):
        storage = self._storage_with_graded_chunks()

        result = self._retriever(
            storage, passage_score_normalization="max"
        ).retrieve("q")

        passages = {
            seed.node_id: seed.reset_probability
            for seed in result.seed_nodes
            if seed.node_type == "passage"
        }
        self.assertEqual(
            set(passages), {"chunk-alice", "chunk-bob", "chunk-carol"}
        )
        self.assertAlmostEqual(
            passages["chunk-carol"], 0.6 * 0.05, places=6
        )

    def test_specificity_exponent_dampens_the_division(self):
        storage = self._storage()
        edges = [("e-Alice", "e-Bob", 1.0)]

        def weight_of_bob(exponent):
            result = self._retriever(
                storage,
                specificity_exponent=exponent,
                graph_reader=FakeGraphReader(
                    edges,
                    {"e-Alice": ["chunk-alice"],
                     "e-Bob": ["chunk-bob", "chunk-alice", "chunk-carol",
                               "chunk-x"],
                     "e-Carol": ["chunk-carol"]},
                ),
            ).retrieve("q")
            return next(
                seed.reset_probability for seed in result.seed_nodes
                if seed.node_id == "e-Bob"
            )

        full = weight_of_bob(1.0)
        root = weight_of_bob(0.5)
        off = weight_of_bob(0.0)

        # Vier Quellchunks: voll teilt durch 4, die Wurzel durch 2, aus gar nicht.
        self.assertAlmostEqual(root, full * 2)
        self.assertAlmostEqual(off, full * 4)

    def test_baseline_passage_instruction_is_selectable(self):
        storage = self._storage()
        embedder = FakeEmbedder([1.0, 0.0, 0.0])
        retriever = self._retriever(storage, embedder=embedder)

        retriever.retrieve(
            "q", overrides=HippoRag2Overrides(passage_instruction="baseline")
        )

        _, passage_query = embedder.calls[0]
        self.assertIn("Wikipedia passages containing", passage_query)

    def test_constant_relation_edge_weight_matches_the_official_graph(self):
        # LightRAG schreibt die Zahl der Quellchunks als Relationsgewicht; im
        # Original haben Fakt- und contains-Kanten beide Gewicht 1.
        reader = FakeGraphReader(
            [("e-Alice", "e-Bob", 10.0)],
            {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"]},
        )
        ppr_graph = get_ppr_graph(reader, 1.0)

        mention = ppr_graph.matrix("mention_count")
        constant = ppr_graph.matrix("constant")

        def share(matrix, source, target):
            return matrix.transition[
                matrix.index_by_node[source], matrix.index_by_node[target]
            ]

        # Mit Mention-Counts zieht die eine schwere Relation 10 von 11 Teilen
        # der Masse ab, bevor sie die Passage erreicht.
        self.assertAlmostEqual(share(mention, "e-Alice", "chunk-alice"), 1 / 11)
        self.assertAlmostEqual(share(constant, "e-Alice", "chunk-alice"), 0.5)

    def test_both_edge_weight_modes_share_one_graph(self):
        reader = FakeGraphReader(
            [("e-Alice", "e-Bob", 3.0)],
            {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"]},
        )
        ppr_graph = get_ppr_graph(reader, 1.0)

        mention = ppr_graph.matrix("mention_count")
        constant = ppr_graph.matrix("constant")

        # Nur die Kantenwerte unterscheiden sich - Knotenreihenfolge und
        # Indexabbildung teilen sich beide Modi, der Graph wird nicht neu gebaut.
        self.assertIs(mention.nodelist, constant.nodelist)
        self.assertIs(mention.index_by_node, constant.index_by_node)
        self.assertIs(ppr_graph, get_ppr_graph(reader, 1.0))

    def test_unknown_edge_weight_mode_is_rejected(self):
        reader = FakeGraphReader(
            [("e-Alice", "e-Bob", 1.0)], {"e-Alice": ["chunk-alice"]}
        )

        with self.assertRaises(ValueError):
            get_ppr_graph(reader, 1.0).matrix("degree")

    def test_ppr_graph_is_built_once_and_reused(self):
        # Rebuilding the entity+passage graph per request was what made this
        # backend slow: it is hundreds of thousands of add_edge calls on a
        # real corpus, before PageRank even runs.
        storage = self._storage()
        reader = FakeGraphReader(
            [("e-Alice", "e-Bob", 1.0)],
            {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"]},
        )
        retriever = self._retriever(storage, graph_reader=reader)

        retriever.retrieve("q")
        first = get_ppr_graph(reader, 1.0)
        retriever.retrieve("q")
        second = get_ppr_graph(reader, 1.0)

        self.assertIs(first, second)

    def test_passage_nodes_are_known_to_the_graph(self):
        reader = FakeGraphReader(
            [("e-Alice", "e-Bob", 1.0)],
            {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"]},
        )

        ppr_graph = get_ppr_graph(reader, 1.0)

        self.assertEqual(
            ppr_graph.passage_node_ids, frozenset({"chunk-alice", "chunk-bob"})
        )
        self.assertIn("chunk-alice", ppr_graph.graph)

    def test_retrieve_rejects_invalid_input(self):
        storage = self._storage()
        retriever = self._retriever(storage)
        with self.assertRaises(ValueError):
            retriever.retrieve("   ")
        with self.assertRaises(ValueError):
            retriever.retrieve("q", top_k_chunks=0)


class RecognitionMemoryTest(unittest.TestCase):
    class _Client:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def complete(self, messages, *, temperature=0.0, max_tokens=None):
            self.calls.append(messages)
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    def _triples(self):
        return [
            HippoRag2Triple(
                relation_id=f"r{i}", source_entity_id=f"e{i}",
                target_entity_id=f"t{i}", source_name=f"s{i}",
                target_name=f"t{i}", description="d", similarity=0.9 - i * 0.1,
            )
            for i in range(3)
        ]

    def test_keeps_only_the_selected_indices(self):
        client = self._Client('{"keep":[0,2]}')
        kept = PromptTripleFilter(client=client).filter("q", self._triples())

        self.assertEqual([t.relation_id for t in kept], ["r0", "r2"])

    def test_empty_verdict_falls_back_to_all_triples(self):
        # Returning nothing would leave the walk with no phrase seeds at all;
        # an unfiltered walk is the better failure mode.
        client = self._Client('{"keep":[]}')
        triples = self._triples()

        self.assertEqual(
            PromptTripleFilter(client=client).filter("q", triples), triples
        )

    def test_llm_failure_degrades_to_all_triples(self):
        client = self._Client(RuntimeError("boom"))
        triples = self._triples()

        self.assertEqual(
            PromptTripleFilter(client=client).filter("q", triples), triples
        )

    def test_unparsable_output_degrades_to_all_triples(self):
        client = self._Client("no json here")
        triples = self._triples()

        self.assertEqual(
            PromptTripleFilter(client=client).filter("q", triples), triples
        )

    def test_single_triple_skips_the_llm_call(self):
        client = self._Client('{"keep":[]}')
        triples = self._triples()[:1]

        self.assertEqual(
            PromptTripleFilter(client=client).filter("q", triples), triples
        )
        self.assertEqual(client.calls, [])


class HippoRag2ContextRelationsTest(unittest.TestCase):
    """Der Faktenblock im gerenderten Kontext.

    Bis 2026-09-03 rendete `_render_context` nur Chunks und nackte
    Entitaetsnamen, waehrend LightRAG denselben Benchmark-Prompt mit
    beschriebenen Relationen fuellt. Diese Tests halten fest, dass beide
    Systeme jetzt dieselbe Kontextstruktur liefern und dass sich das alte
    Verhalten fuer eine Ablationszelle wiederherstellen laesst."""

    def setUp(self):
        clear_ppr_graph()

    def _storage(self) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        for name, chunk in (("Alice", "chunk-alice"), ("Bob", "chunk-bob"),
                            ("Carol", "chunk-carol")):
            entity = _entity(f"e-{name}", name, chunk)
            storage.upsert_entity(
                entity.model_copy(update={"description": f"{name} beschrieben"})
            )
        storage.chunks["chunk-alice"] = _chunk("chunk-alice", [1.0, 0.0, 0.0])
        storage.chunks["chunk-bob"] = _chunk("chunk-bob", [0.0, 1.0, 0.0])
        storage.chunks["chunk-carol"] = _chunk("chunk-carol", [0.0, 0.0, 1.0])
        storage.upsert_relation(_relation("r-ab", "Alice", "Bob", [1.0, 0.0, 0.0]))
        storage.upsert_relation(_relation("r-bc", "Bob", "Carol", [0.0, 0.0, 1.0]))
        storage.upsert_relation(_relation("r-ca", "Carol", "Alice", [0.8, 0.6, 0.0]))
        return storage

    def _retriever(self, storage, **overrides) -> HippoRag2Retriever:
        defaults = dict(
            storage=storage,
            graph_reader=FakeGraphReader(
                [("e-Alice", "e-Bob", 1.0), ("e-Bob", "e-Carol", 1.0)],
                {"e-Alice": ["chunk-alice"], "e-Bob": ["chunk-bob"],
                 "e-Carol": ["chunk-carol"]},
            ),
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        )
        defaults.update(overrides)
        return HippoRag2Retriever(**defaults)

    def test_expanded_is_the_default_and_fills_a_relationship_block(self):
        result = self._retriever(self._storage()).retrieve("q")

        self.assertTrue(result.relations)
        self.assertIn("-----Relationships-----", result.context)
        for relation in result.relations:
            self.assertIn(relation.description, result.context)

    def test_none_restores_the_previous_context(self):
        # Die Ablationszelle: identisch zu allen Laeufen vor 2026-09-03 -
        # also auch **ohne** Entitaetsbeschreibungen. Die sind kein
        # Nebeneffekt, sondern ein spuerbarer Teil des Kontextbudgets; blieben
        # sie stehen, waere die Kontrollzelle keine.
        result = self._retriever(
            self._storage(), context_relations="none"
        ).retrieve("q")

        self.assertEqual(result.relations, [])
        self.assertNotIn("-----Relationships-----", result.context)
        self.assertNotIn("beschrieben", result.context)
        self.assertIn("-----Entities-----", result.context)
        # Die Beschreibung fehlt nur im Kontext, nicht im Ergebnisobjekt.
        self.assertTrue(all(item.description for item in result.entities))

    def test_matched_renders_only_the_triples_that_seeded_the_walk(self):
        result = self._retriever(
            self._storage(), context_relations="matched"
        ).retrieve("q")

        self.assertTrue(result.relations)
        self.assertEqual(
            {item.origin for item in result.relations}, {"matched"}
        )
        matched_ids = {
            triple.relation_id for triple in result.triples if triple.kept
        }
        self.assertEqual(
            {item.relation_id for item in result.relations}, matched_ids
        )

    def test_matched_triples_come_first_and_are_not_repeated_as_expanded(self):
        # Ohne die Deduplizierung stuende ein gematchtes Tripel zweimal im
        # Kontext - einmal als `matched`, einmal aus der Expansion.
        result = self._retriever(self._storage()).retrieve("q")

        ids = [item.relation_id for item in result.relations]
        origins = [item.origin for item in result.relations]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(origins, sorted(origins, key=lambda o: o != "matched"))

    def test_the_limit_caps_the_block(self):
        result = self._retriever(
            self._storage(), context_relation_limit=1
        ).retrieve("q")

        self.assertEqual(len(result.relations), 1)

    def test_a_zero_limit_switches_the_block_off(self):
        result = self._retriever(
            self._storage(), context_relation_limit=0
        ).retrieve("q")

        self.assertEqual(result.relations, [])
        self.assertNotIn("-----Relationships-----", result.context)

    def test_request_overrides_beat_the_retriever_fields(self):
        # Wie bei den Seeding-Stellschrauben: ein Sweep darf die Zelle
        # umschalten, ohne den Core neu zu starten.
        retriever = self._retriever(self._storage())

        result = retriever.retrieve(
            "q", overrides=HippoRag2Overrides(context_relations="none")
        )

        self.assertEqual(result.relations, [])

    def test_entity_descriptions_are_rendered(self):
        # `_rank_entities` laedt die Entitaeten ohnehin vollstaendig; vorher
        # stand nur der nackte Name im Kontext.
        result = self._retriever(self._storage()).retrieve("q")

        self.assertTrue(result.entities)
        self.assertIn("Alice beschrieben", result.context)
        self.assertTrue(
            all(item.description for item in result.entities)
        )

    def test_an_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._retriever(
                self._storage(), context_relations="everything"
            ).retrieve("q")

    def test_sources_stay_ahead_of_the_facts(self):
        # Das Zeichenbudget schneidet von hinten ab; die Dokumente duerfen
        # nie vor dem Faktenblock verloren gehen.
        result = self._retriever(self._storage()).retrieve("q")

        self.assertLess(
            result.context.index("-----Sources-----"),
            result.context.index("-----Relationships-----"),
        )


if __name__ == "__main__":
    unittest.main()
