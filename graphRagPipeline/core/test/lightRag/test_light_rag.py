from __future__ import annotations

import io
import json
import math
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch

import lightRag.storage as storage_module
from lightRag.chunk_vector_cache import ChunkVectorCache
from lightRag.storage import clamped_cosine
import lightRag.graph_creation as graph_creation_module
import lightRag.query_analysis as query_analysis_module
from lightRag.LightRagDocumentProcessor import (
    LightRagDocumentProcessor,
    _triple_vector_text,
)
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import (
    COMPLETION_DELIMITER,
    TUPLE_DELIMITER,
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelation,
    PromptGraphCreator,
    parse_extraction_records,
    repair_tuple_delimiter_corruption,
)
from lightRag.indexing import LightRagIndexer, make_entity_id
from lightRag.llm import OpenAICompatibleChatClient
from llm.clients import log_token_usage
from lightRag.models import QueryKeywords
from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
    RankedChunk,
    RankedEntity,
    RankedRelation,
)
from lightRag.retrieval import LightRagRetriever
from lightRag.reranking import PromptChunkReranker
from lightRag.query_analysis import PromptQueryAnalyzer
from lightRag.storage import Neo4jLightRagStorage
from lightRag.summarization import (
    DescriptionAccumulator,
    PromptDescriptionSummarizer,
)
from test_support import InMemoryLightRagStorage


class FakeGraphCreator:
    def create(self, text: str, title: str = "") -> ExtractedGraph:
        if "second" in text:
            alice_description = "Alice leads the second research phase."
        else:
            alice_description = "Alice leads the initial research phase."
        return ExtractedGraph(
            entities=[
                ExtractedEntity(
                    name="Alice",
                    description=alice_description,
                ),
                ExtractedEntity(
                    name="Project X",
                    description="Project X is a research project.",
                ),
            ],
            relationships=[
                ExtractedRelation(
                    source="Alice",
                    target="Project X",
                    description="Alice leads Project X.",
                    keywords=["research collaboration"],
                )
            ],
        )


class FakeEmbedder:
    def __init__(self) -> None:
        self.query_batches: list[list[str]] = []

    def encode_document(self, document: str) -> list[float]:
        return self._encode(document)

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.query_batches.append(list(queries))
        return [self._encode(query) for query in queries]

    @staticmethod
    def _encode(text: str) -> list[float]:
        normalized = text.casefold()
        vector = [
            1.0 if "alice" in normalized else 0.0,
            1.0 if "research" in normalized or "collaboration" in normalized else 0.0,
            1.0 if "project x" in normalized else 0.0,
        ]
        if not any(vector):
            return [1.0, 1.0, 1.0]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]


class FakeQueryAnalyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=["Alice"],
            high_level_keywords=["research collaboration"],
        )


class MultiQueryAnalyzer:
    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords(
            low_level_keywords=["Alice", "Project X"],
            high_level_keywords=["research", "collaboration"],
        )


class EdwardWoodGraphCreator:
    def create(self, text: str, title: str = "") -> ExtractedGraph:
        return ExtractedGraph(
            entities=[
                ExtractedEntity(
                    name="Edward Davis Wood Jr.",
                    description="An American filmmaker.",
                )
            ]
        )


class FailingGraphCreator:
    def create(self, text: str, title: str = "") -> ExtractedGraph:
        raise RuntimeError("extraction failed")


class FakeDescriptionSummarizer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def summarize(
        self, description_type: str, name: str, descriptions: list[str]
    ) -> str:
        self.calls.append(list(descriptions))
        return f"summary-{len(self.calls)}"


class RecordingConnection:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.calls: list[tuple[str, dict]] = []

    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.queries.append(normalized)
        self.calls.append((normalized, dict(params or {})))
        if "SET d.lightRagId" in normalized and "RETURN elementId(d)" in normalized:
            return [{"element_id": "document-element-id"}]
        return []


class ExistingEntityConnection(RecordingConnection):
    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.queries.append(normalized)
        self.calls.append((normalized, dict(params or {})))
        if "RETURN elementId(e) AS element_id" in normalized:
            return [{"element_id": "existing-entity"}]
        return []


class MigratedConnection(RecordingConnection):
    """Wie RecordingConnection, aber mit gesetztem Migrationsmarker."""

    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.queries.append(normalized)
        self.calls.append((normalized, dict(params or {})))
        if "LightRagMigration" in normalized and "RETURN m.key" in normalized:
            return [{"key": "canonical-name-v1"}]
        return []


class RecordingChatClient:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def complete(
        self, messages, *, temperature: float = 0.0, max_tokens=None
    ) -> str:
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self.outputs:
            raise AssertionError("No fake chat output left")
        return self.outputs.pop(0)


class FakeHttpResponse:
    status_code = 200
    headers: dict[str, str] = {}

    @staticmethod
    def raise_for_status() -> None:
        return None

    @staticmethod
    def json() -> dict:
        return {"choices": [{"message": {"content": "plain response"}}]}


class FakeHttpSession:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.adapters: dict[str, object] = {}

    # Der echte Client konfiguriert beim Aufbau den Verbindungspool.
    def mount(self, prefix: str, adapter: object) -> None:
        self.adapters[prefix] = adapter

    def post(self, url: str, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return FakeHttpResponse()


def _build_index() -> tuple[InMemoryLightRagStorage, LightRagIndexer]:
    storage = InMemoryLightRagStorage()
    indexer = LightRagIndexer(
        storage=storage,
        graph_creator=FakeGraphCreator(),
        embedder=FakeEmbedder(),
        chunker=LightRagChunker(chunk_size=50, overlap=5),
    )
    return storage, indexer


class ReverseChunkReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self,
        question: str,
        chunks: list[RankedChunk],
        top_k: int,
    ) -> list[RankedChunk]:
        self.calls.append(
            (question, [item.chunk.id for item in chunks], top_k)
        )
        return list(reversed(chunks))[:top_k]


class LightRagTests(unittest.TestCase):
    def test_graph_creation_and_query_analysis_are_independent(self) -> None:
        self.assertTrue(hasattr(graph_creation_module, "GraphCreator"))
        self.assertFalse(hasattr(graph_creation_module, "QueryAnalyzer"))
        self.assertTrue(hasattr(query_analysis_module, "QueryAnalyzer"))
        self.assertFalse(hasattr(query_analysis_module, "GraphCreator"))

    def test_test_storage_is_not_exposed_by_application_storage(self) -> None:
        self.assertFalse(hasattr(storage_module, "InMemoryLightRagStorage"))

    def test_plain_chat_client_sends_openai_compatible_request(self) -> None:
        session = FakeHttpSession()
        client = OpenAICompatibleChatClient(
            api_base="https://example.test/v1/",
            model="test-model",
            api_key="secret",
            max_retries=0,
            session=session,
        )

        output = client.complete(
            [{"role": "user", "content": "question"}],
            temperature=0.0,
            max_tokens=123,
        )

        self.assertEqual(output, "plain response")
        self.assertEqual(
            session.calls[0]["url"],
            "https://example.test/v1/chat/completions",
        )
        self.assertEqual(session.calls[0]["json"]["model"], "test-model")
        self.assertEqual(session.calls[0]["json"]["max_tokens"], 123)
        self.assertEqual(
            session.calls[0]["headers"]["Authorization"], "Bearer secret"
        )

    def test_storage_dependency_initializes_schema_only_once_concurrently(self) -> None:
        sentinel = object()
        previous = storage_module._LIGHT_RAG_STORAGE
        storage_module._LIGHT_RAG_STORAGE = None
        try:
            with (
                patch.object(storage_module, "getDbConnection", return_value=object()),
                patch.object(
                    storage_module,
                    "Neo4jLightRagStorage",
                    return_value=sentinel,
                ) as constructor,
            ):
                with ThreadPoolExecutor(max_workers=10) as executor:
                    storages = list(
                        executor.map(
                            lambda _: storage_module.get_light_rag_storage(),
                            range(30),
                        )
                    )
            self.assertTrue(all(storage is sentinel for storage in storages))
            constructor.assert_called_once()
        finally:
            storage_module._LIGHT_RAG_STORAGE = previous

    def test_find_entity_query_orders_by_projected_priority(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.find_entity_by_name("Alice")

        query = next(
            candidate
            for candidate in connection.queries
            if "$canonical" in candidate
        )
        self.assertIn("AS light_rag_priority", query)
        self.assertIn("ORDER BY light_rag_priority, id", query)
        self.assertNotIn("ORDER BY CASE WHEN e.lightRagId", query)

    def test_schema_indexes_the_canonical_name_and_the_relation_id(self) -> None:
        connection = RecordingConnection()

        Neo4jLightRagStorage(connection, embedding_dimensions=3)

        schema = "\n".join(connection.queries)
        self.assertIn("FOR (e:Entity) ON (e.lightRagCanonicalName)", schema)
        self.assertIn("FOR ()-[r:RELATED]-() ON (r.lightRagId)", schema)

    def test_id_lookups_avoid_the_element_id_scan(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        connection.queries.clear()

        storage.get_entity(make_entity_id("Alice"))
        storage.get_relation("lr-rel-" + "0" * 32)

        self.assertTrue(connection.queries)
        for query in connection.queries:
            self.assertNotIn("OR elementId(", query)

    def test_a_foreign_id_still_reaches_the_element_id_branch(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        connection.queries.clear()

        storage.get_entity("4:9f8a7b6c-0000-4000-8000-000000000000:17")

        self.assertTrue(
            any("elementId(e)=$id" in query for query in connection.queries)
        )

    def test_index_coverage_is_read_from_the_migration_marker(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        connection.queries.clear()

        self.assertFalse(storage._canonical_name_index_covers_all())

        query = connection.queries[-1]
        self.assertIn("MATCH (m:LightRagMigration {key:$key})", query)
        self.assertNotIn("MATCH (e:Entity)", query)

    def test_name_lookup_drops_the_scan_path_once_the_marker_is_set(self) -> None:
        connection = MigratedConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        connection.queries.clear()

        storage.find_entity_by_name("Alice")

        self.assertNotIn(
            "toLower(trim(e.name))", "\n".join(connection.queries)
        )

    def test_name_lookup_keeps_the_scan_path_while_the_index_has_gaps(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        storage._canonical_name_coverage = False
        connection.queries.clear()

        storage.find_entity_by_name("Alice")

        self.assertTrue(
            any("toLower(trim(e.name))" in query for query in connection.queries)
        )

    def test_relation_upsert_matches_each_endpoint_on_its_own(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        source = make_entity_id("Alice")
        target = make_entity_id("Bob")

        storage.upsert_relation(
            LightRagRelation(
                id="lr-rel-" + "1" * 32,
                source_entity_id=source,
                target_entity_id=target,
                source_name="Alice",
                target_name="Bob",
                description="Alice knows Bob.",
                embedding=[1.0, 0.0, 0.0],
                triple_embedding=[0.0, 1.0, 0.0],
            )
        )

        query = connection.queries[-1]
        self.assertNotIn("MATCH (source:Entity), (target:Entity)", query)
        self.assertIn(
            "MATCH (source:Entity {lightRagId:$relation.source_entity_id})", query
        )
        self.assertIn(
            "MATCH (target:Entity {lightRagId:$relation.target_entity_id})", query
        )

    def test_entity_upsert_links_its_chunks_through_the_id_index(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.upsert_entity(
            LightRagEntity(
                id=make_entity_id("Alice"),
                name="Alice",
                description="A researcher.",
                embedding=[1.0, 0.0, 0.0],
                source_chunk_ids=["lr-chunk-" + "a" * 32],
            )
        )

        query = connection.queries[-1]
        self.assertIn("MATCH (c:Chunk {lightRagId:chunk_id})", query)
        self.assertNotIn("elementId(c)=chunk_id", query)

    def test_optional_version_four_properties_use_dynamic_migration_reads(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_entities(["entity"])
        entity_query = connection.queries[-1]
        storage.get_relations(["relation"])
        relation_query = connection.queries[-1]

        self.assertIn("e[$description_property]", entity_query)
        self.assertIn("e[$description_fragments_property]", entity_query)
        self.assertIn("e[$all_source_chunk_ids_property]", entity_query)
        self.assertNotIn("e.lightRagDescription,", entity_query)
        self.assertNotIn("e.lightRagDescriptionFragments", entity_query)
        self.assertNotIn("e.lightRagAllSourceChunkIds", entity_query)
        self.assertIn("r[$description_fragments_property]", relation_query)
        self.assertIn("r[$all_source_chunk_ids_property]", relation_query)
        self.assertIn("r[$typed_source_chunk_ids_property]", relation_query)
        self.assertNotIn("r.typedSourceChunkIds", relation_query)
        self.assertNotIn("r.lightRagDescriptionFragments", relation_query)
        self.assertNotIn("r.lightRagAllSourceChunkIds", relation_query)
        self.assertEqual(
            connection.calls[-1][1]["description_fragments_property"],
            "lightRagDescriptionFragments",
        )
        self.assertEqual(
            connection.calls[-1][1]["all_source_chunk_ids_property"],
            "lightRagAllSourceChunkIds",
        )
        self.assertEqual(
            connection.calls[-1][1]["typed_source_chunk_ids_property"],
            "typedSourceChunkIds",
        )

    def test_entity_sources_expand_chunk_links_only_as_fallback(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_entities(["entity"])

        query = connection.queries[-1]
        # Ein Aggregat neben e im CASE lehnt Neo4j 5 ab; die COLLECT-Unterabfrage ist keins.
        self.assertNotIn("collect(DISTINCT", query)
        self.assertNotIn("OPTIONAL MATCH (e)-[:referenced_in]", query)
        self.assertIn(
            "ELSE COLLECT { MATCH (e)-[:referenced_in]->(chunk:Chunk) "
            "RETURN DISTINCT coalesce( chunk.lightRagId,elementId(chunk)) }",
            query,
        )
        self.assertNotIn("OR elementId(e) IN $ids", query)
        self.assertIn("MATCH (e:Entity) WHERE e.lightRagId IN $ids RETURN e UNION", query)

    def test_graph_creation_performs_continuation_pass(self) -> None:
        client = RecordingChatClient([
            (
                "ANALYSIS:\nAlice is explicit.\nFINAL:\n"
                f"entity{TUPLE_DELIMITER}Alice{TUPLE_DELIMITER}A researcher.\n"
                f"{COMPLETION_DELIMITER}"
            ),
            (
                "ANALYSIS:\nProject X and the leadership relation were missed.\n"
                "FINAL:\n"
                    f"entity{TUPLE_DELIMITER}Project X{TUPLE_DELIMITER}"
                    f"A research project.\nrelation{TUPLE_DELIMITER}Alice"
                    f"{TUPLE_DELIMITER}Project X{TUPLE_DELIMITER}research leadership"
                    f"{TUPLE_DELIMITER}Alice leads Project X.\n"
                    f"{COMPLETION_DELIMITER}"
            ),
        ])
        graph_creator = PromptGraphCreator(client, max_gleaning=1)

        graph = graph_creator.create("Alice leads Project X.")

        self.assertEqual({entity.name for entity in graph.entities}, {"Alice", "Project X"})
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(len(client.calls), 2)
        first_prompt = "\n".join(
            message["content"] for message in client.calls[0]["messages"]
        )
        self.assertIn("step by step", first_prompt)
        self.assertIn("Marie Curie", first_prompt)
        self.assertIn("The Blue Horizon", first_prompt)
        self.assertNotIn(
            "lightrag", re.sub(r"[\s_-]+", "", first_prompt.casefold())
        )
        gleaning_prompt = "\n".join(
            message["content"] for message in client.calls[1]["messages"]
        )
        self.assertIn("entity<|#|>name<|#|>description", gleaning_prompt)
        self.assertIn("relation<|#|>source<|#|>target", gleaning_prompt)
        self.assertNotIn(
            "lightrag", re.sub(r"[\s_-]+", "", gleaning_prompt.casefold())
        )

    def test_retrieval_keyword_prompt_uses_cot_few_shots_and_json(self) -> None:
        client = RecordingChatClient([
            "ANALYSIS:\nSplit concrete and thematic terms.\nFINAL:\n```json\n"
            + json.dumps({
                "reasoning": "Alice is concrete; collaboration is thematic.",
                "high_level_keywords": ["research collaboration"],
                "low_level_keywords": ["Alice", "Project X"],
            })
            + "\n```"
        ])
        query_analyzer = PromptQueryAnalyzer(client)

        keywords = query_analyzer.analyze("How is Alice connected to Project X?")

        self.assertEqual(keywords.low_level_keywords, ["Alice", "Project X"])
        self.assertEqual(
            keywords.high_level_keywords, ["research collaboration"]
        )
        prompt = "\n".join(
            message["content"] for message in client.calls[0]["messages"]
        )
        self.assertIn("step by step", prompt)
        self.assertIn("The Shape of Water", prompt)
        self.assertIn("Bodleian Library", prompt)
        self.assertIn("similarity search over stored entity", prompt)
        self.assertIn("similarity search over stored relationship", prompt)
        self.assertNotIn(
            "lightrag", re.sub(r"[\s_-]+", "", prompt.casefold())
        )

    def test_invalid_keyword_json_falls_back_to_complete_question(self) -> None:
        client = RecordingChatClient(["ANALYSIS: uncertain\nFINAL: not JSON"])
        query_analyzer = PromptQueryAnalyzer(client)

        keywords = query_analyzer.analyze("Who is Alice?")

        self.assertEqual(keywords.high_level_keywords, ["Who is Alice?"])
        self.assertEqual(keywords.low_level_keywords, ["Who is Alice?"])

    def test_prompt_description_summary_uses_final_cot_section(self) -> None:
        client = RecordingChatClient([
            "ANALYSIS:\nThe facts are complementary.\n"
            "FINAL:\nAlice leads both research phases."
        ])
        summarizer = PromptDescriptionSummarizer(client)

        summary = summarizer.summarize(
            "entity",
            "Alice",
            ["Alice leads phase one.", "Alice leads phase two."],
        )

        self.assertEqual(summary, "Alice leads both research phases.")
        prompt = "\n".join(
            message["content"] for message in client.calls[0]["messages"]
        )
        self.assertIn("step by step", prompt)
        self.assertIn("Ada Lovelace", prompt)
        self.assertNotIn(
            "lightrag", re.sub(r"[\s_-]+", "", prompt.casefold())
        )

    def test_graph_record_parser_repairs_corrupt_and_glued_delimiters(self) -> None:
        graph = parse_extraction_records(
            "entity<|##|>Alice<||>A researcher."
            "<|#|>relation<|#|>Alice||#||Project X<|#|>leadership"
            "<|#|>Alice leads Project X.<|COMPLETE|>"
        )

        self.assertIn("Alice", {entity.name for entity in graph.entities})
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(graph.relationships[0].target, "Project X")
        self.assertEqual(graph.relationships[0].keywords, ["leadership"])

    def test_all_public_lightrag_delimiter_repairs_are_supported(self) -> None:
        corruptions = [
            "<|##|>", "<|#||#|>", "<|#|||#|>", r"<|\#|>",
            "<|>", "<||>", "<X|#|>", "<|#|Y>", "<X|#|Y>",
            "<||#||>", "<#>", "<#|>", "<|#>", "<X#|>",
            "<|#X>", "<|#|", "<|#:", "<||#>", "<||",
            "|#|>", "<|#|>|", "||#||",
        ]

        for corruption in corruptions:
            with self.subTest(corruption=corruption):
                self.assertEqual(
                    repair_tuple_delimiter_corruption(corruption),
                    TUPLE_DELIMITER,
                )

    def test_accumulated_descriptions_use_iterative_map_reduce(self) -> None:
        summarizer = FakeDescriptionSummarizer()
        accumulator = DescriptionAccumulator(
            summarizer=summarizer,
            force_summary_after=3,
            summary_max_tokens=4,
            summary_context_tokens=6,
        )

        result = accumulator.materialize(
            "entity",
            "Alice",
            [f"description {index} has facts" for index in range(5)],
        )

        self.assertTrue(result.llm_was_used)
        self.assertGreaterEqual(len(summarizer.calls), 2)
        self.assertEqual(result.fragments, [result.description])

    def test_native_graph_creation_remains_ontology_free(self) -> None:
        self.assertNotIn("aliases", LightRagEntity.model_fields)
        self.assertNotIn("source_strengths", LightRagRelation.model_fields)
        self.assertNotIn("entity_type", ExtractedEntity.model_fields)
        self.assertNotIn("strength", ExtractedRelation.model_fields)

    def test_neo4j_storage_writes_only_shared_nodes_and_native_edges(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        document = LightRagDocument(id="doc", name="source", content_hash="hash")
        chunk = LightRagChunk(
            id="chunk", document_id="doc", document_name="source",
            position=0, text="Alice leads Project X", embedding=[1.0, 0.0, 0.0],
        )
        storage.upsert_chunks(document, [chunk])
        storage.upsert_entity(
            LightRagEntity(
                id="alice", name="Alice", description="A project lead.",
                source_chunk_ids=["chunk"], embedding=[1.0, 0.0, 0.0],
            )
        )
        storage.upsert_relation(
            LightRagRelation(
                id="relation", source_entity_id="alice", target_entity_id="project",
                source_name="Alice", target_name="Project X",
                description="Alice leads Project X.", source_chunk_ids=["chunk"],
                embedding=[1.0, 1.0, 0.0],
            )
        )

        cypher = "\n".join(connection.queries)
        self.assertNotIn(":LightRagEntity", cypher)
        self.assertNotIn(":LightRagChunk", cypher)
        self.assertNotIn(":LightRagRelation", cypher)
        self.assertIn("MERGE (e:Entity", cypher)
        self.assertIn("MERGE (c:Chunk", cypher)
        self.assertIn("[r:RELATED", cypher)

    def test_neo4j_storage_enriches_matching_current_entity_node(self) -> None:
        connection = ExistingEntityConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.upsert_entity(
            LightRagEntity(
                id="alice", name="Alice", description="A researcher.",
                embedding=[1.0, 0.0, 0.0],
            )
        )

        cypher = "\n".join(connection.queries)
        self.assertIn("MATCH (e:Entity) WHERE elementId(e)=$element_id", cypher)
        self.assertNotIn("MERGE (e:Entity {lightRagId:$entity.id})", cypher)

    def test_chunker_is_deterministic_and_overlaps(self) -> None:
        chunker = LightRagChunker(chunk_size=4, overlap=1)

        self.assertEqual(
            chunker.split("one two three four five six seven"),
            ["one two three four", "four five six seven"],
        )

    def test_incremental_indexing_deduplicates_and_is_idempotent(self) -> None:
        storage, indexer = _build_index()

        self.assertIsInstance(
            indexer.document_processor, LightRagDocumentProcessor
        )
        first = indexer.index_document("first.txt", "first source text")
        second = indexer.index_document("second.txt", "second source text")
        retry = indexer.index_document("first.txt", "first source text")

        self.assertFalse(first.skipped)
        self.assertFalse(second.skipped)
        self.assertTrue(retry.skipped)
        self.assertEqual(len(storage.entities), 2)
        self.assertEqual(len(storage.relations), 1)

        alice = storage.entities[make_entity_id("ALICE")]
        self.assertEqual(len(alice.source_chunk_ids), 2)
        self.assertIn("initial research phase", alice.description)
        self.assertIn("second research phase", alice.description)

        relation = next(iter(storage.relations.values()))
        self.assertEqual(relation.mention_count, 2)
        self.assertEqual(relation.weight, 2.0)
        self.assertEqual(len(relation.source_chunk_ids), 2)

        status = storage.get_document_status(first.document_id)
        self.assertIsNotNone(status)
        self.assertEqual(status.status, "processed")
        self.assertEqual(status.chunks_count, first.chunks_indexed)
        self.assertEqual(len(status.chunk_ids), first.chunks_indexed)

    def test_entity_type_survives_incremental_indexing_and_retrieval(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        alice = storage.find_entity_by_name("Alice")
        alice.entity_type = "person"
        storage.upsert_entity(alice)

        indexer.index_document("second.txt", "second source text")
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )
        result = retriever.retrieve("How is Alice involved?", top_k=10)
        entities = {item.entity.name: item.entity for item in result.entities}

        self.assertEqual(entities["Alice"].entity_type, "person")
        self.assertIsNone(entities["Project X"].entity_type)
        self.assertEqual(len(entities["Alice"].source_chunk_ids), 2)

    def test_failed_indexing_preserves_chunks_and_failure_status(self) -> None:
        storage = InMemoryLightRagStorage()
        indexer = LightRagIndexer(
            storage=storage,
            graph_creator=FailingGraphCreator(),
            embedder=FakeEmbedder(),
        )

        with self.assertRaisesRegex(RuntimeError, "extraction failed"):
            indexer.index_document("failed.txt", "text that fails extraction")

        status = next(iter(storage.document_statuses.values()))
        self.assertEqual(status.status, "failed")
        self.assertEqual(status.error_message, "extraction failed")
        self.assertGreater(status.chunks_count, 0)
        self.assertEqual(set(status.chunk_ids), set(storage.chunks))

    def test_deletion_retry_metadata_has_a_lifecycle(self) -> None:
        storage, indexer = _build_index()
        result = indexer.index_document("first.txt", "first source text")

        started = indexer.begin_deletion(result.document_id)
        failed = indexer.mark_deletion_failed(
            result.document_id, "graph", "temporary Neo4j failure"
        )
        completed = indexer.mark_deletion_complete(result.document_id)

        self.assertEqual(started.deletion.attempts, 1)
        self.assertTrue(failed.deletion.failed)
        self.assertEqual(failed.deletion.failure_stage, "graph")
        self.assertFalse(completed.deletion.failed)
        self.assertIsNotNone(completed.deletion.completed_at)
        self.assertEqual(completed.status, "processed")

    def test_local_retrieval_expands_entity_to_relation_and_chunks(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve("What does Alice lead?", mode="local", top_k=10)

        self.assertEqual(result.entities[0].entity.name, "Alice")
        self.assertEqual(
            {item.entity.name for item in result.entities}, {"Alice", "Project X"}
        )
        self.assertEqual(len(result.relations), 1)
        self.assertEqual(result.relations[0].matched_by, ["entity-neighbor"])
        self.assertEqual(result.chunks[0].chunk.document_name, "first.txt")
        self.assertIn("-----Entities-----", result.context)
        self.assertIn("-----Relationships-----", result.context)
        self.assertIn("-----Sources-----", result.context)

    def test_local_relations_are_prioritized_by_edge_degree_then_weight(
        self,
    ) -> None:
        storage = InMemoryLightRagStorage()
        storage.entities = {
            entity_id: LightRagEntity(
                id=entity_id,
                name=entity_id,
                description=f"{entity_id} description",
                embedding=(
                    [1.0, 0.0, 0.0]
                    if entity_id == "alice"
                    else [0.0, 1.0, 0.0]
                ),
            )
            for entity_id in ("alice", "hub", "leaf", "extra-1", "extra-2")
        }

        def relation(
            relation_id: str,
            source: str,
            target: str,
            weight: float,
        ) -> LightRagRelation:
            return LightRagRelation(
                id=relation_id,
                source_entity_id=source,
                target_entity_id=target,
                source_name=source,
                target_name=target,
                description=f"{source} is related to {target}",
                weight=weight,
            )

        storage.relations = {
            "z-high-degree": relation("z-high-degree", "alice", "hub", 1.0),
            "a-high-weight": relation("a-high-weight", "alice", "leaf", 10.0),
            "hub-extra-1": relation("hub-extra-1", "hub", "extra-1", 1.0),
            "hub-extra-2": relation("hub-extra-2", "hub", "extra-2", 1.0),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve("Alice", mode="local", top_k=2)

        self.assertEqual(
            [item.relation.id for item in result.relations],
            ["z-high-degree", "a-high-weight"],
        )

    def test_neo4j_neighbor_relations_use_degree_and_weight_order(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_relations_for_entities(["alice"], limit=10)

        query = connection.queries[-1]
        self.assertIn("COUNT { (source)-[:RELATED]-() }", query)
        self.assertIn("COUNT { (target)-[:RELATED]-() }", query)
        # Typisierte Praedikatkanten duerfen weder expandiert noch mitgezaehlt werden.
        self.assertIn("MATCH (seed)-[r:RELATED]-(:Entity)", query)
        self.assertNotIn("-[]-", query)
        # Rang vor LIMIT, Relationsvektoren werden nicht gelesen.
        self.assertIn("ORDER BY rank_degree DESC, rank_weight DESC, rank_id LIMIT $limit", query)
        self.assertNotIn("r.embedding", query)
        self.assertIn(
            "ORDER BY edge_degree DESC, weight DESC, id LIMIT $limit",
            query,
        )

    def test_neo4j_neighbor_relations_use_specificity_order_when_enabled(
        self,
    ) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_relations_for_entities(["alice"], limit=10, use_specificity=True)

        query = connection.queries[-1]
        self.assertIn(
            "ORDER BY mention_count ASC, id LIMIT $limit",
            query,
        )
        self.assertNotIn("edge_degree DESC", query)

    def test_local_relations_are_prioritized_by_specificity_when_enabled(
        self,
    ) -> None:
        storage = InMemoryLightRagStorage()
        storage.entities = {
            entity_id: LightRagEntity(
                id=entity_id,
                name=entity_id,
                description=f"{entity_id} description",
                embedding=(
                    [1.0, 0.0, 0.0]
                    if entity_id == "alice"
                    else [0.0, 1.0, 0.0]
                ),
            )
            for entity_id in ("alice", "hub", "leaf", "extra-1", "extra-2")
        }

        def relation(
            relation_id: str,
            source: str,
            target: str,
            mention_count: int,
        ) -> LightRagRelation:
            return LightRagRelation(
                id=relation_id,
                source_entity_id=source,
                target_entity_id=target,
                source_name=source,
                target_name=target,
                description=f"{source} is related to {target}",
                mention_count=mention_count,
            )

        storage.relations = {
            # Highest structural degree (alice-hub, plus hub's two extra
            # edges) but frequently (re-)extracted -> least specific.
            "z-high-degree": relation("z-high-degree", "alice", "hub", 50),
            # Low degree but also mentioned rarely -> most specific.
            "a-rare": relation("a-rare", "alice", "leaf", 1),
            "hub-extra-1": relation("hub-extra-1", "hub", "extra-1", 1),
            "hub-extra-2": relation("hub-extra-2", "hub", "extra-2", 1),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
            use_specificity_weighting=True,
        )

        result = retriever.retrieve("Alice", mode="local", top_k=2)

        # With specificity enabled the low-mention_count relation now wins
        # the tie against the high-degree/high-mention_count one - the exact
        # reverse of test_local_relations_are_prioritized_by_edge_degree_then_weight.
        self.assertEqual(
            [item.relation.id for item in result.relations],
            ["a-rare", "z-high-degree"],
        )

    def test_entity_score_is_dampened_by_source_count_when_specificity_enabled(
        self,
    ) -> None:
        storage = InMemoryLightRagStorage()
        storage.entities = {
            "hub": LightRagEntity(
                id="hub",
                name="Hub",
                description="A common entity.",
                source_chunk_ids=[f"hub-{index}" for index in range(100)],
                embedding=[1.0, 0.0, 0.0],
            ),
            "rare": LightRagEntity(
                id="rare",
                name="Rare",
                description="A rare entity.",
                source_chunk_ids=["rare-0"],
                embedding=[1.0, 0.0, 0.0],
            ),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
            use_specificity_weighting=True,
        )

        result = retriever.retrieve("Alice", mode="local", top_k=10)

        # Both match the query perfectly (raw cosine 1.0), but the hub
        # entity's 100 source chunks dampen its score, unlike
        # test_entity_score_is_not_boosted_by_source_count's default
        # (use_specificity_weighting=False) case where both stay at 1.0.
        # Sublinear: 1/(1+ln 100) = 0.178, nicht 1/100 - die reine Inversion
        # haette die Aehnlichkeit vollstaendig ueberstimmt.
        scores = {item.entity.id: item.score for item in result.entities}
        self.assertEqual(scores["rare"], 1.0)
        self.assertAlmostEqual(scores["hub"], 1.0 / (1.0 + math.log(100)))
        self.assertLess(scores["hub"], scores["rare"])

    def test_entity_ranking_can_flip_in_favor_of_the_specific_entity(
        self,
    ) -> None:
        storage = InMemoryLightRagStorage()
        storage.entities = {
            "hub": LightRagEntity(
                id="hub",
                name="Hub",
                description="A common entity mentioned across many chunks.",
                source_chunk_ids=[f"hub-{index}" for index in range(100)],
                embedding=[1.0, 0.0, 0.0],
            ),
            "rare": LightRagEntity(
                id="rare",
                name="Rare",
                description="A specific entity mentioned once.",
                source_chunk_ids=["rare-0"],
                embedding=[0.9, math.sqrt(1 - 0.9 ** 2), 0.0],
            ),
        }

        def retrieve_top_hit(use_specificity: bool) -> str:
            retriever = LightRagRetriever(
                storage=storage,
                query_analyzer=FakeQueryAnalyzer(),
                embedder=FakeEmbedder(),
                use_specificity_weighting=use_specificity,
            )
            # top_k must stay >= 2 here: it also bounds the initial vector
            # search (_retrieve_from_entities), not just the final ranking
            # cutoff - at top_k=1 "rare" would never be retrieved at all,
            # and there would be nothing for it to win against.
            result = retriever.retrieve("Alice", mode="local", top_k=5)
            return result.entities[0].entity.id

        # Default: the raw vector match wins (hub's 1.0 cosine beats rare's
        # 0.9), reproducing the current, unchanged behaviour.
        self.assertEqual(retrieve_top_hit(use_specificity=False), "hub")
        # With specificity weighting the same raw scores flip the winner:
        # 1.0 * 1/(1+ln 100) = 0.178 for hub vs. 0.9 * 1.0 = 0.9 for rare.
        self.assertEqual(retrieve_top_hit(use_specificity=True), "rare")

    def test_retrieve_can_override_specificity_weighting_per_call(self) -> None:
        # The Core API (and callers like the HotpotQA benchmark, which sweeps
        # this setting the same way it already sweeps k/questions) toggle
        # this per request rather than only at retriever-construction time.
        storage = InMemoryLightRagStorage()
        storage.entities = {
            "hub": LightRagEntity(
                id="hub",
                name="Hub",
                description="A common entity mentioned across many chunks.",
                source_chunk_ids=[f"hub-{index}" for index in range(100)],
                embedding=[1.0, 0.0, 0.0],
            ),
            "rare": LightRagEntity(
                id="rare",
                name="Rare",
                description="A specific entity mentioned once.",
                source_chunk_ids=["rare-0"],
                embedding=[0.9, math.sqrt(1 - 0.9 ** 2), 0.0],
            ),
        }
        # Constructed with the default (False) - the override argument below
        # must still be able to flip the winner without reconstructing the
        # retriever, and an explicit False must reproduce the constructor
        # default unchanged.
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        default_result = retriever.retrieve("Alice", mode="local", top_k=5)
        explicit_false_result = retriever.retrieve(
            "Alice", mode="local", top_k=5, use_specificity_weighting=False
        )
        overridden_result = retriever.retrieve(
            "Alice", mode="local", top_k=5, use_specificity_weighting=True
        )

        self.assertEqual(default_result.entities[0].entity.id, "hub")
        self.assertEqual(explicit_false_result.entities[0].entity.id, "hub")
        self.assertEqual(overridden_result.entities[0].entity.id, "rare")

    def test_global_retrieval_expands_relation_to_both_endpoints(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve(
            "Which research collaborations exist?", mode="global", top_k=10
        )

        self.assertEqual(result.relations[0].matched_by, ["high-level-vector"])
        self.assertEqual(
            {item.entity.name for item in result.entities}, {"Alice", "Project X"}
        )
        self.assertTrue(
            all("relation-endpoint" in item.matched_by for item in result.entities)
        )
        self.assertLessEqual(result.chunks[0].score, 1.0)
        self.assertGreater(result.chunks[0].score, 0.0)
        self.assertTrue(math.isclose(result.relations[0].relation.weight, 1.0))

    def test_hybrid_retrieval_fuses_both_keyword_levels(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve("How is Alice involved?", mode="hybrid", top_k=10)

        self.assertEqual(
            result.relations[0].matched_by,
            ["entity-neighbor", "high-level-vector"],
        )
        self.assertIn("low-level-vector", result.entities[0].matched_by)

    def test_hybrid_is_the_default_retrieval_mode(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve("How is Alice involved?", top_k=10)

        self.assertEqual(result.mode, "hybrid")
        self.assertEqual(
            result.relations[0].matched_by,
            ["entity-neighbor", "high-level-vector"],
        )

    def test_unknown_retrieval_mode_is_rejected(self) -> None:
        storage, _ = _build_index()
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        with self.assertRaisesRegex(ValueError, "Unsupported LightRAG mode"):
            retriever.retrieve("How is Alice involved?", mode="unsupported")

    def test_keywords_are_joined_once_per_retrieval_level(self) -> None:
        storage, indexer = _build_index()
        indexer.index_document("first.txt", "first source text")
        embedder = FakeEmbedder()
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=MultiQueryAnalyzer(),
            embedder=embedder,
        )

        retriever.retrieve("How is Alice involved?", mode="hybrid", top_k=10)

        self.assertEqual(
            embedder.query_batches,
            [[
                "Alice, Project X",
                "research, collaboration",
                "How is Alice involved?",
            ]],
        )

    def test_hybrid_vector_reranks_only_graph_linked_chunks(self) -> None:
        storage = InMemoryLightRagStorage()
        entity_id = make_entity_id("Alice")
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id,
            name="Alice",
            description="A researcher.",
            source_chunk_ids=["distractor", "relevant"],
            embedding=[1.0, 0.0, 0.0],
        )
        storage.chunks = {
            "distractor": LightRagChunk(
                id="distractor",
                document_id="doc-1",
                document_name="distractor.txt",
                position=0,
                text="Unrelated research material.",
                embedding=[0.0, 1.0, 0.0],
            ),
            "relevant": LightRagChunk(
                id="relevant",
                document_id="doc-2",
                document_name="relevant.txt",
                position=1,
                text="Alice is the relevant person.",
                embedding=[1.0, 0.0, 0.0],
            ),
            "unlinked": LightRagChunk(
                id="unlinked",
                document_id="doc-3",
                document_name="unlinked.txt",
                position=0,
                text="Alice appears here too.",
                embedding=[1.0, 0.0, 0.0],
            ),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve(
            "Alice",
            mode="hybrid",
            top_k=10,
            top_k_chunks=2,
        )

        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            ["relevant", "distractor"],
        )
        self.assertAlmostEqual(result.chunks[0].score, 1.0)
        self.assertNotIn("unlinked", {item.chunk.id for item in result.chunks})

    def test_mix_mode_adds_independent_vector_chunks_hybrid_would_miss(
        self,
    ) -> None:
        """Mix mode ports official LightRAG's `_get_vector_context` fallback:
        a chunk the graph never reached can still surface through a plain,
        graph-unrestricted ANN search, merged round-robin with the
        graph-linked candidates (vector chunks first, per
        `_merge_all_chunks`)."""
        storage = InMemoryLightRagStorage()
        entity_id = make_entity_id("Alice")
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id,
            name="Alice",
            description="A researcher.",
            source_chunk_ids=["graph-only"],
            embedding=[1.0, 0.0, 0.0],
        )
        storage.chunks = {
            "vector-only": LightRagChunk(
                id="vector-only",
                document_id="doc-1",
                document_name="vector-only.txt",
                position=0,
                text="Alice is mentioned here, but the graph never linked it.",
                embedding=[1.0, 0.0, 0.0],
            ),
            "filler": LightRagChunk(
                id="filler",
                document_id="doc-2",
                document_name="filler.txt",
                position=1,
                text="Loosely related filler text.",
                embedding=[0.6, 0.8, 0.0],
            ),
            "graph-only": LightRagChunk(
                id="graph-only",
                document_id="doc-3",
                document_name="graph-only.txt",
                position=2,
                text="Alice's own chunk, reached only through the graph.",
                embedding=[0.0, 1.0, 0.0],
            ),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        hybrid_result = retriever.retrieve(
            "Alice", mode="hybrid", top_k=10, top_k_chunks=2
        )
        mix_result = retriever.retrieve(
            "Alice", mode="mix", top_k=10, top_k_chunks=2
        )

        self.assertEqual(
            [item.chunk.id for item in hybrid_result.chunks], ["graph-only"]
        )
        self.assertTrue(
            all(item.source == "graph" for item in hybrid_result.chunks)
        )

        mix_ids = [item.chunk.id for item in mix_result.chunks]
        self.assertIn("vector-only", mix_ids)
        self.assertIn("graph-only", mix_ids)
        self.assertNotIn("filler", mix_ids)
        sources_by_id = {item.chunk.id: item.source for item in mix_result.chunks}
        self.assertEqual(sources_by_id["vector-only"], "vector")
        self.assertEqual(sources_by_id["graph-only"], "graph")

    def test_model_reranker_only_receives_graph_linked_candidates(self) -> None:
        storage = InMemoryLightRagStorage()
        entity_id = make_entity_id("Alice")
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id,
            name="Alice",
            description="A researcher.",
            source_chunk_ids=["graph-1", "graph-2", "graph-3"],
            embedding=[1.0, 0.0, 0.0],
        )
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=chunk_id,
                document_name=f"{chunk_id}.txt",
                position=index,
                text=chunk_id,
                embedding=embedding,
            )
            for index, (chunk_id, embedding) in enumerate([
                ("graph-1", [1.0, 0.0, 0.0]),
                ("graph-2", [0.8, 0.6, 0.0]),
                ("graph-3", [0.6, 0.8, 0.0]),
                ("unlinked", [1.0, 0.0, 0.0]),
            ])
        }
        reranker = ReverseChunkReranker()
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
            reranker=reranker,
            related_chunk_number=10,
            rerank_candidate_multiplier=3,
        )

        result = retriever.retrieve(
            "Alice",
            mode="hybrid",
            top_k=10,
            top_k_chunks=2,
        )

        self.assertEqual(
            reranker.calls,
            [("Alice", ["graph-1", "graph-2", "graph-3"], 2)],
        )
        self.assertEqual(
            [item.chunk.id for item in result.chunks],
            ["graph-3", "graph-2"],
        )
        self.assertNotIn("unlinked", {item.chunk.id for item in result.chunks})

        without_reranking = retriever.retrieve(
            "Alice",
            mode="hybrid",
            top_k=10,
            top_k_chunks=2,
            enable_rerank=False,
        )
        self.assertEqual(
            [item.chunk.id for item in without_reranking.chunks],
            ["graph-1", "graph-2"],
        )
        self.assertEqual(len(reranker.calls), 1)

    def test_prompt_reranker_parses_scores_and_falls_back_safely(self) -> None:
        chunks = [
            RankedChunk(
                chunk=LightRagChunk(
                    id=f"chunk-{index}",
                    document_id=f"doc-{index}",
                    document_name=f"doc-{index}.txt",
                    position=index,
                    text=f"evidence {index}",
                ),
                score=0.9 - index * 0.1,
            )
            for index in range(3)
        ]
        client = RecordingChatClient([
            "```json\n"
            '{"results":['
            '{"index":2,"score":0.95},'
            '{"index":0,"score":0.7},'
            '{"index":1,"score":0.1}]}'
            "\n```"
        ])
        reranker = PromptChunkReranker(client=client)

        result = reranker.rerank("question", chunks, top_k=2)

        self.assertEqual(
            [item.chunk.id for item in result],
            ["chunk-2", "chunk-0"],
        )
        self.assertEqual([item.score for item in result], [0.95, 0.7])

        fallback = PromptChunkReranker(
            client=RecordingChatClient(["invalid"])
        ).rerank("question", chunks, top_k=2)
        self.assertEqual(
            [item.chunk.id for item in fallback],
            ["chunk-0", "chunk-1"],
        )

    def test_hybrid_chunks_are_selected_per_source_and_round_robin_merged(self) -> None:
        storage = InMemoryLightRagStorage()
        first_entity = LightRagEntity(
            id="e1",
            name="Entity One",
            description="First entity.",
            source_chunk_ids=["entity-best", "shared", "entity-low"],
        )
        second_entity = LightRagEntity(
            id="e2",
            name="Entity Two",
            description="Second entity.",
            source_chunk_ids=["shared", "entity-second"],
        )
        relation = LightRagRelation(
            id="r1",
            source_entity_id="e1",
            target_entity_id="e2",
            source_name="Entity One",
            target_name="Entity Two",
            description="The entities are related.",
            source_chunk_ids=["shared", "relation-best", "relation-low"],
        )
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=chunk_id,
                document_name=f"{chunk_id}.txt",
                position=index,
                text=chunk_id,
                embedding=embedding,
            )
            for index, (chunk_id, embedding) in enumerate([
                ("entity-best", [1.0, 0.0, 0.0]),
                ("shared", [0.9, 0.435, 0.0]),
                ("entity-low", [0.3, 0.954, 0.0]),
                ("entity-second", [0.7, 0.714, 0.0]),
                ("relation-best", [0.98, 0.2, 0.0]),
                ("relation-low", [0.6, 0.8, 0.0]),
            ])
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        chunks = retriever._rank_chunks(
            [
                RankedEntity(entity=first_entity, score=0.9),
                RankedEntity(entity=second_entity, score=0.8),
            ],
            [RankedRelation(relation=relation, score=0.85)],
            [1.0, 0.0, 0.0],
            top_k_chunks=6,
            mode="hybrid",
        )

        self.assertEqual(
            [item.chunk.id for item in chunks],
            [
                "entity-best",
                "relation-best",
                "shared",
                "relation-low",
                "entity-second",
                "entity-low",
            ],
        )
        self.assertEqual(chunks[2].supporting_item_ids, ["e1", "e2", "r1"])

    def test_missing_chunk_embeddings_use_occurrence_weighted_polling(self) -> None:
        storage = InMemoryLightRagStorage()
        first_entity = LightRagEntity(
            id="e1",
            name="Entity One",
            description="First entity.",
            source_chunk_ids=["single", "shared"],
        )
        second_entity = LightRagEntity(
            id="e2",
            name="Entity Two",
            description="Second entity.",
            source_chunk_ids=["shared", "second"],
        )
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=chunk_id,
                document_name=f"{chunk_id}.txt",
                position=index,
                text=chunk_id,
                embedding=[],
            )
            for index, chunk_id in enumerate(["single", "shared", "second"])
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        chunks = retriever._rank_chunks(
            [
                RankedEntity(entity=first_entity, score=0.9),
                RankedEntity(entity=second_entity, score=0.8),
            ],
            [],
            [1.0, 0.0, 0.0],
            top_k_chunks=5,
            mode="hybrid",
        )

        self.assertEqual(
            [item.chunk.id for item in chunks],
            ["shared", "single", "second"],
        )
        self.assertTrue(all(item.score == 0.0 for item in chunks))

    def test_single_entity_uses_public_vector_chunk_budget(self) -> None:
        storage = InMemoryLightRagStorage()
        entity_id = make_entity_id("Alice")
        chunk_ids = [f"chunk-{index:02d}" for index in range(30)]
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id,
            name="Alice",
            description="A highly connected entity.",
            source_chunk_ids=chunk_ids,
            embedding=[1.0, 0.0, 0.0],
        )
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=f"doc-{index:02d}",
                document_name=f"source-{index:02d}.txt",
                position=index,
                text=f"Source {index}",
                embedding=(
                    [1.0, 0.0, 0.0]
                    if index == 29
                    else [0.0, 1.0, 0.0]
                ),
            )
            for index, chunk_id in enumerate(chunk_ids)
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve(
            "Alice",
            mode="local",
            top_k=10,
            top_k_chunks=20,
        )

        # int(related_chunk_number * number_of_entities / 2)
        # = int(5 * 1 / 2) = 2
        self.assertEqual(len(result.chunks), 2)
        self.assertEqual(result.chunks[0].chunk.id, "chunk-29")

    def test_graph_visible_entity_sources_are_fifo_capped(self) -> None:
        storage = InMemoryLightRagStorage(max_source_ids_per_entity=3)
        entity_id = make_entity_id("Alice")
        all_ids = [f"chunk-{index}" for index in range(5)]
        storage.entities[entity_id] = LightRagEntity(
            id=entity_id,
            name="Alice",
            description="A researcher.",
            source_chunk_ids=all_ids,
        )
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=chunk_id,
                document_name=f"{chunk_id}.txt",
                position=index,
                text=chunk_id,
                embedding=[1.0, 0.0, 0.0],
            )
            for index, chunk_id in enumerate(all_ids)
        }

        candidates = storage.get_graph_chunk_candidates(
            [entity_id],
            [],
            [1.0, 0.0, 0.0],
            chunks_per_entity=10,
            chunks_per_relation=10,
            max_candidates=20,
        )

        self.assertEqual(
            [candidate.chunk_id for candidate in candidates], all_ids[-3:]
        )
        self.assertEqual(storage.entities[entity_id].source_chunk_ids, all_ids)

    def test_neo4j_caps_visible_but_persists_full_source_provenance(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(
            connection,
            embedding_dimensions=3,
            max_source_ids_per_entity=2,
            max_source_ids_per_relation=2,
        )
        source_ids = ["chunk-1", "chunk-2", "chunk-3"]
        storage.upsert_entity(
            LightRagEntity(
                id="alice",
                name="Alice",
                description="A researcher.",
                source_chunk_ids=source_ids,
            )
        )
        storage.upsert_relation(
            LightRagRelation(
                id="relation",
                source_entity_id="alice",
                target_entity_id="project",
                source_name="Alice",
                target_name="Project X",
                description="Alice leads Project X.",
                source_chunk_ids=source_ids,
            )
        )

        entity_call = next(
            call for call in connection.calls
            if "e.lightRagAllSourceChunkIds=$entity.source_chunk_ids" in call[0]
        )
        relation_call = next(
            call for call in connection.calls
            if "r.lightRagAllSourceChunkIds=$relation.source_chunk_ids" in call[0]
        )
        self.assertEqual(entity_call[1]["visible_source_chunk_ids"], source_ids[-2:])
        self.assertEqual(entity_call[1]["entity"]["source_chunk_ids"], source_ids)
        self.assertEqual(relation_call[1]["visible_source_chunk_ids"], source_ids[-2:])
        self.assertEqual(relation_call[1]["relation"]["source_chunk_ids"], source_ids)

    def test_entity_score_is_not_boosted_by_source_count(self) -> None:
        storage = InMemoryLightRagStorage()
        storage.entities = {
            "hub": LightRagEntity(
                id="hub",
                name="Hub",
                description="A common entity.",
                source_chunk_ids=[f"hub-{index}" for index in range(100)],
                embedding=[1.0, 0.0, 0.0],
            ),
            "rare": LightRagEntity(
                id="rare",
                name="Rare",
                description="A rare entity.",
                source_chunk_ids=["rare-0"],
                embedding=[1.0, 0.0, 0.0],
            ),
        }
        retriever = LightRagRetriever(
            storage=storage,
            query_analyzer=FakeQueryAnalyzer(),
            embedder=FakeEmbedder(),
        )

        result = retriever.retrieve("Alice", mode="local", top_k=10)

        self.assertEqual(
            {item.entity.id: item.score for item in result.entities},
            {"hub": 1.0, "rare": 1.0},
        )

    def test_relation_without_exact_sources_uses_endpoint_intersection(self) -> None:
        storage = InMemoryLightRagStorage()
        source_id = make_entity_id("Alice")
        target_id = make_entity_id("Project X")
        relation = LightRagRelation(
            id="relation",
            source_entity_id=source_id,
            target_entity_id=target_id,
            source_name="Alice",
            target_name="Project X",
            description="Alice leads Project X.",
            source_chunk_ids=[],
            embedding=[0.0, 1.0, 0.0],
        )
        storage.entities = {
            source_id: LightRagEntity(
                id=source_id,
                name="Alice",
                description="A researcher.",
                source_chunk_ids=["source-only", "shared"],
            ),
            target_id: LightRagEntity(
                id=target_id,
                name="Project X",
                description="A project.",
                source_chunk_ids=["target-only", "shared"],
            ),
        }
        storage.relations[relation.id] = relation
        storage.chunks = {
            chunk_id: LightRagChunk(
                id=chunk_id,
                document_id=chunk_id,
                document_name=f"{chunk_id}.txt",
                position=0,
                text=chunk_id,
                embedding=[1.0, 0.0, 0.0],
            )
            for chunk_id in ("source-only", "target-only", "shared")
        }

        candidates = storage.get_graph_chunk_candidates(
            [],
            [relation.id],
            [1.0, 0.0, 0.0],
            chunks_per_entity=5,
            chunks_per_relation=5,
            max_candidates=100,
        )

        self.assertEqual([candidate.chunk_id for candidate in candidates], ["shared"])

    def test_neo4j_native_relation_fallback_uses_intersection_query(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_graph_chunk_candidates(
            [],
            ["relation"],
            [1.0, 0.0, 0.0],
            chunks_per_entity=5,
            chunks_per_relation=5,
            max_candidates=100,
        )

        cypher = "\n".join(connection.queries)
        self.assertIn(
            "MATCH (source)-[:referenced_in]->(c:Chunk) "
            "<-[:referenced_in]-(target)",
            cypher,
        )
        self.assertNotIn("reduce(all_chunks=source_chunks", cypher)

    def test_graph_chunk_candidates_seek_instead_of_scanning(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_graph_chunk_candidates(
            ["entity"],
            ["relation"],
            [1.0, 0.0, 0.0],
            chunks_per_entity=5,
            chunks_per_relation=5,
            max_candidates=100,
        )

        lookups = [q for q in connection.queries if q.startswith("UNWIND $item_ids")]
        cypher = "\n".join(lookups)
        self.assertEqual(len(lookups), 4)
        # Jede dieser Formen erzwang je Id einen Label- oder Kantenscan.
        self.assertNotIn("coalesce(r.lightRagId,elementId(r))=item_id", cypher)
        self.assertNotIn("OR elementId(e)=item_id", cypher)
        self.assertNotIn("OR elementId(c)=source_chunk_id", cypher)
        self.assertIn("MATCH (e:Entity {lightRagId:item_id})", cypher)
        self.assertIn("[r:RELATED {lightRagId:item_id}]", cypher)
        self.assertIn("MATCH (c:Chunk {lightRagId:source_chunk_id})", cypher)
        self.assertIn("WHERE elementId(r)=item_id AND r.lightRagId IS NULL", cypher)

    def test_entity_and_relation_lookups_do_not_load_vectors(self) -> None:
        connection = RecordingConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        storage.get_entities(["entity"])
        storage.get_relations(["relation"])

        lookups = [q for q in connection.queries if "$ids" in q]
        self.assertEqual(len(lookups), 3)
        for query in lookups:
            self.assertIn("[] AS embedding", query)
            self.assertNotIn(".embedding,[]) AS embedding", query)

    def test_score_chunks_returns_raw_clamped_cosine(self) -> None:
        class ScoreConnection(RecordingConnection):
            def execute_query(self, query, params=None):
                super().execute_query(query, params)
                if "vector.similarity.cosine" not in query:
                    return []
                return [
                    {"id": "a", "similarity": 0.75},
                    {"id": "b", "similarity": 0.25},
                    {"id": "c", "similarity": None},
                ]

        connection = ScoreConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)

        scores = storage._score_chunks_in_db(["a", "b", "c"], [1.0, 0.0, 0.0])

        self.assertEqual(scores, {"a": 0.5, "b": 0.0, "c": None})
        query, params = [
            call for call in connection.calls if "vector.similarity.cosine" in call[0]
        ][-1]
        self.assertEqual(params["ids"], ["a", "b", "c"])
        self.assertNotIn("AS embedding", query)

    def test_score_chunks_uses_ready_vector_cache_and_db_for_the_rest(self) -> None:
        class CacheConnection(RecordingConnection):
            def execute_query(self, query, params=None):
                super().execute_query(query, params)
                if "ORDER BY c.lightRagId" in query:
                    if params["after"]:
                        return []
                    return [
                        {"id": "a", "embedding": [1.0, 1.0, 0.0]},
                        {"id": "z", "embedding": [0.0, 0.0, 0.0]},
                        {"id": "short", "embedding": [1.0]},
                    ]
                if "vector.similarity.cosine" in query:
                    return [{"id": item, "similarity": 1.0} for item in params["ids"]]
                return []

        connection = CacheConnection()
        storage = Neo4jLightRagStorage(connection, embedding_dimensions=3)
        storage._chunk_vectors._load()
        storage._chunk_vectors._state = "ready"

        scores = storage.score_chunks(["a", "z", "short", "new"], [1.0, 0.0, 0.0])

        self.assertAlmostEqual(scores["a"], clamped_cosine([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]))
        self.assertIsNone(scores["z"])
        self.assertEqual(scores["short"], 1.0)
        self.assertEqual(scores["new"], 1.0)
        db_calls = [c for c in connection.calls if "vector.similarity.cosine" in c[0]]
        self.assertEqual(db_calls[-1][1]["ids"], ["short", "new"])

    def test_vector_cache_pages_and_forgets_overwritten_chunks(self) -> None:
        pages = {
            "": [{"id": f"c{index}", "embedding": [1.0, float(index)]} for index in range(1000)],
            "c999": [{"id": "d0", "embedding": [0.0, 1.0]}],
        }

        class PageConnection:
            def __init__(self):
                self.afters = []

            def execute_query(self, query, params=None):
                self.afters.append(params["after"])
                return pages.get(params["after"], [])

        connection = PageConnection()
        cache = ChunkVectorCache(connection)
        cache._load()

        self.assertTrue(cache.ready)
        self.assertEqual(connection.afters, ["", "c999"])
        scores, missing = cache.score(["d0", "c1", "unknown"], [0.0, 2.0])
        self.assertAlmostEqual(scores["d0"], 1.0)
        self.assertAlmostEqual(scores["c1"], clamped_cosine([0.0, 2.0], [1.0, 1.0]))
        self.assertEqual(missing, ["unknown"])
        cache.discard(["d0"])
        self.assertEqual(cache.score(["d0"], [0.0, 1.0]), ({}, ["d0"]))
        self.assertEqual(cache.score(["c1"], [1.0]), ({"c1": None}, []))

    def test_in_memory_score_chunks_matches_python_cosine(self) -> None:
        storage = InMemoryLightRagStorage()
        storage.chunks = {
            "a": LightRagChunk(
                id="a", document_id="d", document_name="d", position=0,
                text="a", embedding=[1.0, 1.0, 0.0],
            ),
            "b": LightRagChunk(
                id="b", document_id="d", document_name="d", position=1,
                text="b", embedding=[],
            ),
        }

        scores = storage.score_chunks(["a", "b", "missing"], [1.0, 0.0, 0.0])

        self.assertAlmostEqual(scores["a"], 1 / math.sqrt(2))
        self.assertIsNone(scores["b"])
        self.assertNotIn("missing", scores)

    def test_document_title_does_not_create_ontology_aliases(self) -> None:
        storage = InMemoryLightRagStorage()
        indexer = LightRagIndexer(
            storage=storage,
            graph_creator=EdwardWoodGraphCreator(),
            embedder=FakeEmbedder(),
        )

        indexer.index_document(
            "Ed Wood",
            "Edward Davis Wood Jr. was an American filmmaker.",
        )

        entity = storage.entities[make_entity_id("Edward Davis Wood Jr.")]
        self.assertEqual(entity.name, "Edward Davis Wood Jr.")
        self.assertNotIn(make_entity_id("Ed Wood"), storage.entities)

    def test_concurrent_documents_do_not_lose_entity_or_relation_sources(self) -> None:
        storage, indexer = _build_index()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda item: indexer.index_document(*item),
                    [
                        ("first.txt", "first source text"),
                        ("second.txt", "second source text"),
                    ],
                )
            )

        self.assertTrue(all(not result.skipped for result in results))
        alice = storage.entities[make_entity_id("Alice")]
        relation = next(iter(storage.relations.values()))
        self.assertEqual(len(alice.source_chunk_ids), 2)
        self.assertEqual(len(relation.source_chunk_ids), 2)
        self.assertEqual(relation.mention_count, 2)
        self.assertEqual(relation.weight, 2.0)


class TitleRecordingGraphCreator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def create(self, text: str, title: str = "") -> ExtractedGraph:
        self.calls.append((text, title))
        return ExtractedGraph()


class EndpointOnlyGraphCreator:
    """Chunk 1 names Alice as an entity, chunk 2 only as a relation endpoint."""

    def create(self, text: str, title: str = "") -> ExtractedGraph:
        if "second" in text:
            return ExtractedGraph(
                relationships=[
                    ExtractedRelation(
                        source="Alice",
                        target="Bob",
                        description="Alice mentors Bob.",
                        keywords=["mentoring"],
                    )
                ]
            )
        return ExtractedGraph(
            entities=[
                ExtractedEntity(name="Alice", description="A researcher.")
            ]
        )


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.documents: list[str] = []

    def encode_document(self, document: str) -> list[float]:
        self.documents.append(document)
        return super().encode_document(document)


def _build_processor(graph_creator, embedder=None) -> tuple[
    InMemoryLightRagStorage, LightRagDocumentProcessor
]:
    storage = InMemoryLightRagStorage()
    processor = LightRagDocumentProcessor(
        storage=storage,
        graph_creator=graph_creator,
        embedder=embedder or FakeEmbedder(),
        chunker=LightRagChunker(chunk_size=50, overlap=5),
        description_accumulator=DescriptionAccumulator(
            summarizer=FakeDescriptionSummarizer()
        ),
    )
    return storage, processor


def _chunk_of(chunk_id: str, text: str) -> LightRagChunk:
    return LightRagChunk(
        id=chunk_id,
        document_id="doc-1",
        document_name="Alice",
        position=0,
        text=text,
    )


class IndexingImprovementsTests(unittest.TestCase):
    def test_indexing_prompt_carries_the_document_title(self) -> None:
        client = RecordingChatClient([
            f"ANALYSIS:\nx\nFINAL:\nentity{TUPLE_DELIMITER}Alice"
            f"{TUPLE_DELIMITER}A researcher.\n{COMPLETION_DELIMITER}"
        ])

        PromptGraphCreator(client, max_gleaning=0).create(
            "She leads Project X.", "Alice"
        )

        prompt = client.calls[0]["messages"][-1]["content"]
        self.assertIn("Source title: Alice", prompt)
        self.assertIn("She leads Project X.", prompt)

    def test_indexing_prompt_omits_an_empty_title(self) -> None:
        client = RecordingChatClient([
            f"ANALYSIS:\nx\nFINAL:\n{COMPLETION_DELIMITER}"
        ])

        PromptGraphCreator(client, max_gleaning=0).create("Body only.", "  ")

        prompt = client.calls[0]["messages"][-1]["content"]
        self.assertNotIn("Source title:", prompt)

    def test_processor_passes_the_document_name_as_title(self) -> None:
        graph_creator = TitleRecordingGraphCreator()
        _, processor = _build_processor(graph_creator)

        processor._index_chunk(_chunk_of("chunk-1", "first source text"))

        self.assertEqual(graph_creator.calls, [("first source text", "Alice")])

    def test_relation_endpoint_keeps_the_chunk_it_reappears_in(self) -> None:
        # Alice exists from chunk 1; chunk 2 mentions her only as an endpoint.
        storage, processor = _build_processor(EndpointOnlyGraphCreator())

        processor._index_chunk(_chunk_of("chunk-1", "first source text"))
        processor._index_chunk(_chunk_of("chunk-2", "second source text"))

        alice = storage.find_entity_by_name("Alice")
        assert alice is not None
        self.assertEqual(alice.source_chunk_ids, ["chunk-1", "chunk-2"])

    def test_relations_get_a_terse_triple_vector_of_their_own(self) -> None:
        embedder = RecordingEmbedder()
        storage, processor = _build_processor(
            EndpointOnlyGraphCreator(), embedder
        )

        processor._index_chunk(_chunk_of("chunk-2", "second source text"))

        relation = next(iter(storage.relations.values()))
        self.assertTrue(relation.triple_embedding)
        self.assertIn("(Alice, mentoring, Bob)", embedder.documents)

    def test_triple_vector_text_drops_the_description(self) -> None:
        relation = LightRagRelation(
            id="r-1",
            source_entity_id="e-alice",
            target_entity_id="e-bob",
            source_name="Alice",
            target_name="Bob",
            description="Alice has mentored Bob since the second phase.",
            keywords=["mentoring", "research", "phase", "extra"],
        )

        self.assertEqual(
            _triple_vector_text(relation),
            "(Alice, mentoring research phase, Bob)",
        )

    def test_triple_vector_text_falls_back_when_keywords_are_missing(self) -> None:
        relation = LightRagRelation(
            id="r-1",
            source_entity_id="e-alice",
            target_entity_id="e-bob",
            source_name="Alice",
            target_name="Bob",
            description="Alice and Bob.",
        )

        self.assertEqual(
            _triple_vector_text(relation), "(Alice, related to, Bob)"
        )


class _RecordingEmbedder(FakeEmbedder):
    """Trennt Einzel- von Batchaufrufen des Indexierungspfads."""

    def __init__(self) -> None:
        super().__init__()
        self.document_batches: list[list[str]] = []
        self.single_documents: list[str] = []

    def encode_document(self, document: str) -> list[float]:
        self.single_documents.append(document)
        return super().encode_document(document)

    def batch_encode_documents(self, documents: list[str]) -> list[list[float]]:
        self.document_batches.append(list(documents))
        return [FakeEmbedder._encode(document) for document in documents]


class EntityEmbeddingBatchTests(unittest.TestCase):
    """Das Batch-Embedding je Chunk darf nur den Aufrufschnitt aendern."""

    FIRST_TEXT = "Alice leads the initial research phase of Project X."
    SECOND_TEXT = "Alice leads the second research phase of Project X."

    def _indexer(self, storage, embedder) -> LightRagIndexer:
        return LightRagIndexer(
            storage=storage,
            graph_creator=FakeGraphCreator(),
            embedder=embedder,
            chunker=LightRagChunker(chunk_size=50, overlap=5),
        )

    def _index_first_document(self, embedder) -> InMemoryLightRagStorage:
        storage = InMemoryLightRagStorage()
        self._indexer(storage, embedder).index_document(
            name="First", text=self.FIRST_TEXT
        )
        return storage

    def test_chunk_entities_are_embedded_in_one_batch(self) -> None:
        embedder = _RecordingEmbedder()

        self._index_first_document(embedder)

        self.assertIn(
            [
                "Alice\nAlice leads the initial research phase.",
                "Project X\nProject X is a research project.",
            ],
            embedder.document_batches,
        )
        self.assertEqual(embedder.single_documents, [])

    def test_one_batch_per_category_instead_of_one_per_item(self) -> None:
        embedder = _RecordingEmbedder()

        self._index_first_document(embedder)

        # Ein Chunk, zwei Entitaeten, eine Relation mit zwei Vektoren.
        self.assertEqual(
            [len(batch) for batch in embedder.document_batches], [1, 2, 2]
        )
        self.assertEqual(embedder.single_documents, [])

    def test_batched_graph_matches_the_per_item_path(self) -> None:
        batched = self._index_first_document(_RecordingEmbedder())
        # FakeEmbedder kennt kein batch_encode_documents und faellt einzeln zurueck.
        single = self._index_first_document(FakeEmbedder())

        for attribute in ("entities", "relations"):
            with self.subTest(attribute=attribute):
                self.assertEqual(
                    {
                        key: value.model_dump()
                        for key, value in getattr(batched, attribute).items()
                    },
                    {
                        key: value.model_dump()
                        for key, value in getattr(single, attribute).items()
                    },
                )

    def test_plan_is_discarded_when_the_entity_changed_meanwhile(self) -> None:
        storage = self._index_first_document(_RecordingEmbedder())
        indexer = self._indexer(storage, _RecordingEmbedder())
        entity_id = make_entity_id("Alice")
        interfering_fragment = "Alice also mentors the team."
        planned = storage.entities[entity_id]
        interfering = planned.model_copy(
            update={
                "description_fragments": [
                    *planned.description_fragments,
                    interfering_fragment,
                ]
            }
        )
        original = storage.find_entity_by_name
        lookups: list[str] = []

        def find_entity_by_name(name: str):
            """Erst nach dem Planungsdurchlauf liegt das fremde Fragment vor."""
            lookups.append(name)
            entity = original(name)
            if entity is None or entity.id != entity_id:
                return entity
            return entity if lookups.count(name) == 1 else interfering

        with patch.object(
            storage, "find_entity_by_name", side_effect=find_entity_by_name
        ):
            indexer.index_document(name="Second", text=self.SECOND_TEXT)

        self.assertIn(
            interfering_fragment, storage.entities[entity_id].description_fragments
        )

    def test_relation_plan_is_discarded_when_the_relation_changed_meanwhile(
        self,
    ) -> None:
        storage = self._index_first_document(_RecordingEmbedder())
        indexer = self._indexer(storage, _RecordingEmbedder())
        (relation_id,) = storage.relations
        interfering_keyword = "mentoring"
        planned = storage.relations[relation_id]
        interfering = planned.model_copy(
            update={"keywords": [*planned.keywords, interfering_keyword]}
        )
        original = storage.get_relation
        lookups: list[str] = []

        def get_relation(identifier: str):
            """Erst nach dem Planungsdurchlauf liegt das fremde Keyword vor."""
            lookups.append(identifier)
            relation = original(identifier)
            if relation is None or identifier != relation_id:
                return relation
            return relation if lookups.count(identifier) == 1 else interfering

        with patch.object(storage, "get_relation", side_effect=get_relation):
            indexer.index_document(name="Second", text=self.SECOND_TEXT)

        self.assertIn(interfering_keyword, storage.relations[relation_id].keywords)


class TokenUsageLogTests(unittest.TestCase):
    """Jeder Aufruf weist seinen Verbrauch aus, sofern der Endpunkt ihn liefert."""

    def _printed(self, completion) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            log_token_usage("test-model", completion)
        return buffer.getvalue().strip()

    def test_usage_is_printed_per_call(self) -> None:
        self.assertEqual(
            self._printed(
                {
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 300,
                        "total_tokens": 1500,
                    }
                }
            ),
            "[llm] test-model input=1200 output=300 total=1500",
        )

    def test_a_missing_total_is_summed(self) -> None:
        self.assertEqual(
            self._printed({"usage": {"prompt_tokens": 10, "completion_tokens": 4}}),
            "[llm] test-model input=10 output=4 total=14",
        )

    def test_a_response_without_usage_stays_silent(self) -> None:
        self.assertEqual(self._printed({"choices": []}), "")


if __name__ == "__main__":
    unittest.main()
