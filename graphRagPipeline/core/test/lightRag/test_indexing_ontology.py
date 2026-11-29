from __future__ import annotations

import json
import unittest

from Indexing_onthologie.api import (
    get_indexing_ontology_schema,
    indexingOntologyRouter,
)
from Indexing_onthologie.extraction import OntologyGraphCreator, parse_ontology_json
from Indexing_onthologie.indexing import OntologyIndexer
from Indexing_onthologie.models import (
    OntologyEvidenceStatus,
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from Indexing_onthologie.storage import InMemoryOntologyIndexMetadataStore
from lightRag.chunking import LightRagChunker
from lightRag.summarization import DescriptionAccumulator
from test_support import InMemoryLightRagStorage


class _ConstantEmbedder:
    def __init__(self) -> None:
        self.documents: list[str] = []

    def encode_document(self, document: str) -> list[float]:
        self.documents.append(document)
        return [1.0, 0.0]

    def batch_encode_documents(self, documents) -> list[list[float]]:
        self.documents.extend(documents)
        return [[1.0, 0.0] for _ in documents]


class _PassthroughSummarizer:
    def summarize(
        self,
        description_type: str,
        name: str,
        descriptions: list[str],
    ) -> str:
        return " ".join(descriptions)


class _StaticGraphCreator:
    def __init__(self, graph: OntologyExtractedGraph) -> None:
        self.graph = graph

    def create(self, text: str, title: str = "") -> OntologyExtractedGraph:
        return self.graph.model_copy(deep=True)


class _RecordingClient:
    def __init__(self, output: str) -> None:
        self.output = output
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        messages,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self.output


class _SequenceClient(_RecordingClient):
    def __init__(self, outputs: list[str]) -> None:
        super().__init__("")
        self.outputs = list(outputs)

    def complete(
        self,
        messages,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        super().complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self.outputs.pop(0)


class HeavyOntologyTests(unittest.TestCase):
    def test_schema_has_the_requested_heavy_size(self) -> None:
        self.assertEqual(56, len(HEAVY_ONTOLOGY.classes))
        self.assertEqual(30, len(HEAVY_ONTOLOGY.relations))

    def test_hierarchy_and_domain_range_are_resolved(self) -> None:
        self.assertIn("creative_work", HEAVY_ONTOLOGY.lineage("film"))
        self.assertTrue(
            HEAVY_ONTOLOGY.accepts("directed_by", ["film"], ["director"])
        )
        self.assertFalse(
            HEAVY_ONTOLOGY.accepts("directed_by", ["country"], ["director"])
        )


class OntologyExtractionTests(unittest.TestCase):
    def test_valid_relation_keeps_its_controlled_predicate(self) -> None:
        output = json.dumps(
            {
                "entities": [
                    {
                        "name": "The Example",
                        "types": ["film"],
                        "aliases": [],
                        "description": "The Example is a film.",
                        "evidence": "The film The Example",
                    },
                    {
                        "name": "Ada Director",
                        "types": ["director"],
                        "aliases": [],
                        "description": "Ada Director directed The Example.",
                        "evidence": "directed by Ada Director",
                    },
                ],
                "relations": [
                    {
                        "source": "The Example",
                        "predicate": "directed_by",
                        "target": "Ada Director",
                        "keywords": ["film direction"],
                        "description": "Ada Director directed The Example.",
                        "evidence": "directed by Ada Director",
                    }
                ],
            }
        )

        graph = parse_ontology_json(output)

        self.assertEqual("directed_by", graph.relationships[0].predicate)
        self.assertEqual("valid", graph.relationships[0].validation_status)
        self.assertIn("creative_work", graph.entities[0].ontology_types)

    def test_unknown_and_invalid_values_fall_back_without_dropping_fact(self) -> None:
        output = json.dumps(
            {
                "entities": [
                    {
                        "name": "Exampleland",
                        "types": ["invented_type"],
                        "description": "Exampleland is described in the source.",
                    },
                    {
                        "name": "Ada Director",
                        "types": ["director"],
                        "description": "Ada Director is a director.",
                    },
                ],
                "relations": [
                    {
                        "source": "Exampleland",
                        "predicate": "directed_by",
                        "target": "Ada Director",
                        "description": "The source states this unusual relation.",
                    },
                    {
                        "source": "Ada Director",
                        "predicate": "invented_predicate",
                        "target": "Exampleland",
                        "description": "The source states another relation.",
                    },
                ],
            }
        )

        graph = parse_ontology_json(output)

        self.assertEqual(["entity"], graph.entities[0].ontology_types)
        self.assertEqual("related_to", graph.relationships[0].predicate)
        self.assertEqual(
            "domain_range_violation",
            graph.relationships[0].validation_status,
        )
        self.assertEqual("fallback", graph.relationships[1].validation_status)
        self.assertEqual(2, len(graph.relationships))

    def test_creator_uses_catalog_and_rejects_unsupported_evidence(self) -> None:
        output = json.dumps(
            {
                "entities": [
                    {
                        "name": "The Example",
                        "types": ["film"],
                        "description": "The Example is a film.",
                        "evidence": "unsupported quote",
                    },
                    {
                        "name": "Ada Director",
                        "types": ["director"],
                        "description": "Ada Director directed The Example.",
                        "evidence": "Ada Director",
                    },
                ],
                "relations": [
                    {
                        "source": "The Example",
                        "predicate": "directed_by",
                        "target": "Ada Director",
                        "description": "Ada Director directed The Example.",
                        "evidence": "directed by Ada Director",
                    }
                ],
            }
        )
        client = _RecordingClient(output)
        creator = OntologyGraphCreator(client)

        graph = creator.create(
            "The Example was directed by Ada Director.",
            "The Example",
        )

        self.assertEqual("", graph.entities[0].evidence)
        self.assertEqual(
            "directed by Ada Director", graph.relationships[0].evidence
        )
        self.assertEqual("grounded", graph.relationships[0].evidence_status)
        system_prompt = client.calls[0]["messages"][0]["content"]
        self.assertIn("directed_by", system_prompt)
        self.assertEqual(4_096, client.calls[0]["max_tokens"])

    def test_creator_retries_malformed_json_once(self) -> None:
        valid_output = json.dumps(
            {
                "entities": [
                    {
                        "name": "The Example",
                        "types": ["film"],
                        "description": "The Example is a film.",
                        "evidence": "The Example",
                    }
                ],
                "relations": [],
            }
        )
        client = _SequenceClient(["not json", valid_output])

        graph = OntologyGraphCreator(client).create("The Example is a film.")

        self.assertEqual(1, len(graph.entities))
        self.assertEqual(2, len(client.calls))
        repair_prompt = client.calls[1]["messages"][-1]["content"]
        self.assertIn("Validation error", repair_prompt)


class OntologyIndexingIntegrationTests(unittest.TestCase):
    def test_indexer_persists_native_graph_and_directed_assertion(self) -> None:
        graph = OntologyExtractedGraph(
            entities=[
                OntologyExtractedEntity(
                    name="The Example",
                    description="The Example is a film.",
                    ontology_types=["film", "creative_work", "work", "entity"],
                    raw_types=["film"],
                ),
                OntologyExtractedEntity(
                    name="Ada Director",
                    description="Ada Director directed The Example.",
                    ontology_types=["director", "artist", "person", "agent", "entity"],
                    raw_types=["director"],
                ),
            ],
            relationships=[
                OntologyExtractedRelation(
                    source="The Example",
                    target="Ada Director",
                    description="Ada Director directed The Example.",
                    keywords=["directed_by", "film direction"],
                    predicate="directed_by",
                    proposed_predicate="directed_by",
                    raw_predicate="directed_by",
                    validation_status="valid",
                    evidence="directed by Ada Director",
                    evidence_status="grounded",
                )
            ],
        )
        light_storage = InMemoryLightRagStorage()
        metadata_store = InMemoryOntologyIndexMetadataStore()
        embedder = _ConstantEmbedder()
        indexer = OntologyIndexer(
            storage=light_storage,
            graph_creator=_StaticGraphCreator(graph),
            embedder=embedder,
            chunker=LightRagChunker(chunk_size=100, overlap=0),
            description_accumulator=DescriptionAccumulator(
                summarizer=_PassthroughSummarizer()
            ),
            metadata_store=metadata_store,
        )

        result = indexer.index_document(
            "The Example",
            "The Example was directed by Ada Director.",
        )

        self.assertEqual(2, result.entities_upserted)
        self.assertEqual(1, result.relations_upserted)
        self.assertEqual(1, result.assertions_upserted)
        self.assertEqual(2, len(metadata_store.entities))
        assertion = next(iter(metadata_store.assertions.values()))
        self.assertEqual("directed_by", assertion.predicate)
        self.assertEqual("The Example", assertion.source_name)
        self.assertEqual("Ada Director", assertion.target_name)
        self.assertEqual(1, len(light_storage.relations))
        self.assertTrue(
            any(
                "Ontology types: Film, Creative work, Work" in document
                for document in embedder.documents
            )
        )

    def test_unverified_assertion_is_not_projected_to_native_graph(self) -> None:
        graph = _example_graph(evidence_status="unverified")
        light_storage = InMemoryLightRagStorage()
        metadata_store = InMemoryOntologyIndexMetadataStore()
        indexer = _indexer(graph, light_storage, metadata_store)

        result = indexer.index_document(
            "The Example",
            "The Example was directed by Ada Director.",
        )

        self.assertEqual(0, result.relations_upserted)
        self.assertEqual(1, result.unverified_assertions)
        self.assertEqual(1, len(metadata_store.assertions))
        self.assertEqual(0, len(light_storage.relations))

    def test_same_fact_reuses_assertion_and_accumulates_chunk_sources(self) -> None:
        graph = _example_graph(evidence_status="grounded")
        light_storage = InMemoryLightRagStorage()
        metadata_store = InMemoryOntologyIndexMetadataStore()
        indexer = _indexer(graph, light_storage, metadata_store)

        indexer.index_document("Document A", "First source text.")
        indexer.index_document("Document B", "Second source text.")

        self.assertEqual(1, len(metadata_store.assertions))
        assertion = next(iter(metadata_store.assertions.values()))
        self.assertEqual(2, len(assertion.source_chunk_ids))
        self.assertEqual(1, len(assertion.evidence_quotes))

    def test_api_exposes_schema_index_and_status_routes(self) -> None:
        paths = {route.path for route in indexingOntologyRouter.routes}
        self.assertEqual(
            {
                "/indexingOntology/schema",
                "/indexingOntology/index",
                "/indexingOntology/documents/{document_id}/status",
            },
            paths,
        )
        schema = get_indexing_ontology_schema()
        self.assertEqual(56, schema.class_count)
        self.assertEqual(30, schema.relation_count)


def _example_graph(
    evidence_status: OntologyEvidenceStatus,
) -> OntologyExtractedGraph:
    return OntologyExtractedGraph(
        entities=[
            OntologyExtractedEntity(
                name="The Example",
                description="The Example is a film.",
                ontology_types=["film", "creative_work", "work", "entity"],
            ),
            OntologyExtractedEntity(
                name="Ada Director",
                description="Ada Director directed The Example.",
                ontology_types=["director", "artist", "person", "agent", "entity"],
            ),
        ],
        relationships=[
            OntologyExtractedRelation(
                source="The Example",
                target="Ada Director",
                description="Ada Director directed The Example.",
                keywords=["directed_by"],
                predicate="directed_by",
                proposed_predicate="directed_by",
                raw_predicate="directed_by",
                validation_status="valid",
                evidence="directed by Ada Director",
                evidence_status=evidence_status,
            )
        ],
    )


def _indexer(
    graph: OntologyExtractedGraph,
    light_storage: InMemoryLightRagStorage,
    metadata_store: InMemoryOntologyIndexMetadataStore,
) -> OntologyIndexer:
    return OntologyIndexer(
        storage=light_storage,
        graph_creator=_StaticGraphCreator(graph),
        embedder=_ConstantEmbedder(),
        chunker=LightRagChunker(chunk_size=100, overlap=0),
        description_accumulator=DescriptionAccumulator(
            summarizer=_PassthroughSummarizer()
        ),
        metadata_store=metadata_store,
    )


if __name__ == "__main__":
    unittest.main()
