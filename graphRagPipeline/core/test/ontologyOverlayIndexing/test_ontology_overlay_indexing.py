from __future__ import annotations

import json
import os
import unittest
from unittest.mock import Mock, patch

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from Indexing_onthologie.models import (
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.storage import InMemoryOntologyIndexMetadataStore
from indexingTyped.storage import InMemoryTypedGraphStore
from lightRag.LightRagDocumentProcessor import make_entity_id, sha256, stable_id
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import ExtractedEntity, ExtractedGraph, ExtractedRelation
from lightRag.indexing import LightRagIndexer
from lightRag.summarization import DescriptionAccumulator
from ontologyOverlayIndexing.annotator import (
    OntologyOverlayAnnotator,
    PromptOntologyOverlayAnnotator,
)
from Indexing_onthologie.ontology_dbpedia_core import DBPEDIA_CORE_ONTOLOGY
from Indexing_onthologie.ontology_small import SMALL_ONTOLOGY
from Indexing_onthologie.ontology_yago45 import YAGO45_ONTOLOGY
from Indexing_onthologie.storage import (
    get_ontology_index_metadata_store,
    get_ontology_index_metadata_store_no_tbox,
)
from ontologyOverlayIndexing.api import OVERLAY_ENDPOINTS, ontologyOverlayRouter
from ontologyOverlayIndexing.indexing import (
    OntologyOverlayIndexer,
    build_ontology_overlay_indexer,
    ontology_overlay_indexer_dependency,
)
from ontologyOverlayIndexing.storage import InMemoryOntologyOverlayStateStore
from ontologyRetrieval.config import get_retrieval_ontology
from test_support import InMemoryLightRagStorage


class _ConstantEmbedder:
    def __init__(self) -> None:
        self.documents: list[str] = []

    def encode_document(self, document: str) -> list[float]:
        self.documents.append(document)
        return [1.0, 0.0]

    def batch_encode_documents(self, documents: list[str]) -> list[list[float]]:
        self.documents.extend(documents)
        return [[1.0, 0.0] for _ in documents]


class _PassthroughSummarizer:
    def summarize(
        self, description_type: str, name: str, descriptions: list[str]
    ) -> str:
        return " ".join(descriptions)


class _BaseGraphCreator:
    def create(self, text: str, title: str = "") -> ExtractedGraph:
        return _base_graph()


class _StaticAnnotator:
    def __init__(self, graph: OntologyExtractedGraph) -> None:
        self.graph = graph
        self.calls: list[ExtractedGraph] = []

    def annotate(
        self, text: str, title: str, base_graph: ExtractedGraph
    ) -> OntologyExtractedGraph:
        self.calls.append(base_graph.model_copy(deep=True))
        return self.graph.model_copy(deep=True)


class _QueuedClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, *, temperature: float, max_tokens: int) -> str:
        self.calls.append(list(messages))
        return self.responses.pop(0)


class _BatchClient:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def complete(self, messages, *, temperature: float, max_tokens: int) -> str:
        request = json.loads(messages[1]["content"])
        self.requests.append(request)
        return json.dumps(
            {
                "entities": [
                    {
                        "id": item["id"],
                        "types": [
                            "director" if item["name"] == "Ada Director" else "film"
                        ],
                    }
                    for item in request["native_entities"]
                ],
                "relations": [
                    {
                        "id": item["id"],
                        "source_id": item["target_id"],
                        "target_id": item["source_id"],
                        "predicate": "directed_by",
                        "evidence": "directed by Ada Director",
                    }
                    for item in request["native_relations"]
                ],
            }
        )


def _base_graph() -> ExtractedGraph:
    return ExtractedGraph(
        entities=[
            ExtractedEntity(
                name="The Example",
                description="The Example is a film.",
            ),
            ExtractedEntity(
                name="Ada Director",
                description="Ada Director directed The Example.",
            ),
        ],
        relationships=[
            ExtractedRelation(
                source="The Example",
                target="Ada Director",
                description="Ada Director directed The Example.",
                keywords=["film direction"],
            )
        ],
    )


def _overlay_graph() -> OntologyExtractedGraph:
    return OntologyExtractedGraph(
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


def _indexer(
    storage: InMemoryLightRagStorage,
    annotator: OntologyOverlayAnnotator,
    embedder: _ConstantEmbedder | None = None,
) -> tuple[
    OntologyOverlayIndexer,
    InMemoryTypedGraphStore,
    InMemoryOntologyIndexMetadataStore,
    InMemoryOntologyOverlayStateStore,
]:
    typed_store = InMemoryTypedGraphStore()
    metadata_store = InMemoryOntologyIndexMetadataStore()
    state_store = InMemoryOntologyOverlayStateStore()
    indexer = OntologyOverlayIndexer(
        storage=storage,
        graph_creator=_BaseGraphCreator(),
        overlay_annotator=annotator,
        embedder=embedder or _ConstantEmbedder(),
        chunker=LightRagChunker(chunk_size=100, overlap=0),
        description_accumulator=DescriptionAccumulator(
            summarizer=_PassthroughSummarizer()
        ),
        typed_store=typed_store,
        metadata_store=metadata_store,
        state_store=state_store,
        ontology=HEAVY_REFINED_ONTOLOGY,
    )
    return indexer, typed_store, metadata_store, state_store


class PromptOverlayAnnotatorTests(unittest.TestCase):
    def test_large_graph_batches_keep_global_ids_and_validate_types_together(self) -> None:
        films = [
            ExtractedEntity(name=f"Film {index}", description="A film.")
            for index in range(27)
        ]
        base = ExtractedGraph(
            entities=[*films, _base_graph().entities[1]],
            relationships=[
                ExtractedRelation(
                    source="Ada Director",
                    target=film.name,
                    description="A film directed by Ada Director.",
                )
                for film in films
            ],
        )
        original = base.model_copy(deep=True)
        client = _BatchClient()

        graph = PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY).annotate(
            "All films were directed by Ada Director.", "Films", base
        )

        requested_ids = []
        for request in client.requests:
            batch_ids = [
                item["id"]
                for key in ("native_entities", "native_relations")
                for item in request[key]
            ]
            self.assertLessEqual(len(batch_ids), 24)
            requested_ids.extend(batch_ids)
            visible_ids = {
                item["id"]
                for key in ("native_entities", "context_entities")
                for item in request[key]
            }
            for relation in request["native_relations"]:
                self.assertIn(relation["source_id"], visible_ids)
                self.assertIn(relation["target_id"], visible_ids)
        self.assertEqual(len(client.requests), 3)
        self.assertEqual(
            requested_ids,
            [
                *(f"E{index}" for index in range(28)),
                *(f"R{index}" for index in range(27)),
            ],
        )
        self.assertEqual(base, original)
        self.assertEqual(len(graph.entities), 28)
        self.assertEqual(len(graph.relationships), 27)
        self.assertTrue(all(
            item.validation_status == "valid" for item in graph.relationships
        ))
        self.assertTrue(all(
            item.evidence_status == "grounded" for item in graph.relationships
        ))
        self.assertEqual(
            {item.source for item in graph.relationships}, {film.name for film in films}
        )
        self.assertTrue(all(
            item.target == "Ada Director" for item in graph.relationships
        ))

    def test_repair_regenerates_without_repeating_truncated_output(self) -> None:
        invalid = '{"entities":[{"id":"E0","evidence":"' + "x" * 24_000
        client = _QueuedClient([
            invalid,
            '{"entities":[{"id":"E0","types":["film"]}],"relations":[]}',
        ])

        graph = PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY).annotate(
            "The Example is a film.", "The Example", _base_graph()
        )

        self.assertIn("film", graph.entities[0].ontology_types)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1][1], client.calls[0][1])
        self.assertEqual(
            [message["role"] for message in client.calls[1]], ["system", "user"]
        )
        self.assertNotIn(invalid, str(client.calls[1]))

    def test_failed_repair_splits_batch_without_renumbering_or_losing_annotations(self) -> None:
        invalid = '{"entities":[{"id":"E0"}'
        client = _QueuedClient([
            invalid,
            invalid,
            '{"entities":[{"id":"E0","types":["film"]}],"relations":[]}',
            json.dumps({
                "entities": [{"id": "E1", "types": ["director"]}],
                "relations": [{
                    "id": "R0", "source_id": "E0", "target_id": "E1",
                    "predicate": "directed_by", "evidence": "directed by Ada Director",
                }],
            }),
        ])

        with self.assertLogs("ontologyOverlayIndexing.annotator", level="WARNING"):
            graph = PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY).annotate(
                "The Example was directed by Ada Director.", "The Example", _base_graph()
            )

        self.assertEqual(len(client.calls), 4)
        left = json.loads(client.calls[2][1]["content"])
        right = json.loads(client.calls[3][1]["content"])
        self.assertEqual([item["id"] for item in left["native_entities"]], ["E0"])
        self.assertEqual([item["id"] for item in right["native_entities"]], ["E1"])
        self.assertEqual([item["id"] for item in right["context_entities"]], ["E0"])
        self.assertEqual([item["id"] for item in right["native_relations"]], ["R0"])
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(graph.relationships[0].validation_status, "valid")
        self.assertEqual(graph.relationships[0].evidence_status, "grounded")

    def test_annotations_for_other_batches_cannot_overwrite_entity_types(self) -> None:
        client = _QueuedClient([
            json.dumps({"entities": [
                {"id": "E0", "types": ["film"]},
                {"id": "E1", "types": ["director"]},
            ]}),
            json.dumps({
                "entities": [{"id": "E0", "types": ["person"]}],
                "relations": [{"id": "R0", "predicate": "directed_by"}],
            }),
        ])

        annotator = PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY, max_annotations_per_batch=2)
        graph = annotator.annotate(
            "The Example was directed by Ada Director.", "The Example", _base_graph()
        )

        self.assertIn("film", graph.entities[0].ontology_types)
        self.assertNotIn("person", graph.entities[0].ontology_types)
        self.assertEqual(graph.relationships[0].validation_status, "valid")

    def test_single_item_failure_is_bounded_and_remains_an_error(self) -> None:
        client = _QueuedClient(["invalid", "invalid"])
        annotator = PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY, max_annotations_per_batch=1)

        with self.assertRaisesRegex(ValueError, "failed for E0"):
            annotator.annotate("Source", "Title", _base_graph())

        self.assertEqual(len(client.calls), 2)

    def test_transport_failure_is_not_retried_as_an_annotation_error(self) -> None:
        client = _QueuedClient([])
        with patch.object(
            client, "complete", side_effect=RuntimeError("unavailable")
        ) as complete:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY).annotate(
                    "Source", "Title", _base_graph()
                )

        self.assertEqual(complete.call_count, 1)

    def test_ids_preserve_native_topology_and_allow_direction(self) -> None:
        base = _base_graph().model_copy(
            update={
                "relationships": [
                    ExtractedRelation(
                        source="Ada Director",
                        target="The Example",
                        description="Ada Director directed The Example.",
                        keywords=["film direction"],
                    )
                ]
            }
        )
        payload = json.dumps(
            {
                "entities": [
                    {"id": "E0", "types": ["film"], "aliases": []},
                    {"id": "E1", "types": ["director"], "aliases": []},
                ],
                "relations": [
                    {
                        "id": "R0",
                        "source_id": "E0",
                        "predicate": "directed_by",
                        "target_id": "E1",
                        "evidence": "directed by Ada Director",
                    }
                ],
            }
        )
        annotator = PromptOntologyOverlayAnnotator(
            _QueuedClient([payload]),
            HEAVY_REFINED_ONTOLOGY,
            max_repair_attempts=0,
        )

        graph = annotator.annotate(
            "The Example was directed by Ada Director.",
            "The Example",
            base,
        )

        self.assertEqual(
            [entity.name for entity in graph.entities],
            ["The Example", "Ada Director"],
        )
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(graph.relationships[0].source, "The Example")
        self.assertEqual(graph.relationships[0].target, "Ada Director")
        self.assertEqual(graph.relationships[0].predicate, "directed_by")
        self.assertEqual(graph.relationships[0].evidence_status, "grounded")

    def test_relation_cannot_switch_to_foreign_endpoints(self) -> None:
        base = _base_graph().model_copy(
            update={
                "entities": [
                    *_base_graph().entities,
                    ExtractedEntity(name="Berlin", description="Berlin is a city."),
                ]
            }
        )
        payload = json.dumps(
            {
                "entities": [
                    {"id": "E0", "types": ["film"]},
                    {"id": "E1", "types": ["director"]},
                    {"id": "E2", "types": ["city"]},
                ],
                "relations": [
                    {
                        "id": "R0",
                        "source_id": "E0",
                        "predicate": "located_in",
                        "target_id": "E2",
                    }
                ],
            }
        )
        annotator = PromptOntologyOverlayAnnotator(
            _QueuedClient([payload]),
            HEAVY_REFINED_ONTOLOGY,
            max_repair_attempts=0,
        )

        graph = annotator.annotate("Source text.", "Title", base)

        self.assertEqual(graph.relationships, [])


class OntologyOverlayIndexerFactoryTests(unittest.TestCase):
    def test_builder_passes_its_ontology_to_the_typed_store(self) -> None:
        metadata_store = Mock()

        with (
            patch(
                "ontologyOverlayIndexing.indexing.get_light_rag_storage"
            ),
            patch(
                "ontologyOverlayIndexing.indexing.create_light_rag_chat_client"
            ),
            patch("ontologyOverlayIndexing.indexing.getRemoteEmbedder"),
            patch(
                "ontologyOverlayIndexing.indexing.get_ontology_overlay_state_store"
            ),
            patch(
                "ontologyOverlayIndexing.indexing.get_typed_graph_store"
            ) as get_typed_store,
        ):
            indexer = build_ontology_overlay_indexer(
                metadata_store,
                graph_creator=Mock(),
                ontology=HEAVY_ONTOLOGY,
            )

        get_typed_store.assert_called_once_with()
        self.assertIs(indexer.typed_store, get_typed_store.return_value)
        self.assertIs(indexer.ontology, HEAVY_ONTOLOGY)


class OntologyOverlayIndexerTests(unittest.TestCase):
    def test_failed_batch_does_not_complete_overlay_and_document_can_be_retried(self) -> None:
        entities = json.dumps({"entities": [
            {"id": "E0", "types": ["film"]},
            {"id": "E1", "types": ["director"]},
        ]})
        relations = json.dumps({"relations": [{
            "id": "R0", "predicate": "directed_by",
            "evidence": "directed by Ada Director",
        }]})
        client = _QueuedClient([entities, "invalid", "invalid", entities, relations])
        storage = InMemoryLightRagStorage()
        indexer, typed_store, metadata_store, state_store = _indexer(
            storage,
            PromptOntologyOverlayAnnotator(client, HEAVY_REFINED_ONTOLOGY, max_annotations_per_batch=2),
        )
        text = "The Example was directed by Ada Director."

        with self.assertRaisesRegex(ValueError, "failed for R0"):
            indexer.index_document("The Example", text)

        self.assertFalse(state_store.completed)
        self.assertFalse(typed_store.entities)
        self.assertFalse(metadata_store.assertions)
        self.assertEqual(
            next(iter(storage.document_statuses.values())).status, "failed"
        )

        result = indexer.index_document("The Example", text)

        self.assertFalse(result.skipped)
        self.assertEqual(
            storage.get_document_status(result.document_id).status, "processed"
        )
        self.assertEqual(len(state_store.completed), 1)
        self.assertEqual(len(storage.entities), 2)
        self.assertEqual(len(storage.relations), 1)
        self.assertEqual(result.typed_edges, 1)
        self.assertEqual(len(metadata_store.assertions), 1)
        self.assertTrue(indexer.index_document("The Example", text).skipped)
        self.assertEqual(len(client.calls), 5)

    def test_fresh_index_keeps_native_vectors_schema_free(self) -> None:
        storage = InMemoryLightRagStorage()
        embedder = _ConstantEmbedder()
        annotator = _StaticAnnotator(_overlay_graph())
        indexer, typed_store, metadata_store, _ = _indexer(
            storage, annotator, embedder
        )

        result = indexer.index_document(
            "The Example", "The Example was directed by Ada Director."
        )

        expected_id = stable_id(
            "lr-doc",
            "The Example",
            sha256("The Example was directed by Ada Director."),
        )
        self.assertEqual(result.document_id, expected_id)
        self.assertEqual(result.entities_upserted, 2)
        self.assertEqual(result.relations_upserted, 1)
        self.assertEqual(result.typed_entities, 2)
        self.assertEqual(result.typed_edges, 1)
        self.assertEqual(result.assertions_upserted, 1)
        self.assertEqual(len(storage.relations), 1)
        self.assertEqual(len(typed_store.edges), 1)
        self.assertEqual(len(metadata_store.assertions), 1)
        self.assertFalse(any("Ontology types:" in item for item in embedder.documents))

    def test_fresh_index_preserves_document_and_chunk_url(self) -> None:
        storage = InMemoryLightRagStorage()
        indexer, _, _, _ = _indexer(storage, _StaticAnnotator(_overlay_graph()))

        result = indexer.index_document(
            "The Example",
            "The Example was directed by Ada Director.",
            url="manual/The_Example.adoc",
        )

        self.assertEqual(
            storage.documents[result.document_id].url,
            "manual/The_Example.adoc",
        )
        self.assertEqual(
            {chunk.url for chunk in storage.chunks.values()},
            {"manual/The_Example.adoc"},
        )

    def test_existing_native_document_is_annotated_without_rewriting_base(self) -> None:
        storage = InMemoryLightRagStorage()
        base_indexer = LightRagIndexer(
            storage=storage,
            graph_creator=_BaseGraphCreator(),
            embedder=_ConstantEmbedder(),
            chunker=LightRagChunker(chunk_size=100, overlap=0),
            description_accumulator=DescriptionAccumulator(
                summarizer=_PassthroughSummarizer()
            ),
        )
        text = "The Example was directed by Ada Director."
        base_result = base_indexer.index_document("The Example", text)
        original_entities = {
            key: value.model_copy(deep=True) for key, value in storage.entities.items()
        }
        annotator = _StaticAnnotator(_overlay_graph())
        indexer, typed_store, _, _ = _indexer(storage, annotator)

        result = indexer.index_document("The Example", text)

        self.assertEqual(result.document_id, base_result.document_id)
        self.assertTrue(result.base_document_reused)
        self.assertEqual(result.entities_upserted, 0)
        self.assertEqual(result.relations_upserted, 0)
        self.assertEqual(result.chunks_annotated, 1)
        self.assertEqual(original_entities, storage.entities)
        self.assertEqual(len(typed_store.edges), 1)

    def test_completed_overlay_is_idempotently_skipped(self) -> None:
        storage = InMemoryLightRagStorage()
        annotator = _StaticAnnotator(_overlay_graph())
        indexer, _, _, _ = _indexer(storage, annotator)
        text = "The Example was directed by Ada Director."

        indexer.index_document("The Example", text)
        result = indexer.index_document("The Example", text)

        self.assertTrue(result.skipped)
        self.assertEqual(len(annotator.calls), 1)

    def test_annotations_outside_native_graph_are_skipped(self) -> None:
        overlay = _overlay_graph().model_copy(
            update={
                "entities": [
                    *_overlay_graph().entities,
                    OntologyExtractedEntity(
                        name="Berlin",
                        description="Berlin is a city.",
                        ontology_types=["city", "place", "entity"],
                    ),
                ],
                "relationships": [
                    *_overlay_graph().relationships,
                    OntologyExtractedRelation(
                        source="The Example",
                        target="Berlin",
                        description="The Example is associated with Berlin.",
                        predicate="located_in",
                        proposed_predicate="located_in",
                        raw_predicate="located_in",
                        validation_status="domain_range_violation",
                    ),
                ],
            }
        )
        indexer, typed_store, metadata_store, _ = _indexer(
            InMemoryLightRagStorage(), _StaticAnnotator(overlay)
        )

        result = indexer.index_document(
            "The Example", "The Example was directed by Ada Director."
        )

        self.assertEqual(result.skipped_overlay_entities, 1)
        self.assertEqual(result.skipped_overlay_relations, 1)
        self.assertNotIn(make_entity_id("Berlin"), typed_store.entities)
        self.assertEqual(len(metadata_store.assertions), 1)

    def test_api_exposes_overlay_routes(self) -> None:
        self.assertEqual(
            {route.path for route in ontologyOverlayRouter.routes},
            {
                "/ontologyOverlay/schema",
                "/ontologyOverlay/index",
                "/ontologyOverlay/small/schema",
                "/ontologyOverlay/small/index",
                "/ontologyOverlay/yago45/schema",
                "/ontologyOverlay/yago45/index",
                "/ontologyOverlay/dbpedia/schema",
                "/ontologyOverlay/dbpedia/index",
                "/ontologyOverlay/documents/{document_id}/status",
            },
        )

    def test_overlay_endpoints_differ_only_in_ontology_and_tbox(self) -> None:
        self.assertEqual(
            {
                path: (ontology.name, store)
                for path, (ontology, store) in OVERLAY_ENDPOINTS.items()
            },
            {
                "": (HEAVY_REFINED_ONTOLOGY.name, get_ontology_index_metadata_store),
                "/small": (SMALL_ONTOLOGY.name, get_ontology_index_metadata_store_no_tbox),
                "/yago45": (YAGO45_ONTOLOGY.name, get_ontology_index_metadata_store_no_tbox),
                "/dbpedia": (DBPEDIA_CORE_ONTOLOGY.name, get_ontology_index_metadata_store_no_tbox),
            },
        )
        versions = [ontology.version for ontology, _ in OVERLAY_ENDPOINTS.values()]
        self.assertEqual(len(versions), len(set(versions)))
        for path, (ontology, _) in OVERLAY_ENDPOINTS.items():
            store = Mock()
            with self.subTest(path=path), patch(
                "ontologyOverlayIndexing.indexing.build_ontology_overlay_indexer"
            ) as build, patch(
                "ontologyOverlayIndexing.indexing._default_overlay_graph_creator"
            ):
                ontology_overlay_indexer_dependency(ontology, lambda: store)()
            build.assert_called_once()
            self.assertIs(build.call_args.args[0], store)
            self.assertIs(build.call_args.kwargs["ontology"], ontology)
            schema = next(
                route.endpoint()
                for route in ontologyOverlayRouter.routes
                if route.path == f"/ontologyOverlay{path}/schema"
            )
            self.assertEqual(schema.name, ontology.name)
            self.assertEqual(schema.version, ontology.version)


class OntologyRetrievalConfigurationTests(unittest.TestCase):
    def test_current_overlay_ontology_is_the_retrieval_default(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ONTOLOGY_RETRIEVAL_VERSION", None)

            ontology = get_retrieval_ontology()

        self.assertIs(ontology, HEAVY_REFINED_ONTOLOGY)

    def test_existing_version_override_keeps_legacy_indexes_readable(self) -> None:
        with patch.dict(
            os.environ,
            {"ONTOLOGY_RETRIEVAL_VERSION": HEAVY_ONTOLOGY.version},
        ):
            ontology = get_retrieval_ontology()

        self.assertIs(ontology, HEAVY_ONTOLOGY)


if __name__ == "__main__":
    unittest.main()
