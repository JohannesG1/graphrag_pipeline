from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from Indexing_onthologie.models import (
    OntologyAssertion,
    OntologyEntityMetadata,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HardcodedOntology, unique_phrases
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.storage import (
    OntologyIndexMetadataStore,
    get_ontology_index_metadata_store,
    get_ontology_index_metadata_store_edge_only,
    get_ontology_index_metadata_store_no_tbox,
)
from indexingTyped.graph_reader import invalidate_typed_graph_reader
from indexingTyped.models import TypedEntityRecord, TypedRelationRecord
from indexingTyped.storage import TypedGraphStore, get_typed_graph_store
from lightRag.LightRagDocumentProcessor import (
    EmbeddingService,
    LightRagDocumentProcessor,
    keyed_lock,
    make_entity_id,
    make_relation_id,
    sha256,
    stable_id,
)
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import (
    ExtractedGraph,
    GraphCreator,
    canonical_name,
    normalize_extracted_graph,
)
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagChunk, LightRagDocument
from lightRag.storage import LightRagStorage, get_light_rag_storage
from lightRag.summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from lightRag.twoStepGraphCreation import TwoStepPromptGraphCreator
from llm import collect_token_usage, summarize_token_usage, token_usage_scope
from utils.embedding import getRemoteEmbedder

from .annotator import OntologyOverlayAnnotator, PromptOntologyOverlayAnnotator
from .models import ONTOLOGY_OVERLAY_INDEX_VERSION, OntologyOverlayIndexingResult
from .storage import (
    OntologyOverlayStateStore,
    get_ontology_overlay_state_store,
)


@dataclass
class _OverlayCounts:
    entities: int = 0
    relations: int = 0
    chunks_annotated: int = 0
    entity_candidates: int = 0
    relation_candidates: int = 0
    entities_matched: int = 0
    relations_matched: int = 0
    entities_specific: int = 0
    typed_entities: int = 0
    typed_edges: int = 0
    assertions: int = 0
    fallback_entities: int = 0
    fallback_relations: int = 0
    untyped_relations: int = 0
    domain_range_violations: int = 0
    unverified_assertions: int = 0
    skipped_entities: int = 0
    skipped_relations: int = 0
    skipped_typed_edges: int = 0

    def add(self, other: "_OverlayCounts") -> None:
        for name in vars(self):
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class OntologyOverlayDocumentProcessor(LightRagDocumentProcessor):
    overlay_annotator: OntologyOverlayAnnotator
    typed_store: TypedGraphStore
    metadata_store: OntologyIndexMetadataStore
    ontology: HardcodedOntology

    def process_document(
        self, document: LightRagDocument, text: str
    ) -> OntologyOverlayIndexingResult:
        chunks = self._split_embed_and_store_chunks(document, text)
        counts = _OverlayCounts()
        for chunk in chunks:
            counts.add(self._index_and_annotate_chunk(chunk))
        self.storage.mark_document_complete(document)
        return self._result(document.id, counts, chunks_indexed=len(chunks))

    def annotate_existing_document(
        self, document_id: str, chunks: list[LightRagChunk]
    ) -> OntologyOverlayIndexingResult:
        counts = _OverlayCounts()
        for chunk in chunks:
            counts.add(self._annotate_existing_chunk(chunk))
        return self._result(
            document_id,
            counts,
            chunks_indexed=0,
            base_document_reused=True,
        )

    def _index_and_annotate_chunk(self, chunk: LightRagChunk) -> _OverlayCounts:
        base_graph = normalize_extracted_graph(
            self.graph_creator.create(chunk.text, chunk.document_name)
        )
        entities_by_name = {
            canonical_name(entity.name): entity for entity in base_graph.entities
        }
        entity_count = self._index_entities(base_graph.entities, chunk.id)
        endpoint_count, relation_count = self._index_relations(
            base_graph.relationships,
            chunk.id,
            entities_by_name,
        )
        counts = self._annotate_base_graph(chunk, base_graph)
        counts.entities = entity_count + endpoint_count
        counts.relations = relation_count
        return counts

    def _annotate_existing_chunk(self, chunk: LightRagChunk) -> _OverlayCounts:
        base_graph = normalize_extracted_graph(
            self.graph_creator.create(chunk.text, chunk.document_name)
        )
        return self._annotate_base_graph(chunk, base_graph)

    def _annotate_base_graph(
        self, chunk: LightRagChunk, base_graph: ExtractedGraph
    ) -> _OverlayCounts:
        overlay = self.overlay_annotator.annotate(
            chunk.text,
            chunk.document_name,
            base_graph,
        )
        if not isinstance(overlay, OntologyExtractedGraph):
            raise TypeError("Overlay annotator returned an incompatible graph")
        counts = self._persist_overlay(overlay, chunk.id)
        counts.chunks_annotated = 1
        counts.entity_candidates = len(base_graph.entities)
        counts.relation_candidates = len(base_graph.relationships)
        counts.skipped_entities += max(
            0, len(base_graph.entities) - len(overlay.entities)
        )
        counts.skipped_relations += max(
            0, len(base_graph.relationships) - len(overlay.relationships)
        )
        return counts

    def _persist_overlay(
        self, graph: OntologyExtractedGraph, chunk_id: str
    ) -> _OverlayCounts:
        counts = _OverlayCounts()
        matched_entities: dict[str, tuple[str, str]] = {}
        for extracted in graph.entities:
            entity = self.storage.get_entity(make_entity_id(extracted.name))
            if entity is None:
                counts.skipped_entities += 1
                continue
            primary_type = _most_specific_type(
                extracted.ontology_types, self.ontology
            )
            ontology_types = extracted.ontology_types or self.ontology.lineage(
                self.ontology.class_fallback
            )
            lineage = unique_phrases(
                [
                    lineage_type
                    for type_key in ontology_types
                    for lineage_type in self.ontology.lineage(type_key)
                ]
            )
            self.metadata_store.upsert_entity(
                OntologyEntityMetadata(
                    entity_id=entity.id,
                    canonical_name=entity.name,
                    primary_type=primary_type,
                    ontology_types=ontology_types,
                    raw_types=extracted.raw_types,
                    aliases=extracted.aliases,
                    source_chunk_ids=[chunk_id],
                    ontology_version=self.ontology.version,
                )
            )
            typed = self.typed_store.apply_entity_types(
                TypedEntityRecord(
                    entity_id=entity.id,
                    name=entity.name,
                    primary_type=primary_type,
                    lineage_types=lineage,
                    raw_types=extracted.raw_types,
                    source_chunk_ids=[chunk_id],
                )
            )
            counts.entities_matched += 1
            counts.typed_entities += int(typed)
            if primary_type == self.ontology.class_fallback:
                counts.fallback_entities += 1
            else:
                counts.entities_specific += 1
            matched_entities[canonical_name(extracted.name)] = (
                entity.id,
                entity.name,
            )

        for extracted in graph.relationships:
            source = matched_entities.get(canonical_name(extracted.source))
            target = matched_entities.get(canonical_name(extracted.target))
            if source is None or target is None or source[0] == target[0]:
                counts.skipped_relations += 1
                continue
            relation_id = make_relation_id(source[0], target[0])
            if self.storage.get_relation(relation_id) is None:
                counts.skipped_relations += 1
                continue
            self.metadata_store.upsert_assertion(
                _assertion(
                    extracted,
                    source,
                    target,
                    relation_id,
                    chunk_id,
                    self.ontology,
                )
            )
            counts.relations_matched += 1
            counts.assertions += 1
            if extracted.validation_status == "fallback":
                counts.fallback_relations += 1
            elif extracted.validation_status == "domain_range_violation":
                counts.domain_range_violations += 1
            if extracted.evidence_status == "unverified":
                counts.unverified_assertions += 1

            predicate = _typed_predicate(extracted, self.ontology)
            if predicate is None:
                counts.untyped_relations += 1
                continue
            written = self.typed_store.upsert_typed_edge(
                TypedRelationRecord(
                    source_entity_id=source[0],
                    target_entity_id=target[0],
                    source_name=source[1],
                    target_name=target[1],
                    predicate=predicate,
                    raw_predicate=extracted.raw_predicate,
                    validation_status=extracted.validation_status,
                    source_chunk_ids=[chunk_id],
                )
            )
            if written:
                counts.typed_edges += 1
            else:
                counts.skipped_typed_edges += 1
        return counts

    def _result(
        self,
        document_id: str,
        counts: _OverlayCounts,
        *,
        chunks_indexed: int,
        base_document_reused: bool = False,
    ) -> OntologyOverlayIndexingResult:
        return OntologyOverlayIndexingResult(
            document_id=document_id,
            chunks_indexed=chunks_indexed,
            entities_upserted=counts.entities,
            relations_upserted=counts.relations,
            ontology_name=self.ontology.name,
            ontology_version=self.ontology.version,
            base_document_reused=base_document_reused,
            chunks_annotated=counts.chunks_annotated,
            overlay_entity_candidates=counts.entity_candidates,
            overlay_relation_candidates=counts.relation_candidates,
            overlay_entities_matched=counts.entities_matched,
            overlay_relations_matched=counts.relations_matched,
            overlay_entities_specific=counts.entities_specific,
            typed_entities=counts.typed_entities,
            typed_edges=counts.typed_edges,
            assertions_upserted=counts.assertions,
            fallback_entities=counts.fallback_entities,
            fallback_relations=counts.fallback_relations,
            untyped_relations=counts.untyped_relations,
            domain_range_violations=counts.domain_range_violations,
            unverified_assertions=counts.unverified_assertions,
            skipped_overlay_entities=counts.skipped_entities,
            skipped_overlay_relations=counts.skipped_relations,
            skipped_typed_edges=counts.skipped_typed_edges,
        )


@dataclass
class OntologyOverlayIndexer:
    storage: LightRagStorage
    graph_creator: GraphCreator
    overlay_annotator: OntologyOverlayAnnotator
    embedder: EmbeddingService
    chunker: LightRagChunker
    description_accumulator: DescriptionAccumulator
    typed_store: TypedGraphStore
    metadata_store: OntologyIndexMetadataStore
    state_store: OntologyOverlayStateStore
    ontology: HardcodedOntology
    document_processor: OntologyOverlayDocumentProcessor = field(init=False)

    def __post_init__(self) -> None:
        ensure_typed_schema = getattr(self.typed_store, "ensure_schema", None)
        if callable(ensure_typed_schema):
            ensure_typed_schema()
        self.metadata_store.ensure_schema(self.ontology)
        self.document_processor = OntologyOverlayDocumentProcessor(
            storage=self.storage,
            graph_creator=self.graph_creator,
            embedder=self.embedder,
            chunker=self.chunker,
            description_accumulator=self.description_accumulator,
            overlay_annotator=self.overlay_annotator,
            typed_store=self.typed_store,
            metadata_store=self.metadata_store,
            ontology=self.ontology,
        )

    def index_document(
        self,
        name: str,
        text: str,
        document_id: str | None = None,
        url: str | None = None,
    ) -> OntologyOverlayIndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        content_hash = sha256(text)
        resolved_id = document_id or stable_id(
            "lr-doc", name.strip(), content_hash
        )
        with collect_token_usage() as token_usage, token_usage_scope(
            "ontologyOverlay", document=name.strip(), document_id=resolved_id
        ):
            result = self._index_or_annotate_existing(
                name.strip(), text, content_hash, resolved_id, url
            )
        return result.model_copy(
            update={
                "token_usage": token_usage,
                "token_totals": summarize_token_usage(token_usage),
            }
        )

    def _index_or_annotate_existing(
        self,
        name: str,
        text: str,
        content_hash: str,
        document_id: str,
        url: str | None,
    ) -> OntologyOverlayIndexingResult:
        overlay_key = _overlay_key(self.ontology)
        with keyed_lock(f"document:{document_id}"):
            if self.state_store.is_complete(document_id, overlay_key):
                return OntologyOverlayIndexingResult(
                    document_id=document_id,
                    ontology_name=self.ontology.name,
                    ontology_version=self.ontology.version,
                    skipped=True,
                )
            if self.storage.has_document(document_id):
                result = self._annotate_existing_document(document_id)
            else:
                result = self.document_processor.index_new_document(
                    name,
                    text,
                    content_hash,
                    document_id,
                    url=url,
                )
                if not isinstance(result, OntologyOverlayIndexingResult):
                    raise TypeError(
                        "Overlay document processor returned invalid result"
                    )
            self.state_store.mark_complete(document_id, overlay_key)
            invalidate_typed_graph_reader()
            return result

    def _annotate_existing_document(
        self, document_id: str
    ) -> OntologyOverlayIndexingResult:
        status = self.storage.get_document_status(document_id)
        if status is None:
            raise KeyError(f"Unknown LightRAG document: {document_id}")
        chunks = sorted(
            self.storage.get_chunks(status.chunk_ids),
            key=lambda chunk: chunk.position,
        )
        if len(chunks) != len(status.chunk_ids):
            raise RuntimeError(
                f"Cannot annotate incomplete LightRAG document: {document_id}"
            )
        return self.document_processor.annotate_existing_document(
            document_id, chunks
        )


def _assertion(
    relation: OntologyExtractedRelation,
    source: tuple[str, str],
    target: tuple[str, str],
    relation_id: str,
    chunk_id: str,
    ontology: HardcodedOntology,
) -> OntologyAssertion:
    assertion_id = stable_id(
        "io-assert",
        ontology.version,
        source[0],
        relation.predicate,
        target[0],
    )
    return OntologyAssertion(
        assertion_id=assertion_id,
        relation_id=relation_id,
        source_entity_id=source[0],
        target_entity_id=target[0],
        source_name=source[1],
        target_name=target[1],
        predicate=relation.predicate,
        proposed_predicate=relation.proposed_predicate,
        raw_predicate=relation.raw_predicate,
        description=relation.description,
        evidence=relation.evidence,
        validation_status=relation.validation_status,
        evidence_status=relation.evidence_status,
        source_chunk_id=chunk_id,
        ontology_version=ontology.version,
        description_fragments=[relation.description],
        evidence_quotes=[relation.evidence] if relation.evidence else [],
        source_chunk_ids=[chunk_id],
    )


def _most_specific_type(
    ontology_types: list[str], ontology: HardcodedOntology
) -> str:
    candidates = [
        type_key for type_key in ontology_types if type_key in ontology.classes
    ]
    if not candidates:
        return ontology.class_fallback
    return max(candidates, key=lambda value: len(ontology.lineage(value)))


def _typed_predicate(
    relation: OntologyExtractedRelation, ontology: HardcodedOntology
) -> str | None:
    candidate = (
        relation.proposed_predicate
        if relation.validation_status == "domain_range_violation"
        else relation.predicate
    )
    if candidate == ontology.relation_fallback:
        return None
    return candidate if candidate in ontology.relations else None


def _overlay_key(ontology: HardcodedOntology) -> str:
    return f"{ontology.version}:overlay-v{ONTOLOGY_OVERLAY_INDEX_VERSION}"


def build_ontology_overlay_indexer(
    metadata_store: OntologyIndexMetadataStore,
    *,
    graph_creator: GraphCreator,
    ontology: HardcodedOntology,
    chunker: LightRagChunker | None = None,
) -> OntologyOverlayIndexer:
    """Verdrahtet den Overlay-Indexer; `ontology` ist die einzige Stelle, an der das Schema gewaehlt wird.

    Annotator, Dokumentprozessor, Metadaten-Store (`ensure_schema`) und der
    Overlay-Marker leiten sich daraus ab; der Typed-Store ist
    ontologieunabhaengig."""
    storage = get_light_rag_storage()
    chat_client = create_light_rag_chat_client()
    return OntologyOverlayIndexer(
        storage=storage,
        graph_creator=graph_creator,
        overlay_annotator=PromptOntologyOverlayAnnotator(
            chat_client,
            ontology,
            max_repair_attempts=1,
            max_output_tokens=8_192,
        ),
        embedder=getRemoteEmbedder(),
        chunker=chunker
        or LightRagChunker(
            chunk_size=int(os.getenv("LIGHTRAG_CHUNK_SIZE", "1000")),
            overlap=int(os.getenv("LIGHTRAG_CHUNK_OVERLAP", "100")),
        ),
        description_accumulator=DescriptionAccumulator(
            summarizer=PromptDescriptionSummarizer(
                chat_client,
                max_tokens=int(os.getenv("LIGHTRAG_SUMMARY_OUTPUT_TOKENS", "800")),
            ),
            force_summary_after=int(os.getenv("LIGHTRAG_FORCE_SUMMARY_AFTER", "8")),
            summary_max_tokens=int(os.getenv("LIGHTRAG_SUMMARY_MAX_TOKENS", "1200")),
            summary_context_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_CONTEXT_TOKENS", "12000")
            ),
        ),
        typed_store=get_typed_graph_store(),
        metadata_store=metadata_store,
        state_store=get_ontology_overlay_state_store(),
        ontology=ontology,
    )


def _default_overlay_graph_creator() -> GraphCreator:
    return TwoStepPromptGraphCreator(
        create_light_rag_chat_client(),
        max_gleaning=1,
        use_chain_of_thought=False,
    )


def ontology_overlay_indexer_dependency(
    ontology: HardcodedOntology,
    metadata_store: Callable[[], OntologyIndexMetadataStore] = get_ontology_index_metadata_store,
) -> Callable[[], OntologyOverlayIndexer]:
    """FastAPI-Dependency fuer den Overlay-Indexer mit genau dieser Ontologie.

    Alle Overlay-Endpunkte nutzen dieselbe Verdrahtung und unterscheiden sich
    nur im Schema und darin, ob der Metadaten-Store eine T-Box schreibt."""

    def dependency() -> OntologyOverlayIndexer:
        return build_ontology_overlay_indexer(
            metadata_store(),
            graph_creator=_default_overlay_graph_creator(),
            ontology=ontology,
        )

    return dependency


def get_ontology_overlay_indexer_no_tbox() -> OntologyOverlayIndexer:
    return build_ontology_overlay_indexer(
        get_ontology_index_metadata_store_no_tbox(),
        graph_creator=_default_overlay_graph_creator(),
        ontology=HEAVY_REFINED_ONTOLOGY,
    )


def get_ontology_overlay_indexer_edge_only() -> OntologyOverlayIndexer:
    return build_ontology_overlay_indexer(
        get_ontology_index_metadata_store_edge_only(),
        graph_creator=_default_overlay_graph_creator(),
        ontology=HEAVY_REFINED_ONTOLOGY,
    )
