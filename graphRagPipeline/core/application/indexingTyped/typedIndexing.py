from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import ClassVar

from Indexing_onthologie.extraction import OntologyGraphCreator
from Indexing_onthologie.models import (
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HardcodedOntology, unique_phrases
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from lightRag.LightRagDocumentProcessor import (
    LightRagDocumentProcessor,
    keyed_lock,
    make_entity_id,
    sha256,
    stable_id,
)
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import ExtractedEntity, ExtractedRelation, canonical_name
from lightRag.indexing import LightRagIndexer
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)
from llm import collect_token_usage, summarize_token_usage, token_usage_scope
from lightRag.storage import get_light_rag_storage
from lightRag.summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from utils.embedding import getRemoteEmbedder

from .graph_reader import invalidate_typed_graph_reader
from .models import TypedEntityRecord, TypedIndexingResult, TypedRelationRecord
from .storage import TypedGraphStore, get_typed_graph_store

_ACTIVE_ENTITY_TYPES: ContextVar[dict[str, tuple[str, ...]]] = ContextVar(
    "indexing_typed_active_entity_types",
    default={},
)


@dataclass
class _TypedCounts:
    entities: int = 0
    relations: int = 0
    typed_entities: int = 0
    typed_edges: int = 0
    untyped_relations: int = 0
    domain_range_violations: int = 0
    fallback_entities: int = 0
    skipped_edges: int = 0

    def add(self, other: "_TypedCounts") -> None:
        for name in vars(self):
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class TypedDocumentProcessor(LightRagDocumentProcessor):
    """Schreibt den nativen LightRAG-Graphen und darauf eine Typebene.

    Die Extraktion ist die der ontologiegefuehrten Indexierung, unveraendert.
    Damit unterscheiden sich beide Indizes ausschliesslich in der
    Repraesentation und nicht zusaetzlich im Extraktionsergebnis.

    Der native Pfad laeuft ohne Filter: jede extrahierte Relation erhaelt ihre
    RELATED-Kante wie in der Basis. Die Typebene kommt additiv daneben, damit
    ein gepaarter An/Aus-Vergleich auf demselben Index moeglich bleibt."""

    typed_store: TypedGraphStore = field(default_factory=get_typed_graph_store)
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    def process_document(
        self, document: LightRagDocument, text: str
    ) -> TypedIndexingResult:
        chunks = self._split_embed_and_store_chunks(document, text)
        counts = _TypedCounts()
        for chunk in chunks:
            counts.add(self._index_typed_chunk(chunk))
        self.storage.mark_document_complete(document)
        return TypedIndexingResult(
            document_id=document.id,
            chunks_indexed=len(chunks),
            entities_upserted=counts.entities,
            relations_upserted=counts.relations,
            typed_entities=counts.typed_entities,
            typed_edges=counts.typed_edges,
            untyped_relations=counts.untyped_relations,
            domain_range_violations=counts.domain_range_violations,
            fallback_entities=counts.fallback_entities,
            skipped_edges=counts.skipped_edges,
        )

    def _index_typed_chunk(self, chunk: LightRagChunk) -> _TypedCounts:
        graph = self.graph_creator.create(chunk.text, chunk.document_name)
        if not isinstance(graph, OntologyExtractedGraph):
            raise TypeError("Typed graph creator returned an incompatible graph")
        base_entities = [
            ExtractedEntity(name=item.name, description=item.description)
            for item in graph.entities
        ]
        base_relations = [
            ExtractedRelation(
                source=item.source,
                target=item.target,
                description=item.description,
                keywords=item.keywords,
            )
            for item in graph.relationships
        ]
        entities_by_name = {
            canonical_name(item.name): item for item in base_entities
        }
        type_token = _ACTIVE_ENTITY_TYPES.set(
            {
                canonical_name(item.name): tuple(item.ontology_types)
                for item in graph.entities
            }
        )
        try:
            entity_count = self._index_entities(base_entities, chunk.id)
            endpoint_count, relation_count = self._index_relations(
                base_relations,
                chunk.id,
                entities_by_name,
            )
        finally:
            _ACTIVE_ENTITY_TYPES.reset(type_token)
        counts = self._persist_typed_layer(graph, chunk.id)
        counts.entities = entity_count + endpoint_count
        counts.relations = relation_count
        return counts

    def _entity_vector_text(self, entity: LightRagEntity) -> str:
        types = _ACTIVE_ENTITY_TYPES.get().get(canonical_name(entity.name), ())
        labels = [
            self.ontology.classes[type_key].label
            for type_key in types
            if type_key in self.ontology.classes
            and type_key != self.ontology.class_fallback
        ]
        if not labels:
            return super()._entity_vector_text(entity)
        return "\n".join(
            [
                entity.name,
                f"Ontology types: {', '.join(unique_phrases(labels))}",
                entity.description,
            ]
        )

    def _triple_vector_text(self, relation: LightRagRelation) -> str:
        """Endpunkttypen ins Tripel-Embedding, Format sonst unveraendert.

        HippoRAG 2 sucht `tripleEmbedding`, nicht Entitaetsvektoren; der
        kontrollierte Praedikatname steht dort schon als erstes Keyword. Was
        fehlt, sind die Endpunkttypen - und die kosten nur hier nichts, weil
        der Index ohnehin neu gebaut wird."""
        return super()._triple_vector_text(self._typed_endpoints(relation))

    def _relation_vector_text(self, relation: LightRagRelation) -> str:
        return super()._relation_vector_text(self._typed_endpoints(relation))

    def _typed_endpoints(self, relation: LightRagRelation) -> LightRagRelation:
        """Haengt je Endpunkt die spezifischste Klasse an den Namen."""
        return relation.model_copy(
            update={
                "source_name": _annotated(
                    relation.source_name, self.ontology
                ),
                "target_name": _annotated(
                    relation.target_name, self.ontology
                ),
            }
        )

    def _persist_typed_layer(
        self, graph: OntologyExtractedGraph, chunk_id: str
    ) -> _TypedCounts:
        counts = _TypedCounts()
        for extracted in graph.entities:
            primary_type = _most_specific_type(
                extracted.ontology_types, self.ontology
            )
            if primary_type == self.ontology.class_fallback:
                counts.fallback_entities += 1
            lineage = unique_phrases(
                [
                    value
                    for type_key in (
                        extracted.ontology_types or [self.ontology.class_fallback]
                    )
                    for value in self.ontology.lineage(type_key)
                ]
            )
            applied = self.typed_store.apply_entity_types(
                TypedEntityRecord(
                    entity_id=make_entity_id(extracted.name),
                    name=extracted.name,
                    primary_type=primary_type,
                    lineage_types=lineage,
                    raw_types=extracted.raw_types,
                    source_chunk_ids=[chunk_id],
                )
            )
            if applied:
                counts.typed_entities += 1
        for extracted in graph.relationships:
            predicate = self._typed_predicate(extracted)
            if predicate is None:
                counts.untyped_relations += 1
                continue
            if extracted.validation_status == "domain_range_violation":
                counts.domain_range_violations += 1
            source_id = make_entity_id(extracted.source)
            target_id = make_entity_id(extracted.target)
            if source_id == target_id:
                counts.skipped_edges += 1
                continue
            written = self.typed_store.upsert_typed_edge(
                TypedRelationRecord(
                    source_entity_id=source_id,
                    target_entity_id=target_id,
                    source_name=extracted.source,
                    target_name=extracted.target,
                    predicate=predicate,
                    raw_predicate=extracted.raw_predicate,
                    validation_status=extracted.validation_status,
                    source_chunk_ids=[chunk_id],
                )
            )
            if written:
                counts.typed_edges += 1
            else:
                counts.skipped_edges += 1
        return counts

    def _typed_predicate(
        self, extracted: OntologyExtractedRelation
    ) -> str | None:
        """Waehlt das Praedikat, unter dem die Kante geschrieben wird.

        Eine Domain/Range-Verletzung wird nicht verworfen, sondern unter ihrem
        vorgeschlagenen Praedikat gefuehrt und am Status kenntlich gemacht; so
        bleibt sie im Retrieval per Property ablatierbar. Was auf den Fallback
        faellt, bekommt keine eigene Kante - dafuer gibt es RELATED."""
        if extracted.validation_status == "domain_range_violation":
            candidate = extracted.proposed_predicate
        else:
            candidate = extracted.predicate
        if candidate == self.ontology.relation_fallback:
            return None
        return candidate if candidate in self.ontology.relations else None


@dataclass
class TypedIndexer(LightRagIndexer):
    typed_store: TypedGraphStore = field(default_factory=get_typed_graph_store)
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    # Trennt die Zeilen der beiden typisierten Varianten im Tokenprotokoll.
    token_usage_scope_name: ClassVar[str] = "indexingTyped"

    def __post_init__(self) -> None:
        ensure_schema = getattr(self.typed_store, "ensure_schema", None)
        if callable(ensure_schema):
            ensure_schema()
        self.document_processor = TypedDocumentProcessor(
            storage=self.storage,
            graph_creator=self.graph_creator,
            embedder=self.embedder,
            chunker=self.chunker,
            description_accumulator=self.description_accumulator,
            typed_store=self.typed_store,
            ontology=self.ontology,
        )

    def index_document(
        self, name: str, text: str, document_id: str | None = None
    ) -> TypedIndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        content_hash = sha256(text)
        resolved_id = document_id or stable_id(
            "it-doc",
            self.ontology.version,
            name.strip(),
            content_hash,
        )
        # Der Block umschliesst jeden LLM-Aufruf dieses Dokuments - Extraktion,
        # Nachlese und die Zusammenfassungen tief im geteilten Prozessor.
        with collect_token_usage() as token_usage, token_usage_scope(
            self.token_usage_scope_name,
            document=name.strip(),
            document_id=resolved_id,
        ):
            result = self._index_typed_document(
                name, text, content_hash, resolved_id
            )
        return result.model_copy(
            update={
                "token_usage": token_usage,
                "token_totals": summarize_token_usage(token_usage),
            }
        )

    def _index_typed_document(
        self, name: str, text: str, content_hash: str, resolved_id: str
    ) -> TypedIndexingResult:
        with keyed_lock(f"document:{resolved_id}"):
            if self.storage.has_document(resolved_id):
                return TypedIndexingResult(document_id=resolved_id, skipped=True)
            result = self.document_processor.index_new_document(
                name.strip(), text, content_hash, resolved_id
            )
            if not isinstance(result, TypedIndexingResult):
                raise TypeError("Typed document processor returned invalid result")
            invalidate_typed_graph_reader()
            return result


def _annotated(name: str, ontology: HardcodedOntology) -> str:
    """`Freddie Mercury [Singer]` - ohne aufgeloesten Typ der blanke Name."""
    types = _ACTIVE_ENTITY_TYPES.get().get(canonical_name(name), ())
    primary = _most_specific_type(list(types), ontology)
    if primary == ontology.class_fallback:
        return name
    return f"{name} [{ontology.classes[primary].label}]"


def _most_specific_type(
    ontology_types: list[str], ontology: HardcodedOntology
) -> str:
    candidates = [
        type_key for type_key in ontology_types if type_key in ontology.classes
    ]
    if not candidates:
        return ontology.class_fallback
    return max(candidates, key=lambda type_key: len(ontology.lineage(type_key)))


def get_indexing_typed_indexer() -> TypedIndexer:
    storage = get_light_rag_storage()
    chat_client = create_light_rag_chat_client()
    ontology = HEAVY_REFINED_ONTOLOGY
    return TypedIndexer(
        storage=storage,
        graph_creator=OntologyGraphCreator(chat_client, ontology),
        embedder=getRemoteEmbedder(),
        chunker=LightRagChunker(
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
        ontology=ontology,
    )
