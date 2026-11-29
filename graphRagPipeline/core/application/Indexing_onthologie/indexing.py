from __future__ import annotations

import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field

from lightRag.LightRagDocumentProcessor import (
    LightRagDocumentProcessor,
    keyed_lock,
    make_relation_id,
    sha256,
    stable_id,
)
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import ExtractedEntity, ExtractedRelation, canonical_name
from lightRag.indexing import LightRagIndexer
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagChunk, LightRagDocument, LightRagEntity
from lightRag.storage import get_light_rag_storage
from lightRag.summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from llm import token_usage_scope
from utils.embedding import getRemoteEmbedder

from .extraction import OntologyGraphCreator
from .models import (
    OntologyAssertion,
    OntologyEntityMetadata,
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
    OntologyIndexingResult,
)
from .ontology import HardcodedOntology, unique_phrases
from .ontology_refined import HEAVY_REFINED_ONTOLOGY
from .storage import (
    OntologyIndexMetadataStore,
    get_ontology_index_metadata_store,
)

logger = logging.getLogger(__name__)


_ACTIVE_ENTITY_TYPES: ContextVar[dict[str, tuple[str, ...]]] = ContextVar(
    "indexing_ontology_active_entity_types",
    default={},
)


@dataclass
class _OntologyCounts:
    entities: int = 0
    relations: int = 0
    assertions: int = 0
    fallback_entities: int = 0
    fallback_relations: int = 0
    domain_range_violations: int = 0
    unverified_assertions: int = 0
    skipped_assertions: int = 0
    collapsed_relations: int = 0

    def add(self, other: "_OntologyCounts") -> None:
        self.entities += other.entities
        self.relations += other.relations
        self.assertions += other.assertions
        self.fallback_entities += other.fallback_entities
        self.fallback_relations += other.fallback_relations
        self.domain_range_violations += other.domain_range_violations
        self.unverified_assertions += other.unverified_assertions
        self.skipped_assertions += other.skipped_assertions
        self.collapsed_relations += other.collapsed_relations


@dataclass
class OntologyDocumentProcessor(LightRagDocumentProcessor):
    metadata_store: OntologyIndexMetadataStore
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    require_grounded_evidence: bool = field(
        default_factory=lambda: _flag(
            "INDEXING_ONTOLOGY_REQUIRE_GROUNDED_EVIDENCE", False
        )
    )

    def process_document(
        self, document: LightRagDocument, text: str
    ) -> OntologyIndexingResult:
        chunks = self._split_embed_and_store_chunks(document, text)
        counts = _OntologyCounts()
        for chunk in chunks:
            counts.add(self._index_ontology_chunk(chunk))
        self.storage.mark_document_complete(document)
        return OntologyIndexingResult(
            document_id=document.id,
            chunks_indexed=len(chunks),
            entities_upserted=counts.entities,
            relations_upserted=counts.relations,
            assertions_upserted=counts.assertions,
            fallback_entities=counts.fallback_entities,
            fallback_relations=counts.fallback_relations,
            domain_range_violations=counts.domain_range_violations,
            unverified_assertions=counts.unverified_assertions,
            skipped_assertions=counts.skipped_assertions,
            collapsed_relations=counts.collapsed_relations,
        )

    def _index_ontology_chunk(self, chunk: LightRagChunk) -> _OntologyCounts:
        graph = self.graph_creator.create(chunk.text, chunk.document_name)
        if not isinstance(graph, OntologyExtractedGraph):
            raise TypeError("Ontology graph creator returned an incompatible graph")
        graph, collapsed = align_with_persisted_entities(
            graph, self.metadata_store
        )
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
            if not self.require_grounded_evidence
            or item.evidence_status == "grounded"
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
        counts = self._persist_metadata(graph, chunk.id)
        counts.entities = entity_count + endpoint_count
        counts.relations = relation_count
        counts.collapsed_relations = collapsed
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

    def _persist_metadata(
        self, graph: OntologyExtractedGraph, chunk_id: str
    ) -> _OntologyCounts:
        counts = _OntologyCounts()
        for extracted in graph.entities:
            entity = self.storage.find_entity_by_name(extracted.name)
            if entity is None:
                raise RuntimeError(
                    f"Indexed ontology entity is missing: {extracted.name}"
                )
            primary_type = _most_specific_type(
                extracted.ontology_types,
                self.ontology,
            )
            if primary_type == self.ontology.class_fallback:
                counts.fallback_entities += 1
            self.metadata_store.upsert_entity(
                OntologyEntityMetadata(
                    entity_id=entity.id,
                    canonical_name=entity.name,
                    primary_type=primary_type,
                    ontology_types=(
                        extracted.ontology_types
                        or self.ontology.lineage(self.ontology.class_fallback)
                    ),
                    raw_types=extracted.raw_types,
                    aliases=extracted.aliases,
                    source_chunk_ids=[chunk_id],
                    ontology_version=self.ontology.version,
                )
            )
        for extracted in graph.relationships:
            if not self._persist_assertion(extracted, chunk_id):
                counts.skipped_assertions += 1
                continue
            counts.assertions += 1
            if extracted.validation_status == "fallback":
                counts.fallback_relations += 1
            elif extracted.validation_status == "domain_range_violation":
                counts.domain_range_violations += 1
            if extracted.evidence_status == "unverified":
                counts.unverified_assertions += 1
        return counts

    def _persist_assertion(
        self, extracted: OntologyExtractedRelation, chunk_id: str
    ) -> bool:
        """Gibt zurueck, ob die Aussage gespeichert wurde.

        Ein fehlender Endpunkt oder eine fehlende Kante ist ein datenabhaengiger
        Zustand, kein Programmierfehler. Frueher hat er als Ausnahme das gesamte
        Dokument scheitern lassen - bei einem Seeder, der nach 50 Fehlern in
        Folge abbricht, reichten dafuer wenige solcher Dokumente."""
        source = self.storage.find_entity_by_name(extracted.source)
        target = self.storage.find_entity_by_name(extracted.target)
        if source is None or target is None or source.id == target.id:
            return False
        relation_id = make_relation_id(source.id, target.id)
        assertion_id = stable_id(
            "io-assert",
            self.ontology.version,
            source.id,
            extracted.predicate,
            target.id,
        )
        try:
            self.metadata_store.upsert_assertion(
                OntologyAssertion(
                    assertion_id=assertion_id,
                    relation_id=relation_id,
                    source_entity_id=source.id,
                    target_entity_id=target.id,
                    source_name=source.name,
                    target_name=target.name,
                    predicate=extracted.predicate,
                    proposed_predicate=extracted.proposed_predicate,
                    raw_predicate=extracted.raw_predicate,
                    description=extracted.description,
                    evidence=extracted.evidence,
                    validation_status=extracted.validation_status,
                    evidence_status=extracted.evidence_status,
                    source_chunk_id=chunk_id,
                    ontology_version=self.ontology.version,
                    description_fragments=[extracted.description],
                    evidence_quotes=(
                        [extracted.evidence] if extracted.evidence else []
                    ),
                    source_chunk_ids=[chunk_id],
                )
            )
        except KeyError:
            # Wie beim fehlenden Endpunkt oben: ein vom Storage nicht
            # aufloesbares Praedikat (z.B. nicht im Ontologie-Schema
            # registriert) ist ein datenabhaengiger Zustand, kein
            # Programmierfehler, und darf nicht das ganze Dokument
            # scheitern lassen.
            logger.warning(
                "Ontology-Assertion uebersprungen, Praedikat/Endpunkt "
                "unbekannt: assertion_id=%s predicate=%s",
                assertion_id,
                extracted.predicate,
                exc_info=True,
            )
            return False
        return True


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() not in {"0", "false", "no", "off", ""}


@dataclass
class OntologyIndexer(LightRagIndexer):
    metadata_store: OntologyIndexMetadataStore = field(
        default_factory=get_ontology_index_metadata_store
    )
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY

    def __post_init__(self) -> None:
        self.metadata_store.ensure_schema(self.ontology)
        self.document_processor = OntologyDocumentProcessor(
            storage=self.storage,
            graph_creator=self.graph_creator,
            embedder=self.embedder,
            chunker=self.chunker,
            description_accumulator=self.description_accumulator,
            metadata_store=self.metadata_store,
            ontology=self.ontology,
        )

    def index_document(
        self, name: str, text: str, document_id: str | None = None
    ) -> OntologyIndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        content_hash = sha256(text)
        resolved_id = document_id or stable_id(
            "io-doc",
            self.ontology.version,
            name.strip(),
            content_hash,
        )
        with token_usage_scope(
            "indexingOntology", document=name.strip(), document_id=resolved_id
        ), keyed_lock(f"document:{resolved_id}"):
            if self.storage.has_document(resolved_id):
                return OntologyIndexingResult(
                    document_id=resolved_id,
                    skipped=True,
                )
            result = self.document_processor.index_new_document(
                name.strip(), text, content_hash, resolved_id
            )
            if not isinstance(result, OntologyIndexingResult):
                raise TypeError("Ontology document processor returned invalid result")
            return result


def align_with_persisted_entities(
    graph: OntologyExtractedGraph,
    metadata_store: OntologyIndexMetadataStore,
) -> tuple[OntologyExtractedGraph, int]:
    """Loest Zweitnennungen auf den kanonischen Namen auf.

    Gibt zusaetzlich zurueck, wie viele Relationen dabei zu Selbstkanten
    zusammengefallen sind. `normalize_and_validate_graph` prueft Quelle gegen
    Ziel *vor* dieser Aufloesung; kollabieren zwei verschiedene Namen hier auf
    denselben Knoten, legt der Basis-Prozessor keine Kante an, das Metadaten-
    Persistieren hat sie aber trotzdem erwartet - genau daher kam der
    `Unknown LightRAG relation`-KeyError."""
    name_map: dict[str, str] = {}
    entities: dict[str, OntologyExtractedEntity] = {}
    for extracted in graph.entities:
        existing = next(
            (
                metadata
                for candidate in [extracted.name, *extracted.aliases]
                if (metadata := metadata_store.find_entity_by_name(candidate))
                is not None
            ),
            None,
        )
        canonical = existing.canonical_name if existing else extracted.name
        for candidate in [extracted.name, *extracted.aliases]:
            name_map[canonical_name(candidate)] = canonical
        key = canonical_name(canonical)
        previous = entities.get(key)
        entities[key] = OntologyExtractedEntity(
            name=canonical,
            description=_merge_text(
                previous.description if previous else "", extracted.description
            ),
            ontology_types=unique_phrases(
                [
                    *extracted.ontology_types,
                    *(previous.ontology_types if previous else []),
                    *(existing.ontology_types if existing else []),
                ]
            ),
            raw_types=unique_phrases(
                [*(previous.raw_types if previous else []), *extracted.raw_types]
            ),
            aliases=unique_phrases(
                [
                    *(previous.aliases if previous else []),
                    *(existing.aliases if existing else []),
                    *extracted.aliases,
                    *([extracted.name] if canonical != extracted.name else []),
                ]
            ),
            evidence=_merge_text(
                previous.evidence if previous else "", extracted.evidence
            ),
        )
    relationships: list[OntologyExtractedRelation] = []
    collapsed = 0
    for item in graph.relationships:
        source = name_map.get(canonical_name(item.source), item.source)
        target = name_map.get(canonical_name(item.target), item.target)
        if canonical_name(source) == canonical_name(target):
            collapsed += 1
            continue
        relationships.append(
            item.model_copy(update={"source": source, "target": target})
        )
    return (
        OntologyExtractedGraph(
            entities=list(entities.values()),
            relationships=relationships,
        ),
        collapsed,
    )


def _merge_text(left: str, right: str) -> str:
    return "\n".join(unique_phrases([left, right]))


def _most_specific_type(
    ontology_types: list[str],
    ontology: HardcodedOntology,
) -> str:
    candidates = [
        type_key for type_key in ontology_types if type_key in ontology.classes
    ]
    if not candidates:
        return ontology.class_fallback
    return max(candidates, key=lambda type_key: len(ontology.lineage(type_key)))


def get_indexing_ontology_indexer() -> OntologyIndexer:
    storage = get_light_rag_storage()
    metadata_store = get_ontology_index_metadata_store()
    chat_client = create_light_rag_chat_client()
    return OntologyIndexer(
        storage=storage,
        graph_creator=OntologyGraphCreator(chat_client),
        embedder=getRemoteEmbedder(),
        chunker=LightRagChunker(
            chunk_size=int(os.getenv("LIGHTRAG_CHUNK_SIZE", "1000")),
            overlap=int(os.getenv("LIGHTRAG_CHUNK_OVERLAP", "100")),
        ),
        description_accumulator=DescriptionAccumulator(
            summarizer=PromptDescriptionSummarizer(
                chat_client,
                max_tokens=int(
                    os.getenv("LIGHTRAG_SUMMARY_OUTPUT_TOKENS", "800")
                ),
            ),
            force_summary_after=int(
                os.getenv("LIGHTRAG_FORCE_SUMMARY_AFTER", "8")
            ),
            summary_max_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_MAX_TOKENS", "1200")
            ),
            summary_context_tokens=int(
                os.getenv("LIGHTRAG_SUMMARY_CONTEXT_TOKENS", "12000")
            ),
        ),
        metadata_store=metadata_store,
        ontology=HEAVY_REFINED_ONTOLOGY,
    )
