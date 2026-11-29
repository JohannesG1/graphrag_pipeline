from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import ClassVar

from Indexing_onthologie.models import (
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from indexingTyped.storage import TypedGraphStore, get_typed_graph_store
from indexingTyped.twoStepTypedIndexing import TwoStepOntologyGraphCreator
from indexingTyped.typedIndexing import _ACTIVE_ENTITY_TYPES, TypedDocumentProcessor
from lightRag.LightRagDocumentProcessor import (
    keyed_lock,
    make_entity_id,
    sha256,
    stable_id,
)
from lightRag.chunking import LightRagChunker
from lightRag.graph_creation import ExtractedEntity, canonical_name
from lightRag.indexing import LightRagIndexer
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagChunk, LightRagDocument
from lightRag.storage import get_light_rag_storage
from lightRag.summarization import DescriptionAccumulator, PromptDescriptionSummarizer
from llm import (
    collect_token_usage,
    summarize_token_usage,
    token_usage_label,
    token_usage_scope,
)
from utils.embedding import getRemoteEmbedder

from .models import SchemaFilterCounts, StrictTypedIndexingResult, StrictTypedRelation
from .schema_filter import enforce_schema
from .storage import StrictTypedGraphStore, edge_types, get_strict_typed_graph_store


@dataclass(frozen=True)
class _TypedCandidate:
    relation_id: str
    predicate: str
    source_id: str
    target_id: str
    source_name: str
    target_name: str
    description: str
    keywords: list[str]
    raw_predicate: str
    evidence: str
    chunk_id: str


@dataclass(frozen=True)
class _TypedPlan:
    existing_state: str | None
    relation: StrictTypedRelation


@dataclass
class _StrictCounts:
    entities: int = 0
    typed_edges: int = 0
    typed_entities: int = 0
    skipped_edges: int = 0
    dropped: SchemaFilterCounts = field(default_factory=SchemaFilterCounts)

    def add(self, other: "_StrictCounts") -> None:
        self.entities += other.entities
        self.typed_edges += other.typed_edges
        self.typed_entities += other.typed_entities
        self.skipped_edges += other.skipped_edges
        self.dropped.add(other.dropped)


@dataclass
class StrictTypedDocumentProcessor(TypedDocumentProcessor):
    """Zweistufige Extraktion, harter Schemafilter, nur typisierte Kanten.

    Chunks und Entitaetsknoten entstehen wie in LightRAG, die Entitaeten
    tragen zusaetzlich ihre Klassenlinie als Labels. Jede verbliebene Relation
    wird genau einmal geschrieben, als Kante ihres Praedikattyps mit
    Beschreibung, Keywords und beiden Vektoren. Es entstehen weder RELATED-
    Kanten noch Assertion-Knoten.

    Die Vektortexte (Typen im Entitaetsvektor, annotierte Endpunkte im Tripel)
    stammen unveraendert aus `TypedDocumentProcessor`."""

    strict_store: StrictTypedGraphStore = field(
        default_factory=get_strict_typed_graph_store
    )

    def process_document(
        self, document: LightRagDocument, text: str
    ) -> StrictTypedIndexingResult:
        chunks = self._split_embed_and_store_chunks(document, text)
        counts = _StrictCounts()
        for chunk in chunks:
            counts.add(self._index_strict_chunk(chunk))
        self.storage.mark_document_complete(document)
        return StrictTypedIndexingResult(
            document_id=document.id,
            chunks_indexed=len(chunks),
            entities_upserted=counts.entities,
            relations_upserted=counts.typed_edges,
            typed_entities=counts.typed_entities,
            skipped_edges=counts.skipped_edges,
            dropped=counts.dropped,
        )

    def _index_strict_chunk(self, chunk: LightRagChunk) -> _StrictCounts:
        extracted = self.graph_creator.create(chunk.text, chunk.document_name)
        if not isinstance(extracted, OntologyExtractedGraph):
            raise TypeError("Strict typed graph creator returned an incompatible graph")
        graph, dropped = enforce_schema(extracted, self.ontology)
        counts = _StrictCounts(dropped=dropped)
        if not graph.entities:
            return counts
        type_token = _ACTIVE_ENTITY_TYPES.set(
            {
                canonical_name(item.name): tuple(item.ontology_types)
                for item in graph.entities
            }
        )
        try:
            counts.entities = self._index_entities(
                [
                    ExtractedEntity(name=item.name, description=item.description)
                    for item in graph.entities
                ],
                chunk.id,
            )
            counts.typed_edges, counts.skipped_edges = self._index_typed_relations(
                graph.relationships, chunk.id
            )
        finally:
            _ACTIVE_ENTITY_TYPES.reset(type_token)
        # Ohne Relationen schreibt die geerbte Typebene nur die Klassenlabels.
        counts.typed_entities = self._persist_typed_layer(
            graph.model_copy(update={"relationships": []}), chunk.id
        ).typed_entities
        return counts

    def _index_typed_relations(
        self, relations: list[OntologyExtractedRelation], chunk_id: str
    ) -> tuple[int, int]:
        candidates = [
            candidate
            for candidate in (
                self._typed_candidate(item, chunk_id) for item in relations
            )
            if candidate is not None
        ]
        plans = self._plan_typed_relations(candidates)
        written = 0
        for candidate in candidates:
            if self._upsert_typed_relation(
                candidate, plans.get(candidate.relation_id)
            ):
                written += 1
        return written, len(candidates) - written

    def _typed_candidate(
        self, relation: OntologyExtractedRelation, chunk_id: str
    ) -> _TypedCandidate | None:
        """Symmetrische Praedikate bekommen eine feste Richtung, damit A-B und B-A eine Kante sind."""
        source_id = make_entity_id(relation.source)
        target_id = make_entity_id(relation.target)
        if source_id == target_id:
            return None
        source_name, target_name = relation.source, relation.target
        if self.ontology.relations[relation.predicate].symmetric and source_id > target_id:
            source_id, target_id = target_id, source_id
            source_name, target_name = target_name, source_name
        return _TypedCandidate(
            relation_id=stable_id("its-rel", source_id, relation.predicate, target_id),
            predicate=relation.predicate,
            source_id=source_id,
            target_id=target_id,
            source_name=source_name,
            target_name=target_name,
            description=relation.description,
            keywords=list(relation.keywords),
            raw_predicate=relation.raw_predicate,
            evidence=relation.evidence,
            chunk_id=chunk_id,
        )

    def _plan_typed_relations(
        self, candidates: list[_TypedCandidate]
    ) -> dict[str, _TypedPlan]:
        """Ein Embedding-Batch je Chunk; `_upsert_typed_relation` prueft den Zustand unter dem Lock erneut."""
        drafts: dict[str, tuple[str | None, StrictTypedRelation]] = {}
        for candidate in candidates:
            # Ein zweites Vorkommen im selben Chunk faellt auf den Lockpfad zurueck.
            if candidate.relation_id in drafts:
                continue
            existing = self.strict_store.get_relation(
                candidate.relation_id, candidate.predicate
            )
            drafts[candidate.relation_id] = (
                _relation_state(existing),
                self._merged_typed_relation(candidate, existing),
            )
        if not drafts:
            return {}
        vectors = self._embed_documents(
            [
                text
                for _, relation in drafts.values()
                for text in self._relation_vector_texts(relation)
            ]
        )
        return {
            relation_id: _TypedPlan(
                existing_state=state,
                relation=relation.model_copy(
                    update={
                        "embedding": vectors[2 * index],
                        "triple_embedding": vectors[2 * index + 1],
                    }
                ),
            )
            for index, (relation_id, (state, relation)) in enumerate(drafts.items())
        }

    def _upsert_typed_relation(
        self, candidate: _TypedCandidate, plan: _TypedPlan | None
    ) -> bool:
        with keyed_lock(f"relation:{candidate.relation_id}"):
            existing = self.strict_store.get_relation(
                candidate.relation_id, candidate.predicate
            )
            if plan is not None and plan.existing_state == _relation_state(existing):
                return self.strict_store.upsert_relation(plan.relation)
            relation = self._merged_typed_relation(candidate, existing)
            relation.embedding, relation.triple_embedding = self._embed_documents(
                self._relation_vector_texts(relation)
            )
            return self.strict_store.upsert_relation(relation)

    def _merged_typed_relation(
        self, candidate: _TypedCandidate, existing: StrictTypedRelation | None
    ) -> StrictTypedRelation:
        """Das Upsert-Ergebnis ohne Vektoren - gleich fuer Plan und Lockpfad."""
        source_ids = _merge_unique(
            existing.source_chunk_ids if existing else [], [candidate.chunk_id]
        )
        relation_name = (
            f"{candidate.source_name} -{candidate.predicate}-> {candidate.target_name}"
        )
        with token_usage_label(
            "summary.relation",
            subject=relation_name,
            subject_id=candidate.relation_id,
        ):
            merged = self.description_accumulator.merge(
                "relation",
                relation_name,
                existing.description_fragments if existing else [],
                existing.description if existing else "",
                candidate.description,
            )
        return StrictTypedRelation(
            id=candidate.relation_id,
            source_entity_id=candidate.source_id,
            target_entity_id=candidate.target_id,
            source_name=candidate.source_name,
            target_name=candidate.target_name,
            description=merged.description,
            description_fragments=merged.fragments,
            keywords=_merge_unique(
                existing.keywords if existing else [],
                [candidate.predicate, *candidate.keywords],
            ),
            native_type=edge_types(self.ontology)[candidate.predicate],
            weight=float(len(source_ids)),
            mention_count=len(source_ids),
            source_chunk_ids=source_ids,
            predicate=candidate.predicate,
            raw_predicates=_merge_unique(
                existing.raw_predicates if existing else [],
                [candidate.raw_predicate],
            ),
            evidence_quotes=_merge_unique(
                existing.evidence_quotes if existing else [], [candidate.evidence]
            ),
        )


@dataclass
class StrictTypedIndexer(LightRagIndexer):
    typed_store: TypedGraphStore = field(default_factory=get_typed_graph_store)
    strict_store: StrictTypedGraphStore = field(
        default_factory=get_strict_typed_graph_store
    )
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY
    # Eigenes Praefix, damit ein Lauf gegen einen `it2-doc`-Speicher nicht als Duplikat uebersprungen wird.
    document_id_prefix: ClassVar[str] = "its-doc"
    token_usage_scope_name: ClassVar[str] = "indexingStrictTyped"

    def __post_init__(self) -> None:
        for store in (self.typed_store, self.strict_store):
            ensure_schema = getattr(store, "ensure_schema", None)
            if callable(ensure_schema):
                ensure_schema()
        self.document_processor = StrictTypedDocumentProcessor(
            storage=self.storage,
            graph_creator=self.graph_creator,
            embedder=self.embedder,
            chunker=self.chunker,
            description_accumulator=self.description_accumulator,
            typed_store=self.typed_store,
            ontology=self.ontology,
            strict_store=self.strict_store,
        )

    def index_document(
        self, name: str, text: str, document_id: str | None = None
    ) -> StrictTypedIndexingResult:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        content_hash = sha256(text)
        resolved_id = document_id or stable_id(
            self.document_id_prefix,
            self.ontology.version,
            name.strip(),
            content_hash,
        )
        with collect_token_usage() as token_usage, token_usage_scope(
            self.token_usage_scope_name,
            document=name.strip(),
            document_id=resolved_id,
        ):
            result = self._index_strict_document(
                name, text, content_hash, resolved_id
            )
        return result.model_copy(
            update={
                "token_usage": token_usage,
                "token_totals": summarize_token_usage(token_usage),
            }
        )

    def _index_strict_document(
        self, name: str, text: str, content_hash: str, resolved_id: str
    ) -> StrictTypedIndexingResult:
        with keyed_lock(f"document:{resolved_id}"):
            if self.storage.has_document(resolved_id):
                return StrictTypedIndexingResult(document_id=resolved_id, skipped=True)
            result = self.document_processor.index_new_document(
                name.strip(), text, content_hash, resolved_id
            )
            if not isinstance(result, StrictTypedIndexingResult):
                raise TypeError("Strict document processor returned invalid result")
            return result


def _relation_state(relation: StrictTypedRelation | None) -> str | None:
    """Alles, was in das Upsert-Ergebnis eingeht - ohne die beiden Vektoren."""
    if relation is None:
        return None
    return relation.model_dump_json(exclude={"embedding", "triple_embedding"})


def _merge_unique(existing: list[str], incoming: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in [*existing, *incoming]:
        cleaned = (value or "").strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def get_strict_typed_indexer() -> StrictTypedIndexer:
    """Verdrahtung wie `get_indexing_typed_two_step_indexer`, nur mit strengem Prozessor."""
    storage = get_light_rag_storage()
    chat_client = create_light_rag_chat_client()
    ontology = HEAVY_REFINED_ONTOLOGY
    return StrictTypedIndexer(
        storage=storage,
        graph_creator=TwoStepOntologyGraphCreator(
            chat_client, ontology, use_chain_of_thought=False
        ),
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
        strict_store=get_strict_typed_graph_store(
            ontology,
            getattr(storage, "max_source_ids_per_relation", 300),
        ),
        ontology=ontology,
    )
