from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence

from .chunking import LightRagChunker
from .graph_creation import (
    ExtractedEntity,
    ExtractedRelation,
    GraphCreator,
    canonical_name,
)
from .models import (
    IndexingResult,
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)
from llm import token_usage_label

from .storage import LightRagStorage
from .summarization import DescriptionAccumulator


class EmbeddingService(Protocol):
    def encode_document(self, document: str) -> list[float]: ...

    def batch_encode_documents(
        self, documents: str | Sequence[str]
    ) -> list[list[float]]: ...


_LOCKS_GUARD = threading.Lock()
_KEYED_LOCKS: dict[str, threading.RLock] = {}


@contextmanager
def keyed_lock(key: str) -> Iterator[None]:
    """Serialize updates that target the same document or graph item."""

    with _LOCKS_GUARD:
        lock = _KEYED_LOCKS.setdefault(key, threading.RLock())
    with lock:
        yield


@dataclass
class _IndexingCounts:
    entities: int = 0
    relations: int = 0


@dataclass(frozen=True)
class _EntityPlan:
    """Vorberechnetes Upsert-Ergebnis samt des Zustands, aus dem es entstand."""

    existing_state: str | None
    entity: LightRagEntity


@dataclass(frozen=True)
class _RelationPlan:
    """Vorberechnetes Upsert-Ergebnis samt des Zustands, aus dem es entstand."""

    existing_state: str | None
    relation: LightRagRelation


@dataclass(frozen=True)
class _RelationCandidate:
    source_id: str
    target_id: str
    source_name: str
    target_name: str
    description: str
    keywords: list[str]
    chunk_id: str


@dataclass
class LightRagDocumentProcessor:
    """Create chunks and graph items, then persist the indexed document."""

    storage: LightRagStorage
    graph_creator: GraphCreator
    embedder: EmbeddingService
    chunker: LightRagChunker
    description_accumulator: DescriptionAccumulator

    def index_new_document(
        self,
        name: str,
        text: str,
        content_hash: str,
        document_id: str,
        url: str | None = None,
    ) -> IndexingResult:
        document = LightRagDocument(
            id=document_id,
            name=name,
            content_hash=content_hash,
            content_summary=_content_summary(text),
            content_length=len(text),
            url=url,
        )
        self.storage.mark_document_pending(document)
        try:
            return self.process_document(document, text)
        except Exception as error:
            self.storage.mark_document_failed(document, str(error))
            raise

    def process_document(
        self, document: LightRagDocument, text: str
    ) -> IndexingResult:
        chunks = self._split_embed_and_store_chunks(document, text)
        counts = self._extract_and_store_graph_items(chunks)
        return self._complete_document_and_create_result(document, chunks, counts)

    def _split_embed_and_store_chunks(
        self, document: LightRagDocument, text: str
    ) -> list[LightRagChunk]:
        """Split the document, embed its chunks, and persist them."""
        chunks = self._create_chunks(document, text)
        self.storage.upsert_chunks(document, chunks)
        return chunks

    def _extract_and_store_graph_items(
        self, chunks: list[LightRagChunk]
    ) -> _IndexingCounts:
        """Extract and persist entities and relations for every chunk."""
        counts = _IndexingCounts()
        for chunk in chunks:
            indexed_entities, indexed_relations = self._index_chunk(chunk)
            counts.entities += indexed_entities
            counts.relations += indexed_relations
        return counts

    def _complete_document_and_create_result(
        self,
        document: LightRagDocument,
        chunks: list[LightRagChunk],
        counts: _IndexingCounts,
    ) -> IndexingResult:
        """Mark the document complete and report all indexed items."""
        self.storage.mark_document_complete(document)
        return IndexingResult(
            document_id=document.id,
            chunks_indexed=len(chunks),
            entities_upserted=counts.entities,
            relations_upserted=counts.relations,
        )

    def _create_chunks(
        self, document: LightRagDocument, text: str
    ) -> list[LightRagChunk]:
        chunks = [
            LightRagChunk(
                id=stable_id(
                    "lr-chunk", document.id, str(position), chunk_text
                ),
                document_id=document.id,
                document_name=document.name,
                position=position,
                text=chunk_text,
                url=document.url,
            )
            for position, chunk_text in enumerate(self.chunker.split(text))
        ]
        embeddings = self._embed_documents(
            [f"{chunk.document_name}\n{chunk.text}" for chunk in chunks]
        )
        return [
            chunk.model_copy(update={"embedding": embedding})
            for chunk, embedding in zip(chunks, embeddings)
        ]

    def _index_chunk(self, chunk: LightRagChunk) -> tuple[int, int]:
        graph = self.graph_creator.create(chunk.text, chunk.document_name)
        entities_by_name = {
            canonical_name(entity.name): entity for entity in graph.entities
        }
        entity_count = self._index_entities(graph.entities, chunk.id)
        relation_entities, relation_count = self._index_relations(
            graph.relationships,
            chunk.id,
            entities_by_name,
        )
        return entity_count + relation_entities, relation_count

    def _index_entities(
        self,
        entities: list[ExtractedEntity],
        chunk_id: str,
    ) -> int:
        plans = self._plan_entities(entities, chunk_id)
        for extracted in entities:
            self._upsert_entity(
                name=extracted.name,
                description=extracted.description,
                chunk_id=chunk_id,
                plan=plans.get(make_entity_id(extracted.name)),
            )
        return len(entities)

    def _plan_entities(
        self, entities: list[ExtractedEntity], chunk_id: str
    ) -> dict[str, _EntityPlan]:
        """Ein Batch-Embedding je Chunk statt eines Roundtrips je Entitaet.

        Der Vektortext haengt am gemergten Beschreibungszustand, der erst unter
        dem Entity-Lock endgueltig feststeht. Er wird hier deshalb nur
        vorweggenommen; `_upsert_entity` liest den Zustand erneut und verwirft
        den Plan, falls ihn inzwischen jemand veraendert hat. Der Preis dafuer
        ist ein zweiter Lesezugriff je Entitaet - um Groessenordnungen billiger
        als der eingesparte Embeddingaufruf."""
        drafts: dict[str, tuple[str | None, LightRagEntity]] = {}
        for extracted in entities:
            entity_id = make_entity_id(extracted.name)
            # Ein zweites Vorkommen im selben Chunk saehe den Schreibvorgang des
            # ersten nicht und faellt deshalb auf den Lockpfad zurueck.
            if entity_id in drafts:
                continue
            existing = self.storage.find_entity_by_name(extracted.name)
            drafts[entity_id] = (
                _entity_state(existing),
                self._merged_entity(
                    entity_id,
                    extracted.name,
                    extracted.description,
                    chunk_id,
                    existing,
                ),
            )
        if not drafts:
            return {}
        embeddings = self._embed_documents(
            [self._entity_vector_text(entity) for _, entity in drafts.values()]
        )
        return {
            entity_id: _EntityPlan(
                existing_state=state,
                entity=entity.model_copy(update={"embedding": embedding}),
            )
            for (entity_id, (state, entity)), embedding in zip(
                drafts.items(), embeddings
            )
        }

    def _index_relations(
        self,
        relations: list[ExtractedRelation],
        chunk_id: str,
        entities_by_name: dict[str, ExtractedEntity],
    ) -> tuple[int, int]:
        plans = self._plan_relations(relations, chunk_id)
        endpoint_count = 0
        relation_count = 0
        for extracted in relations:
            indexed_endpoints, indexed_relation = self._index_relation(
                extracted, chunk_id, entities_by_name, plans
            )
            endpoint_count += indexed_endpoints
            relation_count += indexed_relation
        return endpoint_count, relation_count

    def _plan_relations(
        self, relations: list[ExtractedRelation], chunk_id: str
    ) -> dict[str, _RelationPlan]:
        """Ein Batch fuer alle Relationsvektoren des Chunks, wie bei den Entitaeten.

        Beide Vektoren haengen am gemergten Zustand, der erst unter dem
        Relations-Lock feststeht; `_upsert_relation` prueft ihn deshalb erneut
        und faellt bei Abweichung auf den alten Pfad zurueck."""
        drafts: dict[str, tuple[str | None, LightRagRelation]] = {}
        for extracted in relations:
            candidate = _relation_candidate(extracted, chunk_id)
            if candidate is None:
                continue
            relation_id = make_relation_id(candidate.source_id, candidate.target_id)
            # Ein zweites Vorkommen im selben Chunk saehe den Schreibvorgang des
            # ersten nicht und faellt deshalb auf den Lockpfad zurueck.
            if relation_id in drafts:
                continue
            existing = self.storage.get_relation(relation_id)
            drafts[relation_id] = (
                _relation_state(existing),
                self._merge_relation(
                    relation_id, _canonical_relation_candidate(candidate), existing
                ),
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
            relation_id: _RelationPlan(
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

    def _index_relation(
        self,
        relation: ExtractedRelation,
        chunk_id: str,
        entities_by_name: dict[str, ExtractedEntity],
        plans: dict[str, _RelationPlan] | None = None,
    ) -> tuple[int, int]:
        candidate = _relation_candidate(relation, chunk_id)
        if candidate is None:
            return 0, 0
        endpoint_count = self._ensure_relation_endpoint(
            candidate.source_id,
            relation.source,
            relation.description,
            chunk_id,
            entities_by_name,
        )
        endpoint_count += self._ensure_relation_endpoint(
            candidate.target_id,
            relation.target,
            relation.description,
            chunk_id,
            entities_by_name,
        )
        relation_id = make_relation_id(candidate.source_id, candidate.target_id)
        self._upsert_relation(candidate, plan=(plans or {}).get(relation_id))
        return endpoint_count, 1

    def _upsert_entity(
        self,
        name: str,
        description: str,
        chunk_id: str,
        plan: _EntityPlan | None = None,
    ) -> None:
        entity_id = make_entity_id(name)
        with keyed_lock(f"entity:{entity_id}"):
            existing = self.storage.find_entity_by_name(name)
            if plan is not None and plan.existing_state == _entity_state(existing):
                self.storage.upsert_entity(plan.entity)
                return
            entity = self._merged_entity(
                entity_id, name, description, chunk_id, existing
            )
            entity.embedding = self.embedder.encode_document(
                self._entity_vector_text(entity)
            )
            self.storage.upsert_entity(entity)

    def _merged_entity(
        self,
        entity_id: str,
        name: str,
        description: str,
        chunk_id: str,
        existing: LightRagEntity | None,
    ) -> LightRagEntity:
        """Das Upsert-Ergebnis ohne Vektor - gleich fuer Plan und Lockpfad."""
        entity_name = existing.name if existing else name
        with token_usage_label(
            "summary.entity", subject=entity_name, subject_id=entity_id
        ):
            merged_description = self.description_accumulator.merge(
                "entity",
                entity_name,
                existing.description_fragments if existing else [],
                existing.description if existing else "",
                description,
            )
        return LightRagEntity(
            id=entity_id,
            name=entity_name,
            description=merged_description.description,
            entity_type=existing.entity_type if existing else None,
            description_fragments=merged_description.fragments,
            source_chunk_ids=_merge_unique(
                existing.source_chunk_ids if existing else [], [chunk_id]
            ),
        )

    # Hooks, damit Subklassen die Vektortexte ersetzen koennen, ohne den
    # Upsert-Ablauf zu kopieren - siehe lightrag_onthologie.
    def _entity_vector_text(self, entity: LightRagEntity) -> str:
        return _entity_vector_text(entity)

    def _relation_vector_text(self, relation: LightRagRelation) -> str:
        return _relation_vector_text(relation)

    def _triple_vector_text(self, relation: LightRagRelation) -> str:
        return _triple_vector_text(relation)

    def _ensure_relation_endpoint(
        self,
        entity_id: str,
        entity_name: str,
        relation_description: str,
        chunk_id: str,
        entities_by_name: dict[str, ExtractedEntity],
    ) -> int:
        with keyed_lock(f"entity:{entity_id}"):
            existing = self.storage.find_entity_by_name(entity_name)
            if existing is not None:
                self._link_entity_to_chunk(existing, chunk_id)
                return 0

            endpoint = entities_by_name.get(canonical_name(entity_name))
            description = (
                endpoint.description
                if endpoint
                else f"Entity participating in: {relation_description}"
            )
            entity = LightRagEntity(
                id=entity_id,
                name=entity_name,
                description=description,
                description_fragments=[description],
                source_chunk_ids=[chunk_id],
            )
            entity.embedding = self.embedder.encode_document(
                self._entity_vector_text(entity)
            )
            self.storage.upsert_entity(entity)
            return 1

    def _link_entity_to_chunk(self, entity: LightRagEntity, chunk_id: str) -> None:
        """Ein Endpunkt, der in diesem Chunk nur als Relationsende auftaucht,
        verlor bisher die Chunk-Verknuepfung - genau die Map, die HippoRAG
        fuer Chunk-Scoring und Passage-Gewichtung liest."""
        source_chunk_ids = _merge_unique(entity.source_chunk_ids, [chunk_id])
        if source_chunk_ids == entity.source_chunk_ids:
            return
        # Kein neues Embedding: Name und Beschreibung aendern sich nicht.
        self.storage.upsert_entity(
            entity.model_copy(update={"source_chunk_ids": source_chunk_ids})
        )

    def _upsert_relation(
        self, candidate: _RelationCandidate, plan: _RelationPlan | None = None
    ) -> None:
        candidate = _canonical_relation_candidate(candidate)
        relation_id = make_relation_id(candidate.source_id, candidate.target_id)
        with keyed_lock(f"relation:{relation_id}"):
            existing = self.storage.get_relation(relation_id)
            if plan is not None and plan.existing_state == _relation_state(existing):
                self.storage.upsert_relation(plan.relation)
                return
            relation = self._merge_relation(relation_id, candidate, existing)
            # Beide Vektoren in einem Batch: ein Roundtrip statt zwei.
            relation.embedding, relation.triple_embedding = self._embed_documents(
                self._relation_vector_texts(relation)
            )
            self.storage.upsert_relation(relation)

    def _relation_vector_texts(self, relation: LightRagRelation) -> list[str]:
        """Beschreibungs- und Tripelvektor in fester Reihenfolge."""
        return [
            self._relation_vector_text(relation),
            self._triple_vector_text(relation),
        ]

    def _merge_relation(
        self,
        relation_id: str,
        candidate: _RelationCandidate,
        existing: LightRagRelation | None,
    ) -> LightRagRelation:
        source_ids = _merge_unique(
            existing.source_chunk_ids if existing else [], [candidate.chunk_id]
        )
        relation_name = f"{candidate.source_name} <-> {candidate.target_name}"
        with token_usage_label(
            "summary.relation", subject=relation_name, subject_id=relation_id
        ):
            merged = self.description_accumulator.merge(
                "relation",
                relation_name,
                existing.description_fragments if existing else [],
                existing.description if existing else "",
                candidate.description,
            )
        return LightRagRelation(
            id=relation_id,
            source_entity_id=candidate.source_id,
            target_entity_id=candidate.target_id,
            source_name=candidate.source_name,
            target_name=candidate.target_name,
            description=merged.description,
            description_fragments=merged.fragments,
            keywords=_merge_unique(
                existing.keywords if existing else [], candidate.keywords
            ),
            native_type="RELATED",
            weight=float(len(source_ids)),
            mention_count=len(source_ids),
            source_chunk_ids=source_ids,
        )

    def _embed_documents(self, documents: list[str]) -> list[list[float]]:
        if not documents:
            return []
        batch = getattr(self.embedder, "batch_encode_documents", None)
        return batch(documents) if callable(batch) else [
            self.embedder.encode_document(document) for document in documents
        ]


def make_entity_id(name: str) -> str:
    return stable_id("lr-ent", canonical_name(name))


def make_relation_id(source_entity_id: str, target_entity_id: str) -> str:
    return stable_id("lr-rel", *sorted((source_entity_id, target_entity_id)))


def stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}-{sha256(chr(31).join(parts))[:32]}"


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_endpoints(
    source_id: str, target_id: str, source_name: str, target_name: str
) -> tuple[str, str, str, str]:
    if source_id <= target_id:
        return source_id, target_id, source_name, target_name
    return target_id, source_id, target_name, source_name


def _canonical_relation_candidate(
    candidate: _RelationCandidate,
) -> _RelationCandidate:
    source_id, target_id, source_name, target_name = _canonical_endpoints(
        candidate.source_id,
        candidate.target_id,
        candidate.source_name,
        candidate.target_name,
    )
    return _RelationCandidate(
        source_id=source_id,
        target_id=target_id,
        source_name=source_name,
        target_name=target_name,
        description=candidate.description,
        keywords=candidate.keywords,
        chunk_id=candidate.chunk_id,
    )


def _relation_candidate(
    relation: ExtractedRelation, chunk_id: str
) -> _RelationCandidate | None:
    """`None`, wenn beide Enden auf dieselbe Entitaet fallen."""
    source_id = make_entity_id(relation.source)
    target_id = make_entity_id(relation.target)
    if source_id == target_id:
        return None
    return _RelationCandidate(
        source_id=source_id,
        target_id=target_id,
        source_name=relation.source,
        target_name=relation.target,
        description=relation.description,
        keywords=relation.keywords,
        chunk_id=chunk_id,
    )


def _relation_state(relation: LightRagRelation | None) -> str | None:
    """Alles, was in das Upsert-Ergebnis eingeht - ohne die beiden Vektoren."""
    if relation is None:
        return None
    return relation.model_dump_json(exclude={"embedding", "triple_embedding"})


def _entity_state(entity: LightRagEntity | None) -> str | None:
    """Alles, was in das Upsert-Ergebnis eingeht - ohne den Vektor."""
    if entity is None:
        return None
    return entity.model_dump_json(exclude={"embedding"})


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


def _entity_vector_text(entity: LightRagEntity) -> str:
    return f"{entity.name}\n{entity.description}"


# Mehr Keywords machen aus dem Praedikat wieder eine Beschreibung.
_MAX_TRIPLE_PREDICATE_KEYWORDS = 3


def _triple_vector_text(relation: LightRagRelation) -> str:
    """Knappes Tripel wie im offiziellen HippoRAG, ohne Beschreibungstext."""
    predicate = " ".join(relation.keywords[:_MAX_TRIPLE_PREDICATE_KEYWORDS])
    return (
        f"({relation.source_name}, {predicate or 'related to'}, "
        f"{relation.target_name})"
    )


def _relation_vector_text(relation: LightRagRelation) -> str:
    return "\n".join(
        part
        for part in [
            ", ".join(relation.keywords),
            relation.source_name,
            relation.target_name,
            relation.description,
        ]
        if part.strip()
    )


def _content_summary(text: str, limit: int = 100) -> str:
    return " ".join(text.split())[:limit]
