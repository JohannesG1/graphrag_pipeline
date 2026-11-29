from __future__ import annotations

import math
from typing import Iterable

from lightRag.storage import clamped_cosine
from lightRag.models import (
    GraphChunkCandidate,
    LIGHTRAG_INDEX_VERSION,
    LightRagChunk,
    LightRagDeletionMetadata,
    LightRagDocument,
    LightRagDocumentStatus,
    LightRagEntity,
    LightRagRelation,
    VectorHit,
    utc_now_iso,
)


class InMemoryLightRagStorage:
    """Deterministic test double for the production storage protocol."""

    def __init__(
        self,
        max_source_ids_per_entity: int = 300,
        max_source_ids_per_relation: int = 300,
    ) -> None:
        _validate_source_limits(
            max_source_ids_per_entity, max_source_ids_per_relation
        )
        self.max_source_ids_per_entity = max_source_ids_per_entity
        self.max_source_ids_per_relation = max_source_ids_per_relation
        self.documents: dict[str, LightRagDocument] = {}
        self.pending_documents: dict[str, LightRagDocument] = {}
        self.chunks: dict[str, LightRagChunk] = {}
        self.entities: dict[str, LightRagEntity] = {}
        self.relations: dict[str, LightRagRelation] = {}
        self.document_statuses: dict[str, LightRagDocumentStatus] = {}

    def initialize_schema(self) -> None:
        return None

    def has_document(self, document_id: str) -> bool:
        document = self.documents.get(document_id)
        return bool(document and document.index_version == LIGHTRAG_INDEX_VERSION)

    def mark_document_pending(self, document: LightRagDocument) -> None:
        now = utc_now_iso()
        previous = self.document_statuses.get(document.id)
        self.pending_documents[document.id] = document.model_copy(deep=True)
        self.document_statuses[document.id] = LightRagDocumentStatus(
            document_id=document.id,
            name=document.name,
            content_hash=document.content_hash,
            content_summary=document.content_summary,
            content_length=document.content_length,
            status="pending",
            created_at=previous.created_at if previous else document.created_at,
            updated_at=now,
            deletion=(
                previous.deletion.model_copy(deep=True)
                if previous else LightRagDeletionMetadata()
            ),
        )

    def upsert_chunks(
        self, document: LightRagDocument, chunks: list[LightRagChunk]
    ) -> None:
        self.pending_documents[document.id] = document.model_copy(deep=True)
        for chunk in chunks:
            self.chunks[chunk.id] = chunk.model_copy(deep=True)
        status = self.document_statuses.get(document.id)
        now = utc_now_iso()
        self.document_statuses[document.id] = LightRagDocumentStatus(
            document_id=document.id,
            name=document.name,
            content_hash=document.content_hash,
            content_summary=document.content_summary,
            content_length=document.content_length,
            status="processing",
            created_at=status.created_at if status else document.created_at,
            updated_at=now,
            chunks_count=len(chunks),
            chunk_ids=[chunk.id for chunk in chunks],
            deletion=(
                status.deletion.model_copy(deep=True)
                if status else LightRagDeletionMetadata()
            ),
        )

    def mark_document_complete(self, document: LightRagDocument) -> None:
        self.documents[document.id] = document.model_copy(deep=True)
        self.pending_documents.pop(document.id, None)
        status = self.document_statuses.get(document.id)
        if status:
            self.document_statuses[document.id] = status.model_copy(
                update={
                    "status": "processed",
                    "updated_at": utc_now_iso(),
                    "error_message": None,
                },
                deep=True,
            )

    def mark_document_failed(
        self, document: LightRagDocument, error_message: str
    ) -> None:
        status = self.document_statuses.get(document.id)
        if status is None:
            self.mark_document_pending(document)
            status = self.document_statuses[document.id]
        self.document_statuses[document.id] = status.model_copy(
            update={
                "status": "failed",
                "updated_at": utc_now_iso(),
                "error_message": error_message,
            },
            deep=True,
        )
        self.pending_documents.pop(document.id, None)

    def get_document_status(
        self, document_id: str
    ) -> LightRagDocumentStatus | None:
        status = self.document_statuses.get(document_id)
        return status.model_copy(deep=True) if status else None

    def update_deletion_metadata(
        self, document_id: str, metadata: LightRagDeletionMetadata
    ) -> None:
        status = self.document_statuses.get(document_id)
        if status is None:
            raise KeyError(f"Unknown test document: {document_id}")
        self.document_statuses[document_id] = status.model_copy(
            update={"deletion": metadata, "updated_at": utc_now_iso()},
            deep=True,
        )

    def get_entity(self, entity_id: str) -> LightRagEntity | None:
        entity = self.entities.get(entity_id)
        return entity.model_copy(deep=True) if entity else None

    def find_entity_by_name(self, name: str) -> LightRagEntity | None:
        canonical = _canonical_name(name)
        for entity in self.entities.values():
            if _canonical_name(entity.name) == canonical:
                return entity.model_copy(deep=True)
        return None

    def get_relation(self, relation_id: str) -> LightRagRelation | None:
        relation = self.relations.get(relation_id)
        return relation.model_copy(deep=True) if relation else None

    def upsert_entity(self, entity: LightRagEntity) -> None:
        self.entities[entity.id] = entity.model_copy(deep=True)

    def upsert_relation(self, relation: LightRagRelation) -> None:
        self.relations[relation.id] = relation.model_copy(deep=True)

    def search_entities(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        return _vector_search(self.entities, query_embeddings, top_k, min_score)

    def search_relations(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        return _vector_search(self.relations, query_embeddings, top_k, min_score)

    def search_relation_triples(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        hits = _vector_search(
            self.relations, query_embeddings, top_k, min_score,
            embedding_attribute="triple_embedding",
        )
        return hits or self.search_relations(query_embeddings, top_k, min_score)

    def search_chunks_by_vector(
        self, query_embedding: list[float], top_k: int
    ) -> list[VectorHit]:
        if not query_embedding:
            return []
        return _vector_search(self.chunks, [query_embedding], top_k, min_score=0.0)

    def get_entities(self, entity_ids: Iterable[str]) -> list[LightRagEntity]:
        return [
            self.entities[item].model_copy(deep=True)
            for item in dict.fromkeys(entity_ids)
            if item in self.entities
        ]

    def get_relations(self, relation_ids: Iterable[str]) -> list[LightRagRelation]:
        results: list[LightRagRelation] = []
        for item in dict.fromkeys(relation_ids):
            relation = self.relations.get(item)
            if relation is None:
                continue
            result = relation.model_copy(deep=True)
            if not result.source_chunk_ids:
                source_entity = self.entities.get(result.source_entity_id)
                target_entity = self.entities.get(result.target_entity_id)
                source_ids = set(
                    source_entity.source_chunk_ids if source_entity else []
                )
                target_ids = set(
                    target_entity.source_chunk_ids if target_entity else []
                )
                result.source_chunk_ids = sorted(source_ids & target_ids)
            results.append(result)
        return results

    def get_relations_for_entities(
        self, entity_ids: Iterable[str], limit: int, use_specificity: bool = False
    ) -> list[LightRagRelation]:
        ids = set(entity_ids)
        matches = [
            relation.model_copy(update={"source_chunk_ids": []}, deep=True)
            for relation in self.relations.values()
            if relation.source_entity_id in ids or relation.target_entity_id in ids
        ]
        if use_specificity:
            # Mirrors Neo4jLightRagStorage's use_specificity branch: prefer
            # relations with a lower mention_count (more specific) instead of
            # a higher structural degree.
            matches.sort(key=lambda relation: (relation.mention_count, relation.id))
        else:
            matches.sort(
                key=lambda relation: (
                    -self._edge_degree(relation),
                    -relation.weight,
                    relation.id,
                )
            )
        return matches[:limit]

    def _edge_degree(self, relation: LightRagRelation) -> int:
        return self._entity_degree(
            relation.source_entity_id
        ) + self._entity_degree(relation.target_entity_id)

    def _entity_degree(self, entity_id: str) -> int:
        return sum(
            1
            for relation in self.relations.values()
            if entity_id in (
                relation.source_entity_id,
                relation.target_entity_id,
            )
        )

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]:
        return [
            self.chunks[item].model_copy(deep=True)
            for item in dict.fromkeys(chunk_ids)
            if item in self.chunks
        ]

    def get_chunk_texts(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]:
        return [chunk.model_copy(update={"embedding": []}) for chunk in self.get_chunks(chunk_ids)]

    def score_chunks(self, chunk_ids: Iterable[str], query_embedding: list[float]) -> dict[str, float | None]:
        return {
            item: clamped_cosine(query_embedding, self.chunks[item].embedding)
            for item in dict.fromkeys(chunk_ids)
            if item in self.chunks
        }

    def get_relation_descriptions(self, pairs) -> dict[frozenset[str], str]:
        descriptions = {}
        for relation in sorted(self.relations.values(), key=lambda item: (-item.weight, item.id)):
            key = frozenset((relation.source_entity_id, relation.target_entity_id))
            if key in {frozenset(pair) for pair in pairs} and key not in descriptions:
                descriptions[key] = ", ".join(relation.keywords) or relation.description
        return descriptions

    def get_graph_chunk_candidates(
        self,
        entity_ids: Iterable[str],
        relation_ids: Iterable[str],
        query_embedding: list[float],
        chunks_per_entity: int,
        chunks_per_relation: int,
        max_candidates: int,
    ) -> list[GraphChunkCandidate]:
        ordered_entity_ids = list(dict.fromkeys(entity_ids))
        ordered_relation_ids = list(dict.fromkeys(relation_ids))
        rows: list[dict] = []

        for entity_id in ordered_entity_ids:
            entity = self.entities.get(entity_id)
            if entity is not None:
                rows.extend(
                    _select_item_chunks(
                        entity_id,
                        _cap_source_ids(
                            entity.source_chunk_ids,
                            self.max_source_ids_per_entity,
                        ),
                        self.chunks,
                        query_embedding,
                        chunks_per_entity,
                    )
                )

        for relation_id in ordered_relation_ids:
            relation = self.relations.get(relation_id)
            if relation is None:
                continue
            source_ids = _cap_source_ids(
                relation.source_chunk_ids,
                self.max_source_ids_per_relation,
            )
            if not source_ids:
                source_entity = self.entities.get(relation.source_entity_id)
                target_entity = self.entities.get(relation.target_entity_id)
                source_chunks = set(
                    source_entity.source_chunk_ids if source_entity else []
                )
                target_chunks = set(
                    target_entity.source_chunk_ids if target_entity else []
                )
                source_ids = sorted(source_chunks & target_chunks)
            rows.extend(
                _select_item_chunks(
                    relation_id,
                    source_ids,
                    self.chunks,
                    query_embedding,
                    chunks_per_relation,
                )
            )

        return _merge_graph_chunk_candidates(
            rows,
            [*ordered_entity_ids, *ordered_relation_ids],
            max_candidates,
        )


def _select_item_chunks(
    supporting_item_id: str,
    chunk_ids: Iterable[str],
    chunks: dict[str, LightRagChunk],
    query_embedding: list[float],
    limit: int,
) -> list[dict]:
    if limit <= 0:
        return []
    candidates = []
    for chunk_id in dict.fromkeys(chunk_ids):
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        vector_score = _optional_cosine(query_embedding, chunk.embedding)
        candidates.append((chunk, vector_score))
    candidates.sort(
        key=lambda item: (
            -int(item[1] is not None),
            -(item[1] if item[1] is not None else 0.0),
            item[0].position,
            item[0].id,
        )
    )
    return [
        {
            "supporting_item_id": supporting_item_id,
            "chunk_id": chunk.id,
            "vector_score": vector_score,
        }
        for chunk, vector_score in candidates[:limit]
    ]


def _merge_graph_chunk_candidates(
    rows: list[dict], ordered_item_ids: list[str], max_candidates: int
) -> list[GraphChunkCandidate]:
    if max_candidates <= 0:
        return []
    item_order = {item_id: index for index, item_id in enumerate(ordered_item_ids)}
    candidates: dict[str, dict] = {}
    for row in rows:
        chunk_id = row.get("chunk_id")
        supporting_item_id = row.get("supporting_item_id")
        if not chunk_id or not supporting_item_id:
            continue
        vector_score = row.get("vector_score")
        if vector_score is not None:
            vector_score = max(0.0, min(1.0, float(vector_score)))
        candidate = candidates.setdefault(
            chunk_id,
            {"supporting_item_ids": [], "vector_score": None},
        )
        if supporting_item_id not in candidate["supporting_item_ids"]:
            candidate["supporting_item_ids"].append(supporting_item_id)
        previous_score = candidate["vector_score"]
        if vector_score is not None and (
            previous_score is None or vector_score > previous_score
        ):
            candidate["vector_score"] = vector_score

    result = [
        GraphChunkCandidate(
            chunk_id=chunk_id,
            supporting_item_ids=sorted(
                candidate["supporting_item_ids"],
                key=lambda item_id: (item_order.get(item_id, len(item_order)), item_id),
            ),
            vector_score=candidate["vector_score"],
        )
        for chunk_id, candidate in candidates.items()
    ]
    result.sort(
        key=lambda candidate: (
            -int(candidate.vector_score is not None),
            -(candidate.vector_score or 0.0),
            min(
                (
                    item_order.get(item_id, len(item_order))
                    for item_id in candidate.supporting_item_ids
                ),
                default=len(item_order),
            ),
            candidate.chunk_id,
        )
    )
    return result[:max_candidates]


def _vector_search(
    records: dict,
    query_embeddings: list[list[float]],
    top_k: int,
    min_score: float,
    embedding_attribute: str = "embedding",
) -> list[VectorHit]:
    if not query_embeddings or top_k <= 0:
        return []
    vectors = {
        record.id: getattr(record, embedding_attribute, [])
        for record in records.values()
    }
    scores = {
        record_id: max(_cosine(query, vector) for query in query_embeddings)
        for record_id, vector in vectors.items()
        if vector
    }
    return [
        VectorHit(id=item, score=score)
        for item, score in sorted(
            (
                (item, score)
                for item, score in scores.items()
                if score >= min_score
            ),
            key=lambda pair: (-pair[1], pair[0]),
        )[:top_k]
    ]


def _optional_cosine(left: list[float], right: list[float]) -> float | None:
    if not left or not right or len(left) != len(right):
        return None
    denominator = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    if denominator == 0.0:
        return None
    return max(0.0, min(1.0, sum(x * y for x, y in zip(left, right)) / denominator))


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    denominator = math.sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    if denominator == 0.0:
        return 0.0
    return max(0.0, min(1.0, sum(x * y for x, y in zip(left, right)) / denominator))


def _canonical_name(value: str) -> str:
    return " ".join((value or "").casefold().split())


def _cap_source_ids(source_ids: Iterable[str], limit: int) -> list[str]:
    unique = list(dict.fromkeys(item for item in source_ids if item))
    return unique[-limit:]


def _validate_source_limits(entity_limit: int, relation_limit: int) -> None:
    if entity_limit < 1:
        raise ValueError("max_source_ids_per_entity must be positive")
    if relation_limit < 1:
        raise ValueError("max_source_ids_per_relation must be positive")
