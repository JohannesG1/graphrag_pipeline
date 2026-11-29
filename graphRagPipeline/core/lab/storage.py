from __future__ import annotations

from typing import Iterable

import numpy as np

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
)

# Bewusst der private Merge aus dem Produktionsmodul statt einer Kopie: er
# entscheidet die Reihenfolge der Chunk-Kandidaten, und eine zweite
# Implementierung wuerde genau dort auseinanderlaufen, wo es niemand bemerkt.
from lightRag.storage import _merge_graph_chunk_candidates, clamped_cosine

from .similarity import (
    apply_score_convention,
    cosine_against_matrix,
    top_k_exact,
    validate_score_convention,
)
from .snapshot import GraphSnapshot


class SnapshotLightRagStorage:
    """`LightRagStorage` ueber einem eingefrorenen Index, ohne Neo4j.

    Die Semantik folgt `Neo4jLightRagStorage`, nicht dem Test-Double
    `InMemoryLightRagStorage`: Letzteres weicht an drei Stellen ab, die auf
    einem Miniaturgraphen unsichtbar bleiben und auf einem echten Korpus die
    Rangfolge veraendern - es kollabiert keine gleichnamigen Entitaeten,
    verwendet die rohe statt der Neo4j-Kosinusskala und rechnet die
    Vektorsuche in einer Python-Schleife.

    Schreibende Methoden des Protocols sind absichtlich nicht implementiert:
    ein Snapshot ist unveraenderlich. Wer Indexierung testen will, baut einen
    neuen Snapshot - das ist Stufe 3 des Prüfstands.
    """

    def __init__(
        self,
        snapshot: GraphSnapshot,
        *,
        score_convention: str | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.score_convention = validate_score_convention(
            score_convention or snapshot.manifest.score_convention
        )
        self.max_source_ids_per_entity = snapshot.manifest.max_source_ids_per_entity
        self.max_source_ids_per_relation = (
            snapshot.manifest.max_source_ids_per_relation
        )

        self._documents = {item.id: item for item in snapshot.documents}
        self._chunks = {item.id: item for item in snapshot.chunks}
        self._entities = {item.id: item for item in snapshot.entities}
        self._relations = {item.id: item for item in snapshot.relations}

        self._chunk_ids = [item.id for item in snapshot.chunks]
        self._entity_ids = [item.id for item in snapshot.entities]
        self._relation_ids = [item.id for item in snapshot.relations]
        self._entity_canonicals = [
            _canonical_name(item.name) or item.id for item in snapshot.entities
        ]
        self._canonical_by_entity_id = dict(
            zip(self._entity_ids, self._entity_canonicals)
        )

        self._entity_degree = _entity_degrees(snapshot.relations)
        self._relations_by_entity = _relations_by_entity(snapshot.relations)
        self._entity_by_canonical = {
            canonical: entity_id
            for canonical, entity_id in zip(self._entity_canonicals, self._entity_ids)
        }

    # ---- Lesepfad: Dokumente ------------------------------------------------

    def initialize_schema(self) -> None:
        return None

    def has_document(self, document_id: str) -> bool:
        document = self._documents.get(document_id)
        return bool(document and document.index_version == LIGHTRAG_INDEX_VERSION)

    def get_document_status(self, document_id: str) -> LightRagDocumentStatus | None:
        document = self._documents.get(document_id)
        if document is None:
            return None
        chunk_ids = [
            chunk.id
            for chunk in self.snapshot.chunks
            if chunk.document_id == document_id
        ]
        return LightRagDocumentStatus(
            document_id=document.id,
            name=document.name,
            content_hash=document.content_hash,
            content_summary=document.content_summary,
            content_length=document.content_length,
            status="processed",
            created_at=document.created_at,
            updated_at=document.created_at,
            chunks_count=len(chunk_ids),
            chunk_ids=chunk_ids,
            deletion=LightRagDeletionMetadata(),
        )

    # ---- Lesepfad: Einzelobjekte -------------------------------------------

    def get_entity(self, entity_id: str) -> LightRagEntity | None:
        entity = self._entities.get(entity_id)
        return entity.model_copy(deep=True) if entity else None

    def find_entity_by_name(self, name: str) -> LightRagEntity | None:
        entity_id = self._entity_by_canonical.get(_canonical_name(name))
        return self.get_entity(entity_id) if entity_id else None

    def get_relation(self, relation_id: str) -> LightRagRelation | None:
        relation = self._relations.get(relation_id)
        return relation.model_copy(deep=True) if relation else None

    def get_entities(self, entity_ids: Iterable[str]) -> list[LightRagEntity]:
        return [
            self._entities[item].model_copy(deep=True, update={"embedding": []})
            for item in dict.fromkeys(entity_ids)
            if item in self._entities
        ]

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]:
        return [
            self._chunks[item].model_copy(deep=True)
            for item in dict.fromkeys(chunk_ids)
            if item in self._chunks
        ]

    def score_chunks(
        self, chunk_ids: Iterable[str], query_embedding: list[float]
    ) -> dict[str, float | None]:
        """Rohskala wie `Neo4jLightRagStorage.score_chunks`, aus den gespeicherten Chunkvektoren."""
        return {
            item: clamped_cosine(query_embedding, self._chunks[item].embedding)
            for item in dict.fromkeys(chunk_ids)
            if item in self._chunks
        }

    def get_relations(self, relation_ids: Iterable[str]) -> list[LightRagRelation]:
        """Wie `_RELATION_RETURN_QUERY(include_sources=True)`.

        Die Quellchunks kommen aus der Relation selbst; ist die Liste leer,
        faellt Neo4j auf den Schnitt der `referenced_in`-Kanten beider
        Endpunkte zurueck. Dort ist die Reihenfolge in Cypher nicht
        festgelegt - hier wird sortiert, damit ein Lauf reproduzierbar bleibt.
        """
        results: list[LightRagRelation] = []
        for item in dict.fromkeys(relation_ids):
            relation = self._relations.get(item)
            if relation is None:
                continue
            # Wie Neo4j: `get_relations` liefert keine Vektoren mit.
            result = relation.model_copy(deep=True, update={"embedding": []})
            if not result.source_chunk_ids:
                result.source_chunk_ids = self._shared_chunk_ids(relation)
            results.append(result)
        return results

    def get_relations_for_entities(
        self, entity_ids: Iterable[str], limit: int, use_specificity: bool = False
    ) -> list[LightRagRelation]:
        """Wie Neo4j mit `include_sources=False`: ohne Quellchunks und Vektoren, sortiert.

        Standard ist die Grad-Praeferenz von LightRAG
        (`edge_degree DESC, weight DESC, id`); `use_specificity` dreht das auf
        HippoRAGs Node Specificity um (`mention_count ASC, id`).
        """
        ids = list(dict.fromkeys(entity_ids))
        if not ids or limit <= 0:
            return []
        seen: dict[str, LightRagRelation] = {}
        for entity_id in ids:
            for relation in self._relations_by_entity.get(entity_id, ()):
                seen.setdefault(relation.id, relation)
        matches = [
            relation.model_copy(update={"source_chunk_ids": [], "embedding": []}, deep=True)
            for relation in seen.values()
        ]
        if use_specificity:
            matches.sort(key=lambda item: (item.mention_count, item.id))
        else:
            matches.sort(
                key=lambda item: (
                    -self._edge_degree(item),
                    -item.weight,
                    item.id,
                )
            )
        return matches[:limit]

    # ---- Lesepfad: Vektorsuche ---------------------------------------------

    def search_entities(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        """Kollabiert gleichnamige Entitaeten, wie `_search_nodes` es tut.

        Neo4j holt dafuer `top_k * 3` Kandidaten, behaelt je kanonischem Namen
        den bestbewerteten und schneidet erst danach auf `top_k`. Ohne diesen
        Schritt belegen Dubletten desselben Namens mehrere Plaetze - der
        Unterschied faellt erst auf einem Korpus mit Alias-Entitaeten auf.
        """
        if not query_embeddings or top_k <= 0:
            return []
        block = self.snapshot.vectors["entity"]
        best_by_name: dict[str, tuple[str, float]] = {}
        for embedding in query_embeddings:
            for entity_id, score in self._search_block(
                block, self._entity_ids, embedding, top_k * 3, min_score
            ):
                canonical = self._canonical_by_entity_id[entity_id]
                previous = best_by_name.get(canonical)
                if previous is None or score > previous[1]:
                    best_by_name[canonical] = (entity_id, score)
        return _rank_hits(dict(best_by_name.values()), top_k)

    def search_relations(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        return self._search_relation_block(
            "relation", query_embeddings, top_k, min_score
        )

    def search_relation_triples(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        """Sucht auf den Tripelvektoren, faellt sonst auf die Beschreibung zurueck."""
        hits = self._search_relation_block(
            "relation_triple", query_embeddings, top_k, min_score
        )
        return hits or self.search_relations(query_embeddings, top_k, min_score)

    def search_chunks_by_vector(
        self, query_embedding: list[float], top_k: int
    ) -> list[VectorHit]:
        """Freie Nachbarschaftssuche ueber alle Chunks, ohne Schwellwert."""
        if not query_embedding or top_k <= 0:
            return []
        block = self.snapshot.vectors["chunk"]
        hits = self._search_block(
            block, self._chunk_ids, query_embedding, top_k, min_score=-1.0
        )
        return [VectorHit(id=item, score=score) for item, score in hits]

    def _search_relation_block(
        self,
        kind: str,
        query_embeddings: list[list[float]],
        top_k: int,
        min_score: float,
    ) -> list[VectorHit]:
        if not query_embeddings or top_k <= 0:
            return []
        block = self.snapshot.vectors[kind]
        best: dict[str, float] = {}
        for embedding in query_embeddings:
            for relation_id, score in self._search_block(
                block, self._relation_ids, embedding, top_k, min_score
            ):
                best[relation_id] = max(score, best.get(relation_id, -1.0))
        return _rank_hits(best, top_k)

    def _search_block(
        self,
        block,
        ids: list[str],
        embedding: list[float],
        top_k: int,
        min_score: float,
    ) -> list[tuple[str, float]]:
        cosine = cosine_against_matrix(
            np.asarray(embedding, dtype=np.float32), block.matrix, block.norms
        )
        scores = apply_score_convention(cosine, self.score_convention)
        return top_k_exact(scores, ids, top_k, min_score, usable=block.usable)

    # ---- Lesepfad: Chunk-Kandidaten ----------------------------------------

    def get_graph_chunk_candidates(
        self,
        entity_ids: Iterable[str],
        relation_ids: Iterable[str],
        query_embedding: list[float],
        chunks_per_entity: int,
        chunks_per_relation: int,
        max_candidates: int,
    ) -> list[GraphChunkCandidate]:
        """Wie die vier Cypher-Zweige in `Neo4jLightRagStorage`.

        Entscheidend und leicht zu uebersehen: Neo4j liest hier
        `lightRagSourceChunkIds`, also die beim Schreiben **gekappte** Liste,
        nicht `lightRagAllSourceChunkIds`. Der Snapshot haelt die volle Liste
        und kappt beim Lesen mit derselben FIFO-Regel.
        """
        ordered_entity_ids = list(dict.fromkeys(entity_ids))
        ordered_relation_ids = list(dict.fromkeys(relation_ids))
        chunk_scores = self._chunk_scores(query_embedding)
        rows: list[dict] = []

        for entity_id in ordered_entity_ids:
            entity = self._entities.get(entity_id)
            if entity is None:
                continue
            source_ids = _cap_source_ids(
                entity.source_chunk_ids, self.max_source_ids_per_entity
            )
            rows.extend(
                self._item_chunks(
                    entity_id, source_ids, chunk_scores, chunks_per_entity
                )
            )

        for relation_id in ordered_relation_ids:
            relation = self._relations.get(relation_id)
            if relation is None:
                continue
            source_ids = _cap_source_ids(
                relation.source_chunk_ids, self.max_source_ids_per_relation
            )
            if not source_ids:
                source_ids = self._shared_chunk_ids(relation)
            rows.extend(
                self._item_chunks(
                    relation_id, source_ids, chunk_scores, chunks_per_relation
                )
            )

        return _merge_graph_chunk_candidates(
            rows, [*ordered_entity_ids, *ordered_relation_ids], max_candidates
        )

    def _item_chunks(
        self,
        supporting_item_id: str,
        chunk_ids: Iterable[str],
        chunk_scores: dict[str, float | None],
        limit: int,
    ) -> list[dict]:
        """Sortiert wie der Cypher-Zweig: Score absteigend, dann Position, dann ID.

        Chunks ohne vergleichbaren Vektor kommen ans Ende. Cypher wuerde sie
        bei `ORDER BY ... DESC` nach vorn ziehen, weil NULL dort als groesster
        Wert gilt; auf einem vollstaendig eingebetteten Index tritt der Fall
        nicht auf, und ans Ende ist die verteidigbare Lesart.
        """
        if limit <= 0:
            return []
        candidates = []
        for chunk_id in dict.fromkeys(chunk_ids):
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            candidates.append((chunk, chunk_scores.get(chunk_id)))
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
                "vector_score": score,
            }
            for chunk, score in candidates[:limit]
        ]

    def _chunk_scores(self, query_embedding: list[float]) -> dict[str, float | None]:
        block = self.snapshot.vectors["chunk"]
        if not query_embedding:
            return {chunk_id: None for chunk_id in self._chunk_ids}
        if len(query_embedding) != block.dimensions:
            return {chunk_id: None for chunk_id in self._chunk_ids}
        cosine = cosine_against_matrix(
            np.asarray(query_embedding, dtype=np.float32), block.matrix, block.norms
        )
        scores = apply_score_convention(cosine, self.score_convention)
        return {
            chunk_id: (float(scores[index]) if block.usable[index] else None)
            for index, chunk_id in enumerate(self._chunk_ids)
        }

    # ---- Hilfsmittel --------------------------------------------------------

    def _edge_degree(self, relation: LightRagRelation) -> int:
        return self._entity_degree.get(
            relation.source_entity_id, 0
        ) + self._entity_degree.get(relation.target_entity_id, 0)

    def _shared_chunk_ids(self, relation: LightRagRelation) -> list[str]:
        source = self._entities.get(relation.source_entity_id)
        target = self._entities.get(relation.target_entity_id)
        source_ids = set(source.source_chunk_ids if source else [])
        target_ids = set(target.source_chunk_ids if target else [])
        return sorted(source_ids & target_ids)

    # ---- Schreibpfad: bewusst gesperrt --------------------------------------

    def mark_document_pending(self, document: LightRagDocument) -> None:
        raise _read_only("mark_document_pending")

    def upsert_chunks(
        self, document: LightRagDocument, chunks: list[LightRagChunk]
    ) -> None:
        raise _read_only("upsert_chunks")

    def mark_document_complete(self, document: LightRagDocument) -> None:
        raise _read_only("mark_document_complete")

    def mark_document_failed(
        self, document: LightRagDocument, error_message: str
    ) -> None:
        raise _read_only("mark_document_failed")

    def update_deletion_metadata(
        self, document_id: str, metadata: LightRagDeletionMetadata
    ) -> None:
        raise _read_only("update_deletion_metadata")

    def upsert_entity(self, entity: LightRagEntity) -> None:
        raise _read_only("upsert_entity")

    def upsert_relation(self, relation: LightRagRelation) -> None:
        raise _read_only("upsert_relation")


def _read_only(method: str) -> NotImplementedError:
    return NotImplementedError(
        f"SnapshotLightRagStorage is read-only; {method} would change the frozen "
        "index. Build a new snapshot instead."
    )


def _rank_hits(scores: dict[str, float], top_k: int) -> list[VectorHit]:
    return [
        VectorHit(id=item, score=score)
        for item, score in sorted(
            scores.items(), key=lambda pair: (-pair[1], pair[0])
        )[:top_k]
    ]


def _entity_degrees(relations: list[LightRagRelation]) -> dict[str, int]:
    degrees: dict[str, int] = {}
    for relation in relations:
        degrees[relation.source_entity_id] = (
            degrees.get(relation.source_entity_id, 0) + 1
        )
        degrees[relation.target_entity_id] = (
            degrees.get(relation.target_entity_id, 0) + 1
        )
    return degrees


def _relations_by_entity(
    relations: list[LightRagRelation],
) -> dict[str, list[LightRagRelation]]:
    index: dict[str, list[LightRagRelation]] = {}
    for relation in relations:
        index.setdefault(relation.source_entity_id, []).append(relation)
        if relation.target_entity_id != relation.source_entity_id:
            index.setdefault(relation.target_entity_id, []).append(relation)
    return index


def _cap_source_ids(source_ids: Iterable[str], limit: int) -> list[str]:
    unique = list(dict.fromkeys(item for item in source_ids if item))
    return unique[-limit:]


def _canonical_name(value: str) -> str:
    return " ".join((value or "").casefold().split())
