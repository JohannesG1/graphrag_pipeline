from __future__ import annotations

import math
import os
import re
import threading
import time
from typing import Iterable, Protocol

from neo4j.exceptions import TransientError

from db.DbConnection import Neo4jConnection, getDbConnection

from .chunk_vector_cache import ChunkVectorCache
from .models import (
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


CANONICAL_NAME_INDEX = "lightrag_entity_canonical_name"
RELATION_ID_INDEX = "lightrag_relation_light_rag_id"
RELATION_EMBEDDING_PROPERTY = "embedding"
RELATION_TRIPLE_EMBEDDING_PROPERTY = "tripleEmbedding"
_RELATION_VECTOR_INDEXES = {
    RELATION_EMBEDDING_PROPERTY: "lightrag_native_relation_embedding",
    RELATION_TRIPLE_EMBEDDING_PROPERTY: "lightrag_native_relation_triple_embedding",
}


class LightRagStorage(Protocol):
    def initialize_schema(self) -> None: ...
    def has_document(self, document_id: str) -> bool: ...
    def mark_document_pending(self, document: LightRagDocument) -> None: ...
    def upsert_chunks(
        self, document: LightRagDocument, chunks: list[LightRagChunk]
    ) -> None: ...
    def mark_document_complete(self, document: LightRagDocument) -> None: ...
    def mark_document_failed(
        self, document: LightRagDocument, error_message: str
    ) -> None: ...
    def get_document_status(
        self, document_id: str
    ) -> LightRagDocumentStatus | None: ...
    def update_deletion_metadata(
        self, document_id: str, metadata: LightRagDeletionMetadata
    ) -> None: ...
    def get_entity(self, entity_id: str) -> LightRagEntity | None: ...
    def find_entity_by_name(self, name: str) -> LightRagEntity | None: ...
    def get_relation(self, relation_id: str) -> LightRagRelation | None: ...
    def upsert_entity(self, entity: LightRagEntity) -> None: ...
    def upsert_relation(self, relation: LightRagRelation) -> None: ...
    def search_entities(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]: ...
    def search_relations(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]: ...
    def search_relation_triples(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]: ...
    def search_chunks_by_vector(
        self, query_embedding: list[float], top_k: int
    ) -> list[VectorHit]: ...
    def get_entities(self, entity_ids: Iterable[str]) -> list[LightRagEntity]: ...
    def get_relations(self, relation_ids: Iterable[str]) -> list[LightRagRelation]: ...
    def get_relations_for_entities(
        self, entity_ids: Iterable[str], limit: int, use_specificity: bool = False
    ) -> list[LightRagRelation]: ...
    def get_chunks(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]: ...
    def get_chunk_texts(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]: ...
    def score_chunks(
        self, chunk_ids: Iterable[str], query_embedding: list[float]
    ) -> dict[str, float | None]: ...
    def get_relation_descriptions(self, pairs: list[tuple[str, str]]) -> dict[frozenset[str], str]: ...
    def get_graph_chunk_candidates(
        self,
        entity_ids: Iterable[str],
        relation_ids: Iterable[str],
        query_embedding: list[float],
        chunks_per_entity: int,
        chunks_per_relation: int,
        max_candidates: int,
    ) -> list[GraphChunkCandidate]: ...


class Neo4jLightRagStorage:
    """LightRAG adapter over the project's existing Neo4j graph.

    No LightRagEntity/LightRagChunk/LightRagRelation nodes are created. The
    adapter reads and enriches the shared Entity, Chunk and Document nodes and
    represents LightRAG relations as native RELATED relationships.
    """

    def __init__(
        self,
        connection: Neo4jConnection,
        embedding_dimensions: int = 2560,
        max_source_ids_per_entity: int = 300,
        max_source_ids_per_relation: int = 300,
    ) -> None:
        if embedding_dimensions < 1:
            raise ValueError("embedding_dimensions must be at least 1")
        _validate_source_limits(
            max_source_ids_per_entity, max_source_ids_per_relation
        )
        self.connection = connection
        self.embedding_dimensions = embedding_dimensions
        self.max_source_ids_per_entity = max_source_ids_per_entity
        self.max_source_ids_per_relation = max_source_ids_per_relation
        self._relationship_index_available: dict[str, bool] = {
            name: False for name in _RELATION_VECTOR_INDEXES
        }
        # None = noch nicht geprueft; siehe _canonical_name_index_covers_all.
        self._canonical_name_coverage: bool | None = None
        self._canonical_name_lock = threading.Lock()
        self._chunk_vectors = ChunkVectorCache(connection)
        self.initialize_schema()

    def initialize_schema(self) -> None:
        statements = [
            "CREATE CONSTRAINT lightrag_generic_document_id IF NOT EXISTS "
            "FOR (d:Document) REQUIRE d.lightRagId IS UNIQUE",
            "CREATE CONSTRAINT lightrag_generic_chunk_id IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.lightRagId IS UNIQUE",
            "CREATE CONSTRAINT lightrag_generic_entity_id IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.lightRagId IS UNIQUE",
            # Ohne diesen Index ist jede Namenssuche ein Label-Scan.
            f"CREATE INDEX {CANONICAL_NAME_INDEX} IF NOT EXISTS "
            "FOR (e:Entity) ON (e.lightRagCanonicalName)",
            # Ohne diesen scannt jede Relationssuche den ganzen Kantensatz.
            f"CREATE INDEX {RELATION_ID_INDEX} IF NOT EXISTS "
            "FOR ()-[r:RELATED]-() ON (r.lightRagId)",
        ]
        for statement in statements:
            self._execute_schema_statement(statement)
        for property_name, index_name in _RELATION_VECTOR_INDEXES.items():
            self._create_relationship_vector_index(property_name, index_name)

    def _create_relationship_vector_index(
        self, property_name: str, index_name: str
    ) -> None:
        try:
            self._execute_schema_statement(
                f"""CREATE VECTOR INDEX {index_name} IF NOT EXISTS
                    FOR ()-[r:RELATED]-() ON (r.{property_name})
                    OPTIONS {{indexConfig: {{
                      `vector.dimensions`: {self.embedding_dimensions},
                      `vector.similarity_function`: 'cosine'
                    }}}}"""
            )
            self._relationship_index_available[property_name] = True
        except Exception:
            # Older Neo4j versions cannot vector-index relationships. Global
            # retrieval then computes cosine over native relationship vectors.
            self._relationship_index_available[property_name] = False

    def _execute_schema_statement(self, statement: str) -> None:
        """Retry transient Neo4j schema-lock conflicts during multi-worker startup."""
        for attempt in range(5):
            try:
                self.connection.execute_query(statement)
                return
            except TransientError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (2**attempt))

    def has_document(self, document_id: str) -> bool:
        rows = self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$id})
               RETURN d.lightRagIndexVersion = $version AS found""",
            {"id": document_id, "version": LIGHTRAG_INDEX_VERSION},
        )
        return bool(rows and rows[0]["found"])

    def _upsert_document_node(self, document: LightRagDocument) -> str:
        matches = self.connection.execute_query(
            """MATCH (d:Document)
               WHERE d.lightRagId=$id
                  OR (d.lightRagId IS NULL AND d.document=$name)
               RETURN elementId(d) AS element_id
               ORDER BY CASE WHEN d.lightRagId=$id THEN 0 ELSE 1 END, element_id
               LIMIT 1""",
            {"id": document.id, "name": document.name},
        )
        if matches:
            selector = "MATCH (d:Document) WHERE elementId(d)=$element_id"
            selector_params = {"element_id": matches[0]["element_id"]}
        else:
            selector = "MERGE (d:Document {lightRagId:$document.id})"
            selector_params = {}
        rows = self.connection.execute_query(
            selector
            + """
               SET d.lightRagId=$document.id,
                   d.document=$document.name,
                   d.lightRagName=$document.name,
                   d.lightRagContentHash=$document.content_hash,
                   d.lightRagContentSummary=$document.content_summary,
                   d.lightRagContentLength=$document.content_length,
                   d.lightRagUrl=coalesce($document.url,d.lightRagUrl),
                   d.lightRagCreatedAt=coalesce(
                     d.lightRagCreatedAt,$document.created_at)
               RETURN elementId(d) AS element_id""",
            {**selector_params, "document": document.model_dump()},
        )
        return rows[0]["element_id"]

    def mark_document_pending(self, document: LightRagDocument) -> None:
        element_id = self._upsert_document_node(document)
        self.connection.execute_query(
            """MATCH (d:Document) WHERE elementId(d)=$element_id
               SET d.lightRagStatus='pending',
                   d.lightRagUpdatedAt=$now,
                   d.lightRagErrorMessage=null,
                   d.lightRagDeletionAttempts=coalesce(
                     d.lightRagDeletionAttempts,0),
                   d.lightRagDeletionFailed=coalesce(
                     d.lightRagDeletionFailed,false)""",
            {"element_id": element_id, "now": utc_now_iso()},
        )

    def upsert_chunks(
        self, document: LightRagDocument, chunks: list[LightRagChunk]
    ) -> None:
        document_element_id = self._upsert_document_node(document)
        self._chunk_vectors.discard(chunk.id for chunk in chunks)
        self.connection.execute_query(
            """MATCH (d:Document) WHERE elementId(d)=$element_id
               SET d.lightRagStatus='processing',
                   d.lightRagUpdatedAt=$now,
                   d.lightRagChunksCount=size($chunk_ids),
                   d.lightRagChunkIds=$chunk_ids,
                   d.lightRagErrorMessage=null""",
            {
                "element_id": document_element_id,
                "now": utc_now_iso(),
                "chunk_ids": [chunk.id for chunk in chunks],
            },
        )

        for chunk in chunks:
            matches = self.connection.execute_query(
                """MATCH (c:Chunk)
                   WHERE c.lightRagId=$chunk.id
                      OR (c.lightRagId IS NULL
                          AND c.document=$chunk.document_name
                          AND coalesce(c.text,'')=$chunk.text)
                   RETURN elementId(c) AS element_id
                   ORDER BY CASE WHEN c.lightRagId=$chunk.id THEN 0 ELSE 1 END,
                            element_id
                   LIMIT 1""",
                {"chunk": chunk.model_dump()},
            )
            if matches:
                chunk_selector = "MATCH (c:Chunk) WHERE elementId(c)=$chunk_element_id"
                chunk_params = {"chunk_element_id": matches[0]["element_id"]}
            else:
                chunk_selector = "MERGE (c:Chunk {lightRagId:$chunk.id})"
                chunk_params = {}
            self.connection.execute_query(
                chunk_selector
                + """
                   SET c.lightRagId=$chunk.id,
                       c.chunkNr=coalesce(c.chunkNr,$chunk.position),
                       c.lightRagPosition=$chunk.position,
                       c.document=$chunk.document_name,
                       c.text=$chunk.text,
                       c.embedding=$chunk.embedding,
                       c.lightRagDocumentId=$chunk.document_id,
                       c.lightRagIndexVersion=$chunk.index_version,
                       c.lightRagUrl=coalesce($chunk.url,c.lightRagUrl)
                   WITH c MATCH (d:Document) WHERE elementId(d)=$document_element_id
                   MERGE (c)-[:PART_OF]->(d)""",
                {
                    **chunk_params,
                    "chunk": chunk.model_dump(),
                    "document_element_id": document_element_id,
                },
            )
        self.connection.execute_query(
            """MATCH (a:Chunk {lightRagDocumentId:$document_id})
               MATCH (b:Chunk {lightRagDocumentId:$document_id})
               WHERE b.lightRagPosition = a.lightRagPosition + 1
               MERGE (a)-[:next]->(b)""",
            {"document_id": document.id},
        )

    def mark_document_complete(self, document: LightRagDocument) -> None:
        self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$document.id})
               SET d.document=$document.name,
                   d.lightRagName=$document.name,
                   d.lightRagContentHash=$document.content_hash,
                   d.lightRagIndexVersion=$document.index_version,
                   d.lightRagStatus='processed',
                   d.lightRagUpdatedAt=$now,
                   d.lightRagErrorMessage=null""",
            {"document": document.model_dump(), "now": utc_now_iso()},
        )

    def mark_document_failed(
        self, document: LightRagDocument, error_message: str
    ) -> None:
        element_id = self._upsert_document_node(document)
        self.connection.execute_query(
            """MATCH (d:Document) WHERE elementId(d)=$element_id
               SET d.lightRagStatus='failed',
                   d.lightRagUpdatedAt=$now,
                   d.lightRagErrorMessage=$error_message""",
            {
                "element_id": element_id,
                "now": utc_now_iso(),
                "error_message": error_message,
            },
        )

    def get_document_status(
        self, document_id: str
    ) -> LightRagDocumentStatus | None:
        rows = self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$id})
               OPTIONAL MATCH (c:Chunk)-[:PART_OF]->(d)
               WITH d,collect(DISTINCT coalesce(
                 c.lightRagId,elementId(c))) AS linked_chunk_ids
               RETURN d.lightRagId AS document_id,
                      coalesce(d.lightRagName,d.document,'') AS name,
                      coalesce(d.lightRagContentHash,'') AS content_hash,
                      coalesce(d.lightRagContentSummary,'') AS content_summary,
                      toInteger(coalesce(d.lightRagContentLength,0)) AS content_length,
                      coalesce(d.lightRagStatus,
                        CASE WHEN d.lightRagIndexVersion=$version
                             THEN 'processed' ELSE 'failed' END) AS status,
                      coalesce(d.lightRagCreatedAt,d.lightRagUpdatedAt,$now)
                        AS created_at,
                      coalesce(d.lightRagUpdatedAt,d.lightRagCreatedAt,$now)
                        AS updated_at,
                      toInteger(coalesce(d.lightRagChunksCount,
                        size(d.lightRagChunkIds),size(linked_chunk_ids),0))
                        AS chunks_count,
                      coalesce(d.lightRagChunkIds,linked_chunk_ids,[]) AS chunk_ids,
                      d.lightRagErrorMessage AS error_message,
                      d.lightRagDeletionRequestedAt AS deletion_requested_at,
                      d.lightRagDeletionLastAttemptAt AS deletion_last_attempt_at,
                      d.lightRagDeletionCompletedAt AS deletion_completed_at,
                      toInteger(coalesce(d.lightRagDeletionAttempts,0))
                        AS deletion_attempts,
                      coalesce(d.lightRagDeletionFailed,false) AS deletion_failed,
                      d.lightRagDeletionFailureStage AS deletion_failure_stage,
                      d.lightRagDeletionErrorMessage AS deletion_error_message""",
            {
                "id": document_id,
                "version": LIGHTRAG_INDEX_VERSION,
                "now": utc_now_iso(),
            },
        )
        return _document_status_from_row(rows[0]) if rows else None

    def update_deletion_metadata(
        self, document_id: str, metadata: LightRagDeletionMetadata
    ) -> None:
        rows = self.connection.execute_query(
            """MATCH (d:Document {lightRagId:$id})
               SET d.lightRagDeletionRequestedAt=$deletion.requested_at,
                   d.lightRagDeletionLastAttemptAt=$deletion.last_attempt_at,
                   d.lightRagDeletionCompletedAt=$deletion.completed_at,
                   d.lightRagDeletionAttempts=$deletion.attempts,
                   d.lightRagDeletionFailed=$deletion.failed,
                   d.lightRagDeletionFailureStage=$deletion.failure_stage,
                   d.lightRagDeletionErrorMessage=$deletion.error_message,
                   d.lightRagUpdatedAt=$now
               RETURN d.lightRagId AS id""",
            {
                "id": document_id,
                "deletion": metadata.model_dump(),
                "now": utc_now_iso(),
            },
        )
        if not rows:
            raise KeyError(f"Unknown LightRAG document: {document_id}")

    def _canonical_name_index_covers_all(self) -> bool:
        """Deckt der Index jede Entitaet ab, ist ein leerer Seek endgueltig.

        Solange auch nur ein benannter Knoten `lightRagCanonicalName` nicht
        traegt, muss die Namenssuche weiter auf den alten Scanpfad
        zurueckfallen. Knoten ohne `name` zaehlen nicht mit: fuer sie ergab auch
        der alte Ausdruck `coalesce(..., toLower(trim(e.name)))` null und traf
        damit nie. Die Antwort aendert sich nur durch
        `tools/backfill_canonical_names.py` und wird je Prozess einmal
        ermittelt. Fehlt die Migration, bricht die Abfrage beim ersten Treffer
        ab; nur der bestaetigende Fall kostet einmalig einen vollen Scan.
        """
        if self._canonical_name_coverage is not None:
            return self._canonical_name_coverage
        with self._canonical_name_lock:
            if self._canonical_name_coverage is None:
                rows = self.connection.execute_query(
                    "MATCH (e:Entity) "
                    "WHERE e.lightRagCanonicalName IS NULL AND e.name IS NOT NULL "
                    "RETURN elementId(e) AS element_id LIMIT 1"
                )
                self._canonical_name_coverage = not rows
            return self._canonical_name_coverage

    def get_entity(self, entity_id: str) -> LightRagEntity | None:
        """Erst der Seek auf `lightRagId`, der elementId-Zweig nur wenn moeglich.

        Als ein `OR` formuliert kann Neo4j den Unique-Constraint nicht nutzen
        und scannt alle Entity-Knoten. Getrennt bleibt das Ergebnis dasselbe:
        eine `stable_id` hat nie das Format einer elementId, der zweite Zweig
        haette fuer sie also ohnehin nie getroffen.
        """
        params = _migration_read_params(
            {"id": entity_id, "version": LIGHTRAG_INDEX_VERSION}
        )
        rows = self.connection.execute_query(
            _ENTITY_RETURN_QUERY(
                "WHERE e.lightRagId=$id", include_embedding=False
            ),
            params,
        )
        if not rows and not _is_stable_id(entity_id):
            rows = self.connection.execute_query(
                _ENTITY_RETURN_QUERY(
                    "WHERE elementId(e)=$id", include_embedding=False
                ),
                params,
            )
        return _entity_from_row(rows[0]) if rows else None

    def find_entity_by_name(self, name: str) -> LightRagEntity | None:
        """Seek ueber `lightRagCanonicalName`, Scanpfad nur bei Luecken im Index.

        Der dynamische Property-Zugriff und das `coalesce` der alten Fassung
        schliessen jeden Index aus. Der Rueckfall deckt weiterhin Knoten ab, die
        die Property nicht tragen; sobald der Index vollstaendig ist, ist ein
        leerer Seek endgueltig und der Scan entfaellt ganz.
        """
        params = _migration_read_params({
            "canonical": _canonical_name(name),
            "version": LIGHTRAG_INDEX_VERSION,
        })
        rows = self.connection.execute_query(
            _ENTITY_RETURN_QUERY(
                "WHERE e.lightRagCanonicalName=$canonical",
                include_embedding=False,
            ) + " ORDER BY light_rag_priority, id LIMIT 1",
            params,
        )
        if not rows and not self._canonical_name_index_covers_all():
            rows = self.connection.execute_query(
                _ENTITY_RETURN_QUERY(
                    "WHERE coalesce(e[$canonical_name_property],"
                    "toLower(trim(e.name)))=$canonical",
                    include_embedding=False,
                ) + " ORDER BY light_rag_priority, id LIMIT 1",
                params,
            )
        return _entity_from_row(rows[0]) if rows else None

    def get_relation(self, relation_id: str) -> LightRagRelation | None:
        """Wie `get_entity`, nur ueber den RELATED-Kantensatz.

        Das `OR` kostete hier am meisten: ohne Seek scannt Neo4j jede Kante samt
        ihren beiden 2560-dimensionalen Vektoren.
        """
        params = _migration_read_params(
            {"id": relation_id, "version": LIGHTRAG_INDEX_VERSION}
        )
        rows = self.connection.execute_query(
            _RELATION_RETURN_QUERY(
                "WHERE r.lightRagId=$id",
                include_embedding=False,
                relationship_types=":RELATED",
            ),
            params,
        )
        if not rows and not _is_stable_id(relation_id):
            rows = self.connection.execute_query(
                _RELATION_RETURN_QUERY(
                    "WHERE elementId(r)=$id", include_embedding=False
                ),
                params,
            )
        return _relation_from_row(rows[0]) if rows else None

    def _find_entity_element_id(self, entity: LightRagEntity) -> str | None:
        """Der Knoten zur Id, ersatzweise der zum kanonischen Namen.

        Die alte Fassung stellte beide Bedingungen als ein `OR` nebeneinander
        und sortierte die Id nach vorn. Nacheinander abgefragt bleibt genau
        diese Rangfolge, aber jeder Schritt ist ein Seek statt eines Scans.
        """
        rows = self.connection.execute_query(
            "MATCH (e:Entity {lightRagId:$id}) "
            "RETURN elementId(e) AS element_id LIMIT 1",
            {"id": entity.id},
        )
        if rows:
            return rows[0]["element_id"]
        canonical = _canonical_name(entity.name)
        rows = self.connection.execute_query(
            "MATCH (e:Entity {lightRagCanonicalName:$canonical}) "
            "RETURN elementId(e) AS element_id ORDER BY element_id LIMIT 1",
            {"canonical": canonical},
        )
        if rows:
            return rows[0]["element_id"]
        if self._canonical_name_index_covers_all():
            return None
        rows = self.connection.execute_query(
            """MATCH (e:Entity)
               WHERE coalesce(e.lightRagCanonicalName,
                              toLower(trim(e.name)))=$canonical
               RETURN elementId(e) AS element_id
               ORDER BY element_id
               LIMIT 1""",
            {"canonical": canonical},
        )
        return rows[0]["element_id"] if rows else None

    def upsert_entity(self, entity: LightRagEntity) -> None:
        element_id = self._find_entity_element_id(entity)
        if element_id is not None:
            selector = "MATCH (e:Entity) WHERE elementId(e)=$element_id"
            params = {"element_id": element_id}
        else:
            selector = "MERGE (e:Entity {lightRagId:$entity.id})"
            params = {}
        self.connection.execute_query(
            selector
            + """
               SET e.lightRagId=$entity.id,
                   e.name=coalesce(e.name,$entity.name),
                   e.lightRagCanonicalName=$canonical,
                   e.embedding=$entity.embedding,
                   e.lightRagIndexVersion=$entity.index_version,
                   e.lightRagDescription=$entity.description,
                    e.lightRagDescriptionFragments=$entity.description_fragments,
                    e.lightRagAllSourceChunkIds=$entity.source_chunk_ids,
                    e.lightRagSourceChunkIds=$visible_source_chunk_ids,
                    e.descriptions=reduce(
                     descriptions=coalesce(e.descriptions,[]),
                     description IN split($entity.description,'\n') |
                     CASE WHEN description IN descriptions THEN descriptions
                          ELSE descriptions + description END)
               FOREACH (entity_type IN CASE WHEN $entity.entity_type IS NULL
                         THEN [] ELSE [$entity.entity_type] END |
                   SET e.lightRagEntityType=entity_type)
               WITH e UNWIND $entity.source_chunk_ids AS chunk_id
               """
            + _chunk_selector(entity.source_chunk_ids)
            + """
               MERGE (e)-[reference:referenced_in]->(c)
               SET reference.occurrenceCount=coalesce(reference.occurrenceCount,1)""",
            {
                **params,
                "entity": entity.model_dump(),
                "canonical": _canonical_name(entity.name),
                "visible_source_chunk_ids": _cap_source_ids(
                    entity.source_chunk_ids,
                    self.max_source_ids_per_entity,
                ),
            },
        )

    def upsert_relation(self, relation: LightRagRelation) -> None:
        """Beide Endpunkte einzeln aufsuchen statt als kartesisches Produkt.

        `MATCH (source:Entity), (target:Entity)` mit je einem `OR` liess Neo4j
        zwei Label-Scans kreuzen - der teuerste Einzelschritt des Schreibpfads.
        """
        self.connection.execute_query(
            entity_selector(
                "source", "$relation.source_entity_id",
                relation.source_entity_id,
            )
            + entity_selector(
                "target", "$relation.target_entity_id",
                relation.target_entity_id,
            )
            + """
               MERGE (source)-[r:RELATED {lightRagId:$relation.id}]->(target)
               SET r.description=$relation.description,
                   r.lightRagDescriptionFragments=$relation.description_fragments,
                   r.keywords=$relation.keywords,
                   r.weight=$relation.weight,
                   r.mentionCount=$relation.mention_count,
                    r.lightRagAllSourceChunkIds=$relation.source_chunk_ids,
                    r.lightRagSourceChunkIds=$visible_source_chunk_ids,
                    r.embedding=$relation.embedding,
                    r.tripleEmbedding=$relation.triple_embedding,
                   r.lightRagIndexVersion=$relation.index_version""",
            {
                "relation": relation.model_dump(),
                "visible_source_chunk_ids": _cap_source_ids(
                    relation.source_chunk_ids,
                    self.max_source_ids_per_relation,
                ),
            },
        )

    def search_entities(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        return self._search_nodes(
            "entity_embedding_cosine", query_embeddings, top_k, min_score,
            collapse_entity_names=True,
        )

    def _search_nodes(
        self, index_name: str, embeddings: list[list[float]], top_k: int,
        min_score: float, collapse_entity_names: bool,
    ) -> list[VectorHit]:
        best: dict[str, float] = {}
        best_by_name: dict[str, tuple[str, float]] = {}
        candidate_pool = top_k * 3 if collapse_entity_names else top_k
        for embedding in embeddings:
            rows = self.connection.execute_query(
                """CALL db.index.vector.queryNodes($index,$top_k,$embedding)
                   YIELD node, score WHERE score >= $min_score
                   RETURN coalesce(node.lightRagId,elementId(node)) AS id,
                          coalesce(node[$canonical_name_property],
                                   toLower(trim(node.name)),elementId(node)) AS canonical,
                          score""",
                _migration_read_params({
                    "index": index_name,
                    "top_k": candidate_pool,
                    "embedding": embedding,
                    "min_score": min_score,
                }),
            )
            for row in rows:
                score = float(row["score"])
                if collapse_entity_names:
                    previous = best_by_name.get(row["canonical"])
                    if previous is None or score > previous[1]:
                        best_by_name[row["canonical"]] = (row["id"], score)
                else:
                    best[row["id"]] = max(score, best.get(row["id"], -1.0))
        if collapse_entity_names:
            best = {item_id: score for item_id, score in best_by_name.values()}
        return _rank_hits(best, top_k)

    def search_relations(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        return self._search_relationships(
            RELATION_EMBEDDING_PROPERTY, query_embeddings, top_k, min_score
        )

    def search_relation_triples(
        self, query_embeddings: list[list[float]], top_k: int, min_score: float
    ) -> list[VectorHit]:
        """Sucht auf den knappen (subject, predicate, object)-Vektoren.

        HippoRAG 2 seedet ueber Query-zu-Tripel-Aehnlichkeit; die lange
        Beschreibung in `r.embedding` verduennt dieses Signal. Relationen aus
        einem Index vor `tripleEmbedding` haben die Property nicht, deshalb
        faellt ein leeres Ergebnis auf die Beschreibungsvektoren zurueck."""
        hits = self._search_relationships(
            RELATION_TRIPLE_EMBEDDING_PROPERTY, query_embeddings, top_k, min_score
        )
        return hits or self.search_relations(query_embeddings, top_k, min_score)

    def _search_relationships(
        self,
        property_name: str,
        query_embeddings: list[list[float]],
        top_k: int,
        min_score: float,
    ) -> list[VectorHit]:
        if not query_embeddings or top_k <= 0:
            return []
        best: dict[str, float] = {}
        indexed_related_relationships = False
        if self._relationship_index_available.get(property_name):
            try:
                for embedding in query_embeddings:
                    rows = self.connection.execute_query(
                        """CALL db.index.vector.queryRelationships(
                             $index,$top_k,$embedding)
                           YIELD relationship, score WHERE score >= $min_score
                           RETURN coalesce(relationship.lightRagId,
                                           elementId(relationship)) AS id, score""",
                        {
                            "index": _RELATION_VECTOR_INDEXES[property_name],
                            "top_k": top_k,
                            "embedding": embedding,
                            "min_score": min_score,
                        },
                    )
                    for row in rows:
                        best[row["id"]] = max(
                            float(row["score"]), best.get(row["id"], -1.0)
                        )
                indexed_related_relationships = True
            except Exception:
                self._relationship_index_available[property_name] = False
        if indexed_related_relationships:
            return _rank_hits(
                {item: score for item, score in best.items() if score >= min_score},
                top_k,
            )
        # Only reached without a usable relationship vector index. This is a
        # full relationship scan that also drags every 2560-dim vector to the
        # client, so it must never run on the indexed path: it used to run
        # unconditionally, filtered by type(r)<>'RELATED'. Since the only
        # Entity->Entity relationship this model creates *is* RELATED, that
        # query could not return a single row - but Neo4j still had to touch
        # every relationship in the graph to prove it, on every request.
        # Invisible on a small test index, a per-request timeout on a full one.
        rows = self.connection.execute_query(
            """MATCH (:Entity)-[r:RELATED]->(:Entity)
               WHERE r[$property] IS NOT NULL
               RETURN coalesce(r.lightRagId,elementId(r)) AS id,
                      r[$property] AS embedding""",
            {"property": property_name},
        )
        for row in rows:
            if not row.get("embedding"):
                continue
            score = max(_cosine(query, row["embedding"]) for query in query_embeddings)
            best[row["id"]] = max(score, best.get(row["id"], -1.0))
        return _rank_hits(
            {item: score for item, score in best.items() if score >= min_score},
            top_k,
        )

    def search_chunks_by_vector(
        self, query_embedding: list[float], top_k: int
    ) -> list[VectorHit]:
        """Independent, graph-unrestricted nearest-neighbour chunk search.

        Mirrors official LightRAG's ``_get_vector_context`` (mix mode): a
        plain ANN lookup against the shared ``chunk_embedding_index`` with no
        entity/relation involvement and no score threshold, so a chunk can
        surface even when the graph retrieval path missed it entirely.
        """
        if not query_embedding or top_k <= 0:
            return []
        rows = self.connection.execute_query(
            """CALL db.index.vector.queryNodes('chunk_embedding_index',$top_k,$embedding)
               YIELD node, score
               RETURN coalesce(node.lightRagId,elementId(node)) AS id, score""",
            {"top_k": top_k, "embedding": query_embedding},
        )
        return _rank_hits({row["id"]: float(row["score"]) for row in rows}, top_k)

    def get_entities(self, entity_ids: Iterable[str]) -> list[LightRagEntity]:
        ids = list(dict.fromkeys(entity_ids))
        if not ids:
            return []
        rows = self.connection.execute_query(
            _ENTITY_RETURN_QUERY(
                "",
                include_sources=True,
                include_embedding=False,
                match_query=_ENTITIES_BY_IDS,
            ),
            _migration_read_params(
                {"ids": ids, "version": LIGHTRAG_INDEX_VERSION}
            ),
        )
        by_id = {row["id"]: _entity_from_row(row) for row in rows}
        return [by_id[item] for item in ids if item in by_id]

    def get_relations(self, relation_ids: Iterable[str]) -> list[LightRagRelation]:
        ids = list(dict.fromkeys(relation_ids))
        if not ids:
            return []
        rows = self.connection.execute_query(
            _RELATION_RETURN_QUERY(
                "",
                include_sources=True,
                include_embedding=False,
                match_query="""CALL {
                    MATCH (source:Entity)-[r:RELATED]->(target:Entity)
                    WHERE r.lightRagId IN $ids
                    RETURN source,r,target
                    UNION
                    MATCH (source:Entity)-[r]->(target:Entity)
                    WHERE elementId(r) IN $ids
                    RETURN source,r,target
                }""",
            ) + ", elementId(r) AS lookup_element_id",
            _migration_read_params(
                {"ids": ids, "version": LIGHTRAG_INDEX_VERSION}
            ),
        )
        resolved = {value for row in rows for value in (row["id"], row.pop("lookup_element_id", None))}
        missing = [item for item in ids if item not in resolved]
        if missing:
            # Legacy relationship types can carry application IDs without a RELATED index.
            rows.extend(self.connection.execute_query(
                _RELATION_RETURN_QUERY(
                    "WHERE r.lightRagId IN $ids", include_embedding=False
                ),
                _migration_read_params({"ids": missing, "version": LIGHTRAG_INDEX_VERSION}),
            ))
        by_id = {row["id"]: _relation_from_row(row) for row in rows}
        return [by_id[item] for item in ids if item in by_id]

    def get_relations_for_entities(
        self, entity_ids: Iterable[str], limit: int, use_specificity: bool = False
    ) -> list[LightRagRelation]:
        ids = list(dict.fromkeys(entity_ids))
        if not ids or limit <= 0:
            return []
        # Default: official LightRAG's degree-preference rule (Kap. 4.1.2) -
        # relations touching high-degree entities win ties, which also means
        # already-collided/hub entities get pulled into more queries. When
        # use_specificity=True this is inverted HippoRAG-style (Node
        # Specificity, s_i = |P_i|^-1): mention_count is already tracked per
        # relation (see _RELATION_RETURN_QUERY) but previously unused in
        # ranking - relations with a *lower* mention_count are more specific
        # and are now preferred instead of high-degree ones.
        #  (Rang 1).
        order_by = (
            "ORDER BY mention_count ASC, id"
            if use_specificity
            else "ORDER BY edge_degree DESC, weight DESC, id"
        )
        # Rangschluessel vor LIMIT, schwere Projektion erst danach.
        rank_key = (
            f"CASE WHEN {_MENTION_COUNT_RAW} < 1 THEN 1 "
            f"ELSE {_MENTION_COUNT_RAW} END AS rank_mentions"
            if use_specificity
            else "COUNT { (source)-[:RELATED]-() } + "
            "COUNT { (target)-[:RELATED]-() } AS rank_degree, "
            "toFloat(coalesce(r.weight,1.0)) AS rank_weight"
        )
        rank_order = (
            "ORDER BY rank_mentions ASC, rank_id"
            if use_specificity
            else "ORDER BY rank_degree DESC, rank_weight DESC, rank_id"
        )
        rows = self.connection.execute_query(
            _RELATION_RETURN_QUERY(
                "",
                include_sources=False,
                include_embedding=False,
                match_query=f"""CALL {{
                        MATCH (seed:Entity) WHERE seed.lightRagId IN $ids
                        RETURN seed
                        UNION
                        MATCH (seed:Entity) WHERE elementId(seed) IN $ids
                        RETURN seed
                    }}
                    MATCH (seed)-[r:RELATED]-(:Entity)
                    WITH DISTINCT r
                    WITH r, startNode(r) AS source, endNode(r) AS target
                    WITH r, source, target,
                         coalesce(r.lightRagId,elementId(r)) AS rank_id,
                         {rank_key}
                    {rank_order} LIMIT $limit""",
            ) + f" {order_by} LIMIT $limit",
            _migration_read_params({
                "ids": ids,
                "limit": limit,
                "version": LIGHTRAG_INDEX_VERSION,
            }),
        )
        return [_relation_from_row(row) for row in rows]

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]:
        return self._get_chunks(chunk_ids, include_embeddings=True)

    def get_chunk_texts(self, chunk_ids: Iterable[str]) -> list[LightRagChunk]:
        return self._get_chunks(chunk_ids, include_embeddings=False)

    def warm_up_chunk_vectors(self) -> None:
        """Startet das Laden der Chunkvektoren, ohne auf das Ende zu warten."""
        self._chunk_vectors.ensure_loading()

    def score_chunks(
        self, chunk_ids: Iterable[str], query_embedding: list[float]
    ) -> dict[str, float | None]:
        """Kosinus je gefundenem Chunk wie `clamped_cosine`, ohne Vektoren zu uebertragen.

        Bekannte Chunks rechnet `ChunkVectorCache` im Speicher, der Rest laeuft
        in Neo4j: dort liefert `vector.similarity.cosine` `(1 + cos) / 2`,
        zurueckgerechnet und geklemmt ergibt das die Rohskala des Python-Pfads.
        Fehlende Chunks fehlen im Ergebnis, Chunks ohne passenden Vektor
        tragen `None`.
        """
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        self._chunk_vectors.ensure_loading()
        if not self._chunk_vectors.ready:
            return self._score_chunks_in_db(ids, query_embedding)
        scores, missing = self._chunk_vectors.score(ids, query_embedding)
        if missing:
            scores.update(self._score_chunks_in_db(missing, query_embedding))
        return scores

    def _score_chunks_in_db(
        self, ids: list[str], query_embedding: list[float]
    ) -> dict[str, float | None]:
        rows = self.connection.execute_query(
            """UNWIND $ids AS requested_id
               CALL {
                 WITH requested_id
                 MATCH (c:Chunk {lightRagId:requested_id}) RETURN c
                 UNION
                 WITH requested_id
                 MATCH (c:Chunk) WHERE elementId(c)=requested_id RETURN c
               }
               WITH requested_id,c,
                    coalesce(c.lightRagId,elementId(c)) AS id
               WHERE id=requested_id
               RETURN id,
                      CASE
                        WHEN size($query_embedding)=0
                          OR c.embedding IS NULL
                          OR size(c.embedding) <> size($query_embedding)
                        THEN null
                        ELSE vector.similarity.cosine(
                               c.embedding,$query_embedding)
                      END AS similarity""",
            {"ids": ids, "query_embedding": query_embedding},
        )
        return {
            row["id"]: (
                None
                if row["similarity"] is None
                else max(0.0, min(1.0, 2.0 * float(row["similarity"]) - 1.0))
            )
            for row in rows
        }

    def get_relation_descriptions(self, pairs: list[tuple[str, str]]) -> dict[frozenset[str], str]:
        if not pairs:
            return {}
        rows = self.connection.execute_query(
            """UNWIND $pairs AS pair
               CALL {
                 WITH pair
                 MATCH (source:Entity {lightRagId:pair[0]}) RETURN source
                 UNION
                 WITH pair
                 MATCH (source:Entity) WHERE elementId(source)=pair[0]
                 RETURN source
               }
               CALL {
                 WITH pair
                 MATCH (target:Entity {lightRagId:pair[1]}) RETURN target
                 UNION
                 WITH pair
                 MATCH (target:Entity) WHERE elementId(target)=pair[1]
                 RETURN target
               }
               MATCH (source)-[r:RELATED]-(target)
               WITH pair,r ORDER BY toFloat(coalesce(r.weight,1.0)) DESC,
                    coalesce(r.lightRagId,elementId(r)) ASC
               WITH pair,head(collect(r)) AS r
               RETURN pair,coalesce(r.keywords,[]) AS keywords,
                      coalesce(r.description,type(r)) AS description""",
            {"pairs": [list(pair) for pair in dict.fromkeys(tuple(sorted(pair)) for pair in pairs)]},
        )
        return {
            frozenset(row["pair"]): ", ".join(row["keywords"]) or row["description"]
            for row in rows
        }

    def _get_chunks(self, chunk_ids: Iterable[str], *, include_embeddings: bool) -> list[LightRagChunk]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        embedding_projection = "coalesce(c.embedding,[])" if include_embeddings else "[]"
        rows = self.connection.execute_query(
            f"""CALL {{
                 MATCH (c:Chunk) WHERE c.lightRagId IN $ids RETURN c
                 UNION
                 MATCH (c:Chunk) WHERE elementId(c) IN $ids RETURN c
               }}
               RETURN coalesce(c.lightRagId,elementId(c)) AS id,
                      coalesce(c.lightRagDocumentId,c.document) AS document_id,
                      coalesce(c.document,'') AS document_name,
                      coalesce(c.lightRagPosition,c.chunkNr,0) AS position,
                      coalesce(c.text,'') AS text,
                       {embedding_projection} AS embedding,
                      coalesce(c.lightRagIndexVersion,$version) AS index_version,
                      c.lightRagUrl AS url""",
            {"ids": ids, "version": LIGHTRAG_INDEX_VERSION},
        )
        chunks = [LightRagChunk.model_validate(row) for row in rows]
        by_id = {chunk.id: chunk for chunk in chunks}
        return [by_id[item] for item in ids if item in by_id]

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

        if ordered_entity_ids:
            rows.extend(
                self.connection.execute_query(
                    f"""UNWIND $item_ids AS item_id
                       {_ENTITY_BY_ITEM}
                       WITH item_id,e
                       WHERE size(coalesce(
                           e[$source_chunk_ids_property],[])) > 0
                       UNWIND e[$source_chunk_ids_property] AS source_chunk_id
                       {_CHUNK_BY_SOURCE}
                       WITH item_id,c,
                            CASE
                              WHEN c.embedding IS NULL
                                OR size(c.embedding) <> size($query_embedding)
                              THEN null
                              ELSE vector.similarity.cosine(
                                     c.embedding,$query_embedding)
                            END AS vector_score
                       WITH item_id,c,vector_score,
                            coalesce(c.lightRagId,elementId(c)) AS chunk_id
                       ORDER BY item_id,vector_score DESC,
                                coalesce(c.lightRagPosition,c.chunkNr,0),chunk_id
                       WITH item_id,
                            collect({{chunk_id:chunk_id,
                                     vector_score:vector_score}})
                              [..$per_item_limit] AS candidates
                       UNWIND candidates AS candidate
                       RETURN item_id AS supporting_item_id,
                              candidate.chunk_id AS chunk_id,
                              candidate.vector_score AS vector_score""",
                    {
                        "item_ids": ordered_entity_ids,
                        "query_embedding": query_embedding,
                        "per_item_limit": chunks_per_entity,
                        "source_chunk_ids_property": "lightRagSourceChunkIds",
                    },
                )
            )
            rows.extend(
                self.connection.execute_query(
                    f"""UNWIND $item_ids AS item_id
                       {_ENTITY_BY_ITEM}
                       WITH item_id,e
                       WHERE size(coalesce(
                           e[$source_chunk_ids_property],[]))=0
                       MATCH (e)-[:referenced_in]->(c:Chunk)
                       WITH item_id,c,
                            CASE
                              WHEN c.embedding IS NULL
                                OR size(c.embedding) <> size($query_embedding)
                              THEN null
                              ELSE vector.similarity.cosine(
                                     c.embedding,$query_embedding)
                            END AS vector_score
                       WITH item_id,c,vector_score,
                            coalesce(c.lightRagId,elementId(c)) AS chunk_id
                       ORDER BY item_id,vector_score DESC,
                                coalesce(c.lightRagPosition,c.chunkNr,0),chunk_id
                       WITH item_id,
                            collect({{chunk_id:chunk_id,
                                     vector_score:vector_score}})
                              [..$per_item_limit] AS candidates
                       UNWIND candidates AS candidate
                       RETURN item_id AS supporting_item_id,
                              candidate.chunk_id AS chunk_id,
                              candidate.vector_score AS vector_score""",
                    {
                        "item_ids": ordered_entity_ids,
                        "query_embedding": query_embedding,
                        "per_item_limit": chunks_per_entity,
                        "source_chunk_ids_property": "lightRagSourceChunkIds",
                    },
                )
            )

        if ordered_relation_ids:
            relation_params = {
                "item_ids": ordered_relation_ids,
                "query_embedding": query_embedding,
                "per_item_limit": chunks_per_relation,
                "source_chunk_ids_property": "lightRagSourceChunkIds",
            }
            rows.extend(
                self.connection.execute_query(
                    f"""UNWIND $item_ids AS item_id
                       {_RELATION_BY_ITEM}
                       WITH item_id,source,r,target
                       WHERE size(coalesce(
                           r[$source_chunk_ids_property],[])) > 0
                       UNWIND r[$source_chunk_ids_property] AS source_chunk_id
                       {_CHUNK_BY_SOURCE}
                       WITH item_id,c,
                            CASE
                              WHEN c.embedding IS NULL
                                OR size(c.embedding) <> size($query_embedding)
                              THEN null
                              ELSE vector.similarity.cosine(
                                     c.embedding,$query_embedding)
                            END AS vector_score
                       WITH item_id,c,vector_score,
                            coalesce(c.lightRagId,elementId(c)) AS chunk_id
                       ORDER BY item_id,vector_score DESC,
                                coalesce(c.lightRagPosition,c.chunkNr,0),chunk_id
                       WITH item_id,
                            collect({{chunk_id:chunk_id,
                                     vector_score:vector_score}})
                              [..$per_item_limit] AS candidates
                       UNWIND candidates AS candidate
                       RETURN item_id AS supporting_item_id,
                              candidate.chunk_id AS chunk_id,
                              candidate.vector_score AS vector_score""",
                    relation_params,
                )
            )
            rows.extend(
                self.connection.execute_query(
                    f"""UNWIND $item_ids AS item_id
                       {_RELATION_BY_ITEM}
                       WITH item_id,source,r,target
                       WHERE size(coalesce(
                           r[$source_chunk_ids_property],[]))=0
                       MATCH (source)-[:referenced_in]->(c:Chunk)
                             <-[:referenced_in]-(target)
                       WITH item_id,c,
                            CASE
                              WHEN c.embedding IS NULL
                                OR size(c.embedding) <> size($query_embedding)
                              THEN null
                              ELSE vector.similarity.cosine(
                                     c.embedding,$query_embedding)
                            END AS vector_score
                       WITH item_id,c,vector_score,
                            coalesce(c.lightRagId,elementId(c)) AS chunk_id
                       ORDER BY item_id,vector_score DESC,
                                coalesce(c.lightRagPosition,c.chunkNr,0),chunk_id
                       WITH item_id,
                            collect({{chunk_id:chunk_id,
                                     vector_score:vector_score}})
                              [..$per_item_limit] AS candidates
                       UNWIND candidates AS candidate
                       RETURN item_id AS supporting_item_id,
                              candidate.chunk_id AS chunk_id,
                              candidate.vector_score AS vector_score""",
                    relation_params,
                )
            )

        return _merge_graph_chunk_candidates(
            rows,
            [*ordered_entity_ids, *ordered_relation_ids],
            max_candidates,
        )


def clamped_cosine(left: list[float], right: list[float]) -> float | None:
    """Kosinus auf [0, 1] geklemmt; `None` bei fehlendem, ungleich langem oder Nullvektor."""
    if not left or not right or len(left) != len(right):
        return None
    denominator = math.sqrt(
        sum(value * value for value in left)
        * sum(value * value for value in right)
    )
    if denominator == 0.0:
        return None
    return max(
        0.0,
        min(1.0, sum(a * b for a, b in zip(left, right)) / denominator),
    )


# Je Id zwei Seeks statt eines Label- bzw. Kantenscans; nur RELATED traegt lightRagId.
_ENTITIES_BY_IDS = """CALL {
                 MATCH (e:Entity) WHERE e.lightRagId IN $ids RETURN e
                 UNION
                 MATCH (e:Entity) WHERE elementId(e) IN $ids RETURN e
               }"""
_ENTITY_BY_ITEM = """CALL {
                         WITH item_id
                         MATCH (e:Entity {lightRagId:item_id})
                         RETURN e
                         UNION
                         WITH item_id
                         MATCH (e:Entity) WHERE elementId(e)=item_id
                         RETURN e
                       }"""
_CHUNK_BY_SOURCE = """CALL {
                         WITH source_chunk_id
                         MATCH (c:Chunk {lightRagId:source_chunk_id})
                         RETURN c
                         UNION
                         WITH source_chunk_id
                         MATCH (c:Chunk) WHERE elementId(c)=source_chunk_id
                         RETURN c
                       }"""
_RELATION_BY_ITEM = """CALL {
                         WITH item_id
                         MATCH (source:Entity)-[r:RELATED {lightRagId:item_id}]->(target:Entity)
                         RETURN source,r,target
                         UNION
                         WITH item_id
                         MATCH (source:Entity)-[r]->(target:Entity)
                         WHERE elementId(r)=item_id AND r.lightRagId IS NULL
                         RETURN source,r,target
                       }"""


def _ENTITY_RETURN_QUERY(
    where: str,
    include_sources: bool = True,
    include_embedding: bool = True,
    match_query: str = "MATCH (e:Entity)",
) -> str:
    if include_sources:
        # Die Chunk-Kanten nur expandieren, wenn die Property leer ist; Hubs haben Tausende.
        source_context = """WITH e,
                    CASE
                      WHEN size(coalesce(
                             e[$all_source_chunk_ids_property],[])) > 0
                      THEN e[$all_source_chunk_ids_property]
                      ELSE COLLECT {
                        MATCH (e)-[:referenced_in]->(chunk:Chunk)
                        RETURN DISTINCT coalesce(
                          chunk.lightRagId,elementId(chunk))
                      }
                    END AS source_chunk_ids"""
        source_expression = "source_chunk_ids"
    else:
        source_context = ""
        source_expression = "[]"
    # Der Schreibpfad berechnet den Vektor ohnehin neu; 2560 Floats je Treffer
    # ueber Bolt zu ziehen ist dort reine Last.
    embedding_expression = (
        "coalesce(e.embedding,[])" if include_embedding else "[]"
    )
    return f"""{match_query} {where}
               {source_context}
               RETURN coalesce(e.lightRagId,elementId(e)) AS id,
                      coalesce(e.name,'') AS name,
                      coalesce(e[$typed_primary_type_property],
                               e[$ontology_primary_type_property],
                               e[$entity_type_property]) AS entity_type,
                      coalesce(e[$description_property],
                               reduce(text='', value IN coalesce(e.descriptions,[]) |
                                 text + CASE WHEN text='' THEN '' ELSE '\\n' END + value),
                               e.description,'') AS description,
                      coalesce(e[$description_fragments_property],[])
                        AS description_fragments,
                      {source_expression} AS source_chunk_ids,
                      {embedding_expression} AS embedding,
                      coalesce(e[$index_version_property],$version) AS index_version,
                      CASE WHEN e.lightRagId IS NULL THEN 1 ELSE 0 END
                        AS light_rag_priority"""


# RELATED verbindet immer zwei Entitaeten; mentionCount wie in `_RELATION_RETURN_QUERY` ohne Quellen.
_MENTION_COUNT_RAW = (
    "toInteger(coalesce(r[$mention_count_property],"
    "size(coalesce(r[$all_source_chunk_ids_property],"
    "r[$source_chunk_ids_property],[])),1))"
)


def _RELATION_RETURN_QUERY(
    where: str,
    include_sources: bool = True,
    include_embedding: bool = True,
    relationship_types: str = "",
    match_query: str | None = None,
) -> str:
    if include_sources:
        source_context = """WITH source,target,r,
                    CASE WHEN size(coalesce(
                               r[$all_source_chunk_ids_property],[])) > 0
                         THEN r[$all_source_chunk_ids_property]
                         WHEN size(coalesce(
                                r[$source_chunk_ids_property],[])) > 0
                         THEN r[$source_chunk_ids_property]
                         WHEN size(coalesce(
                                r[$typed_source_chunk_ids_property],[])) > 0
                         THEN r[$typed_source_chunk_ids_property]
                         ELSE COLLECT {
                             MATCH (source)-[:referenced_in]->(chunk:Chunk)
                                   <-[:referenced_in]-(target)
                             RETURN DISTINCT coalesce(chunk.lightRagId,elementId(chunk)) AS chunk_id
                         } END AS chunk_ids"""
        source_expression = "chunk_ids"
        source_count_expression = "size(chunk_ids)"
    else:
        source_context = ""
        source_expression = "[]"
        source_count_expression = (
            "size(coalesce(r[$all_source_chunk_ids_property],"
            "r[$source_chunk_ids_property],[]))"
        )
    embedding_expression = (
        "coalesce(r.embedding,[])" if include_embedding else "[]"
    )
    match_query = match_query or f"MATCH (source:Entity)-[r{relationship_types}]->(target:Entity)"
    return f"""{match_query} {where}
               {source_context}
               RETURN coalesce(r.lightRagId,elementId(r)) AS id,
                      coalesce(source.lightRagId,elementId(source)) AS source_entity_id,
                      coalesce(target.lightRagId,elementId(target)) AS target_entity_id,
                      coalesce(source.name,'') AS source_name,
                      coalesce(target.name,'') AS target_name,
                      coalesce(r.description,type(r)) AS description,
                      coalesce(r[$description_fragments_property],[])
                        AS description_fragments,
                      coalesce(r[$keywords_property],[]) AS keywords,
                      type(r) AS native_type,
                      COUNT {{ (source)-[:RELATED]-() }} +
                        COUNT {{ (target)-[:RELATED]-() }} AS edge_degree,
                      toFloat(coalesce(r.weight,1.0)) AS weight,
                      CASE
                        WHEN toInteger(coalesce(r[$mention_count_property],
                                               {source_count_expression},1)) < 1
                        THEN 1
                        ELSE toInteger(coalesce(r[$mention_count_property],
                                               {source_count_expression},1))
                      END AS mention_count,
                      {source_expression} AS source_chunk_ids,
                      {embedding_expression} AS embedding,
                      coalesce(r[$index_version_property],$version) AS index_version"""


def _entity_from_row(row: dict) -> LightRagEntity:
    return LightRagEntity.model_validate(row)


def _document_status_from_row(row: dict) -> LightRagDocumentStatus:
    data = dict(row)
    data["deletion"] = LightRagDeletionMetadata(
        requested_at=data.pop("deletion_requested_at", None),
        last_attempt_at=data.pop("deletion_last_attempt_at", None),
        completed_at=data.pop("deletion_completed_at", None),
        attempts=data.pop("deletion_attempts", 0),
        failed=data.pop("deletion_failed", False),
        failure_stage=data.pop("deletion_failure_stage", None),
        error_message=data.pop("deletion_error_message", None),
    )
    return LightRagDocumentStatus.model_validate(data)


def _relation_from_row(row: dict) -> LightRagRelation:
    data = dict(row)
    if isinstance(data.get("keywords"), str):
        data["keywords"] = [
            item.strip() for item in data["keywords"].split(",") if item.strip()
        ]
    data["source_chunk_ids"] = [
        item for item in data.get("source_chunk_ids", []) if item is not None
    ]
    return LightRagRelation.model_validate(data)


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
            {
                "supporting_item_ids": [],
                "vector_score": None,
            },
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
            -(
                candidate.vector_score
                if candidate.vector_score is not None
                else 0.0
            ),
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


def _rank_hits(scores: dict[str, float], top_k: int) -> list[VectorHit]:
    return [
        VectorHit(id=item, score=score)
        for item, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    denominator = math.sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    if denominator == 0:
        return 0.0
    return max(0.0, min(1.0, sum(x * y for x, y in zip(left, right)) / denominator))


# `stable_id` erzeugt Praefix plus 32 Hexzeichen; eine elementId enthaelt
# immer Doppelpunkte und kann dieses Muster nie treffen.
_STABLE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*-[0-9a-f]{32}$")


def _is_stable_id(value: str) -> bool:
    """Ist die Id von `stable_id`, eruebrigt sich jeder elementId-Zweig."""
    return bool(_STABLE_ID_PATTERN.match(value or ""))


def _chunk_selector(chunk_ids: Iterable[str]) -> str:
    """Seek auf `lightRagId`, solange keine Id eine elementId sein kann.

    Der alte `OR`-Zweig zwang je Quell-Chunk einen Scan ueber alle Chunk-Knoten;
    bei haeufigen Entitaeten war das der Posten, der mit der Zahl der Quellen
    mitwuchs.
    """
    if all(_is_stable_id(chunk_id) for chunk_id in chunk_ids):
        return "MATCH (c:Chunk {lightRagId:chunk_id})"
    return (
        "MATCH (c:Chunk)\n"
        "               WHERE c.lightRagId=chunk_id OR elementId(c)=chunk_id"
    )


def entity_selector(variable: str, parameter: str, entity_id: str) -> str:
    """Ein eigenes MATCH je Entitaet, als Seek wo die Id es zulaesst.

    Mehrere Entitaeten in einem `MATCH (a),(b)` mit je einem `OR` zwingen Neo4j,
    zwei Label-Scans zu kreuzen. Getrennte MATCH-Klauseln auf `lightRagId`
    liefern dasselbe Ergebnis als zwei Index-Seeks. Wird auch von der
    Ontologie-Persistenz verwendet.
    """
    if _is_stable_id(entity_id):
        return (
            f"MATCH ({variable}:Entity {{lightRagId:{parameter}}})\n"
            "               "
        )
    return (
        f"MATCH ({variable}:Entity)\n"
        f"               WHERE {variable}.lightRagId={parameter}\n"
        f"                  OR elementId({variable})={parameter}\n"
        "               WITH * "
    )


def _canonical_name(value: str) -> str:
    return " ".join((value or "").casefold().split())


def _migration_read_params(params: dict) -> dict:
    """Use runtime property keys so Neo4j stays quiet on pre-v4 data."""
    return {
        **params,
        "description_property": "lightRagDescription",
        "description_fragments_property": "lightRagDescriptionFragments",
        "all_source_chunk_ids_property": "lightRagAllSourceChunkIds",
        "source_chunk_ids_property": "lightRagSourceChunkIds",
        "typed_source_chunk_ids_property": "typedSourceChunkIds",
        "canonical_name_property": "lightRagCanonicalName",
        "typed_primary_type_property": "typedPrimaryType",
        "ontology_primary_type_property": "indexingOntologyPrimaryType",
        "entity_type_property": "lightRagEntityType",
        "index_version_property": "lightRagIndexVersion",
        "keywords_property": "keywords",
        "mention_count_property": "mentionCount",
    }


def _validate_source_limits(entity_limit: int, relation_limit: int) -> None:
    if entity_limit < 1:
        raise ValueError("max_source_ids_per_entity must be positive")
    if relation_limit < 1:
        raise ValueError("max_source_ids_per_relation must be positive")


def _cap_source_ids(source_ids: Iterable[str], limit: int) -> list[str]:
    """FIFO cap: retain the newest graph-visible IDs in stable order."""
    unique = list(dict.fromkeys(item for item in source_ids if item))
    return unique[-limit:]


_LIGHT_RAG_STORAGE: Neo4jLightRagStorage | None = None
_LIGHT_RAG_STORAGE_LOCK = threading.Lock()


def get_light_rag_storage() -> Neo4jLightRagStorage:
    global _LIGHT_RAG_STORAGE
    if _LIGHT_RAG_STORAGE is None:
        with _LIGHT_RAG_STORAGE_LOCK:
            if _LIGHT_RAG_STORAGE is None:
                dimensions = int(
                    os.getenv(
                        "LIGHTRAG_EMBEDDING_DIMENSIONS",
                        os.getenv("EMBEDDING_DIMENSIONS", "2560"),
                    )
                )
                _LIGHT_RAG_STORAGE = Neo4jLightRagStorage(
                    getDbConnection(),
                    embedding_dimensions=dimensions,
                    max_source_ids_per_entity=int(
                        os.getenv("LIGHTRAG_MAX_SOURCE_IDS_PER_ENTITY", "300")
                    ),
                    max_source_ids_per_relation=int(
                        os.getenv("LIGHTRAG_MAX_SOURCE_IDS_PER_RELATION", "300")
                    ),
                )
    return _LIGHT_RAG_STORAGE


def clear_light_rag_storage() -> None:
    global _LIGHT_RAG_STORAGE
    with _LIGHT_RAG_STORAGE_LOCK:
        _LIGHT_RAG_STORAGE = None
