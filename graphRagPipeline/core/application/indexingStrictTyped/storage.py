from __future__ import annotations

import threading
from typing import Protocol

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from db.DbConnection import Neo4jConnection, getDbConnection
from indexingTyped.storage import _checked, _edge_type_for

from .models import StrictTypedRelation


class StrictTypedGraphStore(Protocol):
    def ensure_schema(self) -> None: ...

    def get_relation(
        self, relation_id: str, predicate: str
    ) -> StrictTypedRelation | None: ...

    def upsert_relation(self, relation: StrictTypedRelation) -> bool: ...


class Neo4jStrictTypedGraphStore:
    """Schreibt jede Relation als Kante ihres Praedikattyps, mit vollem LightRAG-Inhalt.

    Die Properties heissen wie auf RELATED (`description`, `keywords`,
    `embedding`, `tripleEmbedding`, `lightRagAllSourceChunkIds` ...), damit ein
    spaeterer Retriever die vorhandenen Leser nur um den Kantentyp erweitern
    muss. Dazu kommen die `typed*`-Properties der schlanken Typebene.

    Kantentypen werden wie in `indexingTyped.storage` einmalig aus der
    Ontologie gebacken; `related_to` bekommt keine Kante."""

    def __init__(
        self,
        connection: Neo4jConnection,
        ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
        max_source_ids_per_relation: int = 300,
    ) -> None:
        if max_source_ids_per_relation < 1:
            raise ValueError("max_source_ids_per_relation must be positive")
        self.connection = connection
        self.ontology = ontology
        self.max_source_ids_per_relation = max_source_ids_per_relation
        self._edge_types = edge_types(ontology)
        self._read_statements = {
            key: _read_statement(edge_type)
            for key, edge_type in self._edge_types.items()
        }
        self._write_statements = {
            key: _write_statement(edge_type)
            for key, edge_type in self._edge_types.items()
        }
        self._indexes_ready = False
        self._index_lock = threading.Lock()

    def ensure_schema(self) -> None:
        """Ein Range-Index je Kantentyp auf `lightRagId`, sonst wird jedes Upsert zum Kantenscan."""
        if self._indexes_ready:
            return
        with self._index_lock:
            if self._indexes_ready:
                return
            for key, edge_type in self._edge_types.items():
                self.connection.execute_query(
                    f"CREATE INDEX strict_typed_{key}_id IF NOT EXISTS "
                    f"FOR ()-[r:{edge_type}]-() ON (r.lightRagId)"
                )
            self._indexes_ready = True

    def get_relation(
        self, relation_id: str, predicate: str
    ) -> StrictTypedRelation | None:
        statement = self._read_statements.get(predicate)
        if statement is None:
            return None
        rows = self.connection.execute_query(statement, {"id": relation_id})
        return StrictTypedRelation.model_validate(dict(rows[0])) if rows else None

    def upsert_relation(self, relation: StrictTypedRelation) -> bool:
        statement = self._write_statements.get(relation.predicate)
        if statement is None:
            return False
        rows = self.connection.execute_query(
            statement,
            {
                "relation": relation.model_dump(),
                "visible_source_chunk_ids": _cap(
                    relation.source_chunk_ids, self.max_source_ids_per_relation
                ),
            },
        )
        return bool(rows)


class InMemoryStrictTypedGraphStore:
    """Testdouble mit derselben Merge-Semantik wie der Neo4j-Store."""

    def __init__(
        self,
        ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
        known_entity_ids: set[str] | None = None,
    ) -> None:
        self.ontology = ontology
        self.known_entity_ids = known_entity_ids
        self.edge_types = edge_types(ontology)
        self.edges: dict[str, StrictTypedRelation] = {}

    def ensure_schema(self) -> None:
        return None

    def get_relation(
        self, relation_id: str, predicate: str
    ) -> StrictTypedRelation | None:
        relation = self.edges.get(relation_id)
        if relation is None or relation.predicate != predicate:
            return None
        return relation.model_copy(deep=True)

    def upsert_relation(self, relation: StrictTypedRelation) -> bool:
        if relation.predicate not in self.edge_types:
            return False
        if self.known_entity_ids is not None and not {
            relation.source_entity_id,
            relation.target_entity_id,
        } <= self.known_entity_ids:
            return False
        self.edges[relation.id] = relation.model_copy(deep=True)
        return True


def edge_types(ontology: HardcodedOntology) -> dict[str, str]:
    """Praedikatschluessel auf Kantentyp, ohne den Fallback."""
    return {
        key: _edge_type_for(_checked(key))
        for key in ontology.relations
        if key != ontology.relation_fallback
    }


def _read_statement(edge_type: str) -> str:
    return f"""MATCH (source:Entity)-[r:{edge_type} {{lightRagId:$id}}]->(target:Entity)
               RETURN r.lightRagId AS id,
                      source.lightRagId AS source_entity_id,
                      target.lightRagId AS target_entity_id,
                      source.name AS source_name,
                      target.name AS target_name,
                      coalesce(r.description, '') AS description,
                      coalesce(r.lightRagDescriptionFragments, []) AS description_fragments,
                      coalesce(r.keywords, []) AS keywords,
                      type(r) AS native_type,
                      coalesce(r.weight, 1.0) AS weight,
                      coalesce(r.mentionCount, 1) AS mention_count,
                      coalesce(r.lightRagAllSourceChunkIds, []) AS source_chunk_ids,
                      r.typedPredicate AS predicate,
                      coalesce(r.typedRawPredicates, []) AS raw_predicates,
                      coalesce(r.typedEvidence, []) AS evidence_quotes
               LIMIT 1"""


def _write_statement(edge_type: str) -> str:
    return f"""MATCH (source:Entity {{lightRagId:$relation.source_entity_id}})
               MATCH (target:Entity {{lightRagId:$relation.target_entity_id}})
               MERGE (source)-[r:{edge_type} {{lightRagId:$relation.id}}]->(target)
               SET r.description=$relation.description,
                   r.lightRagDescriptionFragments=$relation.description_fragments,
                   r.keywords=$relation.keywords,
                   r.weight=$relation.weight,
                   r.mentionCount=$relation.mention_count,
                   r.lightRagAllSourceChunkIds=$relation.source_chunk_ids,
                   r.lightRagSourceChunkIds=$visible_source_chunk_ids,
                   r.embedding=$relation.embedding,
                   r.tripleEmbedding=$relation.triple_embedding,
                   r.lightRagIndexVersion=$relation.index_version,
                   r.typedPredicate=$relation.predicate,
                   r.typedRawPredicates=$relation.raw_predicates,
                   r.typedValidationStatus='valid',
                   r.typedEvidence=$relation.evidence_quotes,
                   r.typedSourceChunkIds=$relation.source_chunk_ids,
                   r.typedMentionCount=$relation.mention_count
               RETURN r.lightRagId AS id"""


def _cap(source_ids: list[str], limit: int) -> list[str]:
    """Dieselbe FIFO-Kappung wie `lightRag.storage` fuer die sichtbaren Chunk-Ids."""
    unique = list(dict.fromkeys(item for item in source_ids if item))
    return unique[-limit:]


_STORES: dict[tuple[str, str], Neo4jStrictTypedGraphStore] = {}
_STORE_LOCK = threading.Lock()


def get_strict_typed_graph_store(
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
    max_source_ids_per_relation: int = 300,
) -> Neo4jStrictTypedGraphStore:
    """Ein Store je Ontologie, weil die Kantentypen aus ihr gebacken werden."""
    key = (ontology.name, ontology.version)
    store = _STORES.get(key)
    if store is None:
        with _STORE_LOCK:
            store = _STORES.get(key)
            if store is None:
                store = Neo4jStrictTypedGraphStore(
                    getDbConnection(), ontology, max_source_ids_per_relation
                )
                _STORES[key] = store
    return store


def clear_strict_typed_graph_store() -> None:
    with _STORE_LOCK:
        _STORES.clear()
