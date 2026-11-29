from __future__ import annotations

import re
import threading
from typing import Protocol

from db.DbConnection import Neo4jConnection, getDbConnection

from .models import TypedEntityRecord, TypedRelationRecord


_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


class TypedGraphStore(Protocol):
    def apply_entity_types(self, record: TypedEntityRecord) -> bool: ...

    def upsert_typed_edge(self, record: TypedRelationRecord) -> bool: ...


class Neo4jTypedGraphStore:
    """Schreibt Klassen als Labels und Praedikate als gerichtete Kantentypen.

    Der Store haelt keine T-Box im Graphen: `HardcodedOntology` beantwortet
    Linie und Domain/Range bereits im Code, und die einzige Abfrage, die die
    Klassenknoten der Assertion-Variante je gelesen hat, holte daraus nur den
    Klassenschluessel. Als Label steht derselbe Wert ohne Join bereit.

    Der Store kennt keine Ontologie. Welche Klassen und Praedikate gueltig
    sind, entscheidet der Aufrufer anhand seiner Ontologie: er uebergibt die
    volle Klassenlinie und nur Praedikate, die eine eigene Kante bekommen
    (nie den Fallback). Cypher kann Typen und Labels nicht parametrisieren,
    und die APOC-Allowlist des Images gibt nur `apoc.path.*` frei; deshalb
    wird jeder Schluessel gegen `_IDENTIFIER` geprueft, bevor er als Label
    oder Kantentyp in ein Statement eingesetzt wird."""

    def __init__(self, connection: Neo4jConnection) -> None:
        self.connection = connection
        self._edge_statements: dict[str, str] = {}
        self._indexes_ready = False
        self._index_lock = threading.Lock()

    def ensure_schema(self) -> None:
        """Der Basisindex auf `:Entity(lightRagId)` stammt aus LightRAG.

        Hier kommt nur der Property-Index dazu, ohne den ein Filter auf den
        Validierungsstatus zum Kantenscan wird."""
        if self._indexes_ready:
            return
        with self._index_lock:
            if self._indexes_ready:
                return
            self.connection.execute_query(
                "CREATE INDEX typed_entity_primary_type IF NOT EXISTS "
                "FOR (e:Entity) ON (e.typedPrimaryType)"
            )
            self._indexes_ready = True

    def apply_entity_types(self, record: TypedEntityRecord) -> bool:
        rows = self.connection.execute_query(
            """MATCH (e:Entity {lightRagId:$record.entity_id})
               SET e.typedPrimaryType=$record.primary_type,
                   e.typedTypes=reduce(
                     result=coalesce(e.typedTypes,[]),
                     value IN $record.lineage_types |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.typedRawTypes=reduce(
                     result=coalesce(e.typedRawTypes,[]),
                     value IN $record.raw_types |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               RETURN e""",
            {"record": record.model_dump()},
        )
        if not rows:
            return False
        statement = _lineage_statement(record.lineage_types)
        if statement is not None:
            self.connection.execute_query(
                statement, {"entity_id": record.entity_id}
            )
        return True

    def upsert_typed_edge(self, record: TypedRelationRecord) -> bool:
        statement = self._edge_statements.get(record.predicate)
        if statement is None:
            statement = _edge_statement(record.predicate)
            self._edge_statements[record.predicate] = statement
        rows = self.connection.execute_query(
            statement, {"record": record.model_dump()}
        )
        return bool(rows)


class InMemoryTypedGraphStore:
    """Testdouble mit derselben Merge-Semantik wie der Neo4j-Store."""

    def __init__(self, known_entity_ids: set[str] | None = None) -> None:
        self.known_entity_ids = known_entity_ids
        self.labels: dict[str, set[str]] = {}
        self.entities: dict[str, TypedEntityRecord] = {}
        self.edges: dict[tuple[str, str, str], TypedRelationRecord] = {}

    def ensure_schema(self) -> None:
        return None

    def _known(self, entity_id: str) -> bool:
        return self.known_entity_ids is None or entity_id in self.known_entity_ids

    def apply_entity_types(self, record: TypedEntityRecord) -> bool:
        if not self._known(record.entity_id):
            return False
        previous = self.entities.get(record.entity_id)
        self.entities[record.entity_id] = record.model_copy(
            update={
                "lineage_types": _merge(
                    previous.lineage_types if previous else [],
                    record.lineage_types,
                ),
                "raw_types": _merge(
                    previous.raw_types if previous else [], record.raw_types
                ),
            }
        )
        labels = self.labels.setdefault(record.entity_id, set())
        for type_key in record.lineage_types:
            labels.add(_label_for(_checked(type_key)))
        return True

    def upsert_typed_edge(self, record: TypedRelationRecord) -> bool:
        _checked(record.predicate)
        if not self._known(record.source_entity_id) or not self._known(
            record.target_entity_id
        ):
            return False
        key = (record.source_entity_id, record.predicate, record.target_entity_id)
        previous = self.edges.get(key)
        self.edges[key] = record.model_copy(
            update={
                "source_chunk_ids": _merge(
                    previous.source_chunk_ids if previous else [],
                    record.source_chunk_ids,
                )
            }
        )
        return True


def _merge(existing: list[str], incoming: list[str]) -> list[str]:
    result = list(existing)
    for value in incoming:
        if value not in result:
            result.append(value)
    return result


def _label_for(key: str) -> str:
    return "".join(part.capitalize() for part in key.split("_"))


def _edge_type_for(key: str) -> str:
    return key.upper()


def _checked(key: str) -> str:
    if not _IDENTIFIER.match(key):
        raise ValueError(f"Unsafe ontology identifier: {key!r}")
    return key


def _lineage_statement(type_keys: list[str]) -> str | None:
    """Ein Statement, das die vom Aufrufer gelieferte Klassenlinie als Labels setzt.

    Die Linie steht als Labelmenge am Knoten; damit bleibt eine Subklassenfrage
    ein Labelscan statt eines Zwei-Hop-Joins."""
    labels = [_label_for(_checked(key)) for key in type_keys]
    if not labels:
        return None
    return "MATCH (e:Entity {lightRagId:$entity_id}) SET e:" + ":".join(labels)


def _edge_statement(predicate: str) -> str:
    """Ein MERGE fuer genau ein Praedikat; der Fallback wird vorher vom Aufrufer ausgesondert."""
    edge_type = _edge_type_for(_checked(predicate))
    return f"""MATCH (s:Entity {{lightRagId:$record.source_entity_id}})
               MATCH (t:Entity {{lightRagId:$record.target_entity_id}})
               MERGE (s)-[r:{edge_type}]->(t)
               SET r.typedPredicate=$record.predicate,
                   r.typedRawPredicate=$record.raw_predicate,
                   r.typedValidationStatus=$record.validation_status,
                   r.typedSourceChunkIds=reduce(
                     result=coalesce(r.typedSourceChunkIds,[]),
                     value IN $record.source_chunk_ids |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               SET r.typedMentionCount=size(r.typedSourceChunkIds)
               RETURN r"""


_STORE: Neo4jTypedGraphStore | None = None
_STORE_LOCK = threading.Lock()


def get_typed_graph_store() -> Neo4jTypedGraphStore:
    """Liefert den prozessweiten Store; er ist ontologieunabhaengig und daher teilbar."""
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = Neo4jTypedGraphStore(getDbConnection())
    return _STORE


def clear_typed_graph_store() -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = None
