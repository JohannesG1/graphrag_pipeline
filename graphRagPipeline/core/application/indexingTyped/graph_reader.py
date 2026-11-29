from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from db.DbConnection import getDbConnection

from .storage import _checked, _edge_type_for, _label_for


# Dieselbe Begruendung wie beim HippoRAG-Reader: waehrend eines Sweeps wird
# nicht indexiert, und ein kurzes TTL hiesse nur, dass alle Anfragen erneut auf
# denselben kalten Vollzug warten.
DEFAULT_TYPED_CACHE_TTL_SECONDS = float(
    os.getenv("INDEXING_TYPED_CACHE_TTL_SECONDS", "3600")
)


@dataclass(frozen=True)
class TypedGraphEdge:
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    predicate: str
    validation_status: str


class TypedGraphReader(Protocol):
    def get_typed_adjacency(self) -> dict[str, list[TypedGraphEdge]]: ...

    def get_entity_types(self) -> dict[str, list[str]]: ...


class Neo4jTypedGraphReader:
    """Liest die typisierte Ebene, schreibt nie.

    Gelesen wird ueber die Kantentypen und nicht ueber `r.typedPredicate`: die
    29 Typen sind aus der validierten Ontologie gebacken, ein Typscan ist
    indexfrei schnell, ein Property-Filter waere ein Vollscan ueber alle
    Kanten - dieselbe Fehlerklasse wie der Relationship-Scan, der im August die
    LightRAG-Timeouts verursacht hat."""

    def __init__(
        self,
        connection,
        ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
        cache_ttl_seconds: float = DEFAULT_TYPED_CACHE_TTL_SECONDS,
    ) -> None:
        self.connection = connection
        self.ontology = ontology
        self.cache_ttl_seconds = cache_ttl_seconds
        self._edge_pattern = _edge_pattern(ontology)
        self._type_by_label = {
            _label_for(_checked(key)): key for key in ontology.classes
        }
        self._adjacency: dict[str, list[TypedGraphEdge]] = {}
        self._adjacency_at: float | None = None
        self._types: dict[str, list[str]] = {}
        self._types_at: float | None = None
        self._entity_ids: dict[str, str] = {}
        self._entity_ids_at: float | None = None
        self._lock = threading.Lock()

    def get_typed_adjacency(self) -> dict[str, list[TypedGraphEdge]]:
        """Entity-ID auf vollstaendige, gerichtete typisierte Kanten.

        Gerichtet: nur ausgehende Kanten. Ein Aufrufer, der beide Richtungen
        braucht, invertiert selbst - so bleibt sichtbar, welche Richtung im
        Graphen wirklich steht."""
        if _fresh(self._adjacency_at, self.cache_ttl_seconds):
            return self._adjacency
        with self._lock:
            if not _fresh(self._adjacency_at, self.cache_ttl_seconds):
                self._adjacency = self._fetch_adjacency()
                self._adjacency_at = time.monotonic()
        return self._adjacency

    def get_entity_types(self) -> dict[str, list[str]]:
        """entity_id -> Klassenschluessel der gesetzten Labels, ohne Fallback."""
        if _fresh(self._types_at, self.cache_ttl_seconds):
            return self._types
        with self._lock:
            if not _fresh(self._types_at, self.cache_ttl_seconds):
                self._types = self._fetch_types()
                self._types_at = time.monotonic()
        return self._types

    def invalidate(self) -> None:
        with self._lock:
            self._adjacency_at = None
            self._types_at = None
            self._entity_ids_at = None

    def _fetch_adjacency(self) -> dict[str, list[TypedGraphEdge]]:
        entity_ids = self._get_entity_ids()
        rows = self.connection.execute_query(
            f"MATCH (s:Entity)-[r:{self._edge_pattern}]->(t:Entity) "
            "RETURN coalesce(r.lightRagId,elementId(r)) AS relation_id, "
            "elementId(s) AS source, elementId(t) AS target, "
            "coalesce(r.typedPredicate,'') AS predicate, "
            "coalesce(r.typedValidationStatus,'fallback') AS status"
        )
        result: dict[str, list[TypedGraphEdge]] = {}
        for row in rows:
            relation_id = row.get("relation_id")
            source = entity_ids.get(row.get("source"))
            target = entity_ids.get(row.get("target"))
            predicate = row.get("predicate")
            if not relation_id or not source or not target or not predicate:
                continue
            result.setdefault(str(source), []).append(
                TypedGraphEdge(
                    relation_id=str(relation_id),
                    source_entity_id=str(source),
                    target_entity_id=str(target),
                    predicate=str(predicate),
                    validation_status=str(row.get("status", "fallback")),
                )
            )
        for edges in result.values():
            edges.sort(key=lambda edge: (edge.predicate, edge.target_entity_id, edge.relation_id))
        return result

    def _fetch_types(self) -> dict[str, list[str]]:
        """Join two covering index scans without reading entity property chains.

        The type index identifies annotated nodes, including explicit entity
        fallbacks. The ID index supplies their public IDs. Class labels carry
        the complete merged lineage written by the typed store; the base Entity
        label alone must never mark an unannotated node as typed.
        """
        entity_ids = self._get_entity_ids()
        rows = self.connection.execute_query(
            "MATCH (e:Entity) WHERE e.typedPrimaryType IS NOT NULL "
            "RETURN elementId(e) AS node_id, labels(e) AS labels"
        )
        return {
            entity_ids[row["node_id"]]: sorted({
                self._type_by_label[label]
                for label in row.get("labels", [])
                if label in self._type_by_label
            })
            for row in rows
            if row.get("node_id") in entity_ids
        }

    def _get_entity_ids(self) -> dict[str, str]:
        """Load shared ID mappings while the caller holds the reader lock."""
        if _fresh(self._entity_ids_at, self.cache_ttl_seconds):
            return self._entity_ids
        self._entity_ids = {
            row["node_id"]: str(row["entity_id"])
            for row in self.connection.execute_query(
                "MATCH (e:Entity) WHERE e.lightRagId IS NOT NULL "
                "RETURN elementId(e) AS node_id, e.lightRagId AS entity_id"
            )
            if row.get("node_id") and row.get("entity_id")
        }
        self._entity_ids_at = time.monotonic()
        return self._entity_ids


class InMemoryTypedGraphReader:
    """Testdouble mit derselben Signatur."""

    def __init__(
        self,
        adjacency: dict[str, list[TypedGraphEdge]] | None = None,
        entity_types: dict[str, list[str]] | None = None,
    ) -> None:
        self._adjacency = {
            key: list(values) for key, values in (adjacency or {}).items()
        }
        self._types = {
            key: list(values) for key, values in (entity_types or {}).items()
        }

    def get_typed_adjacency(self) -> dict[str, list[TypedGraphEdge]]:
        return self._adjacency

    def get_entity_types(self) -> dict[str, list[str]]:
        return self._types

    def invalidate(self) -> None:
        return None


def _fresh(stamp: float | None, ttl: float) -> bool:
    return stamp is not None and (time.monotonic() - stamp) < ttl


def _edge_pattern(ontology: HardcodedOntology) -> str:
    """`A|B|C` ueber die 29 geschriebenen Kantentypen, ohne den Fallback."""
    types = [
        _edge_type_for(_checked(key))
        for key in ontology.relations
        if key != ontology.relation_fallback
    ]
    if not types:
        raise ValueError("Ontology defines no typed predicate")
    return "|".join(types)


_READERS: dict[HardcodedOntology, Neo4jTypedGraphReader] = {}
_READER_LOCK = threading.Lock()


def get_typed_graph_reader(
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> Neo4jTypedGraphReader:
    with _READER_LOCK:
        if ontology not in _READERS:
            _READERS[ontology] = Neo4jTypedGraphReader(getDbConnection(), ontology)
        return _READERS[ontology]


def clear_typed_graph_reader() -> None:
    with _READER_LOCK:
        _READERS.clear()


def invalidate_typed_graph_reader() -> None:
    with _READER_LOCK:
        for reader in _READERS.values():
            reader.invalidate()
