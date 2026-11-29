from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from db.DbConnection import getDbConnection

from .models import RetrievalAssertion


DEFAULT_ASSERTIONS_PER_ENTITY = int(
    os.getenv("ONTOLOGY_RETRIEVAL_ASSERTIONS_PER_ENTITY", "32")
)
DEFAULT_ASSERTION_LIMIT = int(
    os.getenv("ONTOLOGY_RETRIEVAL_ASSERTION_LIMIT", "400")
)

# Grounded und valide zuerst, damit ein Graddeckel nicht ausgerechnet die
# belegten Aussagen abschneidet; die ID macht die Reihenfolge reproduzierbar.
_QUALITY_ORDER = (
    "CASE WHEN a.evidenceStatus='grounded' THEN 0 ELSE 1 END, "
    "CASE WHEN a.validationStatus='valid' THEN 0 "
    "WHEN a.validationStatus='fallback' THEN 1 ELSE 2 END, "
    "a.assertionId"
)

_ASSERTION_PROJECTION = """RETURN a.assertionId AS assertion_id,
       coalesce(a.relationId,'') AS relation_id,
       coalesce(s.lightRagId, elementId(s)) AS source_entity_id,
       coalesce(t.lightRagId, elementId(t)) AS target_entity_id,
       coalesce(a.sourceName,'') AS source_name,
       coalesce(a.targetName,'') AS target_name,
       coalesce(a.predicate,'') AS predicate,
       coalesce(a.validationStatus,'fallback') AS validation_status,
       coalesce(a.evidenceStatus,'unverified') AS evidence_status,
       coalesce(a.sourceChunkIds,[]) AS source_chunk_ids,
       coalesce(a.ontologyVersion,'') AS ontology_version"""


class OntologyRetrievalStore(Protocol):
    def ensure_retrieval_indexes(self) -> None: ...

    def get_assertions_by_relation_ids(
        self,
        ontology_version: str,
        relation_ids: Sequence[str],
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]: ...

    def get_assertions_by_entity_ids(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
        predicates: Sequence[str] = (),
        per_entity_limit: int = DEFAULT_ASSERTIONS_PER_ENTITY,
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]: ...

    def get_entity_types(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
    ) -> dict[str, list[str]]: ...


class Neo4jOntologyRetrievalStore:
    """Lesender Zugriff auf die Assertion-Ebene.

    Der Store schreibt nie in den Graphen. Die Indexierung erzeugt unter Last
    bereits Neo4j-Deadlocks; ein schreibender Retrievalpfad würde sie in die
    Anfragelatenz tragen."""

    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self._indexes_ready = False
        self._index_lock = threading.Lock()

    def ensure_retrieval_indexes(self) -> None:
        """Ohne diesen Index wird jeder Assertion-Lookup ein Label-Scan.

        Seit das Grounding-Gate der Indexierung abgeschaltet ist, wird jede
        extrahierte Relation als Assertion persistiert; die Knotenzahl liegt
        bei ~74.000 Absätzen in der Größenordnung 10^6. Ein Vollscan darüber
        pro Anfrage ist dieselbe Fehlerklasse wie der Relationship-Scan, der
        im August die LightRAG-Timeouts verursacht hat."""
        if self._indexes_ready:
            return
        with self._index_lock:
            if self._indexes_ready:
                return
            self.connection.execute_query(
                "CREATE INDEX indexing_ontology_assertion_relation "
                "IF NOT EXISTS FOR (a:IndexingOntologyAssertion) "
                "ON (a.ontologyVersion, a.relationId)"
            )
            self.connection.execute_query(
                "CREATE INDEX indexing_ontology_assertion_predicate "
                "IF NOT EXISTS FOR (a:IndexingOntologyAssertion) "
                "ON (a.ontologyVersion, a.predicate)"
            )
            self._indexes_ready = True

    def get_assertions_by_relation_ids(
        self,
        ontology_version: str,
        relation_ids: Sequence[str],
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        unique_ids = _unique(relation_ids)
        if not unique_ids or not ontology_version:
            return []
        self.ensure_retrieval_indexes()
        rows = self.connection.execute_query(
            "MATCH (a:IndexingOntologyAssertion) "
            "WHERE a.ontologyVersion=$version AND a.relationId IN $relation_ids "
            "MATCH (a)-[:SUBJECT]->(s:Entity) "
            "MATCH (a)-[:OBJECT]->(t:Entity) "
            f"WITH a,s,t ORDER BY {_QUALITY_ORDER} LIMIT $limit "
            f"{_ASSERTION_PROJECTION}",
            {
                "version": ontology_version,
                "relation_ids": unique_ids,
                "limit": max(1, limit),
            },
        )
        return [RetrievalAssertion.model_validate(row) for row in rows]

    def get_assertions_by_entity_ids(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
        predicates: Sequence[str] = (),
        per_entity_limit: int = DEFAULT_ASSERTIONS_PER_ENTITY,
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        """Ankerzugang mit hartem Deckel je Anker.

        Hub-Entitäten wie Jahreszahlen sammeln korpusweit beliebig viele
        Aussagen. Ein Beam, der erst in Python prunt, hat die Kosten zu diesem
        Zeitpunkt schon bezahlt - deshalb steht der Deckel in der Query."""
        unique_ids = _unique(entity_ids)
        if not unique_ids or not ontology_version:
            return []
        self.ensure_retrieval_indexes()
        rows = self.connection.execute_query(
            "UNWIND $entity_ids AS entity_id "
            "CALL { WITH entity_id "
            "  MATCH (e:Entity) "
            "  WHERE e.lightRagId=entity_id OR elementId(e)=entity_id "
            "  MATCH (a:IndexingOntologyAssertion)-[:SUBJECT|OBJECT]->(e) "
            "  WHERE a.ontologyVersion=$version "
            "    AND (size($predicates)=0 OR a.predicate IN $predicates) "
            f"  WITH a ORDER BY {_QUALITY_ORDER} LIMIT $per_entity "
            "  RETURN a AS assertion } "
            "WITH DISTINCT assertion AS a "
            "MATCH (a)-[:SUBJECT]->(s:Entity) "
            "MATCH (a)-[:OBJECT]->(t:Entity) "
            f"WITH a,s,t ORDER BY {_QUALITY_ORDER} LIMIT $limit "
            f"{_ASSERTION_PROJECTION}",
            {
                "version": ontology_version,
                "entity_ids": unique_ids,
                "predicates": list(predicates),
                "per_entity": max(1, per_entity_limit),
                "limit": max(1, limit),
            },
        )
        return [RetrievalAssertion.model_validate(row) for row in rows]

    def get_entity_types(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
    ) -> dict[str, list[str]]:
        unique_ids = _unique(entity_ids)
        if not unique_ids or not ontology_version:
            return {}
        rows = self.connection.execute_query(
            "UNWIND $entity_ids AS requested_id "
            "MATCH (e:Entity) "
            "WHERE e.lightRagId=requested_id OR elementId(e)=requested_id "
            "OPTIONAL MATCH (e)-[:INSTANCE_OF]->"
            "(c:IndexingOntologyClass {ontologyVersion:$version}) "
            "RETURN requested_id AS entity_id, "
            "[value IN collect(DISTINCT c.ontologyKey) "
            " WHERE value IS NOT NULL] AS ontology_types",
            {"version": ontology_version, "entity_ids": unique_ids},
        )
        return {
            str(row["entity_id"]): [
                str(value) for value in row.get("ontology_types", []) if value
            ]
            for row in rows
            if row.get("entity_id")
        }


_QUALITY_ORDER_EDGE = (
    "CASE WHEN evidence_status='grounded' THEN 0 ELSE 1 END, "
    "CASE WHEN validation_status='valid' THEN 0 "
    "WHEN validation_status='fallback' THEN 1 ELSE 2 END, "
    "predicate"
)

_ASSERTION_PROJECTION_EDGE = """RETURN
       r.lightRagId + ':' + predicate AS assertion_id,
       r.lightRagId AS relation_id,
       coalesce(s.lightRagId, elementId(s)) AS source_entity_id,
       coalesce(t.lightRagId, elementId(t)) AS target_entity_id,
       coalesce(s.name,'') AS source_name,
       coalesce(t.name,'') AS target_name,
       predicate AS predicate,
       validation_status AS validation_status,
       evidence_status AS evidence_status,
       coalesce(r.indexingOntologySourceChunkIds,[]) AS source_chunk_ids,
       coalesce(r.indexingOntologyVersion,'') AS ontology_version"""


class Neo4jOntologyRetrievalStoreFromEdges:
    """Liest dieselbe Aussagenebene wie Neo4jOntologyRetrievalStore, aber von
    den RELATED-Kanten statt von IndexingOntologyAssertion-Knoten.

    Gegenstueck zu Neo4jOntologyIndexMetadataStoreEdgeOnly. Prädikat,
    Validierungs- und Belegstatus stehen als kodierte Strings in
    r.indexingOntologyFacts, Chunk-IDs in r.indexingOntologySourceChunkIds,
    Typen direkt in e.indexingOntologyTypes (kein INSTANCE_OF/Class noetig).
    """

    def __init__(self, connection: Any) -> None:
        self.connection = connection

    def ensure_retrieval_indexes(self) -> None:
        # RELATED hat schon den Constraint lightrag_relation_light_rag_id
        # (lightRag/storage.py); dafuer ist kein weiterer Index noetig.
        return

    def get_assertions_by_relation_ids(
        self,
        ontology_version: str,
        relation_ids: Sequence[str],
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        unique_ids = _unique(relation_ids)
        if not unique_ids or not ontology_version:
            return []
        rows = self.connection.execute_query(
            "MATCH (r:RELATED) "
            "WHERE r.lightRagId IN $relation_ids "
            "  AND r.indexingOntologyVersion=$version "
            "WITH r, startNode(r) AS s, endNode(r) AS t "
            "UNWIND coalesce(r.indexingOntologyFacts,[]) AS fact "
            "WITH r,s,t,split(fact,'\u0001') AS parts "
            "WITH r,s,t,parts[0] AS predicate,parts[1] AS validation_status, "
            "     parts[2] AS evidence_status "
            f"WITH r,s,t,predicate,validation_status,evidence_status "
            f"ORDER BY {_QUALITY_ORDER_EDGE} LIMIT $limit "
            f"{_ASSERTION_PROJECTION_EDGE}",
            {
                "version": ontology_version,
                "relation_ids": unique_ids,
                "limit": max(1, limit),
            },
        )
        return [RetrievalAssertion.model_validate(row) for row in rows]

    def get_assertions_by_entity_ids(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
        predicates: Sequence[str] = (),
        per_entity_limit: int = DEFAULT_ASSERTIONS_PER_ENTITY,
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        unique_ids = _unique(entity_ids)
        if not unique_ids or not ontology_version:
            return []
        rows = self.connection.execute_query(
            "UNWIND $entity_ids AS entity_id "
            "CALL { WITH entity_id "
            "  MATCH (e:Entity) "
            "  WHERE e.lightRagId=entity_id OR elementId(e)=entity_id "
            "  MATCH (e)-[r:RELATED]-(other:Entity) "
            "  WHERE r.indexingOntologyVersion=$version "
            "  WITH r, startNode(r) AS s, endNode(r) AS t "
            "  UNWIND coalesce(r.indexingOntologyFacts,[]) AS fact "
            "  WITH r,s,t,split(fact,'\u0001') AS parts "
            "  WITH r,s,t,parts[0] AS predicate,parts[1] AS validation_status, "
            "       parts[2] AS evidence_status "
            "  WHERE size($predicates)=0 OR predicate IN $predicates "
            f"  WITH r,s,t,predicate,validation_status,evidence_status "
            f"  ORDER BY {_QUALITY_ORDER_EDGE} LIMIT $per_entity "
            "  RETURN r,s,t,predicate,validation_status,evidence_status } "
            "WITH DISTINCT r,s,t,predicate,validation_status,evidence_status "
            f"ORDER BY {_QUALITY_ORDER_EDGE} LIMIT $limit "
            f"{_ASSERTION_PROJECTION_EDGE}",
            {
                "version": ontology_version,
                "entity_ids": unique_ids,
                "predicates": list(predicates),
                "per_entity": max(1, per_entity_limit),
                "limit": max(1, limit),
            },
        )
        return [RetrievalAssertion.model_validate(row) for row in rows]

    def get_entity_types(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
    ) -> dict[str, list[str]]:
        # e.indexingOntologyTypes ist nicht pro Version gehalten (anders als
        # IndexingOntologyClass); ontology_version wird nur als Gate benutzt,
        # wie bei den anderen Methoden hier.
        unique_ids = _unique(entity_ids)
        if not unique_ids or not ontology_version:
            return {}
        rows = self.connection.execute_query(
            "UNWIND $entity_ids AS requested_id "
            "MATCH (e:Entity) "
            "WHERE e.lightRagId=requested_id OR elementId(e)=requested_id "
            "RETURN requested_id AS entity_id, "
            "coalesce(e.indexingOntologyTypes,[]) AS ontology_types",
            {"entity_ids": unique_ids},
        )
        return {
            str(row["entity_id"]): [
                str(value) for value in row.get("ontology_types", []) if value
            ]
            for row in rows
            if row.get("entity_id")
        }


class InMemoryOntologyRetrievalStore:
    """Testdouble mit denselben Deckeln und derselben Sortierung."""

    def __init__(
        self,
        assertions: Iterable[RetrievalAssertion] = (),
        entity_types: dict[str, Sequence[str]] | None = None,
    ) -> None:
        self.assertions = list(assertions)
        self.entity_types = {
            key: list(values) for key, values in (entity_types or {}).items()
        }
        self.index_calls = 0

    def ensure_retrieval_indexes(self) -> None:
        self.index_calls += 1

    def get_assertions_by_relation_ids(
        self,
        ontology_version: str,
        relation_ids: Sequence[str],
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        wanted = set(_unique(relation_ids))
        if not wanted or not ontology_version:
            return []
        self.ensure_retrieval_indexes()
        matches = [
            item
            for item in self.assertions
            if item.ontology_version == ontology_version
            and item.relation_id in wanted
        ]
        return sorted(matches, key=_quality_key)[: max(1, limit)]

    def get_assertions_by_entity_ids(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
        predicates: Sequence[str] = (),
        per_entity_limit: int = DEFAULT_ASSERTIONS_PER_ENTITY,
        limit: int = DEFAULT_ASSERTION_LIMIT,
    ) -> list[RetrievalAssertion]:
        unique_ids = _unique(entity_ids)
        if not unique_ids or not ontology_version:
            return []
        self.ensure_retrieval_indexes()
        allowed = set(predicates)
        collected: dict[str, RetrievalAssertion] = {}
        for entity_id in unique_ids:
            matches = [
                item
                for item in self.assertions
                if item.ontology_version == ontology_version
                and entity_id
                in (item.source_entity_id, item.target_entity_id)
                and (not allowed or item.predicate in allowed)
            ]
            for item in sorted(matches, key=_quality_key)[
                : max(1, per_entity_limit)
            ]:
                collected.setdefault(item.assertion_id, item)
        return sorted(collected.values(), key=_quality_key)[: max(1, limit)]

    def get_entity_types(
        self,
        ontology_version: str,
        entity_ids: Sequence[str],
    ) -> dict[str, list[str]]:
        if not ontology_version:
            return {}
        return {
            entity_id: list(self.entity_types.get(entity_id, ()))
            for entity_id in _unique(entity_ids)
        }


def _quality_key(assertion: RetrievalAssertion) -> tuple[int, int, str]:
    validation_rank = {"valid": 0, "fallback": 1}.get(
        assertion.validation_status, 2
    )
    return (
        0 if assertion.evidence_status == "grounded" else 1,
        validation_rank,
        assertion.assertion_id,
    )


def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


_STORE: Neo4jOntologyRetrievalStore | None = None
_STORE_LOCK = threading.Lock()


def get_ontology_retrieval_store() -> Neo4jOntologyRetrievalStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = Neo4jOntologyRetrievalStore(getDbConnection())
    return _STORE


_STORE_FROM_EDGES: Neo4jOntologyRetrievalStoreFromEdges | None = None
_STORE_FROM_EDGES_LOCK = threading.Lock()


def get_ontology_retrieval_store_from_edges() -> Neo4jOntologyRetrievalStoreFromEdges:
    global _STORE_FROM_EDGES
    if _STORE_FROM_EDGES is None:
        with _STORE_FROM_EDGES_LOCK:
            if _STORE_FROM_EDGES is None:
                _STORE_FROM_EDGES = Neo4jOntologyRetrievalStoreFromEdges(getDbConnection())
    return _STORE_FROM_EDGES
