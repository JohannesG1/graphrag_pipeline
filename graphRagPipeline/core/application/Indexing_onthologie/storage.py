from __future__ import annotations

import threading
from typing import Protocol

from db.DbConnection import Neo4jConnection, getDbConnection
from lightRag.storage import entity_selector

from .models import OntologyAssertion, OntologyEntityMetadata
from .ontology import HardcodedOntology, unique_phrases


class OntologyIndexMetadataStore(Protocol):
    def ensure_schema(self, ontology: HardcodedOntology) -> None: ...

    def find_entity_by_name(self, name: str) -> OntologyEntityMetadata | None: ...

    def upsert_entity(self, metadata: OntologyEntityMetadata) -> None: ...

    def upsert_assertion(self, assertion: OntologyAssertion) -> None: ...


class Neo4jOntologyIndexMetadataStore:
    """Persist ontology nodes and grounded assertions beside LightRAG data."""

    def __init__(self, connection: Neo4jConnection) -> None:
        self.connection = connection
        self._initialized_versions: dict[str, str] = {}
        self._schema_lock = threading.Lock()

    def _is_initialized(self, ontology: HardcodedOntology) -> bool:
        """Die Version ist der Schluessel aller Ontologieknoten; zwei Schemas duerfen sie nicht teilen."""
        name = self._initialized_versions.get(ontology.version)
        if name is None:
            return False
        if name != ontology.name:
            raise ValueError(
                f"Ontology version {ontology.version!r} is already used by "
                f"{name!r}, cannot index {ontology.name!r} under it"
            )
        return True

    def ensure_schema(self, ontology: HardcodedOntology) -> None:
        if self._is_initialized(ontology):
            return
        with self._schema_lock:
            if self._is_initialized(ontology):
                return
            self._create_constraints()
            self._reject_foreign_version(ontology)
            data = ontology.as_dict()
            self._upsert_classes(data["classes"], ontology)
            self._upsert_relations(data["relations"], ontology)
            self._initialized_versions[ontology.version] = ontology.name

    def _reject_foreign_version(self, ontology: HardcodedOntology) -> None:
        """Bricht ab, wenn die Datenbank dieselbe Version schon fuer ein anderes Schema traegt; Altknoten ohne Namen gelten als passend."""
        rows = self.connection.execute_query(
            """MATCH (c:IndexingOntologyClass {ontologyVersion:$version})
               WHERE c.ontologyName IS NOT NULL AND c.ontologyName <> $name
               RETURN c.ontologyName AS name LIMIT 1""",
            {"version": ontology.version, "name": ontology.name},
        )
        if rows:
            raise ValueError(
                f"Ontology version {ontology.version!r} is already stored for "
                f"{rows[0]['name']!r}, cannot index {ontology.name!r} under it"
            )

    def _create_constraints(self) -> None:
        statements = (
            "CREATE CONSTRAINT indexing_ontology_class IF NOT EXISTS "
            "FOR (c:IndexingOntologyClass) REQUIRE c.ontologyId IS UNIQUE",
            "CREATE CONSTRAINT indexing_ontology_predicate IF NOT EXISTS "
            "FOR (p:IndexingOntologyPredicate) REQUIRE p.ontologyId IS UNIQUE",
            "CREATE CONSTRAINT indexing_ontology_assertion IF NOT EXISTS "
            "FOR (a:IndexingOntologyAssertion) REQUIRE a.assertionId IS UNIQUE",
        )
        for statement in statements:
            self.connection.execute_query(statement)

    def _upsert_classes(self, classes: object, ontology: HardcodedOntology) -> None:
        version = ontology.version
        self.connection.execute_query(
            """UNWIND $classes AS item
               MERGE (c:IndexingOntologyClass {
                 ontologyId:$version + ':' + item.key})
               SET c.ontologyVersion=$version,
                   c.ontologyName=$name,
                   c.ontologyKey=item.key,
                   c.label=item.label,
                   c.description=item.description,
                   c.aliases=item.aliases,
                   c.parentKey=item.parent""",
            {"classes": classes, "version": version, "name": ontology.name},
        )
        self.connection.execute_query(
            """UNWIND $classes AS item
               WITH item WHERE item.parent IS NOT NULL
               MATCH (c:IndexingOntologyClass {
                 ontologyVersion:$version, ontologyKey:item.key})
               MATCH (p:IndexingOntologyClass {
                 ontologyVersion:$version, ontologyKey:item.parent})
               MERGE (c)-[:SUBCLASS_OF]->(p)""",
            {"classes": classes, "version": version},
        )

    def _upsert_relations(self, relations: object, ontology: HardcodedOntology) -> None:
        version = ontology.version
        self.connection.execute_query(
            """UNWIND $relations AS item
               MERGE (p:IndexingOntologyPredicate {
                 ontologyId:$version + ':' + item.key})
               SET p.ontologyVersion=$version,
                   p.ontologyName=$name,
                   p.ontologyKey=item.key,
                   p.label=item.label,
                   p.description=item.description,
                   p.aliases=item.aliases,
                   p.domainKeys=item.domain,
                   p.rangeKeys=item.range,
                   p.symmetric=item.symmetric""",
            {"relations": relations, "version": version, "name": ontology.name},
        )
        self.connection.execute_query(
            """UNWIND $relations AS item
               MATCH (p:IndexingOntologyPredicate {
                 ontologyVersion:$version, ontologyKey:item.key})
               UNWIND item.domain AS domainKey
               MATCH (c:IndexingOntologyClass {
                 ontologyVersion:$version, ontologyKey:domainKey})
               MERGE (p)-[:DOMAIN]->(c)""",
            {"relations": relations, "version": version},
        )
        self.connection.execute_query(
            """UNWIND $relations AS item
               MATCH (p:IndexingOntologyPredicate {
                 ontologyVersion:$version, ontologyKey:item.key})
               UNWIND item.range AS rangeKey
               MATCH (c:IndexingOntologyClass {
                 ontologyVersion:$version, ontologyKey:rangeKey})
               MERGE (p)-[:RANGE]->(c)""",
            {"relations": relations, "version": version},
        )

    def find_entity_by_name(self, name: str) -> OntologyEntityMetadata | None:
        canonical = _canonical_name(name)
        rows = self.connection.execute_query(
            """MATCH (e:Entity)
               WHERE coalesce(e.indexingOntologyCanonicalName,
                              toLower(trim(e.name)))=$canonical
                  OR $canonical IN coalesce(
                       e.indexingOntologyCanonicalAliases,[])
               RETURN coalesce(e.lightRagId,elementId(e)) AS entity_id,
                      coalesce(e.name,'') AS canonical_name,
                      coalesce(e.indexingOntologyPrimaryType,'entity') AS primary_type,
                      coalesce(e.indexingOntologyTypes,['entity']) AS ontology_types,
                      coalesce(e.indexingOntologyRawTypes,[]) AS raw_types,
                      coalesce(e.indexingOntologyAliases,[]) AS aliases,
                      coalesce(e.lightRagAllSourceChunkIds,[]) AS source_chunk_ids,
                      coalesce(e.indexingOntologyVersion,'') AS ontology_version
               ORDER BY CASE WHEN e.lightRagId IS NULL THEN 1 ELSE 0 END,
                        entity_id
               LIMIT 1""",
            {"canonical": canonical},
        )
        return OntologyEntityMetadata.model_validate(rows[0]) if rows else None

    def upsert_entity(self, metadata: OntologyEntityMetadata) -> None:
        rows = self.connection.execute_query(
            entity_selector("e", "$metadata.entity_id", metadata.entity_id)
            + """
               SET e.indexingOntologyCanonicalName=$canonical,
                   e.indexingOntologyPrimaryType=$metadata.primary_type,
                   e.indexingOntologyVersion=$metadata.ontology_version,
                   e.indexingOntologyTypes=reduce(
                     result=coalesce(e.indexingOntologyTypes,[]),
                     value IN $metadata.ontology_types |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyRawTypes=reduce(
                     result=coalesce(e.indexingOntologyRawTypes,[]),
                     value IN $metadata.raw_types |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyAliases=reduce(
                     result=coalesce(e.indexingOntologyAliases,[]),
                     value IN $metadata.aliases |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyCanonicalAliases=reduce(
                     result=coalesce(e.indexingOntologyCanonicalAliases,[]),
                     value IN $canonical_aliases |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               RETURN e""",
            {
                "metadata": metadata.model_dump(),
                "canonical": _canonical_name(metadata.canonical_name),
                "canonical_aliases": [
                    _canonical_name(alias) for alias in metadata.aliases
                ],
            },
        )
        if not rows:
            raise KeyError(f"Unknown LightRAG entity: {metadata.entity_id}")
        self.connection.execute_query(
            entity_selector("e", "$entity_id", metadata.entity_id)
            + """
               UNWIND $types AS type
               MATCH (c:IndexingOntologyClass {
                 ontologyVersion:$version, ontologyKey:type})
               MERGE (e)-[:INSTANCE_OF]->(c)""",
            {
                "entity_id": metadata.entity_id,
                "types": metadata.ontology_types,
                "version": metadata.ontology_version,
            },
        )

    def upsert_assertion(self, assertion: OntologyAssertion) -> None:
        rows = self.connection.execute_query(
            entity_selector(
                "s", "$assertion.source_entity_id", assertion.source_entity_id
            )
            + entity_selector(
                "t", "$assertion.target_entity_id", assertion.target_entity_id
            )
            + """
               MATCH (p:IndexingOntologyPredicate {
                 ontologyVersion:$assertion.ontology_version,
                 ontologyKey:$assertion.predicate})
               MERGE (a:IndexingOntologyAssertion {
                 assertionId:$assertion.assertion_id})
               WITH s,t,p,a,
                    coalesce(a.evidenceStatus,'unverified') AS previousEvidenceStatus
               SET a.relationId=$assertion.relation_id,
                   a.sourceName=$assertion.source_name,
                   a.targetName=$assertion.target_name,
                   a.predicate=$assertion.predicate,
                   a.proposedPredicate=$assertion.proposed_predicate,
                   a.rawPredicate=$assertion.raw_predicate,
                   a.description=$assertion.description,
                   a.evidence=CASE
                     WHEN $assertion.evidence <> '' THEN $assertion.evidence
                     ELSE coalesce(a.evidence,'') END,
                   a.validationStatus=CASE
                     WHEN previousEvidenceStatus='grounded'
                          AND $assertion.evidence_status='unverified'
                     THEN coalesce(a.validationStatus,$assertion.validation_status)
                     ELSE $assertion.validation_status END,
                   a.evidenceStatus=CASE
                     WHEN previousEvidenceStatus='grounded'
                          OR $assertion.evidence_status='grounded'
                     THEN 'grounded' ELSE 'unverified' END,
                   a.sourceChunkId=$assertion.source_chunk_id,
                   a.ontologyVersion=$assertion.ontology_version,
                   a.descriptionFragments=reduce(
                     result=coalesce(a.descriptionFragments,[]),
                     value IN $assertion.description_fragments |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   a.evidenceQuotes=reduce(
                     result=coalesce(a.evidenceQuotes,[]),
                     value IN $assertion.evidence_quotes |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   a.sourceChunkIds=reduce(
                     result=coalesce(a.sourceChunkIds,[]),
                     value IN $assertion.source_chunk_ids |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               MERGE (a)-[:SUBJECT]->(s)
               MERGE (a)-[:OBJECT]->(t)
               MERGE (a)-[:PREDICATE]->(p)
               RETURN a""",
            {"assertion": assertion.model_dump()},
        )
        if not rows:
            raise KeyError(
                "Unknown ontology assertion endpoint or predicate: "
                f"{assertion.assertion_id}"
            )
        self.connection.execute_query(
            """MATCH (a:IndexingOntologyAssertion {
                 assertionId:$assertion.assertion_id})
               OPTIONAL MATCH (c:Chunk {lightRagId:$assertion.source_chunk_id})
               FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END |
                 MERGE (a)-[:EVIDENCE]->(c))""",
            {"assertion": assertion.model_dump()},
        )
        if assertion.evidence_status != "grounded":
            return
        relation_rows = self.connection.execute_query(
            """MATCH (:Entity)-[r:RELATED]-(:Entity)
               WHERE r.lightRagId=$assertion.relation_id
               SET r.indexingOntologyVersion=$assertion.ontology_version,
                   r.indexingOntologyPredicates=reduce(
                     result=coalesce(r.indexingOntologyPredicates,[]),
                     value IN [$assertion.predicate] |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   r.indexingOntologyAssertionIds=reduce(
                     result=coalesce(r.indexingOntologyAssertionIds,[]),
                     value IN [$assertion.assertion_id] |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               RETURN r""",
            {"assertion": assertion.model_dump()},
        )
        if not relation_rows:
            raise KeyError(f"Unknown LightRAG relation: {assertion.relation_id}")


class Neo4jOntologyIndexMetadataStoreNoTbox(Neo4jOntologyIndexMetadataStore):
    """Wie Neo4jOntologyIndexMetadataStore, schreibt aber keine T-Box.

    IndexingOntologyClass/IndexingOntologyPredicate samt SUBCLASS_OF/DOMAIN/
    RANGE werden nie angelegt; kein Retrieval-Pfad liest sie (siehe
    ontologyRetrieval/pathRagOntologyRetrieval, die nur INSTANCE_OF und
    Assertion-Knoten lesen). upsert_entity setzt keine INSTANCE_OF-Kante,
    upsert_assertion keine PREDICATE-Kante; das Praedikat bleibt als
    Property auf der Assertion erhalten.
    """

    def ensure_schema(self, ontology: HardcodedOntology) -> None:
        if self._is_initialized(ontology):
            return
        with self._schema_lock:
            if self._is_initialized(ontology):
                return
            self.connection.execute_query(
                "CREATE CONSTRAINT indexing_ontology_assertion IF NOT EXISTS "
                "FOR (a:IndexingOntologyAssertion) REQUIRE a.assertionId IS UNIQUE"
            )
            self._initialized_versions[ontology.version] = ontology.name

    def upsert_entity(self, metadata: OntologyEntityMetadata) -> None:
        rows = self.connection.execute_query(
            entity_selector("e", "$metadata.entity_id", metadata.entity_id)
            + """
               SET e.indexingOntologyCanonicalName=$canonical,
                   e.indexingOntologyPrimaryType=$metadata.primary_type,
                   e.indexingOntologyVersion=$metadata.ontology_version,
                   e.indexingOntologyTypes=reduce(
                     result=coalesce(e.indexingOntologyTypes,[]),
                     value IN $metadata.ontology_types |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyRawTypes=reduce(
                     result=coalesce(e.indexingOntologyRawTypes,[]),
                     value IN $metadata.raw_types |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyAliases=reduce(
                     result=coalesce(e.indexingOntologyAliases,[]),
                     value IN $metadata.aliases |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   e.indexingOntologyCanonicalAliases=reduce(
                     result=coalesce(e.indexingOntologyCanonicalAliases,[]),
                     value IN $canonical_aliases |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               RETURN e""",
            {
                "metadata": metadata.model_dump(),
                "canonical": _canonical_name(metadata.canonical_name),
                "canonical_aliases": [
                    _canonical_name(alias) for alias in metadata.aliases
                ],
            },
        )
        if not rows:
            raise KeyError(f"Unknown LightRAG entity: {metadata.entity_id}")
        # Keine IndexingOntologyClass-Knoten vorhanden, also keine INSTANCE_OF-Kante.

    def upsert_assertion(self, assertion: OntologyAssertion) -> None:
        rows = self.connection.execute_query(
            entity_selector(
                "s", "$assertion.source_entity_id", assertion.source_entity_id
            )
            + entity_selector(
                "t", "$assertion.target_entity_id", assertion.target_entity_id
            )
            + """
               MERGE (a:IndexingOntologyAssertion {
                 assertionId:$assertion.assertion_id})
               WITH s,t,a,
                    coalesce(a.evidenceStatus,'unverified') AS previousEvidenceStatus
               SET a.relationId=$assertion.relation_id,
                   a.sourceName=$assertion.source_name,
                   a.targetName=$assertion.target_name,
                   a.predicate=$assertion.predicate,
                   a.proposedPredicate=$assertion.proposed_predicate,
                   a.rawPredicate=$assertion.raw_predicate,
                   a.description=$assertion.description,
                   a.evidence=CASE
                     WHEN $assertion.evidence <> '' THEN $assertion.evidence
                     ELSE coalesce(a.evidence,'') END,
                   a.validationStatus=CASE
                     WHEN previousEvidenceStatus='grounded'
                          AND $assertion.evidence_status='unverified'
                     THEN coalesce(a.validationStatus,$assertion.validation_status)
                     ELSE $assertion.validation_status END,
                   a.evidenceStatus=CASE
                     WHEN previousEvidenceStatus='grounded'
                          OR $assertion.evidence_status='grounded'
                     THEN 'grounded' ELSE 'unverified' END,
                   a.sourceChunkId=$assertion.source_chunk_id,
                   a.ontologyVersion=$assertion.ontology_version,
                   a.descriptionFragments=reduce(
                     result=coalesce(a.descriptionFragments,[]),
                     value IN $assertion.description_fragments |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   a.evidenceQuotes=reduce(
                     result=coalesce(a.evidenceQuotes,[]),
                     value IN $assertion.evidence_quotes |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   a.sourceChunkIds=reduce(
                     result=coalesce(a.sourceChunkIds,[]),
                     value IN $assertion.source_chunk_ids |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               MERGE (a)-[:SUBJECT]->(s)
               MERGE (a)-[:OBJECT]->(t)
               RETURN a""",
            {"assertion": assertion.model_dump()},
        )
        if not rows:
            raise KeyError(
                "Unknown ontology assertion endpoint: "
                f"{assertion.assertion_id}"
            )
        self.connection.execute_query(
            """MATCH (a:IndexingOntologyAssertion {
                 assertionId:$assertion.assertion_id})
               OPTIONAL MATCH (c:Chunk {lightRagId:$assertion.source_chunk_id})
               FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END |
                 MERGE (a)-[:EVIDENCE]->(c))""",
            {"assertion": assertion.model_dump()},
        )
        if assertion.evidence_status != "grounded":
            return
        relation_rows = self.connection.execute_query(
            """MATCH (:Entity)-[r:RELATED]-(:Entity)
               WHERE r.lightRagId=$assertion.relation_id
               SET r.indexingOntologyVersion=$assertion.ontology_version,
                   r.indexingOntologyPredicates=reduce(
                     result=coalesce(r.indexingOntologyPredicates,[]),
                     value IN [$assertion.predicate] |
                     CASE WHEN value IN result THEN result ELSE result + value END),
                   r.indexingOntologyAssertionIds=reduce(
                     result=coalesce(r.indexingOntologyAssertionIds,[]),
                     value IN [$assertion.assertion_id] |
                     CASE WHEN value IN result THEN result ELSE result + value END)
               RETURN r""",
            {"assertion": assertion.model_dump()},
        )
        if not relation_rows:
            raise KeyError(f"Unknown LightRAG relation: {assertion.relation_id}")


class Neo4jOntologyIndexMetadataStoreEdgeOnly(Neo4jOntologyIndexMetadataStoreNoTbox):
    """Schreibt weder T-Box noch IndexingOntologyAssertion-Knoten.

    Prädikat, Validierungs- und Belegstatus landen direkt als Properties auf
    der nativen RELATED-Kante, deren lightRagId == assertion.relation_id ist
    (der Overlay legt eine Assertion nur an, wenn diese Kante schon existiert,
    siehe OntologyOverlayDocumentProcessor._persist_overlay). Pro Kante ein
    String-Eintrag je Prädikat in indexingOntologyFacts
    ("<predicate>\x01<validation_status>\x01<evidence_status>"), dieselbe
    sticky-grounded-Merge-Logik wie vorher der Assertion-Knoten. Kein APOC
    noetig (das Cluster erlaubt nur apoc.path.*/apoc.version), reines Cypher.
    """

    def ensure_schema(self, ontology: HardcodedOntology) -> None:
        # Kein Knoten, kein Constraint - es gibt nichts anzulegen.
        return

    def upsert_assertion(self, assertion: OntologyAssertion) -> None:
        rows = self.connection.execute_query(
            "MATCH (r:RELATED) WHERE r.lightRagId=$assertion.relation_id "
            "WITH r, "
            "  [x IN coalesce(r.indexingOntologyFacts,[]) "
            "   WHERE x STARTS WITH $assertion.predicate + '\u0001'] AS existing "
            "WITH r, existing, "
            "  CASE WHEN size(existing)=0 THEN 'unverified' "
            "       ELSE split(existing[0],'\u0001')[2] END AS previousEvidenceStatus, "
            "  CASE WHEN size(existing)=0 THEN null "
            "       ELSE split(existing[0],'\u0001')[1] END AS previousValidationStatus "
            "WITH r, "
            "  CASE WHEN previousEvidenceStatus='grounded' "
            "            AND $assertion.evidence_status='unverified' "
            "       THEN coalesce(previousValidationStatus,$assertion.validation_status) "
            "       ELSE $assertion.validation_status END AS mergedValidationStatus, "
            "  CASE WHEN previousEvidenceStatus='grounded' "
            "            OR $assertion.evidence_status='grounded' "
            "       THEN 'grounded' ELSE 'unverified' END AS mergedEvidenceStatus "
            "SET r.indexingOntologyVersion=$assertion.ontology_version, "
            "    r.indexingOntologyFacts=" 
            "      [x IN coalesce(r.indexingOntologyFacts,[]) "
            "       WHERE NOT x STARTS WITH $assertion.predicate + '\u0001'] "
            "      + [$assertion.predicate + '\u0001' + mergedValidationStatus "
            "         + '\u0001' + mergedEvidenceStatus], "
            "    r.indexingOntologySourceChunkIds=reduce("
            "      result=coalesce(r.indexingOntologySourceChunkIds,[]), "
            "      value IN $assertion.source_chunk_ids | "
            "      CASE WHEN value IN result THEN result ELSE result + value END) "
            "RETURN r",
            {"assertion": assertion.model_dump()},
        )
        if not rows:
            raise KeyError(f"Unknown LightRAG relation: {assertion.relation_id}")


class InMemoryOntologyIndexMetadataStore:
    def __init__(self) -> None:
        self.ontology: HardcodedOntology | None = None
        self.entities: dict[str, OntologyEntityMetadata] = {}
        self.assertions: dict[str, OntologyAssertion] = {}

    def ensure_schema(self, ontology: HardcodedOntology) -> None:
        self.ontology = ontology

    def find_entity_by_name(self, name: str) -> OntologyEntityMetadata | None:
        canonical = _canonical_name(name)
        for metadata in self.entities.values():
            candidates = [metadata.canonical_name, *metadata.aliases]
            if canonical in {_canonical_name(item) for item in candidates}:
                return metadata.model_copy(deep=True)
        return None

    def upsert_entity(self, metadata: OntologyEntityMetadata) -> None:
        existing = self.entities.get(metadata.entity_id)
        self.entities[metadata.entity_id] = metadata.model_copy(
            update={
                "ontology_types": unique_phrases(
                    [
                        *(existing.ontology_types if existing else []),
                        *metadata.ontology_types,
                    ]
                ),
                "raw_types": unique_phrases(
                    [
                        *(existing.raw_types if existing else []),
                        *metadata.raw_types,
                    ]
                ),
                "aliases": unique_phrases(
                    [*(existing.aliases if existing else []), *metadata.aliases]
                ),
                "source_chunk_ids": unique_phrases(
                    [
                        *(existing.source_chunk_ids if existing else []),
                        *metadata.source_chunk_ids,
                    ]
                ),
            }
        )

    def upsert_assertion(self, assertion: OntologyAssertion) -> None:
        existing = self.assertions.get(assertion.assertion_id)
        grounded = bool(
            assertion.evidence_status == "grounded"
            or existing and existing.evidence_status == "grounded"
        )
        self.assertions[assertion.assertion_id] = assertion.model_copy(
            update={
                "evidence": (
                    assertion.evidence
                    or (existing.evidence if existing else "")
                ),
                "evidence_status": "grounded" if grounded else "unverified",
                "description_fragments": unique_phrases(
                    [
                        *(existing.description_fragments if existing else []),
                        *assertion.description_fragments,
                    ]
                ),
                "evidence_quotes": unique_phrases(
                    [
                        *(existing.evidence_quotes if existing else []),
                        *assertion.evidence_quotes,
                    ]
                ),
                "source_chunk_ids": unique_phrases(
                    [
                        *(existing.source_chunk_ids if existing else []),
                        *assertion.source_chunk_ids,
                    ]
                ),
            },
            deep=True,
        )


def _canonical_name(value: str) -> str:
    return " ".join((value or "").casefold().split())


_STORE: Neo4jOntologyIndexMetadataStore | None = None
_STORE_LOCK = threading.Lock()


def get_ontology_index_metadata_store() -> Neo4jOntologyIndexMetadataStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = Neo4jOntologyIndexMetadataStore(getDbConnection())
    return _STORE


def clear_ontology_index_metadata_store() -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = None


_STORE_NO_TBOX: Neo4jOntologyIndexMetadataStoreNoTbox | None = None
_STORE_NO_TBOX_LOCK = threading.Lock()


def get_ontology_index_metadata_store_no_tbox() -> Neo4jOntologyIndexMetadataStoreNoTbox:
    global _STORE_NO_TBOX
    if _STORE_NO_TBOX is None:
        with _STORE_NO_TBOX_LOCK:
            if _STORE_NO_TBOX is None:
                _STORE_NO_TBOX = Neo4jOntologyIndexMetadataStoreNoTbox(getDbConnection())
    return _STORE_NO_TBOX


def clear_ontology_index_metadata_store_no_tbox() -> None:
    global _STORE_NO_TBOX
    with _STORE_NO_TBOX_LOCK:
        _STORE_NO_TBOX = None


_STORE_EDGE_ONLY: Neo4jOntologyIndexMetadataStoreEdgeOnly | None = None
_STORE_EDGE_ONLY_LOCK = threading.Lock()


def get_ontology_index_metadata_store_edge_only() -> Neo4jOntologyIndexMetadataStoreEdgeOnly:
    global _STORE_EDGE_ONLY
    if _STORE_EDGE_ONLY is None:
        with _STORE_EDGE_ONLY_LOCK:
            if _STORE_EDGE_ONLY is None:
                _STORE_EDGE_ONLY = Neo4jOntologyIndexMetadataStoreEdgeOnly(getDbConnection())
    return _STORE_EDGE_ONLY


def clear_ontology_index_metadata_store_edge_only() -> None:
    global _STORE_EDGE_ONLY
    with _STORE_EDGE_ONLY_LOCK:
        _STORE_EDGE_ONLY = None
