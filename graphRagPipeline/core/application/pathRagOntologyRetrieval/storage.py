from __future__ import annotations

from typing import Protocol, Sequence

from ontologyRetrieval.models import RetrievalAssertion
from utils.retrieval_budget import check_budget, phase


class PathOntologyStore(Protocol):
    def incident_assertions(self, version: str, entity_ids: Sequence[str]) -> list[RetrievalAssertion]: ...

    def entity_types(self, version: str, entity_ids: Sequence[str]) -> dict[str, list[str]]: ...


class Neo4jPathOntologyStore:
    """Read complete incident annotations before query-dependent neighbour selection.

    No schema writes, global scans or arbitrary assertion limit are used here.
    The existing Entity.lightRagId index grounds each batch; the request deadline
    bounds high-degree reads. All memoization belongs to the individual request.
    """

    def __init__(self, connection):
        self.connection = connection

    def incident_assertions(self, version, entity_ids):
        result = {}
        ids = sorted(set(entity_ids))
        with phase("ontology_assertions"):
            for offset in range(0, len(ids), 16):
                check_budget()
                rows = self.connection.execute_query(
                    "UNWIND $ids AS entity_id "
                    "MATCH (e:Entity {lightRagId:entity_id}) "
                    "MATCH (a:IndexingOntologyAssertion)-[:SUBJECT|OBJECT]->(e) "
                    "WHERE a.ontologyVersion=$version "
                    "WITH DISTINCT a "
                    "MATCH (a)-[:SUBJECT]->(s:Entity) "
                    "MATCH (a)-[:OBJECT]->(t:Entity) "
                    "RETURN a.assertionId AS assertion_id, "
                    "coalesce(a.relationId,'') AS relation_id, "
                    "s.lightRagId AS source_entity_id, t.lightRagId AS target_entity_id, "
                    "coalesce(a.sourceName,'') AS source_name, "
                    "coalesce(a.targetName,'') AS target_name, "
                    "coalesce(a.predicate,'') AS predicate, "
                    "coalesce(a.validationStatus,'fallback') AS validation_status, "
                    "coalesce(a.evidenceStatus,'unverified') AS evidence_status, "
                    "coalesce(a.sourceChunkIds,[]) AS source_chunk_ids, "
                    "a.ontologyVersion AS ontology_version",
                    {"ids": ids[offset:offset + 16], "version": version},
                )
                for index, row in enumerate(rows):
                    if index % 256 == 0:
                        check_budget()
                    assertion = RetrievalAssertion.model_validate(row)
                    result[assertion.assertion_id] = assertion
        return sorted(result.values(), key=lambda item: item.assertion_id)

    def entity_types(self, version, entity_ids):
        result = {}
        ids = sorted(set(entity_ids))
        with phase("ontology_types"):
            for offset in range(0, len(ids), 256):
                check_budget()
                rows = self.connection.execute_query(
                    "UNWIND $ids AS entity_id "
                    "MATCH (e:Entity {lightRagId:entity_id}) "
                    "OPTIONAL MATCH (e)-[:INSTANCE_OF]->"
                    "(c:IndexingOntologyClass {ontologyVersion:$version}) "
                    "RETURN entity_id, collect(DISTINCT c.ontologyKey) AS types",
                    {"ids": ids[offset:offset + 256], "version": version},
                )
                result.update({row["entity_id"]: row.get("types", []) for row in rows})
        return result
