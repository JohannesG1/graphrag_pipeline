from __future__ import annotations

import unittest

from Indexing_onthologie.models import OntologyAssertion, OntologyEntityMetadata
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from Indexing_onthologie.storage import Neo4jOntologyIndexMetadataStoreNoTbox


class RecordingConnection:
    """Zeichnet jede Cypher-Query auf, ohne eine echte Datenbank zu brauchen."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.queries.append(normalized)
        if "RETURN e" in normalized or "RETURN a" in normalized:
            return [{"e": {}, "a": {}}]
        if "RETURN r" in normalized:
            return [{"r": {}}]
        return []


class NoTboxStorageTest(unittest.TestCase):
    """Neo4jOntologyIndexMetadataStoreNoTbox darf nie T-Box-Struktur schreiben."""

    def test_ensure_schema_creates_only_the_assertion_constraint(self) -> None:
        connection = RecordingConnection()
        store = Neo4jOntologyIndexMetadataStoreNoTbox(connection)

        store.ensure_schema(HEAVY_REFINED_ONTOLOGY)

        self.assertEqual(len(connection.queries), 1)
        self.assertIn("IndexingOntologyAssertion", connection.queries[0])
        self.assertNotIn("IndexingOntologyClass", connection.queries[0])
        self.assertNotIn("IndexingOntologyPredicate", connection.queries[0])

    def test_ensure_schema_is_cached_per_version(self) -> None:
        connection = RecordingConnection()
        store = Neo4jOntologyIndexMetadataStoreNoTbox(connection)

        store.ensure_schema(HEAVY_REFINED_ONTOLOGY)
        store.ensure_schema(HEAVY_REFINED_ONTOLOGY)

        self.assertEqual(len(connection.queries), 1)

    def test_upsert_entity_writes_no_instance_of_edge(self) -> None:
        connection = RecordingConnection()
        store = Neo4jOntologyIndexMetadataStoreNoTbox(connection)

        store.upsert_entity(
            OntologyEntityMetadata(
                entity_id="lr-ent-1",
                canonical_name="Walker Percy",
                primary_type="writer",
                ontology_types=["writer", "person"],
                ontology_version=HEAVY_REFINED_ONTOLOGY.version,
            )
        )

        self.assertEqual(len(connection.queries), 1)
        self.assertNotIn("INSTANCE_OF", connection.queries[0])
        self.assertNotIn("IndexingOntologyClass", connection.queries[0])

    def test_upsert_assertion_writes_no_predicate_edge(self) -> None:
        connection = RecordingConnection()
        store = Neo4jOntologyIndexMetadataStoreNoTbox(connection)

        store.upsert_assertion(
            OntologyAssertion(
                assertion_id="io-assert-1",
                relation_id="lr-rel-1",
                source_entity_id="lr-ent-1",
                target_entity_id="lr-ent-2",
                source_name="Walker Percy",
                target_name="Louisiana",
                predicate="lived_in",
                proposed_predicate="lived_in",
                raw_predicate="lived in",
                description="lebte dort",
                validation_status="valid",
                evidence_status="unverified",
                source_chunk_id="chunk-1",
                ontology_version=HEAVY_REFINED_ONTOLOGY.version,
            )
        )

        joined = " ".join(connection.queries)
        self.assertNotIn("IndexingOntologyPredicate", joined)
        self.assertNotIn(":PREDICATE]", joined)
        self.assertIn(":SUBJECT]->(s)", joined)
        self.assertIn(":OBJECT]->(t)", joined)
        self.assertIn("a.predicate=$assertion.predicate", joined)




class RecordingConnectionForEdge(RecordingConnection):
    """Wie RecordingConnection, liefert aber eine Zeile fuer RETURN r zurueck."""

    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.queries.append(normalized)
        if normalized.endswith("RETURN r"):
            return [{"r": {}}]
        return []


class _EmptyConnection:
    """Antwortet auf jede Query mit keiner Zeile - simuliert eine fehlende Kante."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def execute_query(self, query: str, params=None):
        self.queries.append(" ".join(query.split()))
        return []


class EdgeOnlyStorageTest(unittest.TestCase):
    """Neo4jOntologyIndexMetadataStoreEdgeOnly darf weder T-Box noch Assertion schreiben."""

    def test_ensure_schema_writes_nothing(self) -> None:
        from Indexing_onthologie.storage import Neo4jOntologyIndexMetadataStoreEdgeOnly

        connection = RecordingConnectionForEdge()
        store = Neo4jOntologyIndexMetadataStoreEdgeOnly(connection)

        store.ensure_schema(HEAVY_REFINED_ONTOLOGY)

        self.assertEqual(connection.queries, [])

    def test_upsert_assertion_writes_only_on_related_edge(self) -> None:
        from Indexing_onthologie.storage import Neo4jOntologyIndexMetadataStoreEdgeOnly

        connection = RecordingConnectionForEdge()
        store = Neo4jOntologyIndexMetadataStoreEdgeOnly(connection)

        store.upsert_assertion(
            OntologyAssertion(
                assertion_id="io-assert-1",
                relation_id="lr-rel-1",
                source_entity_id="lr-ent-1",
                target_entity_id="lr-ent-2",
                source_name="Walker Percy",
                target_name="Louisiana",
                predicate="lived_in",
                proposed_predicate="lived_in",
                raw_predicate="lived in",
                description="lebte dort",
                validation_status="valid",
                evidence_status="grounded",
                source_chunk_id="chunk-1",
                ontology_version=HEAVY_REFINED_ONTOLOGY.version,
            )
        )

        self.assertEqual(len(connection.queries), 1)
        query = connection.queries[0]
        self.assertIn("MATCH (r:RELATED)", query)
        self.assertNotIn("IndexingOntologyAssertion", query)
        self.assertNotIn("IndexingOntologyClass", query)
        self.assertNotIn("IndexingOntologyPredicate", query)
        self.assertIn("indexingOntologyFacts", query)
        self.assertIn("indexingOntologySourceChunkIds", query)

    def test_upsert_assertion_raises_when_relation_is_missing(self) -> None:
        from Indexing_onthologie.storage import Neo4jOntologyIndexMetadataStoreEdgeOnly

        connection = _EmptyConnection()
        store = Neo4jOntologyIndexMetadataStoreEdgeOnly(connection)

        with self.assertRaises(KeyError):
            store.upsert_assertion(
                OntologyAssertion(
                    assertion_id="io-assert-2",
                    relation_id="lr-rel-missing",
                    source_entity_id="lr-ent-1",
                    target_entity_id="lr-ent-2",
                    source_name="A",
                    target_name="B",
                    predicate="lived_in",
                    proposed_predicate="lived_in",
                    raw_predicate="lived in",
                    description="x",
                    validation_status="valid",
                    evidence_status="unverified",
                    source_chunk_id="chunk-1",
                    ontology_version=HEAVY_REFINED_ONTOLOGY.version,
                )
            )


if __name__ == "__main__":
    unittest.main()
