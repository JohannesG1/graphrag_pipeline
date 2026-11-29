from __future__ import annotations

import unittest

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY, HardcodedOntology
from Indexing_onthologie.storage import (
    Neo4jOntologyIndexMetadataStore,
    Neo4jOntologyIndexMetadataStoreNoTbox,
)


class _Connection:
    """Zeichnet Queries auf; `foreign_name` simuliert eine schon belegte Version in der DB."""

    def __init__(self, foreign_name: str | None = None) -> None:
        self.foreign_name = foreign_name
        self.calls: list[tuple[str, dict]] = []

    def execute_query(self, query: str, params=None):
        self.calls.append((" ".join(query.split()), params or {}))
        if "RETURN c.ontologyName AS name" in query and self.foreign_name:
            return [{"name": self.foreign_name}]
        return []


def _same_version_other_name() -> HardcodedOntology:
    return HardcodedOntology(
        name="other_ontology",
        version=HEAVY_ONTOLOGY.version,
        classes=HEAVY_ONTOLOGY.classes.values(),
        relations=HEAVY_ONTOLOGY.relations.values(),
    )


class OntologyVersionIdentityTests(unittest.TestCase):
    def test_tbox_nodes_carry_the_ontology_name(self) -> None:
        connection = _Connection()
        Neo4jOntologyIndexMetadataStore(connection).ensure_schema(HEAVY_ONTOLOGY)

        upserts = [
            params
            for query, params in connection.calls
            if "SET c.ontologyVersion" in query or "SET p.ontologyVersion" in query
        ]
        self.assertEqual(len(upserts), 2)
        for params in upserts:
            self.assertEqual(params["name"], HEAVY_ONTOLOGY.name)

    def test_second_schema_under_the_same_version_is_rejected_in_process(self) -> None:
        for store_type in (
            Neo4jOntologyIndexMetadataStore,
            Neo4jOntologyIndexMetadataStoreNoTbox,
        ):
            with self.subTest(store=store_type.__name__):
                store = store_type(_Connection())
                store.ensure_schema(HEAVY_ONTOLOGY)
                store.ensure_schema(HEAVY_ONTOLOGY)

                with self.assertRaisesRegex(ValueError, "already used"):
                    store.ensure_schema(_same_version_other_name())

    def test_version_stored_for_another_schema_is_rejected(self) -> None:
        connection = _Connection(foreign_name="other_ontology")
        store = Neo4jOntologyIndexMetadataStore(connection)

        with self.assertRaisesRegex(ValueError, "already stored"):
            store.ensure_schema(HEAVY_ONTOLOGY)
        self.assertFalse(
            any("MERGE (c:IndexingOntologyClass" in query for query, _ in connection.calls)
        )


if __name__ == "__main__":
    unittest.main()
