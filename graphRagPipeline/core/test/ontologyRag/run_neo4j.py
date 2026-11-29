"""Run the retrieval contract against an explicitly selected empty test database."""

import argparse
import unittest

from neo4j import GraphDatabase, Query

from graphRagPipeline.core.application.ontologyRag.storage import Neo4jStore
from .test_module import TestPipeline


class Connection:
    def __init__(self, driver):
        self.driver = driver

    def execute_query(self, statement, parameters, timeout_seconds=60):
        with self.driver.session() as session:
            return [record.data() for record in session.run(Query(statement, timeout=timeout_seconds), parameters)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True)
    args = parser.parse_args()
    with GraphDatabase.driver(args.uri, auth=None) as driver:
        connection = Connection(driver)
        if connection.execute_query("MATCH (n) RETURN count(n) AS count", {})[0]["count"]:
            parser.error("Integration tests require an empty disposable database")
        TestPipeline.store_factory = staticmethod(lambda: Neo4jStore(connection))
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestPipeline))
        return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
