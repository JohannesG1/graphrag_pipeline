from __future__ import annotations

import unittest
import os
from unittest.mock import patch

from neo4j.exceptions import ServiceUnavailable, TransientError
from db.DbConnection import ConnectionInfo, Neo4jConnection, getDbConnection


class RecordingConnection(Neo4jConnection):
    def __init__(self, indexes: list[dict]) -> None:
        self.indexes = indexes
        self.calls: list[tuple[str, dict | None]] = []

    def execute_query(self, query: str, params=None):
        normalized = " ".join(query.split())
        self.calls.append((normalized, params))
        if normalized.startswith("SHOW INDEXES"):
            return self.indexes
        return []


class SequencedSession:
    def __init__(self, driver: "SequencedDriver") -> None:
        self.driver = driver

    def __enter__(self) -> "SequencedSession":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def run(self, query: str, **params):
        self.driver.calls.append((query, params))
        outcome = self.driver.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class SequencedDriver:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict]] = []
        self.sessions_opened = 0

    def session(self) -> SequencedSession:
        self.sessions_opened += 1
        return SequencedSession(self)

    def close(self) -> None:
        pass


class ConnectionResult:
    def single(self) -> dict[str, str]:
        return {"message": "Neo4j connection successful"}


def _connection_with_driver(driver: SequencedDriver) -> Neo4jConnection:
    connection = object.__new__(Neo4jConnection)
    connection.driver = driver
    return connection


def _index(dimensions: int) -> dict:
    return {
        "type": "VECTOR",
        "labelsOrTypes": ["Chunk"],
        "properties": ["embedding"],
        "options": {
            "indexConfig": {
                "vector.dimensions": dimensions,
                "vector.similarity_function": "COSINE",
            }
        },
    }


class VectorIndexSchemaTests(unittest.TestCase):
    def test_rebuilds_persisted_index_with_wrong_dimensions(self) -> None:
        connection = RecordingConnection([_index(384)])

        connection._createVectorIndex()

        queries = [query for query, _ in connection.calls]
        self.assertTrue(any(query.startswith("DROP INDEX") for query in queries))
        create = next(query for query in queries if query.startswith("CREATE VECTOR INDEX"))
        self.assertIn("`vector.dimensions`: 2560", create)
        self.assertTrue(any(query.startswith("CALL db.awaitIndex") for query in queries))

    def test_keeps_matching_index_and_waits_until_online(self) -> None:
        connection = RecordingConnection([_index(2560)])

        connection._createVectorIndex()

        queries = [query for query, _ in connection.calls]
        self.assertFalse(any(query.startswith("DROP INDEX") for query in queries))
        self.assertFalse(any(query.startswith("CREATE VECTOR INDEX") for query in queries))
        self.assertTrue(any(query.startswith("CALL db.awaitIndex") for query in queries))


class TransientQueryRetryTests(unittest.TestCase):
    def test_retries_deadlock_in_a_new_session_and_returns_rows(self) -> None:
        driver = SequencedDriver([
            TransientError("deadlock one"),
            TransientError("deadlock two"),
            [{"value": 42}],
        ])
        connection = _connection_with_driver(driver)

        with (
            patch("db.DbConnection.random.uniform", return_value=0.025),
            patch("db.DbConnection.time.sleep") as sleep,
        ):
            rows = connection.execute_query("RETURN $value AS value", {"value": 42})

        self.assertEqual(rows, [{"value": 42}])
        self.assertEqual(driver.sessions_opened, 3)
        self.assertEqual(len(driver.calls), 3)
        self.assertEqual(sleep.call_count, 2)


class ConnectionConfigurationTests(unittest.TestCase):
    def tearDown(self) -> None:
        getDbConnection.cache_clear()

    def test_factory_reads_kubernetes_environment(self) -> None:
        environment = {
            "DB_HOST": "neo4j-svc",
            "DB_PORT": "7687",
            "DB_PROTOCOL": "bolt",
            "DB_USER": "neo4j",
            "DB_PASSWORD": "secret",
            "DB_CONNECTION_TIMEOUT_SECONDS": "45",
            "EMBEDDING_DIMENSIONS": "1024",
        }

        with (
            patch.dict(os.environ, environment, clear=False),
            patch("db.DbConnection.Neo4jConnection") as constructor,
        ):
            getDbConnection()

        info: ConnectionInfo = constructor.call_args.kwargs["connectionInfo"]
        self.assertEqual(info.getURI(), "bolt://neo4j-svc:7687")
        self.assertEqual(info.user, "neo4j")
        self.assertEqual(info.password, "secret")
        self.assertEqual(
            constructor.call_args.kwargs["embedding_dimensions"], 1024
        )
        self.assertEqual(
            constructor.call_args.kwargs["connection_timeout_seconds"], 45.0
        )

    def test_connection_retries_until_neo4j_is_available(self) -> None:
        driver = SequencedDriver([
            ServiceUnavailable("starting"),
            ConnectionResult(),
        ])

        with (
            patch("db.DbConnection.GraphDatabase.driver", return_value=driver),
            patch("db.DbConnection.time.sleep") as sleep,
        ):
            connection = Neo4jConnection(
                ConnectionInfo(
                    password="secret",
                    user="neo4j",
                    host="neo4j-svc",
                    port=7687,
                    protocol="bolt",
                ),
                connection_timeout_seconds=10,
            )

        self.assertIs(connection.driver, driver)
        self.assertEqual(driver.sessions_opened, 2)
        sleep.assert_called_once()

    def test_does_not_retry_permanent_errors(self) -> None:
        driver = SequencedDriver([ValueError("invalid query")])
        connection = _connection_with_driver(driver)

        with patch("db.DbConnection.time.sleep") as sleep:
            with self.assertRaisesRegex(ValueError, "invalid query"):
                connection.execute_query("INVALID")

        self.assertEqual(driver.sessions_opened, 1)
        sleep.assert_not_called()

    def test_reraises_after_bounded_number_of_transient_failures(self) -> None:
        driver = SequencedDriver([
            TransientError("deadlock") for _ in range(3)
        ])
        connection = _connection_with_driver(driver)
        connection.TRANSIENT_QUERY_MAX_ATTEMPTS = 3

        with (
            patch("db.DbConnection.random.uniform", return_value=0.025),
            patch("db.DbConnection.time.sleep") as sleep,
        ):
            with self.assertRaises(TransientError):
                connection.execute_query("MERGE (n:Node)")

        self.assertEqual(driver.sessions_opened, 3)
        self.assertEqual(sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
