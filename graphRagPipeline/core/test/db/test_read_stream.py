import unittest
from unittest.mock import MagicMock

from db.DbConnection import Neo4jConnection


class ReadStreamTests(unittest.TestCase):
    def connection(self):
        connection = object.__new__(Neo4jConnection)
        connection.driver = MagicMock()
        session = connection.driver.session.return_value.__enter__.return_value
        return connection, session

    def test_stream_is_lazy_and_closes_session(self):
        connection, session = self.connection()
        session.run.return_value = iter([{"id": "one"}, {"id": "two"}])
        rows = connection.iter_query("MATCH (e) RETURN e.id AS id")
        connection.driver.session.assert_not_called()
        self.assertEqual(list(rows), [{"id": "one"}, {"id": "two"}])
        connection.driver.session.assert_called_once_with(default_access_mode="READ", fetch_size=2000)
        connection.driver.session.return_value.__exit__.assert_called_once()

    def test_partial_stream_failure_closes_session_without_retry(self):
        def records():
            yield {"id": "one"}
            raise RuntimeError("disconnected")
        connection, session = self.connection()
        session.run.return_value = records()
        rows = connection.iter_query("query")
        self.assertEqual(next(rows), {"id": "one"})
        with self.assertRaises(RuntimeError):
            next(rows)
        connection.driver.session.assert_called_once()
        connection.driver.session.return_value.__exit__.assert_called_once()

    def test_snapshot_includes_database_and_consumed_bookmarks(self):
        connection, session = self.connection()
        result = session.run.return_value
        result.single.return_value = {"id": "database"}
        session.last_bookmarks.return_value.raw_values = {"b", "a"}
        self.assertEqual(connection.read_snapshot_token(), ("database", "a", "b"))
        result.consume.assert_called_once()

    def test_missing_bookmark_disables_snapshot_reuse(self):
        connection, session = self.connection()
        session.run.return_value.single.return_value = {"id": "database"}
        session.last_bookmarks.return_value.raw_values = set()
        self.assertIsNone(connection.read_snapshot_token())
