import logging
import os
import random
import time
from functools import lru_cache

from neo4j import GraphDatabase, Query
from neo4j.exceptions import (
    AuthError,
    TransientError,
)
from typing import Any, Optional
from collections.abc import Iterator
from pydantic import BaseModel
from utils.retrieval_budget import bounded_timeout, check_budget, count_work, phase, retry_sleep


logger = logging.getLogger(__name__)

class ConnectionInfo(BaseModel):
    password: str
    user: str
    host: str
    port: int
    protocol: str

    def getURI(self) -> str:
        return f"{self.protocol}://{self.host}:{self.port}"


class Neo4jConnection:

    EMBEDDING_DIMENSIONS = 2560
    VECTOR_INDEX_TIMEOUT_SECONDS = 300
    TRANSIENT_QUERY_MAX_ATTEMPTS = 6
    TRANSIENT_QUERY_INITIAL_DELAY_SECONDS = 0.05
    TRANSIENT_QUERY_MAX_DELAY_SECONDS = 1.0

    def __init__(
            self,
            connectionInfo: ConnectionInfo,
            *,
            embedding_dimensions: int | None = None,
            connection_timeout_seconds: float = 60.0,
    ) -> None:
        if embedding_dimensions is not None:
            if embedding_dimensions < 1:
                raise ValueError("embedding_dimensions must be positive")
            self.EMBEDDING_DIMENSIONS = embedding_dimensions
        if connection_timeout_seconds <= 0:
            raise ValueError("connection_timeout_seconds must be positive")

        self.driver = GraphDatabase.driver(
            connectionInfo.getURI(),
            auth=(connectionInfo.user, connectionInfo.password),
            connection_timeout=bounded_timeout(min(connection_timeout_seconds, 30.0)),
            connection_acquisition_timeout=bounded_timeout(min(connection_timeout_seconds, 30.0)),
        )
        try:
            self.verify_connection(connection_timeout_seconds)
        except Exception:
            self.driver.close()
            raise

    def initialize_schema(self) -> None:
        """Create the database schema once during application startup."""
        self._createVectorIndex()
        self._createVectorIndexForEntities()

    def close(self) -> None:
        self.driver.close()

    def verify_connection(self, timeout_seconds: float = 60.0) -> None:
        """Wait for Neo4j during container startup instead of failing once."""
        deadline = time.monotonic() + timeout_seconds
        delay = 0.5
        while True:
            check_budget()
            try:
                with self.driver.session() as session:
                    result = session.run(
                        Query("RETURN 'Neo4j connection successful' AS message", timeout=bounded_timeout())
                    )
                    print(result.single()["message"])
                    check_budget()
                    return
            except AuthError:
                raise
            except Exception:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                retry_sleep(min(delay, remaining))
                delay = min(delay * 2, 5.0)

    def _createVectorIndex(self):
        self._ensureVectorIndex(
            name="chunk_embedding_index",
            label="Chunk",
            property_name="embedding",
        )

    def _createVectorIndexForEntities (self) -> None:
        self._ensureVectorIndex(
            name="entity_embedding_cosine",
            label="Entity",
            property_name="embedding",
        )

    def _ensureVectorIndex(
            self,
            name: str,
            label: str,
            property_name: str,
    ) -> None:
        """Create the expected vector index, rebuilding stale persisted schemas."""
        rows = self.execute_query(
            """SHOW INDEXES
               YIELD name, type, labelsOrTypes, properties, options, state
               WHERE name = $name
               RETURN type, labelsOrTypes, properties, options, state""",
            {"name": name},
        )
        failed = bool(rows) and str(rows[0].get("state", "")).upper() == "FAILED"
        if failed:
            logger.warning(
                "Vector index %s is in FAILED state and will be recreated", name
            )
        if rows and not failed and self._vectorIndexMatches(
                rows[0], label=label, property_name=property_name
        ):
            self._awaitIndex(name)
            return

        quoted_name = self._quoteIdentifier(name)
        if rows:
            self.execute_query(f"DROP INDEX {quoted_name} IF EXISTS")

        quoted_label = self._quoteIdentifier(label)
        quoted_property = self._quoteIdentifier(property_name)
        self.execute_query(
            f"""CREATE VECTOR INDEX {quoted_name} IF NOT EXISTS
                FOR (node:{quoted_label}) ON (node.{quoted_property})
                OPTIONS {{indexConfig: {{
                  `vector.dimensions`: {self.EMBEDDING_DIMENSIONS},
                  `vector.similarity_function`: 'cosine'
                }}}}"""
        )
        self._awaitIndex(name)

    def _vectorIndexMatches(
            self,
            index: dict[str, Any],
            *,
            label: str,
            property_name: str,
    ) -> bool:
        config = index.get("options", {}).get("indexConfig", {})
        try:
            dimensions = int(config.get("vector.dimensions"))
        except (TypeError, ValueError):
            return False
        similarity = str(config.get("vector.similarity_function", "")).upper()
        return (
            index.get("type") == "VECTOR"
            and index.get("labelsOrTypes") == [label]
            and index.get("properties") == [property_name]
            and dimensions == self.EMBEDDING_DIMENSIONS
            and similarity == "COSINE"
        )

    def _awaitIndex(self, name: str) -> None:
        self.execute_query(
            "CALL db.awaitIndex($name, $timeout_seconds)",
            {
                "name": name,
                "timeout_seconds": self.VECTOR_INDEX_TIMEOUT_SECONDS,
            },
        )

    @staticmethod
    def _quoteIdentifier(value: str) -> str:
        return f"`{value.replace('`', '``')}`"

    def execute_query(
            self,
            query: str,
            params: Optional[dict[str, Any]] = None,
            *,
            timeout_seconds: Optional[float] = None,
    ) -> Any:
        """Execute an auto-commit query and retry transient Neo4j failures.

        Each retry uses a new session, ensuring Neo4j has rolled back and
        released all locks from the failed auto-commit transaction. Permanent
        query and data errors are deliberately not retried.

        `timeout_seconds` setzt ein serverseitiges Transaktionslimit. Ohne
        Angabe bleibt das bisherige Verhalten: gibt der Client die Antwort
        auf, arbeitet Neo4j trotzdem weiter, und die aufgegebene Arbeit
        stapelt sich unter den naechsten Versuchen. Ein abgelaufenes Limit
        wird nicht als transient wiederholt - der zweite Versuch liefe in
        dasselbe Limit und verdoppelte nur die Last.
        """
        query_params = params or {}
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        for attempt in range(self.TRANSIENT_QUERY_MAX_ATTEMPTS):
            try:
                with phase("database"), self.driver.session() as session:
                    limit = bounded_timeout(timeout_seconds)
                    statement = query if limit is None else Query(query, timeout=limit)
                    count_work("database_queries")
                    result = session.run(statement, **query_params)
                    rows = []
                    for index, record in enumerate(result):
                        if index % 256 == 0:
                            check_budget()
                        rows.append(dict(record))
                    return rows
            except TransientError as error:
                if _is_transaction_timeout(error):
                    raise
                if attempt + 1 >= self.TRANSIENT_QUERY_MAX_ATTEMPTS:
                    raise
                delay = self._transient_retry_delay(attempt)
                logger.warning(
                    "Transient Neo4j transaction failure (%s); retrying "
                    "query attempt %d/%d in %.3f seconds",
                    getattr(error, "code", type(error).__name__),
                    attempt + 2,
                    self.TRANSIENT_QUERY_MAX_ATTEMPTS,
                    delay,
                )
                retry_sleep(delay)
        raise AssertionError("unreachable")

    def _transient_retry_delay(self, failed_attempt: int) -> float:
        base_delay = min(
            self.TRANSIENT_QUERY_INITIAL_DELAY_SECONDS * (2 ** failed_attempt),
            self.TRANSIENT_QUERY_MAX_DELAY_SECONDS,
        )
        return random.uniform(base_delay / 2, base_delay)

    def iter_query(
        self, query: str, params: Optional[dict[str, Any]] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream a read without keeping a second copy of the entire result.

        Partial streams are not retried: callers must discard their partial
        result on failure before publishing it as a complete cache.
        """
        with phase("database_stream"), self.driver.session(default_access_mode="READ", fetch_size=2000) as session:
            limit = bounded_timeout()
            statement = query if limit is None else Query(query, timeout=limit)
            count_work("database_queries")
            for index, record in enumerate(session.run(statement, **(params or {}))):
                if index % 256 == 0:
                    check_budget()
                yield dict(record)

    def read_snapshot_token(self) -> tuple[str, ...] | None:
        """Identify the database and its committed state using an opaque bookmark."""
        with self.driver.session(default_access_mode="READ") as session:
            result = session.run("CALL db.info() YIELD id RETURN id")
            row = result.single()
            result.consume()
            bookmarks = sorted(session.last_bookmarks().raw_values)
            if row is None or not bookmarks:
                return None
            return (row["id"], *bookmarks)




def _is_transaction_timeout(error: Exception) -> bool:
    """Ein abgelaufenes Transaktionslimit ist kein transienter Konflikt."""
    return "TransactionTimedOut" in str(getattr(error, "code", "") or "")


@lru_cache(maxsize=1)
def getDbConnection() -> Neo4jConnection:
    port = os.getenv("DB_PORT", "7690") #7688 7687
    dbhost = os.getenv("DB_HOST", "127.0.0.1")
    dbuser = os.getenv("DB_USER", "neo4j")
    dbpassword = os.getenv("DB_PASSWORD", "changeme")
    protocol = os.getenv("DB_PROTOCOL", "bolt")
    connection = ConnectionInfo(port=port, user=dbuser, password=dbpassword,
                                host=dbhost, protocol=protocol)
    return Neo4jConnection(
        connectionInfo=connection,
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "2560")),
        connection_timeout_seconds=float(
            os.getenv("DB_CONNECTION_TIMEOUT_SECONDS", "120")
        ),
    )
