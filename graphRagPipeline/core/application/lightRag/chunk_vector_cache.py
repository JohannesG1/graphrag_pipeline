from __future__ import annotations

import logging
import threading
import time
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)

_PAGE_SIZE = 1000


class ChunkVectorCache:
    """Alle Chunkvektoren einmal im Speicher, damit `score_chunks` nicht je Frage von Platte liest.

    Geladen wird im Hintergrund; bis dahin und fuer Ids, die der Cache nicht
    kennt, bewertet der Aufrufer weiter in Neo4j. Gespeichert wird float32,
    gerechnet float64 - Abweichungen zur Neo4j-Rechnung liegen in der
    Rundung.
    """

    def __init__(self, connection) -> None:
        self.connection = connection
        self._lock = threading.Lock()
        self._state = "empty"
        self._rows: dict[str, int] = {}
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._norms = np.zeros(0, dtype=np.float64)
        self._hits = 0
        self._misses = 0
        self._calls = 0

    @property
    def ready(self) -> bool:
        return self._state == "ready"

    def ensure_loading(self) -> None:
        if self._state != "empty":
            return
        with self._lock:
            if self._state != "empty":
                return
            self._state = "loading"
        threading.Thread(
            target=self._load, name="chunk-vector-cache", daemon=True
        ).start()

    def score(
        self, chunk_ids: Iterable[str], query_embedding: list[float]
    ) -> tuple[dict[str, float | None], list[str]]:
        """Scores fuer bekannte Ids und die Liste der unbekannten."""
        rows, known, missing = self._rows, [], []
        for chunk_id in chunk_ids:
            (known if chunk_id in rows else missing).append(chunk_id)
        self._count(len(known), len(missing))
        if not known:
            return {}, missing
        query = np.asarray(query_embedding, dtype=np.float64)
        query_norm = float(np.linalg.norm(query)) if query.size else 0.0
        if query.ndim != 1 or query.size != self._matrix.shape[1] or query_norm == 0.0:
            return {chunk_id: None for chunk_id in known}, missing
        index = np.fromiter((rows[item] for item in known), dtype=np.int64)
        norms = self._norms[index]
        dots = self._matrix[index].astype(np.float64) @ query
        scores: dict[str, float | None] = {}
        for chunk_id, dot, norm in zip(known, dots, norms):
            scores[chunk_id] = (
                None if norm == 0.0
                else max(0.0, min(1.0, float(dot) / (float(norm) * query_norm)))
            )
        return scores, missing

    def discard(self, chunk_ids: Iterable[str]) -> None:
        """Ueberschriebene Chunks fallen auf Neo4j zurueck statt einen alten Vektor zu liefern."""
        stale = [item for item in chunk_ids if item in self._rows]
        if stale:
            rows = dict(self._rows)
            for item in stale:
                rows.pop(item, None)
            self._rows = rows

    def _count(self, hits: int, misses: int) -> None:
        self._hits += hits
        self._misses += misses
        self._calls += 1
        if self._calls % 50 == 0:
            print(
                f"Chunkvektor-Cache: {self._calls} Aufrufe, "
                f"{self._hits} Treffer, {self._misses} an Neo4j",
                flush=True,
            )

    def _rows_from_neo4j(self):
        """Ein Strom in Speicherreihenfolge, wenn der Treiber greifbar ist, sonst seitenweise."""
        driver = getattr(self.connection, "driver", None)
        if driver is not None:
            with driver.session() as session:
                result = session.run(
                    # Der Label-Scan liest in Speicherreihenfolge, ein Index-Scan spraenge ueber die Platte.
                    "MATCH (c:Chunk) USING SCAN c:Chunk WHERE c.lightRagId IS NOT NULL "
                    "RETURN c.lightRagId AS id, c.embedding AS embedding"
                )
                for record in result:
                    yield dict(record)
            return
        yield from self._pages()

    def _pages(self):
        after = ""
        while True:
            page = self.connection.execute_query(
                """MATCH (c:Chunk)
                   WHERE c.lightRagId > $after
                   RETURN c.lightRagId AS id, c.embedding AS embedding
                   ORDER BY c.lightRagId
                   LIMIT $limit""",
                {"after": after, "limit": _PAGE_SIZE},
            )
            yield from page
            if len(page) < _PAGE_SIZE:
                return
            after = str(page[-1]["id"])

    def _load(self) -> None:
        started = time.monotonic()
        print("Chunkvektor-Cache: Laden gestartet", flush=True)
        try:
            ids: list[str] = []
            vectors: list[np.ndarray] = []
            dimension: int | None = None
            for row in self._rows_from_neo4j():
                embedding = row.get("embedding")
                if not embedding:
                    continue
                vector = np.asarray(embedding, dtype=np.float32)
                if dimension is None:
                    dimension = vector.size
                if vector.ndim != 1 or vector.size != dimension:
                    continue
                ids.append(str(row["id"]))
                vectors.append(vector)
                if len(ids) % 10_000 == 0:
                    print(f"Chunkvektor-Cache: {len(ids)} Vektoren geladen", flush=True)
            matrix = (
                np.vstack(vectors) if vectors
                else np.zeros((0, dimension or 0), dtype=np.float32)
            )
            # Blockweise, damit keine float64-Kopie der ganzen Matrix entsteht.
            self._norms = np.concatenate([
                np.linalg.norm(matrix[start:start + 10_000].astype(np.float64), axis=1)
                for start in range(0, len(matrix), 10_000)
            ]) if len(matrix) else np.zeros(0, dtype=np.float64)
            self._matrix = matrix
            self._rows = {chunk_id: row for row, chunk_id in enumerate(ids)}
            self._state = "ready"
            print(
                f"Chunkvektor-Cache bereit: {len(ids)} Vektoren, "
                f"{matrix.nbytes / 2**20:.0f} MB, {time.monotonic() - started:.0f} s",
                flush=True,
            )
        except Exception as error:
            logger.exception("Chunk vector cache failed; scoring stays in Neo4j")
            print(f"Chunkvektor-Cache fehlgeschlagen, bleibt bei Neo4j: {error}", flush=True)
            self._state = "failed"
