from __future__ import annotations

import os
import socket
import unittest

import numpy as np


SNAPSHOT_ENV = "LAB_CONFORMANCE_SNAPSHOT"
SAMPLE_ENV = "LAB_CONFORMANCE_SAMPLES"
PROBE_TIMEOUT_SECONDS = 2.0


def _reason_to_skip() -> str | None:
    """Warum der Test uebersprungen wird - als Text, nicht als stilles Bestehen.

    Der Port wird direkt per Socket geprueft statt ueber `getDbConnection()`.
    Das ist kein Detail: die Factory ist `lru_cache`d und wartet per Default
    120 Sekunden auf eine Verbindung, sodass eine kaputte Datenbank die
    Testsammlung minutenlang blockieren wuerde - genau dann, wenn man den
    schnellen Prüfstand am dringendsten braucht.
    """
    if not os.getenv(SNAPSHOT_ENV):
        return (
            f"{SNAPSHOT_ENV} ist nicht gesetzt. Erst exportieren "
            "(python -m lab.cli export --out <dir>), dann diesen Test gegen "
            "dieselbe Datenbank laufen lassen."
        )
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = int(os.getenv("DB_PORT", "7687"))
    try:
        with socket.create_connection((host, port), PROBE_TIMEOUT_SECONDS):
            return None
    except OSError as error:
        return f"Neo4j unter {host}:{port} nicht erreichbar: {error}"


_SKIP_REASON = _reason_to_skip()


@unittest.skipIf(_SKIP_REASON is not None, _SKIP_REASON or "")
class Neo4jConformanceTest(unittest.TestCase):
    """Das Fundament des Prüfstands: liefert der Snapshot dieselbe Rangfolge?

    Weicht `SnapshotLightRagStorage` von `Neo4jLightRagStorage` ab, misst jeder
    Prüfstandlauf etwas anderes als die Produktion - und zwar lautlos. Dieser
    Test ist der einzige Teil des Prüfstands, der eine laufende Datenbank
    braucht; er gehoert vor den ersten ernsthaften Lauf und nach jede
    Aenderung am Storage.

    **Beim Bau nie ausgefuehrt.** Die Datenbank dieses Projekts war zu dem
    Zeitpunkt kaputt. Bis dieser Test einmal gruen war, sind alle
    Prüfstandzahlen unter Vorbehalt.
    """

    @classmethod
    def setUpClass(cls):
        from db.DbConnection import getDbConnection
        from lab.snapshot import load_snapshot
        from lab.storage import SnapshotLightRagStorage
        from lightRag.storage import Neo4jLightRagStorage

        cls.snapshot = load_snapshot(os.environ[SNAPSHOT_ENV])
        cls.snapshot_storage = SnapshotLightRagStorage(cls.snapshot)
        cls.neo4j_storage = Neo4jLightRagStorage(
            getDbConnection(),
            embedding_dimensions=cls.snapshot.embedding_dimensions,
            max_source_ids_per_entity=(
                cls.snapshot.manifest.max_source_ids_per_entity
            ),
            max_source_ids_per_relation=(
                cls.snapshot.manifest.max_source_ids_per_relation
            ),
        )
        cls.samples = int(os.getenv(SAMPLE_ENV, "20"))
        cls.queries = cls._sample_queries(cls.samples)

    @classmethod
    def _sample_queries(cls, count: int) -> list[list[float]]:
        """Nimmt echte Chunkvektoren als Anfragen - kein Embedder noetig.

        Sie liegen in derselben Geometrie wie echte Fragen und treffen
        garantiert etwas, was ein Zufallsvektor nicht tut.
        """
        block = cls.snapshot.vectors["chunk"]
        usable = np.flatnonzero(block.usable)
        if usable.size == 0:
            raise unittest.SkipTest("snapshot has no usable chunk vectors")
        # Fester Abstand statt Zufall, damit zwei Laeufe dieselben Fragen stellen.
        step = max(1, usable.size // count)
        chosen = usable[::step][:count]
        return [block.matrix[index].astype(float).tolist() for index in chosen]

    def test_reports_the_score_convention_neo4j_actually_uses(self):
        """Klaert die offene Frage aus `lab/similarity.py`.

        Der Prüfstand rechnet standardmaessig `(1 + cos) / 2`, weil die
        Neo4j-Dokumentation das fuer `vector.similarity.cosine` angibt. Ob die
        Instanz dieses Projekts es genauso macht, sagt erst dieser Vergleich.
        Der Test schlaegt nicht fehl - er schreibt die Antwort in die Ausgabe.
        """
        query = self.queries[0]
        neo4j_hits = self.neo4j_storage.search_chunks_by_vector(query, top_k=5)
        raw_hits = {
            hit.id: hit.score
            for hit in _with_convention(self.snapshot, "raw").search_chunks_by_vector(
                query, top_k=5
            )
        }
        neo4j_convention = {
            hit.id: hit.score
            for hit in _with_convention(
                self.snapshot, "neo4j"
            ).search_chunks_by_vector(query, top_k=5)
        }
        for hit in neo4j_hits:
            raw = raw_hits.get(hit.id)
            mapped = neo4j_convention.get(hit.id)
            if raw is None or mapped is None:
                continue
            print(
                f"[Konvention] {hit.id}: neo4j={hit.score:.6f} "
                f"raw={raw:.6f} (1+cos)/2={mapped:.6f}"
            )

    def test_chunk_search_returns_the_same_ranking(self):
        for index, query in enumerate(self.queries):
            with self.subTest(query=index):
                expected = self.neo4j_storage.search_chunks_by_vector(query, 10)
                actual = self.snapshot_storage.search_chunks_by_vector(query, 10)
                self.assertEqual(
                    [hit.id for hit in actual], [hit.id for hit in expected]
                )

    def test_entity_search_returns_the_same_ranking(self):
        for index, query in enumerate(self.queries):
            with self.subTest(query=index):
                expected = self.neo4j_storage.search_entities([query], 10, 0.0)
                actual = self.snapshot_storage.search_entities([query], 10, 0.0)
                self.assertEqual(
                    [hit.id for hit in actual], [hit.id for hit in expected]
                )

    def test_relation_triple_search_returns_the_same_ranking(self):
        for index, query in enumerate(self.queries):
            with self.subTest(query=index):
                expected = self.neo4j_storage.search_relation_triples(
                    [query], 10, 0.0
                )
                actual = self.snapshot_storage.search_relation_triples(
                    [query], 10, 0.0
                )
                self.assertEqual(
                    [hit.id for hit in actual], [hit.id for hit in expected]
                )

    def test_relations_for_entities_return_the_same_order(self):
        """Die Stelle, an der Test-Double und Produktion heute schon abweichen."""
        entity_ids = [entity.id for entity in self.snapshot.entities[:25]]
        for use_specificity in (False, True):
            with self.subTest(use_specificity=use_specificity):
                expected = self.neo4j_storage.get_relations_for_entities(
                    entity_ids, limit=40, use_specificity=use_specificity
                )
                actual = self.snapshot_storage.get_relations_for_entities(
                    entity_ids, limit=40, use_specificity=use_specificity
                )
                self.assertEqual(
                    [item.id for item in actual], [item.id for item in expected]
                )

    def test_graph_chunk_candidates_match(self):
        entity_ids = [entity.id for entity in self.snapshot.entities[:15]]
        relation_ids = [relation.id for relation in self.snapshot.relations[:15]]
        query = self.queries[0]
        expected = self.neo4j_storage.get_graph_chunk_candidates(
            entity_ids, relation_ids, query, 3, 3, 40
        )
        actual = self.snapshot_storage.get_graph_chunk_candidates(
            entity_ids, relation_ids, query, 3, 3, 40
        )
        self.assertEqual(
            [item.chunk_id for item in actual],
            [item.chunk_id for item in expected],
        )

    def test_graph_reader_edges_match(self):
        from hippoRagRetrieval.storage import get_hippo_rag_graph_reader
        from lab.graph_reader import SnapshotGraphReader

        neo4j_reader = get_hippo_rag_graph_reader()
        snapshot_reader = SnapshotGraphReader(self.snapshot)
        self.assertEqual(
            sorted(snapshot_reader.get_entity_relation_edges()),
            sorted(neo4j_reader.get_entity_relation_edges()),
        )
        expected_sources = neo4j_reader.get_entity_chunk_sources()
        actual_sources = snapshot_reader.get_entity_chunk_sources()
        self.assertEqual(sorted(actual_sources), sorted(expected_sources))
        for key, value in actual_sources.items():
            self.assertEqual(sorted(value), sorted(expected_sources[key]))


def _with_convention(snapshot, convention):
    from lab.storage import SnapshotLightRagStorage

    return SnapshotLightRagStorage(snapshot, score_convention=convention)


if __name__ == "__main__":
    unittest.main()
