"""Traegt `lightRagCanonicalName` auf Entity-Knoten nach, denen sie fehlt.

Ohne die Property faellt `LightRagStorage.find_entity_by_name` weiterhin auf
den alten Scanpfad zurueck, weil ein leerer Index-Seek dann nicht beweist, dass
die Entitaet fehlt. Nach diesem Lauf deckt der Index jede Entitaet ab und der
Scan entfaellt dauerhaft.

Nach einem vollstaendigen Lauf setzt das Skript den Markerknoten
`(:LightRagMigration {key:'canonical-name-v1'})`. Erst er erlaubt dem Core, den
Scanpfad zu ueberspringen; ohne ihn bleibt das alte Verhalten bestehen. Der Lauf
ist wiederholbar und setzt den Marker auch dann, wenn nichts nachzutragen war.

Der geschriebene Wert ist bewusst `toLower(trim(e.name))` und nicht Pythons
`_canonical_name`: genau diesen Ausdruck verwendet der Lesepfad heute als
Rueckfall, unter anderem beim Zusammenfassen gleichnamiger Entitaeten in
`_search_nodes`. Jede andere Normalisierung wuerde Retrievalergebnisse
verschieben.

Aufruf (Core-Umgebungsvariablen gelten, Standardwerte wie in DbConnection):

    & .\\.venv\\Scripts\\python.exe .\\tools\\backfill_canonical_names.py
"""

from __future__ import annotations

import os
import time

from neo4j import GraphDatabase


BATCH_SIZE = 5_000
MIGRATION_KEY = "canonical-name-v1"


def _driver():
    uri = (
        f"{os.getenv('DB_PROTOCOL', 'bolt')}://"
        f"{os.getenv('DB_HOST', '127.0.0.1')}:{os.getenv('DB_PORT', '7690')}"
    )
    auth = (os.getenv("DB_USER", "neo4j"), os.getenv("DB_PASSWORD", "changeme"))
    return GraphDatabase.driver(uri, auth=auth), uri


def _count_missing(session) -> int:
    return session.run(
        "MATCH (e:Entity) "
        "WHERE e.lightRagCanonicalName IS NULL AND e.name IS NOT NULL "
        "RETURN count(e) AS missing"
    ).single()["missing"]


def _backfill_batch(session) -> int:
    record = session.run(
        """MATCH (e:Entity)
           WHERE e.lightRagCanonicalName IS NULL AND e.name IS NOT NULL
           WITH e LIMIT $limit
           SET e.lightRagCanonicalName = toLower(trim(e.name))
           RETURN count(e) AS written""",
        limit=BATCH_SIZE,
    ).single()
    return record["written"] if record else 0


def _mark_complete(session) -> None:
    session.run(
        "MERGE (m:LightRagMigration {key:$key}) SET m.completedAt=$completed_at",
        key=MIGRATION_KEY,
        completed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )


def main() -> None:
    driver, uri = _driver()
    started_at = time.monotonic()
    try:
        with driver.session() as session:
            missing = _count_missing(session)
            print(f"{uri}: {missing} Entitaeten ohne lightRagCanonicalName", flush=True)
            written_total = 0
            while missing:
                written = _backfill_batch(session)
                if written == 0:
                    break
                written_total += written
                print(
                    f"  {written_total}/{missing} nachgetragen "
                    f"({time.monotonic() - started_at:.0f}s)",
                    flush=True,
                )
            remaining = _count_missing(session)
            if remaining == 0:
                _mark_complete(session)
                print(
                    "Marker LightRagMigration{key:'" + MIGRATION_KEY + "'} gesetzt - "
                    "der Core laesst den Scanpfad ab dem naechsten Start aus.",
                    flush=True,
                )
        print(
            f"Fertig: {written_total} geschrieben, {remaining} offen, "
            f"{time.monotonic() - started_at:.0f}s",
            flush=True,
        )
        if remaining:
            raise SystemExit(
                f"{remaining} Entitaeten ohne Namen konnten nicht gefuellt werden"
            )
    finally:
        driver.close()


if __name__ == "__main__":
    main()
