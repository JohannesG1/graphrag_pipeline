"""Vormessung für die ontologiegeführte Suchraumeinschränkung in QASA.

Beantwortet die drei Fragen, die vor dem Bauen zu klären sind:

1. Typabdeckung - welcher Anteil der Entitäten trägt überhaupt ein
   Ontologielabel jenseits von `Entity`. Ist er niedrig, muss die Regel
   "untypisiert passiert immer" so oft greifen, dass kaum geprunt wird.
2. Selektivität der Antwortklasse - welcher Anteil der Entitäten trägt eine
   gegebene Klasse. Das ist direkt die Ersparnis eines Filters auf dem letzten
   Schritt, wo laut Audit 8.550 von 9.502 Sekunden liegen.
3. Umfang der typisierten Kantenschicht gegen die 675.351 `RELATED`-Kanten.
   Nur auf typisierten Kanten lässt sich mehrstufige T-Box-Erreichbarkeit
   rechnen; `RELATED` trägt keine Signatur.

Dazu kommt die rein schematische Rechnung ohne Datenbank: wie eng `Adm(d)`
wäre, wenn der Walk Prädikaten folgen könnte. Einmal mit und einmal ohne
`related_to` - das Prädikat hat Domain und Range `entity` und ist symmetrisch,
verbindet im Schema also alles mit allem und macht jede Erreichbarkeitsrechnung
wertlos.

Alle Zählungen gehen über Neo4js Count-Store und sind unabhängig von der
Graphgröße schnell.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from typing import Iterable

from neo4j import GraphDatabase, Driver

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "graphRagPipeline", "core", "application")
)

from Indexing_onthologie.ontology import HardcodedOntology  # noqa: E402
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY  # noqa: E402


DEFAULT_URI = "bolt://localhost:7691"
DEFAULT_USER = "neo4j"
DEFAULT_PASSWORD = "changeme"

# Verbindet im Schema alles mit allem; in der Erreichbarkeit unbrauchbar.
UNSPEZIFISCHE_PRAEDIKATE = {"related_to"}


def _quote(identifier: str) -> str:
    return "`" + identifier.replace("`", "``") + "`"


def _normalisiert(wert: str) -> str:
    return wert.replace("_", "").replace(" ", "").casefold()


def label_zuordnung(driver: Driver, ontology: HardcodedOntology) -> dict[str, str]:
    """Ordnet Klassenschlüssel den tatsächlich vergebenen Neo4j-Labels zu.

    Über die normalisierte Schreibweise statt über eine geratene Namensregel -
    `creative_work` heißt im Graphen `CreativeWork`, und das soll nicht von
    einer Konvention abhängen, die sich ändern kann.
    """
    with driver.session() as session:
        labels = [row["label"] for row in session.run("CALL db.labels() YIELD label RETURN label")]
    nach_norm = {_normalisiert(label): label for label in labels}
    return {
        key: nach_norm[_normalisiert(key)]
        for key in ontology.classes
        if _normalisiert(key) in nach_norm
    }


def zaehle_labels(driver: Driver, labels: Iterable[str]) -> dict[str, int]:
    ergebnis: dict[str, int] = {}
    with driver.session() as session:
        for label in labels:
            row = session.run(f"MATCH (n:{_quote(label)}) RETURN count(n) AS n").single()
            ergebnis[label] = int(row["n"])
    return ergebnis


def zaehle_kantentypen(driver: Driver) -> dict[str, int]:
    with driver.session() as session:
        typen = [
            row["relationshipType"]
            for row in session.run(
                "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
            )
        ]
        return {
            typ: int(
                session.run(
                    f"MATCH ()-[r:{_quote(typ)}]->() RETURN count(r) AS n"
                ).single()["n"]
            )
            for typ in typen
        }


def typabdeckung(driver: Driver, klassenlabels: Iterable[str]) -> dict[str, int]:
    """Entitäten mit und ohne Ontologielabel jenseits von Entity."""
    labels = list(klassenlabels)
    bedingung = " OR ".join(f"n:{_quote(label)}" for label in labels) or "false"
    with driver.session() as session:
        gesamt = int(session.run("MATCH (n:Entity) RETURN count(n) AS n").single()["n"])
        typisiert = int(
            session.run(
                f"MATCH (n:Entity) WHERE {bedingung} RETURN count(n) AS n"
            ).single()["n"]
        )
    return {"entitaeten": gesamt, "typisiert": typisiert, "untypisiert": gesamt - typisiert}


def schema_erreichbarkeit(
    ontology: HardcodedOntology, *, mit_unspezifischen: bool
) -> dict[str, dict[int, list[str]]]:
    """Klassen, von denen aus eine Zielklasse in <= h Schritten erreichbar ist.

    Gerechnet auf dem Schemagraphen: eine Kante Klasse -> Klasse existiert, wenn
    ein Prädikat sie als Domain und Range zulässt. Subklassen erben die
    Signatur ihrer Vorfahren, deshalb wird über die Linie expandiert.
    """
    klassen = list(ontology.classes)
    nachfahren: dict[str, set[str]] = {k: set() for k in klassen}
    for klasse in klassen:
        for vorfahre in ontology.lineage(klasse):
            nachfahren[vorfahre].add(klasse)

    kanten: dict[str, set[str]] = {k: set() for k in klassen}
    for schluessel, relation in ontology.relations.items():
        if not mit_unspezifischen and schluessel in UNSPEZIFISCHE_PRAEDIKATE:
            continue
        quellen = {k for d in relation.domain for k in nachfahren.get(d, {d})}
        ziele = {k for r in relation.range for k in nachfahren.get(r, {r})}
        for quelle in quellen:
            kanten.setdefault(quelle, set()).update(ziele)
        if relation.symmetric:
            for ziel in ziele:
                kanten.setdefault(ziel, set()).update(quellen)

    # Rückwärts: von welchen Klassen aus ist das Ziel in <= h Schritten erreichbar.
    rueckwaerts: dict[str, set[str]] = {k: set() for k in klassen}
    for quelle, zielmenge in kanten.items():
        for ziel in zielmenge:
            rueckwaerts.setdefault(ziel, set()).add(quelle)

    ergebnis: dict[str, dict[int, list[str]]] = {}
    for ziel in klassen:
        erreichbar = {0: {ziel}}
        besucht = {ziel}
        rand = deque([ziel])
        for hop in (1, 2):
            naechster: set[str] = set()
            for _ in range(len(rand)):
                knoten = rand.popleft()
                for vorgaenger in rueckwaerts.get(knoten, set()):
                    if vorgaenger not in besucht:
                        besucht.add(vorgaenger)
                        naechster.add(vorgaenger)
                        rand.append(vorgaenger)
            erreichbar[hop] = set(erreichbar[hop - 1]) | naechster
        ergebnis[ziel] = {hop: sorted(menge) for hop, menge in erreichbar.items()}
    return ergebnis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=os.getenv("REDUCE_BOLT_URI", DEFAULT_URI))
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD", DEFAULT_PASSWORD))
    parser.add_argument("--json", default="", help="Bericht zusätzlich als JSON ablegen")
    parser.add_argument("--top", type=int, default=15, help="Zeilen je Tabelle")
    args = parser.parse_args()

    ontology = HEAVY_REFINED_ONTOLOGY
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    driver.verify_connectivity()
    try:
        zuordnung = label_zuordnung(driver, ontology)
        label_zahlen = zaehle_labels(driver, zuordnung.values())
        abdeckung = typabdeckung(driver, zuordnung.values())
        kantentypen = zaehle_kantentypen(driver)
    finally:
        driver.close()

    erreichbar_ohne = schema_erreichbarkeit(ontology, mit_unspezifischen=False)
    erreichbar_mit = schema_erreichbarkeit(ontology, mit_unspezifischen=True)

    entitaeten = abdeckung["entitaeten"] or 1
    klassen_gesamt = len(ontology.classes)

    def anteil_entitaeten(klassen: Iterable[str]) -> float:
        # Obergrenze: Knoten mit mehreren zulaessigen Labels zaehlen mehrfach.
        summe = sum(label_zahlen.get(zuordnung[k], 0) for k in klassen if k in zuordnung)
        return min(summe / entitaeten, 1.0)

    bericht = {
        "typabdeckung": {
            **abdeckung,
            "anteil_typisiert": round(abdeckung["typisiert"] / entitaeten, 4),
        },
        "kantentypen": dict(sorted(kantentypen.items(), key=lambda kv: -kv[1])),
        "klassen_im_graphen": len(zuordnung),
        "klassen_in_der_ontologie": klassen_gesamt,
        "klassenzahlen": dict(sorted(label_zahlen.items(), key=lambda kv: -kv[1])),
        "selektivitaet_letzter_schritt": {
            key: round(label_zahlen.get(label, 0) / entitaeten, 4)
            for key, label in zuordnung.items()
        },
        "schema_erreichbarkeit": {
            "ohne_related_to": {
                ziel: {
                    str(hop): {
                        "klassen": len(menge),
                        "anteil_klassen": round(len(menge) / klassen_gesamt, 3),
                        "anteil_entitaeten_obergrenze": round(anteil_entitaeten(menge), 3),
                    }
                    for hop, menge in hops.items()
                }
                for ziel, hops in erreichbar_ohne.items()
            },
            "mit_related_to_hop1_klassen": {
                ziel: len(hops[1]) for ziel, hops in erreichbar_mit.items()
            },
        },
    }

    print(f"Entitäten: {abdeckung['entitaeten']:,}".replace(",", "."))
    print(
        f"davon typisiert: {abdeckung['typisiert']:,}".replace(",", ".")
        + f"  ({bericht['typabdeckung']['anteil_typisiert']:.1%})"
    )
    print(f"Ontologieklassen im Graphen: {len(zuordnung)} von {klassen_gesamt}")

    print("\nKantentypen:")
    for typ, n in list(bericht["kantentypen"].items())[: args.top]:
        print(f"  {typ:32s} {n:>10,}".replace(",", "."))

    print("\nSelektivität als Antwortklasse (Anteil der Entitäten mit dem Label):")
    sortiert = sorted(
        bericht["selektivitaet_letzter_schritt"].items(), key=lambda kv: kv[1]
    )
    for key, anteil in sortiert[: args.top]:
        print(f"  {key:32s} {anteil:>8.2%}")
    print("  ...")
    for key, anteil in sortiert[-3:]:
        print(f"  {key:32s} {anteil:>8.2%}")

    print("\nSchema-Erreichbarkeit ohne related_to, Median über die Zielklassen:")
    for hop in ("0", "1", "2"):
        anteile = [
            eintrag[hop]["anteil_klassen"]
            for eintrag in bericht["schema_erreichbarkeit"]["ohne_related_to"].values()
        ]
        anteile.sort()
        median = anteile[len(anteile) // 2]
        print(f"  <= {hop} Schritte: {median:.1%} der Klassen zulässig (Median)")

    mit = bericht["schema_erreichbarkeit"]["mit_related_to_hop1_klassen"]
    median_mit = sorted(mit.values())[len(mit) // 2]
    print(
        f"\nZum Vergleich mit related_to, 1 Schritt: {median_mit} von {klassen_gesamt} "
        f"Klassen zulässig ({median_mit / klassen_gesamt:.0%})"
    )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(bericht, handle, indent=2, ensure_ascii=False)
        print(f"\nBericht: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
