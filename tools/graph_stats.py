"""Kennzahlen des LightRAG-Graphen gegen Neo4j messen und auf der Konsole ausgeben.

Standalone: importiert nichts aus application/, braucht nur das neo4j-Paket.
Verbindungsdaten kommen aus denselben Env-Variablen wie DbConnection.py
(DB_PROTOCOL, DB_HOST, DB_PORT, DB_USER, DB_PASSWORD).

    .venv\\Scripts\\python.exe tools\\graph_stats.py
    .venv\\Scripts\\python.exe tools\\graph_stats.py --only gradverteilung,hubs_top
    .venv\\Scripts\\python.exe tools\\graph_stats.py --list

Ohne Argumente laufen alle Abfragen vollstaendig durch und alle Tabellen landen
zusaetzlich als CSV unter test/. Das dauert; die propertylesenden Abfragen
(mergegrad, belegstaerke, praedikatsvokabular_top, namen_*) muessen die
Property-Chain jedes Knotens bzw. jeder Kante anfassen, in der auch die
2560-dimensionalen Embeddings liegen. Mit --sample 0.02 sind sie in Sekunden
fertig und liefern Perzentile und Anteile statt absoluter Summen.

Komponenten, Hopreichweite und Dokumentbruecken rechnet der Client: GDS ist nicht
installiert und die Prozedur-Allowlist der Instanz laesst nur apoc.path.* zu.
Diese drei streamen die Kanten- bzw. Referenzliste und brauchen dabei einige
hundert MB Arbeitsspeicher.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from neo4j import GraphDatabase, Query


@dataclass
class Abfrage:
    name: str
    titel: str
    cypher: str
    tabelle: bool = False          # mehrzeiliges Ergebnis statt einer Kennzahlenzeile
    anzeige_zeilen: int = 400000000  # Konsolenausgabe kuerzen, CSV bleibt vollstaendig
    parameter: dict = field(default_factory=dict)
    funktion: Callable | None = None  # clientseitige Auswertung statt reiner Cypher-Abfrage


# Ergebnisse der clientseitigen Auswertungen, damit zwei Abfragen denselben Lauf teilen.
_ZWISCHENSPEICHER: dict = {}


def _stream(sitzung, cypher: str):
    """Grosse Ergebnismengen zeilenweise holen, statt sie im Speicher zu sammeln."""
    return sitzung.run(cypher)


def _komponenten(sitzung, argumente):
    """Union-Find ueber alle RELATED-Kanten - GDS und apoc.algo sind hier nicht verfuegbar."""
    if "komponenten" in _ZWISCHENSPEICHER:
        return _ZWISCHENSPEICHER["komponenten"]

    eltern: list[int] = []
    groesse: list[int] = []
    index: dict[str, int] = {}

    def finde(x: int) -> int:
        wurzel = x
        while eltern[wurzel] != wurzel:
            wurzel = eltern[wurzel]
        while eltern[x] != wurzel:
            eltern[x], x = wurzel, eltern[x]
        return wurzel

    def hole(eid: str) -> int:
        i = index.get(eid)
        if i is None:
            i = len(eltern)
            index[eid] = i
            eltern.append(i)
            groesse.append(1)
        return i

    kanten = 0
    for satz in _stream(sitzung, "MATCH (a:Entity)-[:RELATED]->(b:Entity) "
                                 "RETURN elementId(a) AS a, elementId(b) AS b"):
        kanten += 1
        wa, wb = finde(hole(satz["a"])), finde(hole(satz["b"]))
        if wa == wb:
            continue
        if groesse[wa] < groesse[wb]:
            wa, wb = wb, wa
        eltern[wb] = wa
        groesse[wa] += groesse[wb]

    zaehler: Counter = Counter()
    for i in range(len(eltern)):
        zaehler[finde(i)] += 1
    groessen = sorted(zaehler.values(), reverse=True)

    satz = sitzung.run(
        "MATCH (e:Entity) WHERE NOT EXISTS { (e)-[:RELATED]-() } RETURN count(e) AS n"
    ).single()
    isoliert = satz["n"] if satz else 0

    _ZWISCHENSPEICHER["komponenten"] = {
        "groessen": groessen,
        "isoliert": isoliert,
        "kanten": kanten,
        "verbundene_knoten": len(eltern),
    }
    return _ZWISCHENSPEICHER["komponenten"]


def analyse_komponenten(sitzung, argumente):
    daten = _komponenten(sitzung, argumente)
    groessen, isoliert = daten["groessen"], daten["isoliert"]
    entitaeten = daten["verbundene_knoten"] + isoliert
    groesste = groessen[0] if groessen else 0
    return [{
        "entitaeten": entitaeten,
        "kanten_gelesen": daten["kanten"],
        "komponenten_gesamt": len(groessen) + isoliert,
        "komponenten_mit_kanten": len(groessen),
        "isolierte_entitaeten": isoliert,
        "groesste_komponente": groesste,
        "anteil_groesste": 1.0 * groesste / entitaeten if entitaeten else 0.0,
        "zweitgroesste": groessen[1] if len(groessen) > 1 else 0,
        "komponenten_ab_10": sum(1 for g in groessen if g >= 10),
        "komponenten_ab_100": sum(1 for g in groessen if g >= 100),
        "median_komponente": statistics.median(groessen) if groessen else 0,
    }]


def analyse_komponenten_groessen(sitzung, argumente):
    daten = _komponenten(sitzung, argumente)
    zaehler = Counter(daten["groessen"])
    zaehler[1] += daten["isoliert"]
    return [{"komponentengroesse": g, "anzahl": n} for g, n in sorted(zaehler.items())]


def analyse_hop_reichweite(sitzung, argumente):
    """Erreichbarkeit je Hop, gemittelt ueber eine Zufallsstichprobe nicht isolierter Seeds."""
    tiefe = int(argumente.hop_tiefe)
    seeds = [s["eid"] for s in sitzung.run(
        "MATCH (e:Entity) WHERE EXISTS { (e)-[:RELATED]-() } "
        "WITH e, rand() AS r ORDER BY r LIMIT $n RETURN elementId(e) AS eid",
        n=int(argumente.hop_sample),
    )]
    if not seeds:
        return []

    kumuliert: dict[int, list[int]] = {h: [] for h in range(tiefe + 1)}
    for eid in seeds:
        schalen = {h: 0 for h in range(tiefe + 1)}
        for satz in sitzung.run(
            "MATCH (e) WHERE elementId(e) = $eid "
            f"CALL apoc.path.spanningTree(e, {{relationshipFilter:'RELATED', maxLevel:{tiefe}, bfs:true}}) "
            "YIELD path RETURN length(path) AS hops, count(*) AS n",
            eid=eid,
        ):
            schalen[satz["hops"]] = satz["n"]
        summe = 0
        for h in range(tiefe + 1):
            summe += schalen[h]
            kumuliert[h].append(summe)

    zeilen = []
    for h in range(tiefe + 1):
        werte = kumuliert[h]
        zeilen.append({
            "hops": h,
            "seeds": len(werte),
            "erreichbar_avg": statistics.fmean(werte),
            "erreichbar_median": statistics.median(werte),
            "erreichbar_min": min(werte),
            "erreichbar_max": max(werte),
        })
    return zeilen


def analyse_dokumentbruecken(sitzung, argumente):
    """Kanten danach einteilen, ob ihre Endpunkte ueberhaupt ein Dokument teilen."""
    doknummer: dict[str, int] = {}
    roh: dict[str, set] = {}
    for satz in _stream(sitzung, "MATCH (e:Entity)-[:referenced_in]->(c:Chunk) "
                                 "RETURN elementId(e) AS eid, c.document AS doc"):
        dokument = satz["doc"]
        if dokument is None:
            continue
        nummer = doknummer.setdefault(dokument, len(doknummer))
        roh.setdefault(satz["eid"], set()).add(nummer)
    karte = {eid: tuple(werte) for eid, werte in roh.items()}
    roh.clear()

    uebergreifend = lokal_mit_bruecke = rein_lokal = ohne_dokument = kanten = 0
    for satz in _stream(sitzung, "MATCH (a:Entity)-[:RELATED]->(b:Entity) "
                                 "RETURN elementId(a) AS a, elementId(b) AS b"):
        kanten += 1
        da = karte.get(satz["a"], ())
        db = karte.get(satz["b"], ())
        if not da or not db:
            ohne_dokument += 1
        elif any(x in db for x in da):
            if len(da) > 1 or len(db) > 1:
                lokal_mit_bruecke += 1
            else:
                rein_lokal += 1
        else:
            uebergreifend += 1

    return [{
        "kanten": kanten,
        "dokumente": len(doknummer),
        "dokumentuebergreifend": uebergreifend,
        "anteil_uebergreifend": 1.0 * uebergreifend / kanten if kanten else 0.0,
        "lokal_mit_brueckenendpunkt": lokal_mit_bruecke,
        "rein_lokal": rein_lokal,
        "endpunkt_ohne_dokument": ohne_dokument,
    }]


ABFRAGEN: list[Abfrage] = [
    Abfrage(
        "grundgroessen",
        "Grundgroessen und Dichte",
        """
        MATCH (d:Document) WITH count(d) AS dokumente
        MATCH (c:Chunk) WITH dokumente, count(c) AS chunks
        MATCH (e:Entity) WITH dokumente, chunks, count(e) AS entitaeten
        MATCH ()-[r:RELATED]->()
        WITH dokumente, chunks, entitaeten, count(r) AS relationen
        MATCH ()-[m:referenced_in]->()
        RETURN dokumente, chunks, entitaeten, relationen, count(m) AS referenzen,
               1.0*relationen/entitaeten AS relationen_je_entitaet,
               2.0*relationen/entitaeten AS mittlerer_grad,
               2.0*relationen/(1.0*entitaeten*(entitaeten-1)) AS dichte,
               1.0*count(m)/entitaeten AS chunks_je_entitaet
        """,
    ),
    Abfrage(
        "gradverteilung",
        "Gradverteilung ueber RELATED (ungerichtet)",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:RELATED]-() } AS deg
        RETURN count(e) AS entitaeten, avg(deg) AS avg,
               percentileDisc(deg,0.5) AS median, percentileDisc(deg,0.75) AS p75,
               percentileDisc(deg,0.9) AS p90, percentileDisc(deg,0.99) AS p99,
               percentileDisc(deg,0.999) AS p999, max(deg) AS max, stDev(deg) AS sd,
               sum(CASE WHEN deg=0 THEN 1 ELSE 0 END) AS isoliert,
               sum(CASE WHEN deg=1 THEN 1 ELSE 0 END) AS blaetter,
               sum(CASE WHEN deg=2 THEN 1 ELSE 0 END) AS grad_zwei
        """,
    ),
    Abfrage(
        "grad_richtung",
        "Richtungsasymmetrie (in/out)",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:RELATED]->() } AS raus, COUNT { (e)<-[:RELATED]-() } AS rein
        RETURN avg(raus) AS out_avg, percentileDisc(raus,0.5) AS out_median, max(raus) AS out_max,
               avg(rein) AS in_avg, percentileDisc(rein,0.5) AS in_median, max(rein) AS in_max
        """,
    ),
    Abfrage(
        "hub_schwellen",
        "Entitaeten oberhalb einer Gradschwelle",
        """
        MATCH (e:Entity)
        WITH COUNT { (e)-[:RELATED]-() } AS deg
        WITH collect(deg) AS d
        UNWIND [5,10,20,50,100,200,500,1000] AS schwelle
        RETURN schwelle AS min_grad,
               size([x IN d WHERE x >= schwelle]) AS entitaeten,
               100.0*size([x IN d WHERE x >= schwelle])/size(d) AS prozent
        ORDER BY schwelle
        """,
        tabelle=True,
    ),
    Abfrage(
        "hub_konzentration",
        "Anteil der Kantenmasse auf den staerksten Entitaeten",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:RELATED]-() } AS deg
        ORDER BY deg DESC
        WITH collect(deg) AS d
        WITH d, size(d) AS n, reduce(s=0, x IN d | s+x) AS summe
        RETURN n AS entitaeten, summe/2 AS kanten,
               1.0*reduce(s=0, x IN d[0..toInteger(n*0.001)] | s+x)/summe AS top_0_1_prozent,
               1.0*reduce(s=0, x IN d[0..toInteger(n*0.01)]  | s+x)/summe AS top_1_prozent,
               1.0*reduce(s=0, x IN d[0..toInteger(n*0.1)]   | s+x)/summe AS top_10_prozent
        """,
    ),
    Abfrage(
        "hubs_top",
        "Die groessten Hubs namentlich",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:RELATED]-() } AS grad
        ORDER BY grad DESC LIMIT 50
        RETURN e.name AS name, size(e.name) AS laenge, grad,
               COUNT { (e)-[:referenced_in]->(:Chunk) } AS chunks
        """,
        tabelle=True,
    ),
    Abfrage(
        "gradhistogramm",
        "Gradhistogramm (Rohdaten fuer den Log-Log-Plot)",
        """
        MATCH (e:Entity)
        WITH COUNT { (e)-[:RELATED]-() } AS grad
        RETURN grad, count(*) AS anzahl
        ORDER BY grad
        """,
        tabelle=True,
    ),
    Abfrage(
        "refs_je_entitaet",
        "Chunkreferenzen je Entitaet",
        """
        MATCH (e:Entity)
        WITH COUNT { (e)-[:referenced_in]->(:Chunk) } AS refs
        RETURN avg(refs) AS avg, percentileDisc(refs,0.5) AS median,
               percentileDisc(refs,0.9) AS p90, percentileDisc(refs,0.99) AS p99, max(refs) AS max,
               sum(CASE WHEN refs=0 THEN 1 ELSE 0 END) AS ohne_chunk,
               sum(CASE WHEN refs=1 THEN 1 ELSE 0 END) AS genau_ein_chunk
        """,
    ),
    Abfrage(
        "entitaeten_je_chunk",
        "Entitaeten je Chunk (Extraktionsdichte)",
        """
        MATCH (c:Chunk)
        WITH COUNT { (:Entity)-[:referenced_in]->(c) } AS n
        RETURN count(*) AS chunks, avg(n) AS avg, percentileDisc(n,0.5) AS median,
               percentileDisc(n,0.9) AS p90, max(n) AS max,
               sum(CASE WHEN n=0 THEN 1 ELSE 0 END) AS chunks_ohne_entitaet
        """,
    ),
    Abfrage(
        "chunks_je_dokument",
        "Chunks je Dokument",
        """
        MATCH (c:Chunk)-[:PART_OF]->(d:Document)
        WITH d, count(c) AS n
        RETURN avg(n) AS avg, percentileDisc(n,0.5) AS median, max(n) AS max,
               sum(CASE WHEN n=1 THEN 1 ELSE 0 END) AS ein_chunk_dokumente
        """,
    ),
    Abfrage(
        "bruecken",
        "Brueckenentitaeten (Dokumente je Entitaet)",
        """
        MATCH (e:Entity)-[:referenced_in]->(c:Chunk)
        WITH e, count(DISTINCT c.document) AS dokumente
        RETURN count(e) AS entitaeten_mit_dokument, avg(dokumente) AS avg,
               percentileDisc(dokumente,0.5) AS median, percentileDisc(dokumente,0.99) AS p99,
               max(dokumente) AS max,
               sum(CASE WHEN dokumente=1 THEN 1 ELSE 0 END) AS nur_ein_dokument,
               sum(CASE WHEN dokumente>=2 THEN 1 ELSE 0 END) AS brueckenkandidaten,
               sum(CASE WHEN dokumente>=5 THEN 1 ELSE 0 END) AS ab_fuenf,
               sum(CASE WHEN dokumente>=50 THEN 1 ELSE 0 END) AS ab_fuenfzig
        """,
    ),
    Abfrage(
        "bruecken_top",
        "Die staerksten Bruecken namentlich",
        """
        MATCH (e:Entity)-[:referenced_in]->(c:Chunk)
        WITH e, count(DISTINCT c.document) AS dokumente
        ORDER BY dokumente DESC LIMIT 40
        RETURN e.name AS name, dokumente,
               COUNT { (e)-[:RELATED]-() } AS grad
        """,
        tabelle=True,
    ),
    Abfrage(
        "selbstschleifen",
        "Selbstschleifen",
        "MATCH (e:Entity)-[r:RELATED]->(e) RETURN count(r) AS selbstschleifen",
    ),
    Abfrage(
        "parallelkanten",
        "Parallelkanten zwischen demselben Paar",
        """
        MATCH (a:Entity)-[r:RELATED]->(b:Entity)
        WITH a, b, count(r) AS c
        RETURN sum(c) AS relationen, count(*) AS geordnete_paare,
               sum(CASE WHEN c>1 THEN c-1 ELSE 0 END) AS ueberzaehlig, max(c) AS max_parallel
        """,
    ),
    Abfrage(
        "namensdubletten",
        "Doppelte kanonische Namen",
        """
        MATCH (e:Entity) WHERE e.lightRagCanonicalName IS NOT NULL
        WITH e.lightRagCanonicalName AS kanonisch, count(*) AS n
        WHERE n > 1
        RETURN count(*) AS doppelte_namen, sum(n) AS betroffene_entitaeten,
               sum(n-1) AS ueberzaehlig, max(n) AS schlimmster_fall
        """,
    ),
    Abfrage(
        "namen_laengste",
        "Laengste Entitaetsnamen",
        """
        MATCH (e:Entity)
        WITH e, size(e.name) AS laenge
        ORDER BY laenge DESC LIMIT 40
        RETURN laenge, e.name AS name,
               COUNT { (e)-[:RELATED]-() } AS grad,
               COUNT { (e)-[:referenced_in]->(:Chunk) } AS chunks
        """,
        tabelle=True,
    ),
    Abfrage(
        "namen_beispiele",
        "Beispielnamen je Laengenband",
        """
        UNWIND [[1,10],[11,20],[21,40],[41,60],[61,100],[101,100000]] AS band
        CALL {
          WITH band
          MATCH (e:Entity)
          WHERE size(e.name) >= band[0] AND size(e.name) <= band[1]
          RETURN e.name AS name LIMIT 4
        }
        RETURN toString(band[0]) + '-' + toString(band[1]) AS band,
               size(name) AS laenge, name
        """,
        tabelle=True,
    ),
    Abfrage(
        "belegstaerke",
        "Belegstaerke der Kanten",
        """
        MATCH ()-[r:RELATED]->() WHERE rand() < $stichprobe
        WITH r.weight AS w, coalesce(r.mentionCount,1) AS m
        RETURN count(*) AS stichprobe_n, avg(w) AS weight_avg, percentileDisc(w,0.5) AS weight_median,
               min(w) AS weight_min, max(w) AS weight_max,
               avg(m) AS mentions_avg, percentileDisc(m,0.5) AS mentions_median, max(m) AS mentions_max,
               100.0*sum(CASE WHEN m=1 THEN 1 ELSE 0 END)/count(*) AS prozent_nur_ein_beleg,
               100.0*sum(CASE WHEN m>=3 THEN 1 ELSE 0 END)/count(*) AS prozent_ab_drei_belegen
        """,
    ),
    # Abfrage(
    #     "mergegrad",
    #     "Beschreibungsfragmente je Entitaet",
    #     """
    #     MATCH (e:Entity) WHERE rand() < $stichprobe
    #     WITH size(coalesce(e.descriptions,[])) AS n
    #     RETURN count(*) AS stichprobe_n, avg(n) AS avg, percentileDisc(n,0.5) AS median,
    #            percentileDisc(n,0.9) AS p90, max(n) AS max,
    #            100.0*sum(CASE WHEN n>1 THEN 1 ELSE 0 END)/count(*) AS prozent_zusammengefuehrt,
    #            100.0*sum(CASE WHEN n=0 THEN 1 ELSE 0 END)/count(*) AS prozent_ohne_beschreibung
    #     """,
    # ),
    # Abfrage(
    #     "praedikatsvokabular",
    #     "Emergentes Praedikatsvokabular (gegen 30 Praedikate)",
    #     """
    #     MATCH ()-[r:RELATED]->()
    #     UNWIND coalesce(r.keywords,[]) AS kw
    #     WITH trim(toLower(kw)) AS kw WHERE kw <> ''
    #     WITH kw, count(*) AS n
    #     RETURN count(*) AS distinkte_keywords,
    #            sum(CASE WHEN n=1 THEN 1 ELSE 0 END) AS nur_einmal, sum(n) AS vorkommen
    #     """,
    # ),
    # Abfrage(
    #     "praedikatsvokabular_top",
    #     "Haeufigste Relationskeywords",
    #     """
    #     MATCH ()-[r:RELATED]->()
    #     UNWIND coalesce(r.keywords,[]) AS kw
    #     WITH trim(toLower(kw)) AS kw WHERE kw <> ''
    #     RETURN kw, count(*) AS anzahl ORDER BY anzahl DESC LIMIT 40
    #     """,
    #     tabelle=True,
    # ),
    Abfrage(
        "reziprok",
        "Reziproke Paare",
        """
        MATCH (a:Entity)-[:RELATED]->(b:Entity)
        WHERE elementId(a) < elementId(b) AND EXISTS { (b)-[:RELATED]->(a) }
        RETURN count(DISTINCT [elementId(a), elementId(b)]) AS reziproke_paare
        """,
    ),
    Abfrage(
        "distinkte_paare",
        "Distinkte ungerichtete Paare",
        """
        MATCH (a:Entity)-[:RELATED]-(b:Entity)
        WHERE elementId(a) < elementId(b)
        RETURN count(DISTINCT [elementId(a), elementId(b)]) AS distinkte_paare
        """,
    ),
    Abfrage(
        "bfs_schalen",
        "BFS-Schalenprofil ab dem staerksten Hub",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:RELATED]-() } AS deg
        ORDER BY deg DESC LIMIT 1
        CALL apoc.path.spanningTree(e, {relationshipFilter:'RELATED', maxLevel:4, bfs:true})
        YIELD path
        RETURN length(path) AS hops, count(*) AS knoten ORDER BY hops
        """,
        tabelle=True,
    ),
    Abfrage(
        "komponenten",
        "Zusammenhangskomponenten (Union-Find im Client)",
        "",
        funktion=analyse_komponenten,
    ),
    Abfrage(
        "komponenten_groessen",
        "Groessenverteilung der Komponenten",
        "",
        tabelle=True,
        funktion=analyse_komponenten_groessen,
    ),
    Abfrage(
        "hop_reichweite",
        "Erreichbare Knoten nach 1..n Hops (Zufallsstichprobe)",
        "",
        tabelle=True,
        funktion=analyse_hop_reichweite,
    ),
    Abfrage(
        "dokumentbruecken",
        "Relationen ueber Dokumentgrenzen hinweg",
        "",
        funktion=analyse_dokumentbruecken,
    ),
]


def formatiere(wert) -> str:
    if isinstance(wert, bool) or wert is None:
        return str(wert)
    if isinstance(wert, float):
        if wert != 0 and abs(wert) < 1e-3:
            return f"{wert:.3e}"
        return f"{wert:,.4f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    if isinstance(wert, int):
        return f"{wert:,}".replace(",", ".")
    return str(wert)


def drucke_kennzahlen(zeile: dict) -> None:
    breite = max((len(k) for k in zeile), default=0)
    for schluessel, wert in zeile.items():
        print(f"  {schluessel:<{breite}}  {formatiere(wert)}")


def drucke_tabelle(zeilen: list[dict], grenze: int) -> None:
    if not zeilen:
        print("  (keine Zeilen)")
        return
    spalten = list(zeilen[0].keys())
    sichtbar = zeilen[:grenze]
    breiten = {
        s: max(len(s), *(len(formatiere(z.get(s))) for z in sichtbar)) for s in spalten
    }
    print("  " + "  ".join(s.ljust(breiten[s]) for s in spalten))
    print("  " + "  ".join("-" * breiten[s] for s in spalten))
    for zeile in sichtbar:
        print("  " + "  ".join(formatiere(zeile.get(s)).ljust(breiten[s]) for s in spalten))
    if len(zeilen) > grenze:
        print(f"  ... {len(zeilen) - grenze:,} weitere Zeilen (vollstaendig in der CSV)".replace(",", "."))


def schreibe_csv(verzeichnis: Path, name: str, zeilen: list[dict]) -> Path | None:
    if not zeilen:
        return None
    verzeichnis.mkdir(parents=True, exist_ok=True)
    pfad = verzeichnis / f"{name}.csv"
    with pfad.open("w", newline="", encoding="utf-8") as datei:
        schreiber = csv.DictWriter(datei, fieldnames=list(zeilen[0].keys()))
        schreiber.writeheader()
        schreiber.writerows(zeilen)
    return pfad


def baue_treiber():
    protokoll = os.getenv("DB_PROTOCOL", "bolt")
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = os.getenv("DB_PORT", "7690")
    nutzer = os.getenv("DB_USER", "neo4j")
    passwort = os.getenv("DB_PASSWORD", "changeme")
    uri = f"{protokoll}://{host}:{port}"
    return GraphDatabase.driver(uri, auth=(nutzer, passwort)), uri


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="Kommaliste von Abfragenamen; ohne Angabe laufen alle")
    parser.add_argument("--list", action="store_true", help="nur die Abfragenamen ausgeben")
    parser.add_argument("--csv-dir", default="test", help="Zielordner der Tabellen-CSVs")
    parser.add_argument("--json", default="test/graph_stats.json", help="Sammelergebnis als JSON")
    parser.add_argument("--database", default=os.getenv("DB_NAME", "neo4j"))
    parser.add_argument("--timeout", type=int, default=0,
                        help="Sekunden je Abfrage, 0 = unbegrenzt")
    parser.add_argument("--sample", type=float, default=1.0,
                        help="Anteil 0..1 fuer die propertylesenden Abfragen; 1.0 = Vollscan")
    parser.add_argument("--hop-sample", type=int, default=30, help="Seeds fuer hop_reichweite")
    parser.add_argument("--hop-tiefe", type=int, default=4, help="maximale Hopzahl fuer hop_reichweite")
    argumente = parser.parse_args()

    if argumente.list:
        for abfrage in ABFRAGEN:
            print(f"{abfrage.name:<26} {abfrage.titel}")
        return 0

    if argumente.only:
        gewuenscht = {n.strip() for n in argumente.only.split(",") if n.strip()}
        unbekannt = gewuenscht - {a.name for a in ABFRAGEN}
        if unbekannt:
            print(f"Unbekannte Abfrage(n): {', '.join(sorted(unbekannt))}", file=sys.stderr)
            return 2
        auswahl = [a for a in ABFRAGEN if a.name in gewuenscht]
    else:
        auswahl = list(ABFRAGEN)

    treiber, uri = baue_treiber()
    ergebnisse: dict[str, object] = {}
    csv_verzeichnis = Path(argumente.csv_dir)
    lauf_start = time.perf_counter()

    print(f"Neo4j: {uri}  Datenbank: {argumente.database}")
    print(f"Abfragen: {len(auswahl)}  CSV nach: {csv_verzeichnis}")
    if argumente.sample < 1.0:
        print(f"Stichprobe fuer propertylesende Abfragen: {argumente.sample:.3f}")
    print(f"Timeout je Abfrage: {'unbegrenzt' if not argumente.timeout else str(argumente.timeout) + ' s'}",
          flush=True)

    try:
        with treiber.session(database=argumente.database, default_access_mode="READ") as sitzung:
            for nummer, abfrage in enumerate(auswahl, start=1):
                print()
                print("=" * 78)
                print(f"[{nummer}/{len(auswahl)}] {abfrage.titel}  [{abfrage.name}]")
                print("=" * 78, flush=True)
                start = time.perf_counter()
                try:
                    if abfrage.funktion is not None:
                        zeilen = abfrage.funktion(sitzung, argumente)
                    else:
                        text = (
                            Query(abfrage.cypher, timeout=argumente.timeout)
                            if argumente.timeout else abfrage.cypher
                        )
                        parameter = {"stichprobe": argumente.sample, **abfrage.parameter}
                        zeilen = [dict(d) for d in sitzung.run(text, parameter)]
                except Exception as fehler:  # eine kaputte Abfrage darf den Lauf nicht beenden
                    print(f"  FEHLER: {type(fehler).__name__}: {fehler}", flush=True)
                    ergebnisse[abfrage.name] = {"fehler": str(fehler)}
                    continue
                dauer = time.perf_counter() - start

                if abfrage.tabelle:
                    drucke_tabelle(zeilen, abfrage.anzeige_zeilen)
                    ergebnisse[abfrage.name] = zeilen
                    pfad = schreibe_csv(csv_verzeichnis, abfrage.name, zeilen)
                    if pfad:
                        print(f"  -> {pfad}")
                elif zeilen:
                    drucke_kennzahlen(zeilen[0])
                    ergebnisse[abfrage.name] = zeilen[0]
                else:
                    print("  (kein Ergebnis)")
                    ergebnisse[abfrage.name] = None
                print(f"  [{dauer:.1f} s]", flush=True)
    finally:
        treiber.close()

    if argumente.json:
        pfad = Path(argumente.json)
        pfad.parent.mkdir(parents=True, exist_ok=True)
        pfad.write_text(json.dumps(ergebnisse, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\nJSON: {pfad}")
    print(f"Gesamtlaufzeit: {time.perf_counter() - lauf_start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
