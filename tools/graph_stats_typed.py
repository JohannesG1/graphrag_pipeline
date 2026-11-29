"""Kennzahlen des typisierten Wissensgraphen (Ontologie-Overlay) gegen Neo4j messen.

Gegenstueck zu graph_stats.py fuer die Typebene, die indexingTyped und
ontologyOverlayIndexing auf den nativen LightRAG-Graphen legen:

- Klassen als Labels (volle Linie) plus typedPrimaryType/typedTypes/typedRawTypes,
- je Praedikat ein gerichteter Kantentyp zwischen Entities mit
  typedValidationStatus, typedMentionCount und typedRawPredicate;
  related_to hat keine eigene Kante,
- nur im Overlay: IndexingOntologyAssertion mit SUBJECT/OBJECT/PREDICATE/EVIDENCE,
  INSTANCE_OF und die T-Box als IndexingOntologyClass/IndexingOntologyPredicate.

Die Ontologie (Klassenlinien, Domain/Range) liest das Skript aus der T-Box im
Graphen; fehlt sie, gilt der eingebaute Stand 2.1.0 aus ontology_refined.py.
Aus application/ wird nichts importiert, nur die Ausgabehelfer aus dem
Nachbarmodul graph_stats.py. Verbindung wie dort ueber DB_PROTOCOL, DB_HOST,
DB_PORT, DB_USER, DB_PASSWORD.

    .venv\\Scripts\\python.exe tools\\graph_stats_typed.py
    .venv\\Scripts\\python.exe tools\\graph_stats_typed.py --only typabdeckung,praedikatsverteilung
    .venv\\Scripts\\python.exe tools\\graph_stats_typed.py --sample 0.05
    .venv\\Scripts\\python.exe tools\\graph_stats_typed.py --list

Tabellen landen als CSV unter test/typed/, das Sammelergebnis unter
test/graph_stats_typed.json. Kantentyp- und Labelzahlen kommen aus dem
Count-Store bzw. dem Index auf typedPrimaryType und sind immer exakt. Die mit
"(Stichprobe)" markierten Abfragen lesen Properties und beachten --sample; ihre
Spalte stichprobe_n nennt die tatsaechlich gezogene Menge.

Die typisierten Kantentypen heissen wie die Praedikate in Grossbuchstaben.
PART_OF verbindet auch Chunk->Document, deshalb binden alle Muster beide
Endpunkte an :Entity. Die Wurzelklasse entity hat das Label Entity und wird
damit von jeder Entity getragen; "spezifisch typisiert" meint alles darunter.

typ_komponenten und signaturen rechnen im Client und streamen dafuer die
typisierten Kanten; typprofil streamt die Labels aller Entities.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from neo4j import Query

from graph_stats import (
    Abfrage,
    baue_treiber,
    drucke_kennzahlen,
    drucke_tabelle,
    schreibe_csv,
)


KLASSEN_FALLBACK = "entity"
RELATION_FALLBACK = "related_to"
KANTEN_PLATZHALTER = "__KANTEN__"
_BEZEICHNER = re.compile(r"^[a-z][a-z0-9_]*$")

# Stand ontology_refined.py (HEAVY_REFINED_ONTOLOGY), nur Rueckfall ohne T-Box im Graphen.
_SNAPSHOT_VERSION = "2.1.0"
_SNAPSHOT_KLASSEN: dict[str, str | None] = {
    "entity": None, "agent": "entity", "person": "agent", "artist": "person", "actor": "artist",
    "director": "artist", "writer": "artist", "musician": "artist", "singer": "musician",
    "scientist": "person", "athlete": "person", "politician": "person", "organization": "agent",
    "company": "organization", "institution": "organization",
    "educational_institution": "institution", "government_organization": "institution",
    "sports_team": "organization", "music_group": "organization", "place": "entity",
    "geopolitical_entity": "place", "country": "geopolitical_entity",
    "city": "geopolitical_entity", "region": "geopolitical_entity", "facility": "place",
    "venue": "facility", "natural_place": "place", "work": "entity", "creative_work": "work",
    "film": "creative_work", "television_work": "creative_work", "book": "creative_work",
    "article": "creative_work", "musical_work": "creative_work", "album": "musical_work",
    "song": "musical_work", "software": "work", "product": "entity", "event": "entity",
    "competition": "event", "award": "event", "conflict": "event", "scientific_event": "event",
    "time_expression": "entity", "date": "time_expression", "year": "time_expression",
    "period": "time_expression", "concept": "entity", "discipline": "concept",
    "genre": "concept", "language": "concept", "occupation": "concept",
    "biological_entity": "entity", "species": "biological_entity",
    "disease": "biological_entity", "chemical_substance": "entity", "taxon": "concept",
    "position": "concept", "fictional_character": "entity",
}
_SNAPSHOT_PRAEDIKATE: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]] = {
    "related_to": (("entity",), ("entity",), True),
    "part_of": (("entity",), ("entity",), False),
    "located_in": (("entity",), ("place",), False),
    "born_in": (("person",), ("place",), False),
    "died_in": (("person",), ("place",), False),
    "employed_by": (("person",), ("organization",), False),
    "founded_by": (("organization",), ("person",), False),
    "directed_by": (("creative_work",), ("person",), False),
    "written_by": (("creative_work",), ("person",), False),
    "produced_by": (("creative_work",), ("agent",), False),
    "published_by": (("creative_work",), ("organization",), False),
    "educated_at": (("person",), ("educational_institution",), False),
    "capital_of": (("city",), ("country", "region"), False),
    "uses": (("entity",), ("entity",), False),
    "causes": (("entity",), ("entity",), False),
    "preceded_by": (("entity",), ("entity",), False),
    "same_as": (("entity",), ("entity",), True),
    "member_of": (("agent",), ("organization", "geopolitical_entity"), False),
    "created_by": (("work", "product", "facility"), ("agent",), False),
    "performed_by": (("creative_work",), ("agent",), False),
    "participated_in": (("agent", "work"), ("event",), False),
    "won": (("agent", "work"), ("event",), False),
    "nominated_for": (("agent", "work"), ("event",), False),
    "holds_position": (("person",), ("position", "government_organization"), False),
    "has_type": (("entity",), ("concept",), False),
    "born_on": (("person",), ("time_expression",), False),
    "died_on": (("person",), ("time_expression",), False),
    "dated_on": (("work", "organization", "event", "product", "facility"), ("time_expression",), False),
    "collaborated_with": (("agent",), ("agent",), True),
    "based_on": (("creative_work",), ("work",), False),
    "spouse_of": (("person",), ("person",), True),
    "parent_of": (("person",), ("person",), False),
    "citizen_of": (("person",), ("country",), False),
    "appears_in": (("entity",), ("creative_work",), False),
}
_SNAPSHOT_REIHENFOLGE = {
    schluessel: i for i, schluessel in enumerate([*_SNAPSHOT_KLASSEN, *_SNAPSHOT_PRAEDIKATE])
}

# Ergebnisse der clientseitigen Auswertungen, damit mehrere Abfragen denselben Lauf teilen.
_ZWISCHENSPEICHER: dict = {}


def _geprueft(schluessel: str) -> str:
    """Labels und Kantentypen lassen sich in Cypher nicht parametrisieren, deshalb nur sichere Bezeichner."""
    if not _BEZEICHNER.match(schluessel):
        raise ValueError(f"Unsicherer Ontologiebezeichner: {schluessel!r}")
    return schluessel


def label_fuer(schluessel: str) -> str:
    return "".join(teil.capitalize() for teil in _geprueft(schluessel).split("_"))


def kantentyp_fuer(schluessel: str) -> str:
    return _geprueft(schluessel).upper()


def _versionsschluessel(version: str) -> tuple:
    return tuple(int(teil) if teil.isdigit() else -1 for teil in re.split(r"[.\-+]", version))


def _sortiert(schluessel: Iterable[str]) -> list[str]:
    return sorted(schluessel, key=lambda k: (_SNAPSHOT_REIHENFOLGE.get(k, len(_SNAPSHOT_REIHENFOLGE)), k))


@dataclass
class Ontologie:
    version: str
    quelle: str
    eltern: dict[str, str | None]
    praedikate: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]]
    versionen_im_graph: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.label_zu_klasse = {label_fuer(k): k for k in self.eltern}
        self._linien = {k: self._baue_linie(k) for k in self.eltern}
        self._profile: dict[tuple, tuple[frozenset, str]] = {}

    def _baue_linie(self, klasse: str) -> list[str]:
        linie: list[str] = []
        aktuell: str | None = klasse
        while aktuell is not None and aktuell not in linie:
            linie.append(aktuell)
            aktuell = self.eltern.get(aktuell)
        return linie

    def linie(self, klasse: str) -> list[str]:
        """Klasse zuerst, Wurzel zuletzt; unbekannte Schluessel bleiben allein."""
        return self._linien.get(klasse, [klasse])

    def tiefe(self, klasse: str) -> int:
        return len(self.linie(klasse))

    def huelle(self, klassen: Iterable[str]) -> set[str]:
        ergebnis: set[str] = set()
        for klasse in klassen:
            ergebnis.update(self.linie(klasse))
        return ergebnis

    def blaetter(self, klassen: Iterable[str]) -> list[str]:
        """Die spezifischsten Klassen einer Menge, ohne die Wurzel."""
        spezifisch = {k for k in klassen if k != KLASSEN_FALLBACK}
        oberklassen: set[str] = set()
        for klasse in spezifisch:
            oberklassen.update(self.linie(klasse)[1:])
        return _sortiert(k for k in spezifisch if k not in oberklassen)

    def klassen_aus_labels(self, labels: Iterable[str]) -> set[str]:
        return {self.label_zu_klasse[l] for l in labels if l in self.label_zu_klasse}

    def profil(self, labels: Iterable[str]) -> tuple[frozenset, str]:
        """Typhuelle und Blattsignatur einer Labelmenge, je Kombination nur einmal gerechnet."""
        schluessel = tuple(sorted(labels))
        treffer = self._profile.get(schluessel)
        if treffer is None:
            huelle = frozenset(self.huelle(self.klassen_aus_labels(schluessel)) | {KLASSEN_FALLBACK})
            treffer = (huelle, "+".join(self.blaetter(huelle)) or KLASSEN_FALLBACK)
            self._profile[schluessel] = treffer
        return treffer

    def akzeptiert(self, praedikat: str, quelle: frozenset, ziel: frozenset) -> tuple[bool, bool, bool]:
        """Domain/Range wie HardcodedOntology.accepts, symmetrische Praedikate auch rueckwaerts."""
        domain, range_, symmetrisch = self.praedikate[praedikat]
        domain_ok = any(k in quelle for k in domain)
        range_ok = any(k in ziel for k in range_)
        if domain_ok and range_ok:
            return True, True, True
        if symmetrisch and any(k in ziel for k in domain) and any(k in quelle for k in range_):
            return True, True, True
        return False, domain_ok, range_ok

    @property
    def typisierte_praedikate(self) -> list[str]:
        return [p for p in self.praedikate if p != RELATION_FALLBACK]

    @property
    def kantenmuster(self) -> str:
        return "|".join(kantentyp_fuer(p) for p in self.typisierte_praedikate)


def _snapshot(versionen_im_graph: list[str]) -> Ontologie:
    return Ontologie(
        _SNAPSHOT_VERSION, "snapshot", dict(_SNAPSHOT_KLASSEN), dict(_SNAPSHOT_PRAEDIKATE),
        versionen_im_graph,
    )


def lade_ontologie(sitzung, gewuenscht: str | None, nur_snapshot: bool) -> Ontologie:
    klassen: dict[str, dict[str, str | None]] = {}
    for satz in sitzung.run(
        "MATCH (c:IndexingOntologyClass) "
        "RETURN c.ontologyVersion AS version, c.ontologyKey AS key, c.parentKey AS parent"
    ):
        if satz["version"] and satz["key"] and _BEZEICHNER.match(satz["key"]):
            klassen.setdefault(satz["version"], {})[satz["key"]] = satz["parent"]
    praedikate: dict[str, dict[str, tuple]] = {}
    for satz in sitzung.run(
        "MATCH (p:IndexingOntologyPredicate) "
        "RETURN p.ontologyVersion AS version, p.ontologyKey AS key, "
        "p.domainKeys AS domain, p.rangeKeys AS range, p.symmetric AS symmetric"
    ):
        if satz["version"] and satz["key"] and _BEZEICHNER.match(satz["key"]):
            praedikate.setdefault(satz["version"], {})[satz["key"]] = (
                tuple(satz["domain"] or ()), tuple(satz["range"] or ()), bool(satz["symmetric"]),
            )
    versionen = sorted(set(klassen) & set(praedikate), key=_versionsschluessel)

    if nur_snapshot:
        return _snapshot(versionen)
    if gewuenscht:
        if gewuenscht in versionen:
            version = gewuenscht
        elif gewuenscht == _SNAPSHOT_VERSION:
            return _snapshot(versionen)
        else:
            raise ValueError(
                f"Ontologieversion {gewuenscht} nicht im Graphen (vorhanden: {', '.join(versionen) or '-'})"
            )
    elif versionen:
        version = _SNAPSHOT_VERSION if _SNAPSHOT_VERSION in versionen else versionen[-1]
    else:
        return _snapshot(versionen)

    return Ontologie(
        version,
        "graph",
        {k: klassen[version][k] for k in _sortiert(klassen[version])},
        {k: praedikate[version][k] for k in _sortiert(praedikate[version])},
        versionen,
    )


def _muster(cypher: str, ontologie: Ontologie) -> str:
    return cypher.replace(KANTEN_PLATZHALTER, ontologie.kantenmuster)


def _parameter(argumente) -> dict:
    return {
        "stichprobe": argumente.sample,
        "fallback_klasse": KLASSEN_FALLBACK,
        "fallback_relation": RELATION_FALLBACK,
        "version": argumente.ontologie.version,
    }


def _lauf(sitzung, argumente, cypher: str, **parameter):
    text = _muster(cypher, argumente.ontologie)
    if argumente.timeout:
        text = Query(text, timeout=argumente.timeout)
    return sitzung.run(text, {**_parameter(argumente), **parameter})


def _zahl(sitzung, argumente, cypher: str, **parameter) -> int:
    satz = _lauf(sitzung, argumente, cypher, **parameter).single()
    return satz[0] if satz and satz[0] is not None else 0


def _anteil(zaehler, nenner) -> float:
    return 1.0 * zaehler / nenner if nenner else 0.0


def _typkanten_je_praedikat(sitzung, argumente) -> dict[str, int]:
    """Count-Store je Kantentyp, ohne einen einzigen Kantenscan."""
    if "typkanten" not in _ZWISCHENSPEICHER:
        _ZWISCHENSPEICHER["typkanten"] = {
            p: _zahl(sitzung, argumente, f"MATCH (:Entity)-[r:{kantentyp_fuer(p)}]->() RETURN count(r)")
            for p in argumente.ontologie.typisierte_praedikate
        }
    return _ZWISCHENSPEICHER["typkanten"]


def _entitaeten(sitzung, argumente) -> int:
    if "entitaeten" not in _ZWISCHENSPEICHER:
        _ZWISCHENSPEICHER["entitaeten"] = _zahl(sitzung, argumente, "MATCH (e:Entity) RETURN count(e)")
    return _ZWISCHENSPEICHER["entitaeten"]


def analyse_ontologie(sitzung, argumente):
    o = argumente.ontologie
    snapshot_p = {k: (frozenset(d), frozenset(r), s) for k, (d, r, s) in _SNAPSHOT_PRAEDIKATE.items()}
    eigene_p = {k: (frozenset(d), frozenset(r), s) for k, (d, r, s) in o.praedikate.items()}
    return [{
        "quelle": o.quelle,
        "version": o.version,
        "versionen_im_graph": ", ".join(o.versionen_im_graph) or "-",
        "klassen": len(o.eltern),
        "max_klassentiefe": max((o.tiefe(k) for k in o.eltern), default=0),
        "praedikate": len(o.praedikate),
        "typisierte_kantentypen": len(o.typisierte_praedikate),
        "symmetrische_praedikate": sum(1 for _, _, s in o.praedikate.values() if s),
        "klassen_abweichend_vom_snapshot": len(
            {k for k, _ in set(o.eltern.items()) ^ set(_SNAPSHOT_KLASSEN.items())}
        ),
        "praedikate_abweichend_vom_snapshot": len(
            {k for k, _ in set(eigene_p.items()) ^ set(snapshot_p.items())}
        ),
    }]


def analyse_grundgroessen(sitzung, argumente):
    entitaeten = _entitaeten(sitzung, argumente)
    related = _zahl(sitzung, argumente, "MATCH (:Entity)-[r:RELATED]->() RETURN count(r)")
    typkanten = sum(_typkanten_je_praedikat(sitzung, argumente).values())
    return [{
        "dokumente": _zahl(sitzung, argumente, "MATCH (d:Document) RETURN count(d)"),
        "chunks": _zahl(sitzung, argumente, "MATCH (c:Chunk) RETURN count(c)"),
        "entitaeten": entitaeten,
        "related_kanten": related,
        "typkanten": typkanten,
        "typkanten_je_related": _anteil(typkanten, related),
        "typkanten_je_entitaet": _anteil(typkanten, entitaeten),
        "mittlerer_typgrad": _anteil(2 * typkanten, entitaeten),
        "typdichte": _anteil(2 * typkanten, entitaeten * (entitaeten - 1)),
        "assertionen": _zahl(sitzung, argumente, "MATCH (a:IndexingOntologyAssertion) RETURN count(a)"),
        "instance_of_kanten": _zahl(sitzung, argumente, "MATCH (:Entity)-[r:INSTANCE_OF]->() RETURN count(r)"),
        "tbox_klassenknoten": _zahl(sitzung, argumente, "MATCH (c:IndexingOntologyClass) RETURN count(c)"),
        "tbox_praedikatknoten": _zahl(sitzung, argumente, "MATCH (p:IndexingOntologyPredicate) RETURN count(p)"),
    }]


def _klassen(sitzung, argumente) -> list[dict]:
    """Je Klasse: Primaertyp ueber den Index, Labeltraeger, INSTANCE_OF und mittlere Grade."""
    if "klassen" in _ZWISCHENSPEICHER:
        return _ZWISCHENSPEICHER["klassen"]
    o = argumente.ontologie
    instanzen = {
        satz["k"]: satz["n"]
        for satz in _lauf(sitzung, argumente, """
            MATCH (c:IndexingOntologyClass {ontologyVersion:$version})
            RETURN c.ontologyKey AS k, COUNT { (:Entity)-[:INSTANCE_OF]->(c) } AS n
            """)
    }
    zeilen = []
    for klasse, oberklasse in o.eltern.items():
        label = label_fuer(klasse)
        muster = "(e:Entity)" if label == "Entity" else f"(e:Entity:`{label}`)"
        satz = _lauf(sitzung, argumente, """
            MATCH (e:Entity) WHERE e.typedPrimaryType = $klasse
            WITH COUNT { (e)-[:__KANTEN__]-() } AS typgrad, COUNT { (e)-[:RELATED]-() } AS relgrad
            RETURN count(*) AS n, avg(typgrad) AS typgrad_avg, avg(relgrad) AS relgrad_avg,
                   sum(CASE WHEN typgrad = 0 THEN 1 ELSE 0 END) AS ohne_typkante
            """, klasse=klasse).single()
        zeilen.append({
            "klasse": klasse,
            "label": label,
            "oberklasse": oberklasse or "-",
            "tiefe": o.tiefe(klasse),
            "primaertyp": satz["n"],
            "anteil_an_typisierten": 0.0,
            "label_traeger": _zahl(sitzung, argumente, f"MATCH {muster} RETURN count(e)"),
            "instance_of": instanzen.get(klasse, 0),
            "typgrad_avg": satz["typgrad_avg"],
            "relatedgrad_avg": satz["relgrad_avg"],
            "ohne_typkante": satz["ohne_typkante"],
        })
    typisiert = sum(z["primaertyp"] for z in zeilen)
    for zeile in zeilen:
        zeile["anteil_an_typisierten"] = _anteil(zeile["primaertyp"], typisiert)
    zeilen.sort(key=lambda z: (-z["primaertyp"], z["klasse"]))
    _ZWISCHENSPEICHER["klassen"] = zeilen
    return zeilen


def analyse_klassenverteilung(sitzung, argumente):
    return _klassen(sitzung, argumente)


def _typprofil(sitzung, argumente) -> dict:
    """Liest nur labels(e) - die stehen im Knotensatz, nicht in der Property-Kette mit den Embeddings."""
    if "typprofil" in _ZWISCHENSPEICHER:
        return _ZWISCHENSPEICHER["typprofil"]
    o = argumente.ontologie
    kombinationen: Counter = Counter()
    fremdlabels: Counter = Counter()
    tiefen: Counter = Counter()
    zwischen: dict[tuple, tuple] = {}
    anzahl = mit_klasse = mehrfach = luecken = mit_fremdlabel = max_blaetter = 0
    for satz in _lauf(sitzung, argumente, "MATCH (e:Entity) RETURN labels(e) AS labels"):
        schluessel = tuple(sorted(satz["labels"]))
        info = zwischen.get(schluessel)
        if info is None:
            klassen = o.klassen_aus_labels(schluessel)
            blaetter = tuple(o.blaetter(klassen))
            fremde = tuple(l for l in schluessel if l not in o.label_zu_klasse)
            tiefe = max((o.tiefe(b) for b in blaetter), default=1)
            luecke = bool(o.huelle(klassen) - klassen)
            info = (blaetter, fremde, tiefe, luecke)
            zwischen[schluessel] = info
        blaetter, fremde, tiefe, luecke = info
        anzahl += 1
        tiefen[tiefe] += 1
        if blaetter:
            mit_klasse += 1
        if len(blaetter) > 1:
            mehrfach += 1
            kombinationen["+".join(blaetter)] += 1
        max_blaetter = max(max_blaetter, len(blaetter))
        luecken += luecke
        if fremde:
            mit_fremdlabel += 1
            fremdlabels.update(fremde)
    _ZWISCHENSPEICHER["typprofil"] = {
        "anzahl": anzahl, "mit_klasse": mit_klasse, "mehrfach": mehrfach, "luecken": luecken,
        "mit_fremdlabel": mit_fremdlabel, "max_blaetter": max_blaetter,
        "kombinationen": kombinationen, "fremdlabels": fremdlabels, "tiefen": tiefen,
    }
    return _ZWISCHENSPEICHER["typprofil"]


def analyse_typprofil(sitzung, argumente):
    p = _typprofil(sitzung, argumente)
    return [{
        "entitaeten": p["anzahl"],
        "mit_klassenlabel": p["mit_klasse"],
        "anteil_mit_klassenlabel": _anteil(p["mit_klasse"], p["anzahl"]),
        "nur_wurzellabel": p["anzahl"] - p["mit_klasse"],
        "eindeutig_typisiert": p["mit_klasse"] - p["mehrfach"],
        "mehrfach_typisiert": p["mehrfach"],
        "anteil_mehrfach_an_typisierten": _anteil(p["mehrfach"], p["mit_klasse"]),
        "max_blattklassen": p["max_blaetter"],
        "labels_mit_linienluecke": p["luecken"],
        "entitaeten_mit_fremdlabel": p["mit_fremdlabel"],
        "fremdlabels": ", ".join(f"{l} ({n})" for l, n in p["fremdlabels"].most_common(5)) or "-",
    }]


def analyse_typkonflikte(sitzung, argumente):
    p = _typprofil(sitzung, argumente)
    return [
        {"blattklassen": kombination, "entitaeten": n, "anteil_an_mehrfach": _anteil(n, p["mehrfach"])}
        for kombination, n in p["kombinationen"].most_common()
    ]


def analyse_typtiefe(sitzung, argumente):
    primaer: Counter = Counter()
    for zeile in _klassen(sitzung, argumente):
        primaer[zeile["tiefe"]] += zeile["primaertyp"]
    profil = _typprofil(sitzung, argumente)
    typisiert = sum(primaer.values())
    return [{
        "tiefe": tiefe,
        "primaertyp": primaer[tiefe],
        "anteil_primaer": _anteil(primaer[tiefe], typisiert),
        "tiefstes_label": profil["tiefen"][tiefe],
        "anteil_label": _anteil(profil["tiefen"][tiefe], profil["anzahl"]),
    } for tiefe in range(1, max([*primaer, *profil["tiefen"], 1]) + 1)]


def analyse_praedikatsverteilung(sitzung, argumente):
    o = argumente.ontologie
    kanten = _typkanten_je_praedikat(sitzung, argumente)
    summe = sum(kanten.values())
    assertionen = {
        satz["k"]: satz["n"]
        for satz in _lauf(sitzung, argumente, """
            MATCH (p:IndexingOntologyPredicate {ontologyVersion:$version})
            RETURN p.ontologyKey AS k, COUNT { (:IndexingOntologyAssertion)-[:PREDICATE]->(p) } AS n
            """)
    }
    zeilen = []
    for praedikat, (domain, range_, symmetrisch) in o.praedikate.items():
        zeile = {
            "praedikat": praedikat,
            "domain": "|".join(domain),
            "range": "|".join(range_),
            "symmetrisch": symmetrisch,
            "kanten": kanten.get(praedikat),
            "anteil_kanten": _anteil(kanten.get(praedikat, 0), summe),
            "assertionen": assertionen.get(praedikat, 0),
            "stichprobe_n": None, "anteil_valid": None, "anteil_verletzung": None,
            "belege_avg": None, "quellen": None, "ziele": None,
        }
        if praedikat != RELATION_FALLBACK:
            satz = _lauf(sitzung, argumente, f"""
                MATCH (a:Entity)-[r:{kantentyp_fuer(praedikat)}]->(b:Entity) WHERE rand() < $stichprobe
                WITH a, b, r.typedValidationStatus AS s, coalesce(r.typedMentionCount, 1) AS m
                RETURN count(*) AS n,
                       sum(CASE WHEN s = 'valid' THEN 1 ELSE 0 END) AS valid,
                       sum(CASE WHEN s = 'domain_range_violation' THEN 1 ELSE 0 END) AS verletzung,
                       avg(m) AS belege_avg, count(DISTINCT a) AS quellen, count(DISTINCT b) AS ziele
                """).single()
            zeile.update({
                "stichprobe_n": satz["n"],
                "anteil_valid": _anteil(satz["valid"], satz["n"]),
                "anteil_verletzung": _anteil(satz["verletzung"], satz["n"]),
                "belege_avg": satz["belege_avg"],
                "quellen": satz["quellen"],
                "ziele": satz["ziele"],
            })
        zeilen.append(zeile)
    zeilen.sort(key=lambda z: (-(z["kanten"] if z["kanten"] is not None else -1), z["praedikat"]))
    return zeilen


def _signaturen(sitzung, argumente) -> dict:
    """Domain/Range gegen die heutigen Labels der Endpunkte, unabhaengig vom gespeicherten Status."""
    if "signaturen" in _ZWISCHENSPEICHER:
        return _ZWISCHENSPEICHER["signaturen"]
    o = argumente.ontologie
    signaturen: Counter = Counter()
    konform_je_signatur: dict[tuple, bool] = {}
    z: Counter = Counter()
    for satz in _lauf(sitzung, argumente, """
        MATCH (s:Entity)-[r:__KANTEN__]->(t:Entity) WHERE rand() < $stichprobe
        RETURN type(r) AS typ, labels(s) AS quelle, labels(t) AS ziel, r.typedValidationStatus AS status
        """):
        z["n"] += 1
        praedikat = satz["typ"].lower()
        if praedikat not in o.praedikate:
            z["unbekannter_typ"] += 1
            continue
        quelle, quelle_blatt = o.profil(satz["quelle"])
        ziel, ziel_blatt = o.profil(satz["ziel"])
        konform, domain_ok, range_ok = o.akzeptiert(praedikat, quelle, ziel)
        signatur = (quelle_blatt, praedikat, ziel_blatt)
        signaturen[signatur] += 1
        konform_je_signatur[signatur] = konform
        z["konform"] += konform
        z["domain_verletzt"] += not domain_ok
        z["range_verletzt"] += not range_ok
        z["beide_verletzt"] += not domain_ok and not range_ok
        z["quelle_nur_wurzel"] += quelle_blatt == KLASSEN_FALLBACK
        z["ziel_nur_wurzel"] += ziel_blatt == KLASSEN_FALLBACK
        z["valid_aber_nicht_konform"] += satz["status"] == "valid" and not konform
        z["verletzung_aber_konform"] += satz["status"] == "domain_range_violation" and konform
    _ZWISCHENSPEICHER["signaturen"] = {"z": z, "signaturen": signaturen, "konform": konform_je_signatur}
    return _ZWISCHENSPEICHER["signaturen"]


def analyse_signaturen(sitzung, argumente):
    daten = _signaturen(sitzung, argumente)
    z, signaturen = daten["z"], daten["signaturen"]
    gewertet = z["n"] - z["unbekannter_typ"]
    return [{
        "stichprobe_n": z["n"],
        "unbekannter_kantentyp": z["unbekannter_typ"],
        "konform": z["konform"],
        "anteil_konform": _anteil(z["konform"], gewertet),
        "domain_verletzt": z["domain_verletzt"],
        "range_verletzt": z["range_verletzt"],
        "beide_verletzt": z["beide_verletzt"],
        "quelle_nur_wurzeltyp": z["quelle_nur_wurzel"],
        "ziel_nur_wurzeltyp": z["ziel_nur_wurzel"],
        "status_valid_aber_nicht_konform": z["valid_aber_nicht_konform"],
        "status_verletzung_aber_konform": z["verletzung_aber_konform"],
        "distinkte_signaturen": len(signaturen),
        "distinkte_klassenpaare": len({(q, t) for q, _, t in signaturen}),
        "anteil_top_20_signaturen": _anteil(sum(n for _, n in signaturen.most_common(20)), gewertet),
    }]


def _signaturtabelle(sitzung, argumente, nur_verletzungen: bool) -> list[dict]:
    daten = _signaturen(sitzung, argumente)
    gesamt = sum(daten["signaturen"].values())
    return [{
        "quelle": quelle, "praedikat": praedikat, "ziel": ziel, "kanten": n,
        "anteil": _anteil(n, gesamt), "konform": daten["konform"][(quelle, praedikat, ziel)],
    } for (quelle, praedikat, ziel), n in daten["signaturen"].most_common()
        if not nur_verletzungen or not daten["konform"][(quelle, praedikat, ziel)]]


def analyse_signaturen_top(sitzung, argumente):
    return _signaturtabelle(sitzung, argumente, nur_verletzungen=False)


def analyse_verletzungen_top(sitzung, argumente):
    return _signaturtabelle(sitzung, argumente, nur_verletzungen=True)


def analyse_praedikat_gegenkanten(sitzung, argumente):
    """Bei symmetrischen Praedikaten Vollstaendigkeit, bei gerichteten ein Richtungswiderspruch."""
    o = argumente.ontologie
    kanten = _typkanten_je_praedikat(sitzung, argumente)
    zeilen = []
    for praedikat in o.typisierte_praedikate:
        typ = kantentyp_fuer(praedikat)
        gegen = _zahl(sitzung, argumente, f"""
            MATCH (a:Entity)-[:{typ}]->(b:Entity)
            WHERE a <> b AND EXISTS {{ (b)-[:{typ}]->(a) }}
            RETURN count(*)
            """)
        zeilen.append({
            "praedikat": praedikat,
            "symmetrisch": o.praedikate[praedikat][2],
            "kanten": kanten[praedikat],
            "mit_gegenkante": gegen,
            "anteil_mit_gegenkante": _anteil(gegen, kanten[praedikat]),
        })
    zeilen.sort(key=lambda z: (not z["symmetrisch"], -z["mit_gegenkante"], z["praedikat"]))
    return zeilen


def _zusammenhang(paare: Iterable[tuple[str, str]]) -> tuple[list[int], int, int]:
    """Union-Find mit Pfadkompression und Groessenvereinigung; liefert Groessen, Knoten, Kanten."""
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
    for a, b in paare:
        kanten += 1
        wa, wb = finde(hole(a)), finde(hole(b))
        if wa == wb:
            continue
        if groesse[wa] < groesse[wb]:
            wa, wb = wb, wa
        eltern[wb] = wa
        groesse[wa] += groesse[wb]

    zaehler: Counter = Counter(finde(i) for i in range(len(eltern)))
    return sorted(zaehler.values(), reverse=True), len(eltern), kanten


def _typ_komponenten(sitzung, argumente) -> dict:
    if "typ_komponenten" in _ZWISCHENSPEICHER:
        return _ZWISCHENSPEICHER["typ_komponenten"]
    ergebnis = _lauf(sitzung, argumente, """
        MATCH (a:Entity)-[:__KANTEN__]->(b:Entity)
        RETURN elementId(a) AS a, elementId(b) AS b
        """)
    groessen, knoten, kanten = _zusammenhang((s["a"], s["b"]) for s in ergebnis)
    isoliert = _zahl(sitzung, argumente, """
        MATCH (e:Entity) WHERE NOT EXISTS { (e)-[:__KANTEN__]-() } RETURN count(e)
        """)
    _ZWISCHENSPEICHER["typ_komponenten"] = {
        "groessen": groessen, "knoten": knoten, "kanten": kanten, "isoliert": isoliert,
    }
    return _ZWISCHENSPEICHER["typ_komponenten"]


def analyse_typ_komponenten(sitzung, argumente):
    daten = _typ_komponenten(sitzung, argumente)
    groessen = daten["groessen"]
    groesste = groessen[0] if groessen else 0
    entitaeten = daten["knoten"] + daten["isoliert"]
    return [{
        "entitaeten": entitaeten,
        "typkanten_gelesen": daten["kanten"],
        "knoten_mit_typkante": daten["knoten"],
        "ohne_typkante": daten["isoliert"],
        "komponenten_mit_kanten": len(groessen),
        "groesste_komponente": groesste,
        "anteil_groesste_an_typknoten": _anteil(groesste, daten["knoten"]),
        "anteil_groesste_an_entitaeten": _anteil(groesste, entitaeten),
        "zweitgroesste": groessen[1] if len(groessen) > 1 else 0,
        "komponenten_ab_10": sum(1 for g in groessen if g >= 10),
        "komponenten_ab_100": sum(1 for g in groessen if g >= 100),
        "median_komponente": statistics.median(groessen) if groessen else 0,
    }]


def analyse_typ_komponenten_groessen(sitzung, argumente):
    daten = _typ_komponenten(sitzung, argumente)
    zaehler: Counter = Counter(daten["groessen"])
    return [{"komponentengroesse": g, "anzahl": n} for g, n in sorted(zaehler.items())]


def analyse_typ_hop_reichweite(sitzung, argumente):
    """Erreichbarkeit nur ueber typisierte Kanten, gemittelt ueber Seeds mit mindestens einer Typkante."""
    tiefe = int(argumente.hop_tiefe)
    seeds = [s["eid"] for s in _lauf(sitzung, argumente, """
        MATCH (e:Entity) WHERE EXISTS { (e)-[:__KANTEN__]-() }
        WITH e, rand() AS r ORDER BY r LIMIT $n RETURN elementId(e) AS eid
        """, n=int(argumente.hop_sample))]
    if not seeds:
        return []
    konfiguration = {
        "relationshipFilter": argumente.ontologie.kantenmuster,
        "labelFilter": "+Entity",
        "maxLevel": tiefe,
        "bfs": True,
    }
    kumuliert: dict[int, list[int]] = {h: [] for h in range(tiefe + 1)}
    for eid in seeds:
        schalen = {h: 0 for h in range(tiefe + 1)}
        for satz in _lauf(sitzung, argumente, """
            MATCH (e) WHERE elementId(e) = $eid
            CALL apoc.path.spanningTree(e, $konfiguration) YIELD path
            RETURN length(path) AS hops, count(*) AS n
            """, eid=eid, konfiguration=konfiguration):
            schalen[satz["hops"]] = satz["n"]
        summe = 0
        for h in range(tiefe + 1):
            summe += schalen[h]
            kumuliert[h].append(summe)
    return [{
        "hops": h,
        "seeds": len(kumuliert[h]),
        "erreichbar_avg": statistics.fmean(kumuliert[h]),
        "erreichbar_median": statistics.median(kumuliert[h]),
        "erreichbar_min": min(kumuliert[h]),
        "erreichbar_max": max(kumuliert[h]),
    } for h in range(tiefe + 1)]


def analyse_repraesentationen(sitzung, argumente):
    """Stimmen Labels, typed*-Properties, indexingOntology*-Properties und INSTANCE_OF ueberein?"""
    o = argumente.ontologie
    z: Counter = Counter()
    for satz in _lauf(sitzung, argumente, """
        MATCH (e:Entity) WHERE e.typedPrimaryType IS NOT NULL AND rand() < $stichprobe
        RETURN e.typedPrimaryType AS primaer, coalesce(e.typedTypes, []) AS typen,
               e.indexingOntologyPrimaryType AS io_primaer,
               coalesce(e.indexingOntologyTypes, []) AS io_typen,
               labels(e) AS labels,
               [(e)-[:INSTANCE_OF]->(c:IndexingOntologyClass)
                  WHERE c.ontologyVersion = $version | c.ontologyKey] AS instanz
        """):
        z["n"] += 1
        primaer, typen = satz["primaer"], set(satz["typen"])
        bekannt = {t for t in typen if t in o.eltern}
        label_klassen = o.klassen_aus_labels(satz["labels"])
        z["primaer_nicht_in_typen"] += primaer not in typen
        z["primaer_unbekannt"] += primaer not in o.eltern
        z["unbekannte_typen"] += bool(typen - bekannt)
        z["typen_ohne_volle_linie"] += bool(o.huelle(bekannt) - bekannt)
        z["typen_ohne_label"] += bool(bekannt - label_klassen)
        z["label_ohne_typ"] += bool(label_klassen - bekannt - {KLASSEN_FALLBACK})
        z["primaer_nicht_tiefster"] += bool(bekannt) and o.tiefe(primaer) < max(o.tiefe(t) for t in bekannt)
        if satz["io_primaer"] is None:
            z["ohne_io_metadaten"] += 1
            continue
        io_typen = set(satz["io_typen"])
        z["io_primaer_abweichend"] += satz["io_primaer"] != primaer
        z["io_linie_abweichend"] += o.huelle(io_typen) != typen
        if o.quelle == "graph":
            z["instance_of_abweichend"] += set(satz["instanz"]) != {t for t in io_typen if t in o.eltern}

    ohne_primaer = 0
    mehrere_labels_ohne_primaer = 0
    for satz in _lauf(sitzung, argumente, """
        MATCH (e:Entity) WHERE rand() < $stichprobe AND size(labels(e)) > 1
        WITH e WHERE e.typedPrimaryType IS NULL
        RETURN labels(e) AS labels
        """):
        mehrere_labels_ohne_primaer += 1
        ohne_primaer += bool(o.klassen_aus_labels(satz["labels"]) - {KLASSEN_FALLBACK})

    n = z["n"]
    mit_io = n - z["ohne_io_metadaten"]
    return [{
        "stichprobe_n": n,
        "primaer_nicht_in_typen": z["primaer_nicht_in_typen"],
        "primaer_unbekannt": z["primaer_unbekannt"],
        "unbekannte_typen": z["unbekannte_typen"],
        "typen_ohne_volle_linie": z["typen_ohne_volle_linie"],
        "typen_ohne_label": z["typen_ohne_label"],
        "label_ohne_typ": z["label_ohne_typ"],
        "primaer_nicht_tiefster_typ": z["primaer_nicht_tiefster"],
        "anteil_primaer_nicht_tiefster": _anteil(z["primaer_nicht_tiefster"], n),
        "ohne_io_metadaten": z["ohne_io_metadaten"],
        "io_primaer_abweichend": z["io_primaer_abweichend"],
        "anteil_io_primaer_abweichend": _anteil(z["io_primaer_abweichend"], mit_io),
        "io_linie_abweichend": z["io_linie_abweichend"],
        "instance_of_abweichend": z["instance_of_abweichend"] if o.quelle == "graph" else None,
        "klassenlabel_ohne_primaertyp": ohne_primaer,
        "mehrere_labels_ohne_primaertyp": mehrere_labels_ohne_primaer,
    }]


ABFRAGEN: list[Abfrage] = [
    Abfrage("ontologie", "Verwendete Ontologie (T-Box im Graphen oder Snapshot)", "",
            funktion=analyse_ontologie),
    Abfrage("grundgroessen", "Grundgroessen der typisierten Ebene", "", funktion=analyse_grundgroessen),
    Abfrage(
        "typabdeckung",
        "Typabdeckung der Entities (typedPrimaryType)",
        """
        CALL { MATCH (e:Entity) RETURN count(e) AS entitaeten }
        CALL { MATCH (e:Entity) WHERE e.typedPrimaryType IS NOT NULL RETURN count(e) AS typisiert }
        CALL { MATCH (e:Entity) WHERE e.typedPrimaryType = $fallback_klasse RETURN count(e) AS fallback }
        CALL { MATCH (e:Entity) WHERE EXISTS { (e)-[:__KANTEN__]-() } RETURN count(e) AS mit_typkante }
        CALL { MATCH (e:Entity) WHERE EXISTS { (e)-[:INSTANCE_OF]->() } RETURN count(e) AS mit_instance_of }
        WITH entitaeten, typisiert, fallback, mit_typkante, mit_instance_of,
             CASE WHEN entitaeten = 0 THEN 1 ELSE entitaeten END AS nenner
        RETURN entitaeten, typisiert, typisiert - fallback AS spezifisch, fallback,
               entitaeten - typisiert AS ohne_typ,
               1.0*typisiert/nenner AS anteil_typisiert,
               1.0*(typisiert - fallback)/nenner AS anteil_spezifisch,
               1.0*fallback/nenner AS anteil_fallback,
               mit_typkante, 1.0*mit_typkante/nenner AS anteil_mit_typkante,
               mit_instance_of
        """,
    ),
    Abfrage("klassenverteilung", "Entities je Klasse (Primaertyp, Labels, INSTANCE_OF, Grade)", "",
            tabelle=True, anzeige_zeilen=60, funktion=analyse_klassenverteilung),
    Abfrage("typprofil", "Typprofil aus den Labels (Blattklassen, Mehrfachtypen)", "",
            funktion=analyse_typprofil),
    Abfrage("typkonflikte_top", "Haeufigste Kombinationen unvergleichbarer Blattklassen", "",
            tabelle=True, anzeige_zeilen=30, funktion=analyse_typkonflikte),
    Abfrage("typtiefe", "Spezifitaet: Tiefe des Primaertyps und des tiefsten Labels", "",
            tabelle=True, funktion=analyse_typtiefe),
    Abfrage("praedikatsverteilung", "Typisierte Kanten und Assertions je Praedikat (Status: Stichprobe)", "",
            tabelle=True, funktion=analyse_praedikatsverteilung),
    Abfrage(
        "validierungsstatus",
        "Validierungsstatus und Belegstaerke der Typkanten (Stichprobe)",
        """
        MATCH (:Entity)-[r:__KANTEN__]->(:Entity) WHERE rand() < $stichprobe
        WITH type(r) AS typ, r.typedPredicate AS p, r.typedValidationStatus AS s,
             coalesce(r.typedMentionCount, 1) AS m, r.typedRawPredicate AS roh
        WITH count(*) AS n,
             sum(CASE WHEN s = 'valid' THEN 1 ELSE 0 END) AS valid,
             sum(CASE WHEN s = 'domain_range_violation' THEN 1 ELSE 0 END) AS verletzung,
             sum(CASE WHEN s IS NULL OR NOT (s IN ['valid', 'domain_range_violation']) THEN 1 ELSE 0 END) AS sonstige,
             avg(m) AS belege_avg, percentileDisc(m, 0.5) AS belege_median, max(m) AS belege_max,
             sum(CASE WHEN m = 1 THEN 1 ELSE 0 END) AS ein_beleg,
             sum(CASE WHEN m >= 3 THEN 1 ELSE 0 END) AS ab_drei,
             sum(CASE WHEN roh IS NULL OR trim(roh) = '' THEN 1 ELSE 0 END) AS ohne_rohpraedikat,
             sum(CASE WHEN p IS NULL OR toUpper(p) <> typ THEN 1 ELSE 0 END) AS praedikat_passt_nicht
        WITH *, CASE WHEN n = 0 THEN 1 ELSE n END AS nenner
        RETURN n AS stichprobe_n, valid, verletzung, sonstige,
               100.0*valid/nenner AS prozent_valid, 100.0*verletzung/nenner AS prozent_verletzung,
               belege_avg, belege_median, belege_max,
               100.0*ein_beleg/nenner AS prozent_nur_ein_beleg,
               100.0*ab_drei/nenner AS prozent_ab_drei_belegen,
               ohne_rohpraedikat, praedikat_passt_nicht AS typedpredicate_passt_nicht_zum_kantentyp
        """,
    ),
    Abfrage("signaturen", "Domain/Range-Konformitaet gegen die heutigen Labels (Stichprobe)", "",
            funktion=analyse_signaturen),
    Abfrage("signaturen_top", "Haeufigste Signaturen Quellklasse-Praedikat-Zielklasse (Stichprobe)", "",
            tabelle=True, anzeige_zeilen=40, funktion=analyse_signaturen_top),
    Abfrage("verletzungen_top", "Haeufigste nicht konforme Signaturen (Stichprobe)", "",
            tabelle=True, anzeige_zeilen=30, funktion=analyse_verletzungen_top),
    Abfrage(
        "rohpraedikat_vielfalt",
        "Rohpraedikate je typisiertem Praedikat (Stichprobe)",
        """
        MATCH (:Entity)-[r:__KANTEN__]->(:Entity) WHERE rand() < $stichprobe
        WITH type(r) AS typ, toLower(trim(coalesce(r.typedRawPredicate, ''))) AS roh
        WITH typ, roh, count(*) AS n
        WITH typ, sum(n) AS kanten, count(roh) AS distinkt, max(n) AS haeufigstes
        RETURN toLower(typ) AS praedikat, kanten AS stichprobe_n,
               distinkt AS distinkte_rohpraedikate, 1.0*haeufigstes/kanten AS anteil_haeufigstes
        ORDER BY stichprobe_n DESC, praedikat
        """,
        tabelle=True,
    ),
    Abfrage(
        "rohpraedikate_top",
        "Haeufigste Abbildungen Rohpraedikat -> Praedikat (Stichprobe)",
        """
        MATCH (:Entity)-[r:__KANTEN__]->(:Entity) WHERE rand() < $stichprobe
        WITH toLower(type(r)) AS praedikat, toLower(trim(coalesce(r.typedRawPredicate, ''))) AS roh
        RETURN praedikat, roh AS rohpraedikat, count(*) AS anzahl
        ORDER BY anzahl DESC, praedikat, rohpraedikat LIMIT 80
        """,
        tabelle=True,
        anzeige_zeilen=40,
    ),
    Abfrage(
        "fallback_rohtypen",
        "Rohtypen der Entities, die nur die Wurzelklasse bekamen (Stichprobe)",
        """
        MATCH (e:Entity) WHERE e.typedPrimaryType = $fallback_klasse AND rand() < $stichprobe
        UNWIND coalesce(e.typedRawTypes, []) AS roh
        WITH toLower(trim(toString(roh))) AS rohtyp WHERE rohtyp <> ''
        RETURN rohtyp, count(*) AS anzahl
        ORDER BY anzahl DESC, rohtyp LIMIT 60
        """,
        tabelle=True,
        anzeige_zeilen=40,
    ),
    Abfrage(
        "typ_gradverteilung",
        "Gradverteilung ueber typisierte Kanten (ungerichtet)",
        """
        MATCH (e:Entity)
        WITH COUNT { (e)-[:__KANTEN__]-() } AS deg,
             COUNT { (e)-[:__KANTEN__]->() } AS raus,
             COUNT { (e)<-[:__KANTEN__]-() } AS rein
        RETURN count(*) AS entitaeten, avg(deg) AS avg,
               avg(CASE WHEN deg > 0 THEN deg END) AS avg_ohne_isolierte,
               percentileDisc(deg, 0.5) AS median, percentileDisc(deg, 0.9) AS p90,
               percentileDisc(deg, 0.99) AS p99, percentileDisc(deg, 0.999) AS p999,
               max(deg) AS max, stDev(deg) AS sd,
               sum(CASE WHEN deg = 0 THEN 1 ELSE 0 END) AS ohne_typkante,
               sum(CASE WHEN deg = 1 THEN 1 ELSE 0 END) AS blaetter,
               max(raus) AS out_max, max(rein) AS in_max
        """,
    ),
    Abfrage(
        "typ_gradhistogramm",
        "Typgradhistogramm (Rohdaten fuer den Log-Log-Plot)",
        """
        MATCH (e:Entity)
        WITH COUNT { (e)-[:__KANTEN__]-() } AS grad
        RETURN grad, count(*) AS anzahl
        ORDER BY grad
        """,
        tabelle=True,
        anzeige_zeilen=30,
    ),
    Abfrage(
        "typ_hubs_top",
        "Die groessten Hubs der typisierten Ebene",
        """
        MATCH (e:Entity)
        WITH e, COUNT { (e)-[:__KANTEN__]-() } AS typgrad
        ORDER BY typgrad DESC LIMIT 40
        RETURN e.name AS name, e.typedPrimaryType AS primaertyp, typgrad,
               COUNT { (e)-[:__KANTEN__]->() } AS raus,
               COUNT { (e)<-[:__KANTEN__]-() } AS rein,
               COUNT { (e)-[:RELATED]-() } AS related_grad
        """,
        tabelle=True,
    ),
    Abfrage(
        "related_abdeckung",
        "Wie viele RELATED-Kanten eine Typkante tragen, und in welcher Richtung",
        """
        MATCH (a:Entity)-[:RELATED]->(b:Entity)
        WITH COUNT { (a)-[:__KANTEN__]->(b) } AS vor, COUNT { (b)-[:__KANTEN__]->(a) } AS rueck
        WITH count(*) AS related_kanten,
             sum(CASE WHEN vor + rueck > 0 THEN 1 ELSE 0 END) AS mit_typkante,
             sum(CASE WHEN vor > 0 AND rueck = 0 THEN 1 ELSE 0 END) AS nur_gleiche_richtung,
             sum(CASE WHEN rueck > 0 AND vor = 0 THEN 1 ELSE 0 END) AS nur_gegenrichtung,
             sum(CASE WHEN vor > 0 AND rueck > 0 THEN 1 ELSE 0 END) AS beide_richtungen,
             sum(CASE WHEN vor + rueck > 1 THEN 1 ELSE 0 END) AS mehrere_typkanten,
             max(vor + rueck) AS max_typkanten_je_paar
        WITH *, CASE WHEN related_kanten = 0 THEN 1 ELSE related_kanten END AS nenner
        RETURN related_kanten, mit_typkante, 1.0*mit_typkante/nenner AS anteil_mit_typkante,
               related_kanten - mit_typkante AS ohne_typkante,
               nur_gleiche_richtung, nur_gegenrichtung, beide_richtungen,
               mehrere_typkanten, max_typkanten_je_paar
        """,
    ),
    Abfrage(
        "typkanten_integritaet",
        "Typkanten ohne RELATED-Gegenstueck, Schleifen, Mehrfachpraedikate",
        """
        MATCH (a:Entity)-[t:__KANTEN__]->(b:Entity)
        WITH a, b, count(t) AS n
        WITH n, a = b AS schleife, EXISTS { (a)-[:RELATED]-(b) } AS gedeckt
        RETURN sum(n) AS typkanten, count(*) AS geordnete_paare,
               sum(CASE WHEN schleife THEN n ELSE 0 END) AS selbstschleifen,
               sum(CASE WHEN gedeckt THEN 0 ELSE n END) AS ohne_related,
               sum(CASE WHEN n > 1 THEN 1 ELSE 0 END) AS paare_mit_mehreren_praedikaten,
               max(n) AS max_praedikate_je_paar
        """,
    ),
    Abfrage("praedikat_gegenkanten", "Gegenkanten desselben Praedikats (Symmetrie bzw. Widerspruch)", "",
            tabelle=True, funktion=analyse_praedikat_gegenkanten),
    Abfrage("typ_komponenten", "Zusammenhangskomponenten der typisierten Ebene (Union-Find im Client)", "",
            funktion=analyse_typ_komponenten),
    Abfrage("typ_komponenten_groessen", "Groessenverteilung der typisierten Komponenten", "",
            tabelle=True, anzeige_zeilen=30, funktion=analyse_typ_komponenten_groessen),
    Abfrage("typ_hop_reichweite", "Erreichbare Knoten nach 1..n typisierten Hops (Zufallsstichprobe)", "",
            tabelle=True, funktion=analyse_typ_hop_reichweite),
    # Abfrage(
    #     "assertionen",
    #     "Assertion-Knoten des Overlays (Stichprobe)",
    #     """
    #     MATCH (a:IndexingOntologyAssertion) WHERE rand() < $stichprobe
    #     WITH a.validationStatus AS s, a.evidenceStatus AS ev, a.ontologyVersion AS v, a.predicate AS p,
    #          size(coalesce(a.sourceChunkIds, [])) AS belege,
    #          COUNT { (a)-[:EVIDENCE]->() } AS evidenz,
    #          COUNT { (a)-[:SUBJECT]->() } AS subjekt,
    #          COUNT { (a)-[:OBJECT]->() } AS objekt
    #     WITH count(*) AS n,
    #          sum(CASE WHEN s = 'valid' THEN 1 ELSE 0 END) AS valid,
    #          sum(CASE WHEN s = 'fallback' THEN 1 ELSE 0 END) AS fallback,
    #          sum(CASE WHEN s = 'domain_range_violation' THEN 1 ELSE 0 END) AS verletzung,
    #          sum(CASE WHEN ev = 'grounded' THEN 1 ELSE 0 END) AS grounded,
    #          sum(CASE WHEN p = $fallback_relation THEN 1 ELSE 0 END) AS praedikat_related_to,
    #          sum(CASE WHEN v = $version THEN 1 ELSE 0 END) AS aktuelle_version,
    #          sum(CASE WHEN evidenz = 0 THEN 1 ELSE 0 END) AS ohne_evidenzkante,
    #          sum(CASE WHEN subjekt <> 1 OR objekt <> 1 THEN 1 ELSE 0 END) AS endpunkte_unvollstaendig,
    #          avg(belege) AS belege_avg, percentileDisc(belege, 0.5) AS belege_median, max(belege) AS belege_max
    #     WITH *, CASE WHEN n = 0 THEN 1 ELSE n END AS nenner
    #     RETURN n AS stichprobe_n, valid, fallback, verletzung,
    #            100.0*valid/nenner AS prozent_valid, 100.0*fallback/nenner AS prozent_fallback,
    #            100.0*verletzung/nenner AS prozent_verletzung,
    #            grounded, 100.0*grounded/nenner AS prozent_grounded,
    #            praedikat_related_to, aktuelle_version, ohne_evidenzkante, endpunkte_unvollstaendig,
    #            belege_avg, belege_median, belege_max
    #     """,
    # ),
    # Abfrage("repraesentationen", "Konsistenz Labels / typed* / indexingOntology* / INSTANCE_OF (Stichprobe)", "",
    #         funktion=analyse_repraesentationen),
    # Abfrage(
    #     "overlay_abdeckung",
    #     "Dokumente je ID-Praefix und Overlay-Marker",
    #     """
    #     MATCH (d:Document)
    #     WITH coalesce(d.ontologyOverlayVersions, []) AS marker,
    #          CASE
    #            WHEN d.lightRagId STARTS WITH 'lr-doc' THEN 'lr-doc'
    #            WHEN d.lightRagId STARTS WITH 'it2-doc' THEN 'it2-doc'
    #            WHEN d.lightRagId STARTS WITH 'it-doc' THEN 'it-doc'
    #            WHEN d.lightRagId STARTS WITH 'io-doc' THEN 'io-doc'
    #            ELSE 'andere'
    #          END AS praefix
    #     UNWIND CASE WHEN size(marker) = 0 THEN ['(kein Marker)'] ELSE marker END AS overlay
    #     RETURN praefix, overlay, count(*) AS dokumente
    #     ORDER BY praefix, overlay
    #     """,
    #     tabelle=True,
    # ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="Kommaliste von Abfragenamen; ohne Angabe laufen alle")
    parser.add_argument("--list", action="store_true", help="nur die Abfragenamen ausgeben")
    parser.add_argument("--csv-dir", default="test/typed", help="Zielordner der Tabellen-CSVs")
    parser.add_argument("--json", default="test/graph_stats_typed.json", help="Sammelergebnis als JSON")
    parser.add_argument("--database", default=os.getenv("DB_NAME", "neo4j"))
    parser.add_argument("--timeout", type=int, default=0, help="Sekunden je Abfrage, 0 = unbegrenzt")
    parser.add_argument("--sample", type=float, default=1.0,
                        help="Anteil 0..1 fuer die propertylesenden Abfragen; 1.0 = Vollscan")
    parser.add_argument("--hop-sample", type=int, default=30, help="Seeds fuer typ_hop_reichweite")
    parser.add_argument("--hop-tiefe", type=int, default=4, help="maximale Hopzahl fuer typ_hop_reichweite")
    parser.add_argument("--ontologie-version", default=None,
                        help="T-Box-Version im Graphen; Standard: 2.1.0, sonst die hoechste vorhandene")
    parser.add_argument("--ontologie-snapshot", action="store_true",
                        help="eingebauten Stand 2.1.0 statt der T-Box im Graphen verwenden")
    argumente = parser.parse_args()

    if argumente.list:
        for abfrage in ABFRAGEN:
            print(f"{abfrage.name:<26} {abfrage.titel}")
        return 0
    if not 0.0 < argumente.sample <= 1.0:
        print("--sample muss in (0, 1] liegen", file=sys.stderr)
        return 2

    if argumente.only:
        gewuenscht = {n.strip() for n in argumente.only.split(",") if n.strip()}
        unbekannt = gewuenscht - {a.name for a in ABFRAGEN}
        if unbekannt:
            print(f"Unbekannte Abfrage(n): {', '.join(sorted(unbekannt))}", file=sys.stderr)
            return 2
        auswahl = [a for a in ABFRAGEN if a.name in gewuenscht]
    else:
        auswahl = list(ABFRAGEN)

    # Unbekannte Labels und Kantentypen melden sich sonst als Serverwarnung je Abfrage.
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    treiber, uri = baue_treiber()
    ergebnisse: dict[str, object] = {}
    csv_verzeichnis = Path(argumente.csv_dir)
    lauf_start = time.perf_counter()

    try:
        with treiber.session(database=argumente.database, default_access_mode="READ") as sitzung:
            try:
                argumente.ontologie = lade_ontologie(
                    sitzung, argumente.ontologie_version, argumente.ontologie_snapshot
                )
            except ValueError as fehler:
                print(str(fehler), file=sys.stderr)
                return 2
            ontologie = argumente.ontologie
            ergebnisse["_lauf"] = {
                "zeitpunkt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "uri": uri,
                "datenbank": argumente.database,
                "stichprobe": argumente.sample,
                "ontologie_quelle": ontologie.quelle,
                "ontologie_version": ontologie.version,
                "kantentypen": ontologie.kantenmuster.split("|"),
            }

            print(f"Neo4j: {uri}  Datenbank: {argumente.database}")
            print(f"Ontologie: {ontologie.version} ({ontologie.quelle}), "
                  f"{len(ontologie.eltern)} Klassen, {len(ontologie.typisierte_praedikate)} Kantentypen")
            print(f"Abfragen: {len(auswahl)}  CSV nach: {csv_verzeichnis}")
            if argumente.sample < 1.0:
                print(f"Stichprobe fuer propertylesende Abfragen: {argumente.sample:.3f}")
            print(f"Timeout je Abfrage: {'unbegrenzt' if not argumente.timeout else str(argumente.timeout) + ' s'}",
                  flush=True)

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
                        zeilen = [dict(d) for d in _lauf(sitzung, argumente, abfrage.cypher, **abfrage.parameter)]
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
