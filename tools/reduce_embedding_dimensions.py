"""Reduziert die Embedding-Dimension eines bestehenden Neo4j-Graphen per MRL-Truncation.

qwen3-embedding-4b ist ein Matryoshka-Modell (offiziell 32 bis 2560 Dimensionen).
Fuer solche Modelle ist die reduzierte Repraesentation definitionsgemaess das
Praefix des vollen Vektors, anschliessend wieder auf Laenge 1 normiert - genau
das, was ein serverseitiger `dimensions`-Parameter intern auch tut. Die im
Graphen gespeicherten Vektoren sind bereits L2-normiert (RemoteEmbedder mit
normalize_embeddings=True), also laesst sich die Reduktion vollstaendig offline
auf dem Store rechnen, ohne einen einzigen erneuten Modellaufruf.

Der Modus `verify-model` belegt diese Annahme an echten Daten, bevor der
Transformationslauf startet; `reduce` fuehrt die Transformation serverseitig in
Cypher aus, damit die Vektoren nicht ueber Bolt hin- und hergeschoben werden.

Das Skript schreibt ausschliesslich in die Datenbank, gegen die es verbunden ist.
Es gehoert auf einen Klon, nicht auf den Originalcontainer - die Portpruefung in
`_guard_target` erzwingt das.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import requests
from neo4j import GraphDatabase, Driver

# Port des produktiven Originalcontainers; dagegen darf nie geschrieben werden.
SOURCE_BOLT_PORT = 7690

DEFAULT_BOLT_URI = "bolt://localhost:7691"
DEFAULT_USER = "neo4j"
DEFAULT_PASSWORD = "changeme"

DEFAULT_EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding-4b"

# Textquellen je Oberflaeche, fuer verify-model; erste nicht-leere gewinnt.
TEXT_PROPERTIES = {
    ("node", "Entity"): ["lightRagDescription", "description"],
    ("node", "Chunk"): ["text"],
    ("relationship", "RELATED"): ["description"],
}

# Bekannte Embedding-Oberflaechen aus dem Code; discover ergaenzt gefundene.
KNOWN_SURFACES = [
    ("node", "Entity", "embedding"),
    ("node", "Chunk", "embedding"),
    ("relationship", "RELATED", "embedding"),
    ("relationship", "RELATED", "tripleEmbedding"),
]


# Rueckfall, wenn ein abgebrochener Vorlauf die Indizes schon gedroppt hat.
# Namen und Ziele aus db/DbConnection.py und lightRag/storage.py.
_FALLBACK_INDEX_SPECS = [
    ("entity_embedding_cosine", "node", "Entity", "embedding"),
    ("chunk_embedding_index", "node", "Chunk", "embedding"),
    ("lightrag_native_relation_embedding", "relationship", "RELATED", "embedding"),
    ("lightrag_native_relation_triple_embedding", "relationship", "RELATED", "tripleEmbedding"),
]


@dataclass
class Surface:
    """Eine Stelle im Graphen, an der Vektoren liegen."""

    kind: str
    token: str
    property_name: str
    count: int = 0
    dimension: int | None = None
    element_type: str = ""

    @property
    def label(self) -> str:
        return f"{self.token}.{self.property_name} ({self.kind})"

    @property
    def numeric(self) -> bool:
        """Nur Zahlenlisten sind Vektoren; String-Listen wie Chunk-IDs sind keine."""
        return "FLOAT" in self.element_type.upper() or "INTEGER" in self.element_type.upper()

    def match_clause(self, variable: str = "x") -> str:
        if self.kind == "node":
            return f"MATCH ({variable}:{_quote(self.token)})"
        return f"MATCH ()-[{variable}:{_quote(self.token)}]->()"


@dataclass
class VectorIndex:
    """Definition eines Vektorindex, wie SHOW INDEXES sie liefert."""

    name: str
    entity_type: str
    token: str
    property_name: str
    dimensions: int | None
    similarity: str


FALLBACK_VECTOR_INDEXES = [
    VectorIndex(name=name, entity_type=kind, token=token, property_name=prop,
                dimensions=None, similarity="cosine")
    for name, kind, token, prop in _FALLBACK_INDEX_SPECS
]


def _quote(identifier: str) -> str:
    """Backtick-Quoting fuer Labels und Propertynamen."""
    return "`" + identifier.replace("`", "``") + "`"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(record: dict[str, Any], path: Path | None) -> None:
    """Schreibt eine Fortschrittszeile nach stdout und optional als JSONL."""
    line = " ".join(f"{key}={value}" for key, value in record.items())
    print(f"[{_now()}] {line}", flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": _now(), **record}) + "\n")


def _guard_target(uri: str, allow_source: bool) -> None:
    """Verhindert Schreibzugriffe auf den Originalcontainer."""
    if allow_source:
        return
    if f":{SOURCE_BOLT_PORT}" in uri:
        raise SystemExit(
            f"Abbruch: {uri} zeigt auf den Quellcontainer (Port {SOURCE_BOLT_PORT}). "
            "Auf einen Klon verbinden oder --allow-source setzen."
        )


def _connect(args: argparse.Namespace) -> Driver:
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    driver.verify_connectivity()
    return driver


# ---------------------------------------------------------------- Entdeckung


def list_vector_indexes(driver: Driver) -> list[VectorIndex]:
    """Liest alle Vektorindizes samt konfigurierter Dimension aus."""
    query = "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options"
    indexes: list[VectorIndex] = []
    with driver.session() as session:
        for row in session.run(query):
            if row["type"] != "VECTOR":
                continue
            config = (row["options"] or {}).get("indexConfig", {}) or {}
            dimensions = config.get("vector.dimensions")
            indexes.append(
                VectorIndex(
                    name=row["name"],
                    entity_type="node" if row["entityType"] == "NODE" else "relationship",
                    token=(row["labelsOrTypes"] or [""])[0],
                    property_name=(row["properties"] or [""])[0],
                    dimensions=int(dimensions) if dimensions is not None else None,
                    similarity=str(config.get("vector.similarity_function", "cosine")),
                )
            )
    return indexes


def _sample_list_properties(
    driver: Driver, kind: str, token: str, sample: int, min_dim: int
) -> dict[str, int]:
    """Findet per Stichprobe Properties, die lange Zahlenlisten enthalten."""
    pattern = f"({_quote(token)})" if kind == "node" else f"()-[x:{_quote(token)}]->()"
    variable = "x"
    match = f"MATCH (x:{_quote(token)})" if kind == "node" else f"MATCH {pattern}"
    query = f"""
        {match}
        WITH {variable} LIMIT $sample
        UNWIND keys({variable}) AS key
        WITH key, {variable}[key] AS value
        WHERE value IS NOT NULL AND valueType(value) STARTS WITH 'LIST'
          AND size(value) >= $min_dim
          AND (valueType(value[0]) CONTAINS 'FLOAT' OR valueType(value[0]) CONTAINS 'INTEGER')
        WITH key, size(value) AS dimension
        RETURN key AS property, max(dimension) AS dimension
    """
    with driver.session() as session:
        rows = session.run(query, sample=sample, min_dim=min_dim)
        return {row["property"]: int(row["dimension"]) for row in rows}


def discover_surfaces(driver: Driver, sample: int, min_dim: int) -> list[Surface]:
    """Sammelt Embedding-Oberflaechen aus Vektorindizes, Codewissen und Stichprobe."""
    candidates: dict[tuple[str, str, str], Surface] = {}

    for index in list_vector_indexes(driver):
        key = (index.entity_type, index.token, index.property_name)
        candidates[key] = Surface(*key)

    for key in KNOWN_SURFACES:
        candidates.setdefault(key, Surface(*key))

    with driver.session() as session:
        labels = [row["label"] for row in session.run("CALL db.labels() YIELD label RETURN label")]
        types = [
            row["relationshipType"]
            for row in session.run(
                "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
            )
        ]

    for label in labels:
        for prop, _dim in _sample_list_properties(driver, "node", label, sample, min_dim).items():
            candidates.setdefault(("node", label, prop), Surface("node", label, prop))
    for rel_type in types:
        for prop, _dim in _sample_list_properties(
            driver, "relationship", rel_type, sample, min_dim
        ).items():
            candidates.setdefault(
                ("relationship", rel_type, prop), Surface("relationship", rel_type, prop)
            )

    surfaces = [surface for surface in candidates.values() if surface.token]
    for index, surface in enumerate(surfaces, start=1):
        started = time.monotonic()
        _measure_surface(driver, surface)
        vermerk = "" if surface.numeric else "  [keine Zahlenliste, wird uebersprungen]"
        print(
            f"[{_now()}] entdeckt {index}/{len(surfaces)} {surface.label}: "
            f"{surface.count} Eintraege, dim={surface.dimension}, "
            f"typ={surface.element_type or 'unbekannt'}, "
            f"{time.monotonic() - started:.1f}s{vermerk}",
            flush=True,
        )
    return [surface for surface in surfaces if surface.count > 0 and surface.numeric]


def _measure_surface(driver: Driver, surface: Surface) -> None:
    """Zaehlt belegte Vektoren und liest eine Beispieldimension.

    Die Dimension kommt bewusst aus einem einzigen Record: `size()` auf einem
    Array-Property zwingt Neo4j, den Vektor aus dem dynamischen Store zu lesen.
    Ueber alle Records gerechnet waere das ein Vollscan der gesamten Vektordaten
    fuer eine Zahl, die in jedem Record dieselbe ist. Die Zaehlung prueft nur die
    Existenz des Propertys und fasst den Arrayinhalt nicht an.
    """
    variable = "x"
    prop = _quote(surface.property_name)
    count_query = f"""
        {surface.match_clause(variable)}
        WHERE {variable}.{prop} IS NOT NULL
        RETURN count(*) AS total
    """
    dimension_query = f"""
        {surface.match_clause(variable)}
        WHERE {variable}.{prop} IS NOT NULL
        RETURN size({variable}.{prop}) AS dimension,
               valueType({variable}.{prop}[0]) AS element LIMIT 1
    """
    with driver.session() as session:
        surface.count = int(session.run(count_query).single()["total"] or 0)
        if surface.count == 0:
            surface.dimension = None
            return
        row = session.run(dimension_query).single()
    surface.dimension = int(row["dimension"]) if row and row["dimension"] is not None else None
    surface.element_type = str(row["element"]) if row and row["element"] is not None else ""


# --------------------------------------------------------------- Modellcheck


def _embed(
    texts: Sequence[str],
    *,
    url: str,
    model: str,
    api_key: str | None,
    dimensions: int | None = None,
    timeout: float = 120.0,
) -> list[list[float]]:
    """Ruft den OpenAI-kompatiblen Embeddings-Endpunkt auf."""
    payload: dict[str, Any] = {"input": list(texts), "model": model}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    headers = {"accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout)
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda item: item.get("index", 0))
    return [[float(value) for value in item["embedding"]] for item in data]


def _normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return list(vector)
    return [value / norm for value in vector]


def _truncate(vector: Sequence[float], dimension: int) -> list[float]:
    return _normalize(vector[:dimension])


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _sample_texts(driver: Driver, limit: int) -> list[str]:
    """Zieht Beispieltexte aus dem Graphen fuer den Modellcheck."""
    texts: list[str] = []
    for (kind, token), properties in TEXT_PROPERTIES.items():
        coalesce = ", ".join(f"x.{_quote(name)}" for name in properties)
        variable = "x"
        match = (
            f"MATCH (x:{_quote(token)})"
            if kind == "node"
            else f"MATCH ()-[x:{_quote(token)}]->()"
        )
        query = f"""
            {match}
            WITH coalesce({coalesce}, '') AS text
            WHERE size(text) > 40
            RETURN text LIMIT $limit
        """
        with driver.session() as session:
            texts.extend(row["text"] for row in session.run(query, limit=limit))
    return texts


def verify_model(driver: Driver, args: argparse.Namespace) -> int:
    """Prueft, ob Truncation die native Reduktion des Endpunkts reproduziert."""
    log_path = Path(args.log) if args.log else None
    texts = _sample_texts(driver, args.sample)
    if len(texts) < 8:
        raise SystemExit("Zu wenige Beispieltexte im Graphen gefunden.")
    random.Random(args.seed).shuffle(texts)
    texts = texts[: args.sample]
    _log({"schritt": "verify-model", "texte": len(texts), "ziel_dim": args.dim}, log_path)

    full = _embed(
        texts,
        url=args.embedding_url,
        model=args.embedding_model,
        api_key=args.api_key,
        timeout=args.embedding_timeout,
    )
    source_dim = len(full[0])
    _log({"schritt": "voll", "dimension": source_dim}, log_path)
    if source_dim <= args.dim:
        raise SystemExit(f"Modell liefert {source_dim} Dimensionen, Ziel {args.dim} ist nicht kleiner.")

    truncated = [_truncate(vector, args.dim) for vector in full]

    # Prueft, ob der Endpunkt den dimensions-Parameter ueberhaupt annimmt.
    native: list[list[float]] | None = None
    native_error = ""
    try:
        native = _embed(
            texts,
            url=args.embedding_url,
            model=args.embedding_model,
            api_key=args.api_key,
            dimensions=args.dim,
            timeout=args.embedding_timeout,
        )
        if len(native[0]) != args.dim:
            native_error = f"Endpunkt lieferte {len(native[0])} statt {args.dim} Dimensionen"
            native = None
    except requests.RequestException as error:
        native_error = str(error)[:200]

    if native is not None:
        agreements = [
            _cosine(_normalize(a), b) for a, b in zip(native, truncated)
        ]
        _log(
            {
                "schritt": "nativ_vs_truncation",
                "min_cosinus": round(min(agreements), 6),
                "mittel_cosinus": round(sum(agreements) / len(agreements), 6),
            },
            log_path,
        )
    else:
        _log({"schritt": "nativ_nicht_verfuegbar", "grund": native_error or "unbekannt"}, log_path)

    # Rangtreue: wie stark veraendert die Reduktion die Nachbarschaftsordnung.
    queries = list(range(min(args.rank_queries, len(texts))))
    overlaps: list[float] = []
    shifts: list[float] = []
    for q in queries:
        others = [i for i in range(len(texts)) if i != q]
        full_rank = sorted(others, key=lambda i: -_cosine(full[q], full[i]))
        small_rank = sorted(others, key=lambda i: -_cosine(truncated[q], truncated[i]))
        k = min(args.top_k, len(others))
        overlaps.append(len(set(full_rank[:k]) & set(small_rank[:k])) / k)
        positions = {node: rank for rank, node in enumerate(small_rank)}
        shifts.append(
            sum(abs(positions[node] - rank) for rank, node in enumerate(full_rank[:k])) / k
        )

    result = {
        "schritt": "rangtreue",
        "quell_dim": source_dim,
        "ziel_dim": args.dim,
        "top_k": args.top_k,
        "overlap_mittel": round(sum(overlaps) / len(overlaps), 4),
        "overlap_min": round(min(overlaps), 4),
        "rangverschiebung_mittel": round(sum(shifts) / len(shifts), 3),
    }
    _log(result, log_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


# ------------------------------------------------------------ Transformation


def _drop_vector_indexes(driver: Driver, indexes: Sequence[VectorIndex], log: Path | None) -> None:
    """Vektorindizes muessen vor dem Schreiben weg, sonst kollidiert die Dimension."""
    with driver.session() as session:
        for index in indexes:
            session.run(f"DROP INDEX {_quote(index.name)} IF EXISTS")
            _log({"schritt": "index_drop", "name": index.name}, log)


def _create_vector_indexes(
    driver: Driver, indexes: Sequence[VectorIndex], dimension: int, log: Path | None
) -> None:
    """Legt die zuvor entfernten Indizes mit der neuen Dimension wieder an."""
    with driver.session() as session:
        for index in indexes:
            if index.entity_type == "node":
                target = f"(node:{_quote(index.token)}) ON (node.{_quote(index.property_name)})"
            else:
                target = f"()-[rel:{_quote(index.token)}]-() ON (rel.{_quote(index.property_name)})"
            statement = f"""
                CREATE VECTOR INDEX {_quote(index.name)} IF NOT EXISTS
                FOR {target}
                OPTIONS {{indexConfig: {{
                  `vector.dimensions`: {dimension},
                  `vector.similarity_function`: '{index.similarity}'
                }}}}
            """
            try:
                session.run(statement)
                _log({"schritt": "index_create", "name": index.name, "dim": dimension}, log)
            except Exception as error:
                _log(
                    {"schritt": "index_create_fehler", "name": index.name, "fehler": str(error)[:200]},
                    log,
                )


def _reduce_surface(
    driver: Driver,
    surface: Surface,
    dimension: int,
    pass_size: int,
    batch_size: int,
    log: Path | None,
) -> int:
    """Kuerzt und normiert alle Vektoren einer Oberflaeche serverseitig."""
    variable = "x"
    prop = _quote(surface.property_name)
    query = f"""
        {surface.match_clause(variable)}
        WHERE {variable}.{prop} IS NOT NULL AND size({variable}.{prop}) > $dim
        WITH {variable} LIMIT $pass_size
        CALL ({variable}) {{
            WITH {variable}, {variable}.{prop}[0..$dim] AS v
            WITH {variable}, v, sqrt(reduce(s = 0.0, value IN v | s + value * value)) AS norm
            SET {variable}.{prop} = CASE WHEN norm = 0.0 THEN v ELSE [value IN v | value / norm] END
        }} IN TRANSACTIONS OF $batch_size ROWS
    """
    done = 0
    started = time.monotonic()
    while True:
        with driver.session() as session:
            summary = session.run(
                query, dim=dimension, pass_size=pass_size, batch_size=batch_size
            ).consume()
        changed = summary.counters.properties_set
        if changed == 0:
            break
        done += changed
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = max(surface.count - done, 0)
        _log(
            {
                "schritt": "reduce",
                "oberflaeche": surface.label,
                "fertig": done,
                "gesamt": surface.count,
                "vektoren_pro_s": round(rate, 1),
                "rest_minuten": round(remaining / rate / 60, 1) if rate > 0 else None,
            },
            log,
        )
    return done


def reduce(driver: Driver, args: argparse.Namespace) -> int:
    """Fuehrt die vollstaendige Reduktion inklusive Indexpflege aus."""
    log_path = Path(args.log) if args.log else None
    surfaces = discover_surfaces(driver, args.sample, args.min_dim)
    if not surfaces:
        raise SystemExit("Keine Embedding-Oberflaechen gefunden.")

    pending = [s for s in surfaces if (s.dimension or 0) > args.dim and s.numeric]

    # Erlaubt, fertige Oberflaechen zu ueberspringen; der Wiederaufnahmefilter
    # muesste sonst jeden bereits gekuerzten Vektor lesen, nur um ihn zu verwerfen.
    if args.only:
        gewuenscht = {name.strip() for name in args.only.split(",") if name.strip()}
        pending = [s for s in pending if f"{s.token}.{s.property_name}" in gewuenscht]
    if args.skip_surface:
        ausgenommen = {name.strip() for name in args.skip_surface.split(",") if name.strip()}
        pending = [s for s in pending if f"{s.token}.{s.property_name}" not in ausgenommen]
    _log(
        {
            "schritt": "start",
            "ziel_dim": args.dim,
            "oberflaechen": len(surfaces),
            "zu_reduzieren": len(pending),
            "vektoren": sum(s.count for s in pending),
        },
        log_path,
    )
    for surface in surfaces:
        _log(
            {
                "schritt": "oberflaeche",
                "name": surface.label,
                "anzahl": surface.count,
                "dimension": surface.dimension,
            },
            log_path,
        )

    if not pending:
        _log({"schritt": "nichts_zu_tun"}, log_path)
        return 0

    indexes = list_vector_indexes(driver)
    if not indexes:
        # Ein abgebrochener Vorlauf hat die Indizes bereits gedroppt; ohne Rueckfall
        # endete der Graph ohne Vektorindizes. Namen aus DbConnection und lightRag/storage.
        indexes = list(FALLBACK_VECTOR_INDEXES)
        _log({"schritt": "indizes_fehlen", "rueckfall": [i.name for i in indexes]}, log_path)
    _drop_vector_indexes(driver, indexes, log_path)

    total = 0
    for surface in pending:
        total += _reduce_surface(
            driver, surface, args.dim, args.pass_size, args.batch_size, log_path
        )

    if not args.skip_index:
        _create_vector_indexes(driver, indexes, args.dim, log_path)

    _log({"schritt": "fertig", "geschriebene_vektoren": total}, log_path)
    return 0


# ------------------------------------------------------------------ Pruefung


def _surfaces_from_names(driver: Driver, namen: Iterable[str]) -> list[Surface]:
    """Baut Oberflaechen direkt aus Namen, ohne den Entdeckungslauf.

    Die Entdeckung tastet jedes Label und jeden Kantentyp ab; bei einem Graphen
    mit 50 Ontologieklassen ist das teuer, wenn ohnehin nur die vier echten
    Vektoroberflaechen interessieren.
    """
    with driver.session() as session:
        kantentypen = {
            row["relationshipType"]
            for row in session.run(
                "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
            )
        }

    bekannt = {(token, prop): kind for kind, token, prop in KNOWN_SURFACES}
    surfaces: list[Surface] = []
    for name in namen:
        token, _, prop = name.partition(".")
        if not token or not prop:
            raise SystemExit(f"Oberflaechenname erwartet als 'Label.property', bekam '{name}'")
        kind = bekannt.get((token, prop)) or ("relationship" if token in kantentypen else "node")
        surface = Surface(kind, token, prop)
        _measure_surface(driver, surface)
        surfaces.append(surface)
    return surfaces


def rebuild_index(driver: Driver, args: argparse.Namespace) -> int:
    """Legt fehlende Vektorindizes auf der Zieldimension an.

    Eigener Modus, weil `reduce` bei leerer Arbeitsliste vorher zurueckkehrt und
    weil ein Drop-and-Create bestehender, korrekter Indizes Stunden HNSW-Aufbau
    kosten wuerde - hier faellt nur, was die falsche Dimension hat.
    """
    log_path = Path(args.log) if args.log else None
    vorhanden = {index.name: index for index in list_vector_indexes(driver)}

    fehlend: list[VectorIndex] = []
    for kandidat in FALLBACK_VECTOR_INDEXES:
        aktuell = vorhanden.get(kandidat.name)
        if aktuell is None:
            fehlend.append(kandidat)
            _log({"schritt": "index_fehlt", "name": kandidat.name}, log_path)
        elif aktuell.dimensions != args.dim:
            _log(
                {"schritt": "index_falsche_dim", "name": kandidat.name, "ist": aktuell.dimensions},
                log_path,
            )
            _drop_vector_indexes(driver, [aktuell], log_path)
            fehlend.append(kandidat)
        else:
            _log({"schritt": "index_ok", "name": kandidat.name, "dim": aktuell.dimensions}, log_path)

    if fehlend:
        _create_vector_indexes(driver, fehlend, args.dim, log_path)

    # CREATE VECTOR INDEX kehrt sofort zurueck, die Befuellung laeuft im Hintergrund.
    with driver.session() as session:
        rows = [
            {
                "name": row["name"],
                "state": row["state"],
                "prozent": row["populationPercent"],
            }
            for row in session.run(
                "SHOW INDEXES YIELD name, type, state, populationPercent "
                "WHERE type = 'VECTOR' RETURN name, state, populationPercent"
            )
        ]
    print(json.dumps({"ziel_dim": args.dim, "indizes": rows}, indent=2, ensure_ascii=False))
    return 0


def verify_db(driver: Driver, args: argparse.Namespace) -> int:
    """Zaehlt nach, ob jede Oberflaeche vollstaendig auf der Zieldimension liegt."""
    log_path = Path(args.log) if args.log else None
    if args.only:
        surfaces = _surfaces_from_names(
            driver, [name.strip() for name in args.only.split(",") if name.strip()]
        )
    else:
        surfaces = discover_surfaces(driver, args.sample, args.min_dim)
    report: list[dict[str, Any]] = []
    ok = True
    for surface in surfaces:
        variable = "x"
        prop = _quote(surface.property_name)
        query = f"""
            {surface.match_clause(variable)}
            WHERE {variable}.{prop} IS NOT NULL
            WITH size({variable}.{prop}) AS dimension
            RETURN dimension, count(*) AS anzahl ORDER BY anzahl DESC
        """
        with driver.session() as session:
            rows = [{"dimension": row["dimension"], "anzahl": row["anzahl"]} for row in session.run(query)]
        abweichend = sum(row["anzahl"] for row in rows if row["dimension"] != args.dim)
        ok = ok and abweichend == 0
        report.append({"oberflaeche": surface.label, "verteilung": rows, "abweichend": abweichend})

    indexes = [asdict(index) for index in list_vector_indexes(driver)]
    result = {"ziel_dim": args.dim, "vollstaendig": ok, "oberflaechen": report, "indizes": indexes}
    _log({"schritt": "verify-db", "vollstaendig": ok}, log_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if ok else 1


def discover(driver: Driver, args: argparse.Namespace) -> int:
    """Listet Oberflaechen, Vektorzahlen und den Speicherertrag der Reduktion."""
    surfaces = discover_surfaces(driver, args.sample, args.min_dim)
    rows = []
    bytes_now = 0
    bytes_after = 0
    for surface in surfaces:
        dimension = surface.dimension or 0
        current = surface.count * dimension * 8
        after = surface.count * min(dimension, args.dim) * 8
        bytes_now += current
        bytes_after += after
        rows.append(
            {
                "oberflaeche": surface.label,
                "anzahl": surface.count,
                "dimension": dimension,
                "elementtyp": surface.element_type,
                "gb_jetzt": round(current / 1024**3, 2),
                "gb_nachher": round(after / 1024**3, 2),
            }
        )
    result = {
        "ziel_dim": args.dim,
        "oberflaechen": rows,
        "gb_jetzt": round(bytes_now / 1024**3, 2),
        "gb_nachher": round(bytes_after / 1024**3, 2),
        "gb_ersparnis": round((bytes_now - bytes_after) / 1024**3, 2),
        "indizes": [asdict(index) for index in list_vector_indexes(driver)],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "mode", choices=["discover", "verify-model", "reduce", "rebuild-index", "verify-db"]
    )
    parser.add_argument("--dim", type=int, default=512, help="Zieldimension (MRL: 32..2560)")
    parser.add_argument("--uri", default=os.getenv("REDUCE_BOLT_URI", DEFAULT_BOLT_URI))
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD", DEFAULT_PASSWORD))
    parser.add_argument("--allow-source", action="store_true", help="Schreibschutz gegen Port 7690 aufheben")
    parser.add_argument("--pass-size", type=int, default=20000, help="Zeilen je Durchlauf")
    parser.add_argument("--batch-size", type=int, default=500, help="Zeilen je Teiltransaktion")
    parser.add_argument("--sample", type=int, default=200, help="Stichprobe fuer Entdeckung und Modellcheck")
    parser.add_argument("--min-dim", type=int, default=32, help="Ab welcher Listenlaenge als Embedding gilt")
    parser.add_argument("--top-k", type=int, default=10, help="k fuer die Rangtreue in verify-model")
    parser.add_argument("--rank-queries", type=int, default=50, help="Anzahl Anfragen fuer die Rangtreue")
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--skip-index", action="store_true", help="Vektorindizes nicht neu anlegen")
    parser.add_argument("--only", default="", help="Nur diese Oberflaechen, z. B. 'Chunk.embedding'")
    parser.add_argument("--skip-surface", default="", help="Diese Oberflaechen auslassen, kommagetrennt")
    parser.add_argument("--log", default="", help="JSONL-Datei fuer den Fortschritt")
    parser.add_argument("--embedding-url", default=os.getenv("EMBEDDING_API_URL", DEFAULT_EMBEDDING_URL))
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--embedding-timeout", type=float, default=120.0)
    parser.add_argument("--api-key", default=os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY", "")))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode in {"reduce", "rebuild-index"}:
        _guard_target(args.uri, args.allow_source)
    driver = _connect(args)
    try:
        if args.mode == "discover":
            return discover(driver, args)
        if args.mode == "verify-model":
            return verify_model(driver, args)
        if args.mode == "reduce":
            return reduce(driver, args)
        if args.mode == "rebuild-index":
            return rebuild_index(driver, args)
        return verify_db(driver, args)
    finally:
        driver.close()


if __name__ == "__main__":
    sys.exit(main())
