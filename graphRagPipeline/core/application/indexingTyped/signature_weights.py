from __future__ import annotations

"""Signaturbasierte Kantengewichte fuer den PPR-Walk.

Die Idee in einem Satz: CatRAG (Findings ACL 2026) zeigt auf derselben
Systemfamilie und demselben Datensatz, dass *anfrageabhaengige Kantengewichte*
der groesste Hebel im HippoRAG-2-Walk sind - bewertet dort aber jede Kante mit
einem zusaetzlichen LLM-Aufruf. Eine Ontologie liefert dasselbe Signal aus der
Signatur `(Kopfklasse, Praedikat, Zielklasse)`, ohne Aufruf zur Laufzeit.

Drei Entwurfsentscheidungen, die begruendet werden muessen:

1. **Gelesen wird an der typisierten Kante, nicht an der Relation.**
   `make_relation_id` hasht das *sortierte* Entitaetspaar, und
   `_canonical_relation_candidate` dreht die Endpunkte auf `source <= target`,
   bevor die LightRAG-Relation geschrieben wird. Quelle und Ziel einer
   Relation tragen also nicht die extrahierte Richtung. Die typisierte Ebene
   (`(s)-[:PRAEDIKAT]->(t)`) tut es - deshalb kommen die Signaturen von dort.
2. **Ein Faktor je gerichteter Kante.** Die CSR-Matrix enthaelt zu jeder
   ungerichteten Kante beide Eintraege. Ein Uebergang `a -> b` kann damit
   anders gewichtet werden als `b -> a`, obwohl der Graph ungerichtet ist. Das
   ist der einzige Punkt, an dem die Richtung ueberhaupt in den Walk kommt.
3. **Weich, nie hart.** Unbekannte Typen behalten das native Gewicht,
   widerspruechliche werden abgewertet und nicht entfernt. Der Graph ist
   LLM-extrahiert und lueckenhaft; ein harter Filter darauf ist genau der
   Eingriff, der in diesem Projekt bereits negativ gemessen wurde.

Der Modus `permuted` ist die Kontrollzelle: eine deterministische Bijektion
ueber die Klassenschluessel laesst dieselbe Maschinerie mit bedeutungslosen
Klassen laufen. Sie trennt "das Schema traegt Signal" von "eine zusaetzliche
Scoring-Dimension traegt Signal".
"""

import hashlib
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

from Indexing_onthologie.ontology import HardcodedOntology
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY

from .answer_type import primary_types
from .graph_reader import TypedGraphEdge
from .models import AnswerTypeHint


SignatureWeightMode = Literal["off", "signature", "permuted"]
SIGNATURE_WEIGHT_MODES: tuple[str, ...] = ("off", "signature", "permuted")

# (Kopfklasse, Praedikat, Zielklasse) in Richtung des Walkschritts.
Signature = tuple[str, str, str]


class SignatureWeightSettings(BaseModel):
    """Alles, was den Faktor bestimmt - und damit auch den Cacheschluessel."""

    mode: SignatureWeightMode = "signature"
    # Die Zielentitaet eines Fakts ist der haeufigere Ort der Antwort, deshalb
    # traegt der Zieltreffer mehr als der Kopftreffer.
    answer_tail_boost: float = Field(default=0.6, ge=0.0, le=10.0)
    answer_head_boost: float = Field(default=0.2, ge=0.0, le=10.0)
    # Nur wenn *beide* Enden typisiert sind und keines passt. Ein unbekannter
    # Typ ist kein Widerspruch, sondern fehlende Information.
    mismatch_penalty: float = Field(default=0.3, ge=0.0, le=1.0)
    # Vergleichsfragen verbinden gleichartige Entitaeten; das ist eine
    # Typaussage und braucht keinen Antworttyp.
    comparison_same_class_boost: float = Field(default=0.3, ge=0.0, le=10.0)
    min_multiplier: float = Field(default=0.5, gt=0.0, le=1.0)
    max_multiplier: float = Field(default=3.0, ge=1.0, le=20.0)
    permutation_seed: int = Field(default=20260904, ge=0)
    # Nur diagnostisch: wie viele Kantengruppen im Bericht auftauchen.
    max_reported_groups: int = Field(default=10, ge=0, le=200)

    def cache_key(self) -> str:
        """Die Parameter gehen in den Matrixcache ein, sonst liefert eine
        zweite Zelle die Matrix der ersten zurueck."""
        parts = (
            self.mode,
            f"{self.answer_tail_boost:g}",
            f"{self.answer_head_boost:g}",
            f"{self.mismatch_penalty:g}",
            f"{self.comparison_same_class_boost:g}",
            f"{self.min_multiplier:g}",
            f"{self.max_multiplier:g}",
            str(self.permutation_seed),
        )
        return ":".join(parts)

    def slug(self) -> str:
        """Kurzform fuer Konfigurations- und Dateinamen."""
        if self.mode == "off":
            return "sigoff"
        head = "sigperm" if self.mode == "permuted" else "sig"
        return (
            f"{head}"
            f"t{_slug_number(self.answer_tail_boost)}"
            f"h{_slug_number(self.answer_head_boost)}"
            f"m{_slug_number(self.mismatch_penalty)}"
            f"c{_slug_number(self.comparison_same_class_boost)}"
        )


@dataclass(frozen=True)
class WeightProfile:
    """Die Anfrageklasse, fuer die eine Matrix gilt - nicht die Anfrage."""

    question_type: str
    answer_type: str | None

    def key(self) -> str:
        return f"{self.question_type}/{self.answer_type or '-'}"


class SignatureWeightDiagnostics(BaseModel):
    """Was der Lauf getan hat, in der Antwort, damit ein Sweep es auswerten
    kann, ohne den Core zu instrumentieren."""

    mode: SignatureWeightMode = "signature"
    applied: bool = False
    fallback_reason: str | None = None
    question_type: str = ""
    answer_type: str | None = None
    answer_type_status: str = "abstained"
    settings: SignatureWeightSettings = Field(
        default_factory=SignatureWeightSettings
    )
    typed_edge_entries: int = Field(default=0, ge=0)
    graph_edge_entries: int = Field(default=0, ge=0)
    signature_groups: int = Field(default=0, ge=0)
    boosted_entries: int = Field(default=0, ge=0)
    penalized_entries: int = Field(default=0, ge=0)
    neutral_entries: int = Field(default=0, ge=0)
    max_multiplier_applied: float = Field(default=1.0, ge=0.0)
    min_multiplier_applied: float = Field(default=1.0, ge=0.0)
    matrix_cache_key: str = ""
    build_latency_ms: float = Field(default=0.0, ge=0.0)
    top_groups: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class EdgeGroupIndex:
    """Zuordnung `CSR-Eintrag -> Signaturgruppe`, einmal je Graph gebaut.

    Der Sinn der Gruppierung: verschiedene Kantenpaare teilen sich sehr oft
    dieselbe Signaturmenge. Damit kostet eine neue Anfrageklasse nur noch eine
    Tabelle ueber die Gruppen statt eine Schleife ueber alle Kanteneintraege -
    und genau deshalb bleibt das Verfahren cachebar.
    """

    group_of_entry: np.ndarray
    group_signatures: tuple[tuple[Signature, ...], ...]

    @property
    def typed_entries(self) -> int:
        return int(np.count_nonzero(self.group_of_entry >= 0))


def build_pair_signatures(
    typed_adjacency: Mapping[str, Sequence[TypedGraphEdge]],
    entity_types: Mapping[str, Sequence[str]],
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> dict[tuple[str, str], tuple[Signature, ...]]:
    """`(Quelle, Ziel) -> Signaturen`, in der Richtung des typisierten Fakts.

    Beide Richtungen werden getrennt gefuehrt. Ein Paar ohne typisierte Kante
    taucht nicht auf und behaelt damit spaeter den Faktor 1,0.
    """
    entity_ids = set()
    for source, edges in typed_adjacency.items():
        entity_ids.add(source)
        for edge in edges:
            entity_ids.add(edge.target_entity_id)
    classes = primary_types(entity_ids, dict(entity_types), ontology)

    collected: dict[tuple[str, str], list[Signature]] = {}
    for edges in typed_adjacency.values():
        for edge in edges:
            head = classes.get(edge.source_entity_id, "")
            tail = classes.get(edge.target_entity_id, "")
            if not head and not tail:
                # Ohne jede Klasseninformation traegt die Kante nichts, was das
                # native Gewicht nicht schon sagt.
                continue
            signature: Signature = (head, edge.predicate, tail)
            key = (edge.source_entity_id, edge.target_entity_id)
            bucket = collected.setdefault(key, [])
            if signature not in bucket:
                bucket.append(signature)
    return {
        key: tuple(sorted(values)) for key, values in collected.items()
    }


def build_group_index(
    nodelist: Sequence[str],
    rows: np.ndarray,
    cols: np.ndarray,
    pair_signatures: Mapping[tuple[str, str], tuple[Signature, ...]],
) -> EdgeGroupIndex:
    """Die eine teure Schleife - einmal je Graph, nicht je Anfrage."""
    group_of_entry = np.full(rows.shape[0], -1, dtype=np.int32)
    if not pair_signatures:
        return EdgeGroupIndex(group_of_entry, ())
    index_by_signatures: dict[tuple[Signature, ...], int] = {}
    groups: list[tuple[Signature, ...]] = []
    nodes = list(nodelist)
    for position in range(rows.shape[0]):
        source = nodes[int(rows[position])]
        target = nodes[int(cols[position])]
        signatures = pair_signatures.get((source, target))
        if signatures is None:
            continue
        group = index_by_signatures.get(signatures)
        if group is None:
            group = len(groups)
            index_by_signatures[signatures] = group
            groups.append(signatures)
        group_of_entry[position] = group
    return EdgeGroupIndex(group_of_entry, tuple(groups))


def multiplier_table(
    group_signatures: Sequence[tuple[Signature, ...]],
    profile: WeightProfile,
    settings: SignatureWeightSettings,
    ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY,
) -> np.ndarray:
    """Ein Faktor je Signaturgruppe. Aggregiert wird ueber das Maximum.

    Maximum, nicht Summe oder Mittel: eine Kante zwischen zwei Entitaeten kann
    mehrere Fakten tragen, und es genuegt, dass *einer* davon zur Frage passt.
    Dieselbe Fusionsregel benutzt `_match_triples` fuer die beiden Fact-Queries.
    """
    if not group_signatures:
        return np.ones(0, dtype=float)
    permutation = (
        _permuted_classes(ontology, settings.permutation_seed)
        if settings.mode == "permuted"
        else None
    )
    table = np.ones(len(group_signatures), dtype=float)
    for index, signatures in enumerate(group_signatures):
        values = [
            _signature_multiplier(
                signature, profile, settings, ontology, permutation
            )
            for signature in signatures
        ]
        boosting = [value for value in values if value > 1.0]
        # Ein passender Fakt genuegt; abgewertet wird nur, wenn *kein* Fakt
        # der Kante zur Frage passt.
        aggregated = max(boosting) if boosting else min(values, default=1.0)
        table[index] = float(
            min(max(aggregated, settings.min_multiplier), settings.max_multiplier)
        )
    return table


def _signature_multiplier(
    signature: Signature,
    profile: WeightProfile,
    settings: SignatureWeightSettings,
    ontology: HardcodedOntology,
    permutation: Mapping[str, str] | None,
) -> float:
    head, _predicate, tail = signature
    if permutation is not None:
        head = permutation.get(head, head)
        tail = permutation.get(tail, tail)
    delta = 0.0
    target = profile.answer_type
    if target:
        if tail and ontology.is_a(tail, target):
            delta += settings.answer_tail_boost
        elif head and ontology.is_a(head, target):
            delta += settings.answer_head_boost
        elif head and tail:
            delta -= settings.mismatch_penalty
    if profile.question_type == "comparison" and head and tail and head == tail:
        delta += settings.comparison_same_class_boost
    return 1.0 + delta


def _permuted_classes(
    ontology: HardcodedOntology, seed: int
) -> dict[str, str]:
    """Deterministische Bijektion ueber die Klassenschluessel.

    Sie erhaelt die Verteilung der Faktoren und zerstoert ihre Bedeutung -
    genau das, was eine Kontrollzelle leisten muss. Deterministisch, damit die
    Zelle reproduzierbar ist, und ohne `random`, damit sie nicht vom
    Prozesszustand abhaengt.
    """
    keys = sorted(ontology.classes)
    if len(keys) < 2:
        return {}
    ordered = sorted(
        keys,
        key=lambda key: hashlib.sha256(
            f"{seed}:{key}".encode("utf-8")
        ).hexdigest(),
    )
    mapping = dict(zip(keys, ordered))
    # Ein Fixpunkt waere kein Fehler, aber eine Bijektion ohne jeden Fixpunkt
    # ist die schaerfere Kontrolle.
    fixed = [key for key in keys if mapping[key] == key]
    for key in fixed:
        partner = next(
            (other for other in keys if mapping[other] != other), None
        )
        if partner is None:
            break
        mapping[key], mapping[partner] = mapping[partner], mapping[key]
    return mapping


def describe_groups(
    index: EdgeGroupIndex,
    table: np.ndarray,
    limit: int,
) -> list[str]:
    """Die staerksten Gruppen als lesbare Zeilen fuer die Diagnostik."""
    if limit <= 0 or table.size == 0:
        return []
    counts = np.bincount(
        index.group_of_entry[index.group_of_entry >= 0],
        minlength=table.size,
    )
    order = np.argsort(-(np.abs(table - 1.0) * np.log1p(counts)))
    lines: list[str] = []
    for group in order[:limit]:
        if abs(float(table[group]) - 1.0) < 1e-9:
            continue
        signatures = index.group_signatures[int(group)]
        rendered = ", ".join(
            f"{head or '?'}-{predicate}->{tail or '?'}"
            for head, predicate, tail in signatures[:3]
        )
        lines.append(
            f"x{table[int(group)]:.2f} ({int(counts[int(group)])} Kanten): {rendered}"
        )
    return lines


def profile_from(
    question_type: str,
    hint: AnswerTypeHint,
) -> WeightProfile:
    target = hint.target_type if hint.status == "predicted" else None
    return WeightProfile(
        question_type=(question_type or "unclear").strip().casefold(),
        answer_type=target,
    )


def _slug_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p").replace("-", "m")


def entries_summary(multipliers: np.ndarray) -> tuple[int, int, int, float, float]:
    if multipliers.size == 0:
        return 0, 0, 0, 1.0, 1.0
    boosted = int(np.count_nonzero(multipliers > 1.0 + 1e-9))
    penalized = int(np.count_nonzero(multipliers < 1.0 - 1e-9))
    neutral = int(multipliers.size - boosted - penalized)
    return (
        boosted,
        penalized,
        neutral,
        float(multipliers.max()),
        float(multipliers.min()),
    )


def resolve_multipliers(
    index: EdgeGroupIndex,
    table: np.ndarray,
) -> np.ndarray:
    """Gruppentabelle auf die Kanteneintraege ausrollen - reines numpy."""
    if table.size == 0:
        return np.ones(index.group_of_entry.shape[0], dtype=float)
    lookup = np.concatenate((table, np.ones(1, dtype=float)))
    positions = np.where(
        index.group_of_entry >= 0, index.group_of_entry, table.size
    )
    return lookup[positions]
