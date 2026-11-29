"""Ontologiefilter für die Expansion: was gar nicht erst gelesen werden muss.

Zwei Kanäle, einzeln abschaltbar und an verschiedenen Stellen wirksam.

Der **Knotenfilter** setzt ein Labelprädikat ins Topologie-Match. Ein Kandidat
fällt weg, bevor `dst.embedding` dereferenziert wird — das trifft die
4.167.905 geladenen Zielembeddings, von denen 64 % ohnehin verworfen werden.
Gemessen tragen für Zielklassen der Tiefe >=3 im Median 1,77 % der 388.669
Entitäten die Klasse.

Der **Kantenfilter** ersetzt `-[r:RELATED]-` durch die typisierten Prädikate,
deren Signatur die Zielklasse zulässt. Gemessen: 564.455 typisierte Kanten
gegen 675.351 `RELATED`, und für Tiefe >=3 lassen im Median 39,0 % der
typisierten Kanten die Zielklasse zu.

Wichtig für die Auswertung: Der Kantenfilter verlässt die native Kantenmenge.
Die 16,4 % Paare ohne typisiertes Gegenstück — vom Extraktor als `related_to`
klassifiziert und deshalb ohne eigene Kante — sind dann nicht erreichbar. Das
ist eine benannte Ablation, kein kostenloser Gewinn.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from Indexing_onthologie.ontology import HardcodedOntology


# Diese sechs haben Range `entity` und landen überall; sie schränken nichts ein,
# müssen aber mitgeführt werden, weil sie zur Zielklasse führen können.
OFFENE_PRAEDIKATE = ("part_of", "same_as", "uses", "preceded_by", "causes")


@dataclass(frozen=True)
class FastSettings:
    """Schalter der beiden Kanäle."""

    node_filter: bool = False
    edge_filter: bool = False
    min_class_depth: int = 3

    @property
    def aktiv(self) -> bool:
        return self.node_filter or self.edge_filter

    def validate(self) -> None:
        if self.min_class_depth < 0:
            raise ValueError("min_class_depth must not be negative")


@dataclass(frozen=True)
class OntologyFilter:
    """Die je Anfrage berechneten Mengen, fertig für die Query."""

    admitted_labels: tuple[str, ...] = ()
    depth_peer_labels: tuple[str, ...] = ()
    relation_types: tuple[str, ...] = ()
    node_filter: bool = False
    edge_filter: bool = False

    @property
    def aktiv(self) -> bool:
        return (self.node_filter and bool(self.admitted_labels)) or (
            self.edge_filter and bool(self.relation_types)
        )


@dataclass(frozen=True)
class FastDiagnostics:
    """Trennt `kein Effekt` von `gar nicht gelaufen`."""

    node_filter: bool = False
    edge_filter: bool = False
    applied: bool = False
    fallback_reason: str | None = None
    target_type: str | None = None
    class_depth: int = 0
    admitted_labels: int = 0
    relation_types: int = 0
    typed_relation_types: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "node_filter": self.node_filter,
            "edge_filter": self.edge_filter,
            "applied": self.applied,
            "fallback_reason": self.fallback_reason,
            "target_type": self.target_type,
            "class_depth": self.class_depth,
            "admitted_labels": self.admitted_labels,
            "relation_types": self.relation_types,
            "typed_relation_types": self.typed_relation_types,
        }


_AKTIVER_FILTER: ContextVar[OntologyFilter | None] = ContextVar(
    "qasa_ontology_fast_filter", default=None
)


def aktiver_filter() -> OntologyFilter | None:
    return _AKTIVER_FILTER.get()


def setze_filter(filter_: OntologyFilter | None):
    """Gibt das Token zurück; der Aufrufer setzt im finally zurück."""
    return _AKTIVER_FILTER.set(filter_)


def loese_filter(token) -> None:
    _AKTIVER_FILTER.reset(token)


def _nachfahren(ontology: HardcodedOntology) -> dict[str, set[str]]:
    ergebnis: dict[str, set[str]] = {k: set() for k in ontology.classes}
    for klasse in ontology.classes:
        for vorfahre in ontology.lineage(klasse):
            ergebnis[vorfahre].add(klasse)
    return ergebnis


def _label_fuer(klasse: str, label_map: Mapping[str, str]) -> str | None:
    return label_map.get(klasse)


def baue_filter(
    *,
    ontology: HardcodedOntology,
    label_map: Mapping[str, str],
    relation_type_map: Mapping[str, str],
    target_type: str | None,
    settings: FastSettings,
) -> tuple[OntologyFilter | None, FastDiagnostics]:
    """Berechnet zulässige Labels und Kantentypen für eine Antwortklasse.

    `label_map` bildet Klassenschlüssel auf das tatsächlich im Graphen vergebene
    Neo4j-Label ab, `relation_type_map` analog auf den Kantentyp. Beide kommen
    aus einer Abfrage von `db.labels()` beziehungsweise `db.relationshipTypes()`
    und werden gecacht - geraten wird nichts.
    """
    settings.validate()
    basis = FastDiagnostics(
        node_filter=settings.node_filter,
        edge_filter=settings.edge_filter,
        typed_relation_types=len(relation_type_map),
    )

    if not settings.aktiv:
        return None, replace(basis, fallback_reason="filters_off")
    if not target_type:
        return None, replace(basis, fallback_reason="no_answer_class_predicted")

    resolved = ontology.resolve_class(target_type, use_fallback=False)
    if not resolved:
        return None, replace(
            basis, fallback_reason="answer_class_not_in_ontology", target_type=target_type
        )

    tiefe = len(ontology.lineage(resolved))
    if tiefe < settings.min_class_depth:
        return None, replace(
            basis,
            fallback_reason="answer_class_too_generic",
            target_type=resolved,
            class_depth=tiefe,
        )

    nachfahren = _nachfahren(ontology)

    # Zugelassen ist die Zielklasse samt allem, was darunter liegt.
    zugelassen = {
        label
        for klasse in nachfahren.get(resolved, {resolved})
        if (label := _label_fuer(klasse, label_map))
    }

    # Gleiche Tiefe wie die Zielklasse: wer keins davon trägt, ist auf dieser
    # Ebene nicht typisiert und passiert, statt an einer Abdeckungsluecke zu
    # scheitern.
    gleichtief = {
        label
        for klasse in ontology.classes
        if len(ontology.lineage(klasse)) == tiefe
        and (label := _label_fuer(klasse, label_map))
    }

    # Kantentypen, deren Domain oder Range die Zielklasse zulaesst. Beide
    # Richtungen, weil der Walk ungerichtet laeuft - eine Ueberannaeherung, die
    # nie eine Kante ausschliesst, die zur Zielklasse fuehren koennte.
    kantentypen = set()
    for schluessel, relation in ontology.relations.items():
        typ = relation_type_map.get(schluessel)
        if typ is None:
            continue
        endpunkte = set(relation.domain) | set(relation.range)
        if any(resolved in nachfahren.get(term, {term}) for term in endpunkte):
            kantentypen.add(typ)
        elif schluessel in OFFENE_PRAEDIKATE:
            kantentypen.add(typ)

    filter_ = OntologyFilter(
        admitted_labels=tuple(sorted(zugelassen)),
        depth_peer_labels=tuple(sorted(gleichtief)),
        relation_types=tuple(sorted(kantentypen)),
        node_filter=settings.node_filter,
        edge_filter=settings.edge_filter,
    )
    diagnose = replace(
        basis,
        applied=filter_.aktiv,
        fallback_reason=None if filter_.aktiv else "empty_filter",
        target_type=resolved,
        class_depth=tiefe,
        admitted_labels=len(filter_.admitted_labels),
        relation_types=len(filter_.relation_types),
    )
    return (filter_ if filter_.aktiv else None), diagnose


def _quote(identifier: str) -> str:
    return "`" + identifier.replace("`", "``") + "`"


def baue_topologie_query(filter_: OntologyFilter) -> tuple[str, dict[str, object]]:
    """Setzt Kanten- und Knotenfilter in die Topologie-Query.

    Die Kantentypen gehen als Bezeichner in den String, nicht als Parameter:
    `type(r) IN $liste` kann Neo4j nicht in das Pattern ziehen und würde alle
    Kanten scannen. Die Namen stammen aus `db.relationshipTypes()`, sind also
    kein Nutzereingabe-Pfad; gequotet wird trotzdem.
    """
    if filter_.edge_filter and filter_.relation_types:
        muster = "|".join(_quote(typ) for typ in filter_.relation_types)
    else:
        muster = "`RELATED`"

    bedingungen = []
    parameter: dict[str, object] = {}
    if filter_.node_filter and filter_.admitted_labels:
        bedingungen.append(
            "(any(label IN labels(dst) WHERE label IN $admitted_labels)"
            " OR NOT any(label IN labels(dst) WHERE label IN $depth_peer_labels))"
        )
        parameter["admitted_labels"] = list(filter_.admitted_labels)
        parameter["depth_peer_labels"] = list(filter_.depth_peer_labels)

    where = ("\n    WHERE " + " AND ".join(bedingungen)) if bedingungen else ""
    query = f"""UNWIND $frontier AS item
    MATCH (src:Entity)
    WHERE src.lightRagId=item.id OR elementId(src)=item.id
    MATCH (src)-[r:{muster}]-(dst:Entity){where}
    RETURN item.position AS source_position, item.id AS source_id,
           elementId(dst) AS target_element_id,
           elementId(r) AS relation_element_id"""
    return query, parameter
