"""Export einer gelernten Ontologie als `HardcodedOntology` fuer den Core.

Der Core erwartet in `Indexing_onthologie/ontology.py` Klassen mit
`key/label/description/parent/aliases` und Relationen mit
`key/label/description/domain/range`. Genau das erzeugt dieser Export -- als
Python-Modul, nicht als Turtle, weil der Core keine RDF-Bibliothek kennt und
kein Laufzeitparser eingefuehrt werden soll.

Zwei Dinge muss der Export ergaenzen, weil der Core sie voraussetzt: eine
Wurzelklasse `entity` als `class_fallback` und eine Relation `related_to` als
`relation_fallback`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Sequence

from .models import ModuleOntology
from .profiles import Profile

ROOT_CLASS = "entity"
FALLBACK_RELATION = "related_to"

_NON_WORD = re.compile(r"[^\w]+")
_UMLAUTS = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}


def core_key(value: str) -> str:
    """Bezeichner in der Normalform des Cores: kleingeschrieben, Unterstriche."""
    lowered = (value or "").strip().casefold()
    for source, target in _UMLAUTS.items():
        lowered = lowered.replace(source, target)
    return _NON_WORD.sub("_", lowered).strip("_")


def build_terms(
    ontology: ModuleOntology, profile: Profile
) -> tuple[list[tuple], list[tuple]]:
    """Klassen- und Relationstupel in Core-Form, bereits validiert und entdoppelt."""
    parent_of = {edge.child: edge.parent for edge in ontology.taxonomy}

    keys: dict[str, str] = {}
    used: set[str] = {ROOT_CLASS}
    for item in profile.upper_classes:
        keys[item.id] = _unique(core_key(item.id), used)
    for item in ontology.classes:
        keys[item.id] = _unique(core_key(item.label) or core_key(item.id), used)

    classes: list[tuple] = [
        (ROOT_CLASS, "Entity", "Wurzelklasse; vom Core als Rueckfall verlangt", None, ())
    ]
    for item in profile.upper_classes:
        classes.append((keys[item.id], item.label, item.description, ROOT_CLASS, ()))
    for item in ontology.classes:
        parent = parent_of.get(item.id)
        classes.append(
            (
                keys[item.id],
                item.label,
                item.definition or f"Aus dem Korpus gelernt ({item.support} Belege)",
                keys.get(parent, ROOT_CLASS),
                tuple(item.aliases),
            )
        )

    known = {entry[0] for entry in classes}
    relations: list[tuple] = [
        (
            FALLBACK_RELATION,
            "Related to",
            "Unspezifische Beziehung; vom Core als Rueckfall verlangt",
            (ROOT_CLASS,),
            (ROOT_CLASS,),
        )
    ]
    seen_relations: set[str] = {FALLBACK_RELATION}
    for item in ontology.properties:
        domain = keys.get(item.domain)
        range_ = keys.get(item.range)
        # Eine Relation ins Leere wuerde die Validierung des Cores sprengen.
        if domain not in known or range_ not in known:
            continue
        key = _unique(core_key(item.label) or core_key(item.id), seen_relations)
        relations.append(
            (
                key,
                item.label,
                item.definition or f"Aus dem Korpus gelernt ({item.support} Belege)",
                (domain,),
                (range_,),
            )
        )
    return classes, relations


def render_module(
    ontology: ModuleOntology,
    profile: Profile,
    *,
    name: str,
    version: str,
    run_id: str = "",
) -> str:
    """Fertiges Python-Modul, das eine `HardcodedOntology` definiert."""
    classes, relations = build_terms(ontology, profile)
    header = (
        '"""Gelernte Ontologie, erzeugt von ontologyLearning. Nicht von Hand editieren.\n\n'
        f"Quelle: Lauf {run_id or '-'}, Profil {profile.name}, "
        f"{len(ontology.classes)} gelernte Klassen, {len(ontology.properties)} gelernte Relationen.\n"
        "Neu erzeugen mit `cli.py export-core <lauf-id>`.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from .ontology import HardcodedOntology, OntologyClass, OntologyRelation\n\n\n"
    )
    class_lines = "\n".join(f"    {_class_literal(entry)}," for entry in classes)
    relation_lines = "\n".join(f"    {_relation_literal(entry)}," for entry in relations)
    return (
        f"{header}LEARNED_CLASSES = (\n{class_lines}\n)\n\n"
        f"LEARNED_RELATIONS = (\n{relation_lines}\n)\n\n"
        "LEARNED_ONTOLOGY = HardcodedOntology(\n"
        f"    name={name!r},\n"
        f"    version={version!r},\n"
        "    classes=LEARNED_CLASSES,\n"
        "    relations=LEARNED_RELATIONS,\n"
        ")\n"
    )


def _class_literal(entry: tuple) -> str:
    key, label, description, parent, aliases = entry
    parts = [repr(key), repr(label), repr(_clean(description)), repr(parent)]
    if aliases:
        parts.append(repr(tuple(aliases)))
    return f"OntologyClass({', '.join(parts)})"


def _relation_literal(entry: tuple) -> str:
    key, label, description, domain, range_ = entry
    return (
        f"OntologyRelation({key!r}, {label!r}, {_clean(description)!r}, "
        f"{tuple(domain)!r}, {tuple(range_)!r})"
    )


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()[:300]


def _unique(base: str, used: set[str]) -> str:
    candidate = base or "term"
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def statistics(classes: Sequence[tuple], relations: Sequence[tuple]) -> dict[str, int]:
    depth: dict[str, int] = {}
    parent_of = {entry[0]: entry[3] for entry in classes}
    for key in parent_of:
        level, node, seen = 0, key, set()
        while parent_of.get(node) and node not in seen:
            seen.add(node)
            node = parent_of[node]
            level += 1
        depth[key] = level
    pairs = defaultdict(set)
    for entry in relations:
        pairs[(entry[3][0], entry[4][0])].add(entry[0])
    return {
        "classes": len(classes),
        "relations": len(relations),
        "max_depth": max(depth.values()) if depth else 0,
        "connected_class_pairs": len(pairs),
    }
