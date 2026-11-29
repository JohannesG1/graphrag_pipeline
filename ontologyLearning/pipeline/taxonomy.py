"""Stufe 3: Taxonomie-Induktion innerhalb je einer Oberklasse.

Das Modell entscheidet nur ueber subClassOf-Kanten zwischen Klassen derselben
Oberklasse. Was danach kommt -- Zyklenbereinigung, transitive Reduktion,
Anhaengen der Waisen -- ist deterministisch, weil LLMs nachweislich flache und
inkonsistente Hierarchien liefern und genau das hier repariert werden muss.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from .llmio import ChatClient, complete_json
from .models import OntologyClass, TaxonomyEdge
from .profiles import Profile

_SYSTEM_DE = "Du bestimmst Ist-ein-Beziehungen zwischen Fachbegriffen und antwortest nur mit JSON."
_SYSTEM_EN = "You determine is-a relations between domain terms and answer with JSON only."

_USER_DE = """Alle folgenden Begriffe gehoeren zur Oberklasse "{upper_class}".
Bestimme, welcher Begriff ein Unterbegriff eines anderen aus derselben Liste ist.

Regeln:
- Nur echte Ist-ein-Beziehungen: jedes X muss ein Y sein.
- Teil-Ganzes ("besteht aus") ist KEINE Ist-ein-Beziehung und gehoert nicht hierher.
- Nur Begriffe aus der Liste verwenden, keine neuen erfinden.
- Jeder Begriff hat hoechstens einen direkten Oberbegriff.
- Im Zweifel keine Kante ausgeben.

Begriffe mit Definition:
{items}

Antworte als JSON:
{{"edges": [{{"child": "...", "parent": "..."}}]}}"""

_USER_EN = """All of the following terms belong to the upper class "{upper_class}".
Decide which term is a subtype of another term from the same list.

Rules:
- Only genuine is-a relations: every X must be a Y.
- Part-whole ("consists of") is NOT an is-a relation and does not belong here.
- Only use terms from the list, do not invent new ones.
- Each term has at most one direct parent.
- When in doubt, emit no edge.

Terms with definitions:
{items}

Answer as JSON:
{{"edges": [{{"child": "...", "parent": "..."}}]}}"""


def induce(
    classes: Sequence[OntologyClass],
    profile: Profile,
    *,
    client: ChatClient | None = None,
    batch_size: int = 40,
) -> list[TaxonomyEdge]:
    """Kanten sammeln, bereinigen und jede Klasse an die Oberklassenebene binden."""
    by_id = {item.id: item for item in classes}
    edges: list[TaxonomyEdge] = []

    if client is not None:
        for upper_class, group in _by_upper_class(classes):
            for batch in _batches(group, batch_size):
                edges.extend(_ask_edges(client, profile, upper_class, batch))

    edges = _drop_unknown(edges, by_id)
    edges = _count_support(edges)
    edges = _transitive_reduction(edges)
    edges = _break_cycles(edges)
    edges = _single_parent(edges)
    edges.extend(_attach_to_upper(classes, edges))
    return sorted(edges, key=lambda edge: (edge.parent, edge.child))


def _by_upper_class(
    classes: Sequence[OntologyClass],
) -> list[tuple[str, list[OntologyClass]]]:
    grouped: dict[str, list[OntologyClass]] = defaultdict(list)
    for item in classes:
        grouped[item.upper_class].append(item)
    return [
        (upper, sorted(group, key=lambda item: -item.support))
        for upper, group in grouped.items()
        if len(group) > 1
    ]


def _batches(items: Sequence[OntologyClass], size: int) -> Iterable[Sequence[OntologyClass]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _ask_edges(
    client: ChatClient,
    profile: Profile,
    upper_class: str,
    batch: Sequence[OntologyClass],
) -> list[TaxonomyEdge]:
    german = profile.language == "de"
    rendered = "\n".join(
        f"- {item.label}: {item.definition or '(keine Definition im Text)'}"[:300]
        for item in batch
    )
    prompt = (_USER_DE if german else _USER_EN).format(
        upper_class=upper_class, items=rendered
    )
    try:
        payload = complete_json(
            client, _SYSTEM_DE if german else _SYSTEM_EN, prompt, max_tokens=2048
        )
    except Exception:
        return []
    by_label = {item.label.casefold(): item.id for item in batch}
    raw_edges = payload.get("edges") if isinstance(payload, dict) else payload
    if not isinstance(raw_edges, list):
        return []

    edges: list[TaxonomyEdge] = []
    for entry in raw_edges:
        if not isinstance(entry, dict):
            continue
        child = by_label.get(str(entry.get("child", "")).strip().casefold())
        parent = by_label.get(str(entry.get("parent", "")).strip().casefold())
        if child and parent and child != parent:
            edges.append(TaxonomyEdge(child=child, parent=parent, source="llm"))
    return edges


def _drop_unknown(
    edges: Sequence[TaxonomyEdge], by_id: dict[str, OntologyClass]
) -> list[TaxonomyEdge]:
    return [edge for edge in edges if edge.child in by_id and edge.parent in by_id]


def _count_support(edges: Sequence[TaxonomyEdge]) -> list[TaxonomyEdge]:
    """Doppelte Kanten aus mehreren Batches zu einer Kante mit Belegzahl verdichten."""
    counted: dict[tuple[str, str], int] = defaultdict(int)
    for edge in edges:
        counted[(edge.child, edge.parent)] += 1
    return [
        TaxonomyEdge(child=child, parent=parent, support=support, source="llm")
        for (child, parent), support in sorted(counted.items())
    ]


def _single_parent(edges: Sequence[TaxonomyEdge]) -> list[TaxonomyEdge]:
    """Mehrfachvererbung wird nicht gelernt, sondern auf den bestbelegten Elternteil reduziert."""
    best: dict[str, TaxonomyEdge] = {}
    for edge in edges:
        current = best.get(edge.child)
        if (
            current is None
            or edge.support > current.support
            or (edge.support == current.support and edge.parent < current.parent)
        ):
            best[edge.child] = edge
    return list(best.values())


def _break_cycles(edges: Sequence[TaxonomyEdge]) -> list[TaxonomyEdge]:
    """Rueckwaertskanten einer Tiefensuche entfernen; iterativ wegen tiefer Ketten."""
    parents: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        parents[edge.child].add(edge.parent)

    removed: set[tuple[str, str]] = set()
    state: dict[str, int] = {}
    for root in sorted(parents):
        if root in state:
            continue
        stack: list[tuple[str, list[str]]] = [(root, sorted(parents.get(root, ())))]
        state[root] = 0
        while stack:
            node, pending = stack[-1]
            if not pending:
                state[node] = 1
                stack.pop()
                continue
            parent = pending.pop()
            if (node, parent) in removed:
                continue
            marker = state.get(parent)
            if marker == 0:
                removed.add((node, parent))
            elif marker is None:
                state[parent] = 0
                stack.append((parent, sorted(parents.get(parent, ()))))
    return [edge for edge in edges if (edge.child, edge.parent) not in removed]


def _transitive_reduction(edges: Sequence[TaxonomyEdge]) -> list[TaxonomyEdge]:
    """Kante Kind->Vorfahr entfernen, wenn derselbe Vorfahr ueber einen anderen Elternteil erreichbar ist."""
    parents: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        parents[edge.child].add(edge.parent)

    redundant: set[tuple[str, str]] = set()
    for child, direct in parents.items():
        for parent in direct:
            seen: set[str] = set()
            stack = [item for item in direct if item != parent]
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node == parent:
                    redundant.add((child, parent))
                    break
                stack.extend(parents.get(node, ()))
    return [edge for edge in edges if (edge.child, edge.parent) not in redundant]


def _attach_to_upper(
    classes: Sequence[OntologyClass], edges: Sequence[TaxonomyEdge]
) -> list[TaxonomyEdge]:
    """Jede Klasse ohne Elternteil haengt direkt unter ihrer Oberklasse."""
    has_parent = {edge.child for edge in edges}
    return [
        TaxonomyEdge(child=item.id, parent=item.upper_class, source="profile")
        for item in classes
        if item.id not in has_parent
    ]
