"""Stufe 6: Validierung.

Die Reasoner-Stufe ist bewusst optional: HermiT und Pellet brauchen eine
Java-Runtime, die im Cluster nicht vorausgesetzt wird. Die deterministischen
Pruefungen darunter fangen die Fehlerklassen ab, die LLM-Ontologien nachweislich
produzieren -- flache Hierarchien, Zyklen, Signaturen ins Leere.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from rdflib import Graph

from .models import ModuleOntology, ValidationFinding, ValidationReport
from .profiles import Profile


def validate(
    ontology: ModuleOntology,
    profile: Profile,
    turtle: str,
    *,
    run_reasoner: bool = False,
) -> ValidationReport:
    findings: list[ValidationFinding] = []
    graph = Graph()
    triple_count = 0
    try:
        graph.parse(data=turtle, format="turtle")
        triple_count = len(graph)
    except Exception as error:
        findings.append(
            ValidationFinding(code="syntax", severity="error", message=f"Turtle nicht parsebar: {error}")
        )

    known = {item.id for item in ontology.classes} | set(profile.upper_class_ids)
    findings.extend(_check_taxonomy(ontology, known))
    findings.extend(_check_properties(ontology, known))
    findings.extend(_check_classes(ontology))
    if run_reasoner:
        findings.extend(_run_reasoner(turtle))

    return ValidationReport(
        ok=not any(item.severity == "error" for item in findings),
        triple_count=triple_count,
        class_count=len(ontology.classes),
        property_count=len(ontology.properties),
        findings=findings,
    )


def _check_taxonomy(ontology: ModuleOntology, known: set[str]) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    parents: dict[str, list[str]] = defaultdict(list)
    for edge in ontology.taxonomy:
        parents[edge.child].append(edge.parent)
        for node in (edge.child, edge.parent):
            if node not in known:
                findings.append(
                    ValidationFinding(
                        code="unknown_class_in_edge",
                        severity="error",
                        message=f"subClassOf verweist auf unbekannte Klasse '{node}'",
                        subjects=[edge.child, edge.parent],
                    )
                )

    multiple = [child for child, values in parents.items() if len(set(values)) > 1]
    if multiple:
        findings.append(
            ValidationFinding(
                code="multiple_parents",
                severity="warning",
                message=f"{len(multiple)} Klassen haben mehr als einen direkten Oberbegriff",
                subjects=sorted(multiple)[:20],
            )
        )

    cycles = _find_cycles({child: values[0] for child, values in parents.items() if values})
    if cycles:
        findings.append(
            ValidationFinding(
                code="cycle",
                severity="error",
                message=f"{len(cycles)} Zyklen in subClassOf",
                subjects=sorted(cycles)[:20],
            )
        )

    orphans = [item.id for item in ontology.classes if item.id not in parents]
    if orphans:
        findings.append(
            ValidationFinding(
                code="orphan_class",
                severity="error",
                message=f"{len(orphans)} Klassen haengen an keiner Oberklasse",
                subjects=sorted(orphans)[:20],
            )
        )

    depth = _max_depth({child: values[0] for child, values in parents.items() if values})
    if ontology.classes and depth < 2:
        findings.append(
            ValidationFinding(
                code="flat_hierarchy",
                severity="warning",
                message=f"Hierarchie ist flach (Tiefe {depth}); nur die Oberklassenebene traegt Struktur",
            )
        )
    return findings


def _check_properties(ontology: ModuleOntology, known: set[str]) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    dangling = [
        item.id
        for item in ontology.properties
        if item.domain not in known or item.range not in known
    ]
    if dangling:
        findings.append(
            ValidationFinding(
                code="dangling_signature",
                severity="error",
                message=f"{len(dangling)} Properties mit Domain oder Range ausserhalb des Klassenraums",
                subjects=sorted(dangling)[:20],
            )
        )

    signatures: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for item in ontology.properties:
        signatures[item.id].add((item.domain, item.range))
    ambiguous = [key for key, values in signatures.items() if len(values) > 1]
    if ambiguous:
        findings.append(
            ValidationFinding(
                code="ambiguous_signature",
                severity="error",
                message=f"{len(ambiguous)} Properties mit mehreren Signaturen; in OWL ergibt das einen Schnitt",
                subjects=sorted(ambiguous)[:20],
            )
        )

    singletons = [item.id for item in ontology.properties if item.support < 2]
    if singletons:
        findings.append(
            ValidationFinding(
                code="single_evidence_property",
                severity="warning",
                message=f"{len(singletons)} Properties stuetzen sich auf genau einen Beleg",
                subjects=sorted(singletons)[:20],
            )
        )
    return findings


def _check_classes(ontology: ModuleOntology) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    by_label: dict[str, list[str]] = defaultdict(list)
    for item in ontology.classes:
        by_label[item.label.casefold()].append(item.id)
    duplicates = [ids for ids in by_label.values() if len(ids) > 1]
    if duplicates:
        findings.append(
            ValidationFinding(
                code="duplicate_label",
                severity="warning",
                message=f"{len(duplicates)} Labels sind mehrfach vergeben",
                subjects=sorted(item for group in duplicates for item in group)[:20],
            )
        )

    undefined = [item.id for item in ontology.classes if not item.definition]
    if undefined and ontology.classes:
        share = len(undefined) / len(ontology.classes)
        if share > 0.7:
            findings.append(
                ValidationFinding(
                    code="mostly_undefined",
                    severity="warning",
                    message=f"{share:.0%} der Klassen haben keine Definition aus dem Text",
                )
            )
    return findings


def _run_reasoner(turtle: str) -> list[ValidationFinding]:
    """Optionaler HermiT-Lauf ueber owlready2; ohne Java gibt es einen Hinweis statt eines Fehlers."""
    try:
        import tempfile
        from pathlib import Path

        import owlready2
    except ImportError:
        return [
            ValidationFinding(
                code="reasoner_unavailable",
                severity="warning",
                message="owlready2 ist nicht installiert; Konsistenzpruefung uebersprungen",
            )
        ]
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ontology.owl"
            Graph().parse(data=turtle, format="turtle").serialize(destination=str(path), format="xml")
            world = owlready2.World()
            world.get_ontology(path.as_uri()).load()
            with world.get_ontology("http://tmp/reason"):
                owlready2.sync_reasoner(world, debug=0)
    except owlready2.OwlReadyInconsistentOntologyError:
        return [
            ValidationFinding(
                code="inconsistent",
                severity="error",
                message="Reasoner meldet eine inkonsistente Ontologie",
            )
        ]
    except Exception as error:
        return [
            ValidationFinding(
                code="reasoner_failed",
                severity="warning",
                message=f"Reasoner nicht ausfuehrbar: {error}",
            )
        ]
    return []


def _find_cycles(parent_of: dict[str, str]) -> set[str]:
    cycles: set[str] = set()
    for start in parent_of:
        seen: set[str] = set()
        node: str | None = start
        while node is not None and node in parent_of:
            if node in seen:
                cycles.add(start)
                break
            seen.add(node)
            node = parent_of.get(node)
    return cycles


def _max_depth(parent_of: dict[str, str]) -> int:
    best = 0
    for start in parent_of:
        depth = 0
        node: str | None = start
        seen: set[str] = set()
        while node in parent_of and node not in seen:
            seen.add(node)
            node = parent_of[node]
            depth += 1
            if depth > 64:
                break
        best = max(best, depth)
    return best


def summarize(report: ValidationReport) -> str:
    """Einzeiler fuer CLI und UI."""
    errors = sum(1 for item in report.findings if item.severity == "error")
    warnings = sum(1 for item in report.findings if item.severity == "warning")
    state = "ok" if report.ok else "FEHLER"
    return (
        f"{state}: {report.class_count} Klassen, {report.property_count} Properties, "
        f"{report.triple_count} Tripel, {errors} Fehler, {warnings} Warnungen"
    )
