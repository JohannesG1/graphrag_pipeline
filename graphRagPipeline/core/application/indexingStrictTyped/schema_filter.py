from __future__ import annotations

from Indexing_onthologie.models import (
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HardcodedOntology
from lightRag.graph_creation import canonical_name

from .models import SchemaFilterCounts


def enforce_schema(
    graph: OntologyExtractedGraph, ontology: HardcodedOntology
) -> tuple[OntologyExtractedGraph, SchemaFilterCounts]:
    """Behaelt nur, was sich eindeutig auf die Ontologie abbilden laesst.

    Die Extraktion laeuft vorher unveraendert; hier wird nur verworfen, nie
    umgedeutet. Eine Relation bleibt, wenn sie ein spezifisches Praedikat mit
    erfuellter Domain/Range traegt, ihr Evidenzzitat im Quelltext steht und
    beide Endpunkte eine echte Ontologieklasse haben. Eine Entitaet bleibt,
    wenn sie typisiert ist und an mindestens einer verbliebenen Relation
    haengt."""
    counts = SchemaFilterCounts()
    typed = {
        canonical_name(item.name): item
        for item in graph.entities
        if is_typed_entity(item, ontology)
    }
    counts.untyped_entities = len(graph.entities) - len(typed)

    relationships: list[OntologyExtractedRelation] = []
    for item in graph.relationships:
        reason = _rejection_reason(item, typed, ontology)
        if reason is None:
            relationships.append(item)
        else:
            setattr(counts, reason, getattr(counts, reason) + 1)

    connected = {
        canonical_name(name)
        for item in relationships
        for name in (item.source, item.target)
    }
    entities = [
        item
        for item in graph.entities
        if canonical_name(item.name) in typed
        and canonical_name(item.name) in connected
    ]
    counts.isolated_entities = len(typed) - len(entities)
    return (
        OntologyExtractedGraph(entities=entities, relationships=relationships),
        counts,
    )


def is_typed_entity(
    entity: OntologyExtractedEntity, ontology: HardcodedOntology
) -> bool:
    """Wahr, sobald eine Klasse ausser dem Fallback aufgeloest wurde."""
    return any(
        value in ontology.classes and value != ontology.class_fallback
        for value in entity.ontology_types
    )


def _rejection_reason(
    relation: OntologyExtractedRelation,
    typed: dict[str, OntologyExtractedEntity],
    ontology: HardcodedOntology,
) -> str | None:
    if relation.validation_status == "domain_range_violation":
        return "domain_range_violations"
    if (
        relation.validation_status != "valid"
        or relation.predicate == ontology.relation_fallback
        or relation.predicate not in ontology.relations
    ):
        return "fallback_relations"
    if relation.evidence_status != "grounded":
        return "unverified_relations"
    if (
        canonical_name(relation.source) not in typed
        or canonical_name(relation.target) not in typed
    ):
        return "untyped_endpoint_relations"
    return None
