"""Stufe 5: deterministische Serialisierung nach Turtle.

Das Modell schreibt nie Turtle. Es liefert validiertes JSON, und erst dieser
Schritt erzeugt daraus RDF -- so ist jede Aussage in der Datei auf genau eine
Extraktionsentscheidung zurueckfuehrbar.
"""

from __future__ import annotations

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

from .models import ModuleOntology
from .profiles import Profile


def build_graph(ontology: ModuleOntology, profile: Profile) -> Graph:
    """Ontologie als rdflib-Graph; Reihenfolge spielt keine Rolle, Turtle wird sortiert."""
    namespace = Namespace(ontology.base_iri)
    graph = Graph()
    graph.bind("", namespace)
    graph.bind("owl", OWL)
    graph.bind("rdfs", RDFS)
    graph.bind("skos", SKOS)
    graph.bind("dcterms", DCTERMS)

    ontology_iri = URIRef(ontology.base_iri.rstrip("#/"))
    graph.add((ontology_iri, RDF.type, OWL.Ontology))
    graph.add((ontology_iri, DCTERMS.title, Literal(ontology.name)))
    graph.add((ontology_iri, DCTERMS.source, Literal(f"profile:{ontology.profile}")))

    # Ohne diese Deklaration waere der Belegzaehler in OWL DL eine undeklarierte Property.
    graph.add((namespace["support"], RDF.type, OWL.AnnotationProperty))

    language = profile.language
    for upper in profile.upper_classes:
        node = namespace[upper.id]
        graph.add((node, RDF.type, OWL.Class))
        graph.add((node, RDFS.label, Literal(upper.label, lang=language)))
        graph.add((node, RDFS.comment, Literal(upper.description, lang=language)))

    for item in ontology.classes:
        node = namespace[item.id]
        graph.add((node, RDF.type, OWL.Class))
        graph.add((node, RDFS.label, Literal(item.label, lang=language)))
        if item.definition:
            graph.add((node, SKOS.definition, Literal(item.definition, lang=language)))
        for alias in item.aliases:
            graph.add((node, SKOS.altLabel, Literal(alias, lang=language)))
        graph.add((node, namespace["support"], Literal(item.support, datatype=XSD.integer)))
        for evidence in item.evidence:
            graph.add((node, DCTERMS.source, Literal(f"{evidence.document}#{evidence.chunk_id}")))

    for edge in ontology.taxonomy:
        graph.add((namespace[edge.child], RDFS.subClassOf, namespace[edge.parent]))

    for upper in profile.upper_properties:
        _add_property(graph, namespace, upper.id, upper.label, upper.domain, upper.range, upper.description, language)

    for prop in ontology.properties:
        _add_property(graph, namespace, prop.id, prop.label, prop.domain, prop.range, prop.definition, language)
        graph.add((namespace[prop.id], namespace["support"], Literal(prop.support, datatype=XSD.integer)))

    return graph


def _add_property(
    graph: Graph,
    namespace: Namespace,
    identifier: str,
    label: str,
    domain: str,
    range_: str,
    comment: str,
    language: str,
) -> None:
    node = namespace[identifier]
    graph.add((node, RDF.type, OWL.ObjectProperty))
    graph.add((node, RDFS.label, Literal(label, lang=language)))
    graph.add((node, RDFS.domain, namespace[domain]))
    graph.add((node, RDFS.range, namespace[range_]))
    if comment:
        graph.add((node, RDFS.comment, Literal(comment, lang=language)))


def to_turtle(ontology: ModuleOntology, profile: Profile) -> str:
    return build_graph(ontology, profile).serialize(format="turtle")
