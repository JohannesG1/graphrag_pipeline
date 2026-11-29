from __future__ import annotations

import re
from collections import defaultdict

from rdflib import BNode, Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef
from rdflib.namespace import SKOS

from .models import Finding, OntologyBundle, OntologyDocument, OntologyRequest, SchemaTerm, VERSION, stable_id


SH = Namespace("http://www.w3.org/ns/shacl#")
ROLES = {OWL.Class: "class", RDFS.Class: "class", OWL.ObjectProperty: "object_property", OWL.DatatypeProperty: "datatype_property", OWL.AnnotationProperty: "annotation_property", OWL.NamedIndividual: "individual"}
SUPPORTED_SHAPES = {"NodeShape", "PropertyShape", "targetClass", "targetNode", "property", "path", "class", "datatype", "minCount", "maxCount", "in", "or", "and", "nodeKind", "IRI", "Literal", "message", "severity", "Warning", "Violation", "deactivated"}


def parse_documents(documents: list[OntologyDocument]) -> Graph:
    graph = Graph()
    for document in documents:
        if re.search(r"<!\s*(?:DOCTYPE|ENTITY)", document.text, re.I):
            raise ValueError("DTD and entity declarations are not supported")
        try:
            graph.parse(data=document.text, format=document.format, publicID="urn:ontology-rag:document:" + stable_id("source", document.name))
        except Exception as error:
            raise ValueError("Invalid RDF document: " + document.name) from error
    if len(graph) > 250_000:
        raise ValueError("Ontology exceeds 250000 triples")
    return graph


def expression(graph: Graph, node, visited: frozenset = frozenset()) -> dict:
    if isinstance(node, URIRef):
        return {"kind": "named", "iri": str(node)}
    if node in visited or len(visited) >= 16:
        return {"kind": "preserved_only", "reference": str(node)}
    for predicate, kind in [(OWL.unionOf, "any_of"), (OWL.intersectionOf, "all_of")]:
        head = graph.value(node, predicate)
        if head is not None:
            try:
                return {"kind": kind, "items": [expression(graph, item, visited | {node}) for item in graph.items(head)]}
            except ValueError:
                break
    return {"kind": "preserved_only", "reference": str(node)}


def compile_ontology(request: OntologyRequest) -> OntologyBundle:
    graph = parse_documents(request.documents)
    shapes = parse_documents(request.shapes)
    defined = {str(s) for s in graph.subjects(RDF.type, OWL.Ontology)}
    missing = {str(o) for o in graph.objects(None, OWL.imports)} - defined
    if missing:
        raise ValueError("Unresolved ontology imports: " + ", ".join(sorted(missing)))
    capabilities = {name: "supported" for name in ["named_classes", "multiple_parents", "individuals", "literals", "union_intersection", "inverse_properties", "schema_queries", "shacl_core_subset"]}
    for predicate in [OWL.onProperty, OWL.qualifiedCardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.cardinality, OWL.minCardinality, OWL.maxCardinality, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.oneOf, OWL.complementOf, OWL.propertyChainAxiom, OWL.sameAs]:
        if any(graph.triples((None, predicate, None))):
            capabilities[str(predicate)] = "preserved_only"
    for term in set(shapes.predicates()) | set(shapes.objects(None, RDF.type)):
        if str(term).startswith(str(SH)) and str(term)[len(str(SH)):] not in SUPPORTED_SHAPES:
            capabilities[str(term)] = "preserved_only"
    if any(isinstance(path, BNode) for path in shapes.objects(None, SH.path)):
        capabilities["complex_shape_paths"] = "preserved_only"
    for characteristic in (OWL.TransitiveProperty, OWL.AsymmetricProperty, OWL.IrreflexiveProperty, OWL.FunctionalProperty, OWL.InverseFunctionalProperty):
        if any(graph.subjects(RDF.type, characteristic)):
            capabilities[str(characteristic)] = "preserved_only"
    if any(str(name).startswith(str(SH)) or name == "complex_shape_paths" for name, status in capabilities.items() if status == "preserved_only"):
        capabilities["shacl_core_subset"] = "preserved_only"
    required = [name for name in request.required_capabilities if capabilities.get(name) != "supported"]
    if required:
        raise ValueError("Required capabilities unavailable: " + ", ".join(required))
    roles: dict[URIRef, set[str]] = defaultdict(set)
    for subject, type_ in graph.subject_objects(RDF.type):
        if isinstance(subject, URIRef) and type_ in ROLES:
            roles[subject].add(ROLES[type_])
    classes = {iri for iri, values in roles.items() if "class" in values}
    for subject, type_ in graph.subject_objects(RDF.type):
        if isinstance(subject, URIRef) and type_ in classes:
            roles[subject].add("individual")
    terms = []
    for iri, kinds in sorted(roles.items(), key=lambda pair: str(pair[0])):
        for role in sorted(kinds):
            parents = set(graph.objects(iri, RDFS.subClassOf if role == "class" else RDFS.subPropertyOf))
            if role == "class":
                parents |= set(graph.objects(iri, OWL.equivalentClass)) | set(graph.subjects(OWL.equivalentClass, iri))
            terms.append(SchemaTerm(
                iri=str(iri), role=role,
                labels=sorted({str(o) for p in (RDFS.label, SKOS.prefLabel) for o in graph.objects(iri, p)}),
                aliases=sorted({str(o) for o in graph.objects(iri, SKOS.altLabel)}),
                parents=sorted(str(o) for o in parents if isinstance(o, URIRef)),
                types=sorted(str(o) for o in graph.objects(iri, RDF.type) if o in classes),
                domains=[expression(graph, o) for o in graph.objects(iri, RDFS.domain)],
                ranges=[expression(graph, o) for o in graph.objects(iri, RDFS.range)],
                inverse=sorted({str(o) for o in graph.objects(iri, OWL.inverseOf)} | {str(o) for o in graph.subjects(OWL.inverseOf, iri)}),
                characteristics=sorted(str(o) for o in graph.objects(iri, RDF.type) if str(o).endswith("Property") and o not in ROLES),
            ))
    findings = [Finding(code="preserved_only", message="Construct retained without execution: " + name) for name, state in capabilities.items() if state == "preserved_only"]
    manifest = request.model_dump()
    manifest["documents"] = sorted(manifest["documents"], key=lambda d: (d["name"], d["text"]))
    manifest["shapes"] = sorted(manifest["shapes"], key=lambda d: (d["name"], d["text"]))
    return OntologyBundle(id=stable_id("onto", VERSION, manifest), name=request.name, documents=request.documents, shapes=request.shapes, terms=terms, capabilities=capabilities, findings=findings, rdf_turtle=graph.serialize(format="turtle"), shapes_turtle=shapes.serialize(format="turtle"))


def ancestors(bundle: OntologyBundle, iri: str, role: str = "class") -> set[str]:
    parents = {term.iri: term.parents for term in bundle.terms if term.role == role}
    seen, pending = set(), [iri]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(parents.get(current, []))
    return seen


def compatible(bundle: OntologyBundle, types: list[str], expr: dict) -> bool | None:
    known = set().union(*(ancestors(bundle, type_) for type_ in types))
    kind = expr.get("kind")
    if kind == "named":
        return True if expr["iri"] in known else None
    if kind not in {"any_of", "all_of"}:
        return None
    results = [compatible(bundle, types, child) for child in expr.get("items", [])]
    if not results:
        return None
    if kind == "any_of":
        return True if True in results else None
    return True if all(value is True for value in results) else None


def validate_shapes(bundle: OntologyBundle, data: Graph) -> list[Finding]:
    if bundle.capabilities.get("shacl_core_subset") != "supported":
        raise ValueError("SHACL bundle contains unsupported constraints; validation cannot be asserted")
    shapes = Graph().parse(data=bundle.shapes_turtle, format="turtle")
    findings = []

    def conforms(node, shape, visited=frozenset()):
        if shape in visited or len(visited) >= 16:
            return False
        if bool(shapes.value(shape, SH.deactivated)):
            return True
        path = shapes.value(shape, SH.path)
        if isinstance(path, BNode):
            return False
        values = list(data.objects(node, path)) if path else [node]
        for predicate, compare in [(SH.minCount, lambda a, b: a >= b), (SH.maxCount, lambda a, b: a <= b)]:
            count = shapes.value(shape, predicate)
            if count is not None and not compare(len(values), int(count)):
                return False
        for value in values:
            target = shapes.value(shape, SH["class"])
            if target is not None and not any(str(target) in ancestors(bundle, str(t)) for t in data.objects(value, RDF.type)):
                return False
            datatype = shapes.value(shape, SH.datatype)
            if datatype is not None and (not isinstance(value, Literal) or value.ill_typed or (value.datatype or URIRef("http://www.w3.org/2001/XMLSchema#string")) != datatype):
                return False
            node_kind = shapes.value(shape, SH.nodeKind)
            if node_kind == SH.IRI and not isinstance(value, URIRef) or node_kind == SH.Literal and not isinstance(value, Literal):
                return False
            allowed = shapes.value(shape, SH["in"])
            if allowed is not None and value not in list(shapes.items(allowed)):
                return False
            for predicate, operation in [(SH["or"], any), (SH["and"], all)]:
                head = shapes.value(shape, predicate)
                if head is not None and not operation(conforms(value, child, visited | {shape}) for child in shapes.items(head)):
                    return False
        return all(conforms(node, child, visited | {shape}) for child in shapes.objects(shape, SH.property))

    for shape in set(shapes.subjects(SH.targetClass, None)) | set(shapes.subjects(SH.targetNode, None)):
        targets = set(shapes.objects(shape, SH.targetNode))
        for class_ in shapes.objects(shape, SH.targetClass):
            targets |= {s for s, t in data.subject_objects(RDF.type) if str(class_) in ancestors(bundle, str(t))}
        for node in targets:
            if not conforms(node, shape):
                findings.append(Finding(code="shape_violation", severity="error", subjects=[str(node)], message="Shape failed on explicit data and class hierarchy: " + str(shape)))
    return findings
