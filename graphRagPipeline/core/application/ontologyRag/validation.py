from rdflib import Graph, Literal, OWL, URIRef

from .models import ERP, Finding
from .ontology import ancestors


def validate_facts(bundle, resources, facts):
    """Check explicit typing separately from the source support of an assertion."""

    schema = {term.iri: term for term in bundle.terms if term.role in {"object_property", "datatype_property"}}
    resource_map = {resource.id: resource for resource in resources}
    graph = Graph().parse(data=bundle.rdf_turtle, format="turtle")
    disjoint = {frozenset((str(left), str(right))) for left, right in graph.subject_objects(OWL.disjointWith)}
    lineage = {resource.id: set().union(*(ancestors(bundle, type_) for type_ in resource.types)) for resource in resources}

    def check(id_, expression):
        if expression.get("kind") == "named":
            expected = expression["iri"]
            if expected in lineage.get(id_, set()):
                return True
            if any(frozenset((actual, expected)) in disjoint for actual in lineage.get(id_, set())):
                return False
            return None
        values = [check(id_, item) for item in expression.get("items", [])]
        if not values:
            return None
        if expression.get("kind") == "any_of":
            return True if True in values else False if all(value is False for value in values) else None
        if expression.get("kind") == "all_of":
            return False if False in values else True if all(value is True for value in values) else None
        return None

    findings = []
    for fact in facts:
        if fact.support != "supported":
            fact.validation = "unknown"
            continue
        term = schema.get(fact.predicate)
        checks = []
        if fact.subject not in resource_map or fact.object.kind == "resource" and fact.object.value not in resource_map:
            checks.append(False)
        if fact.object.kind == "literal":
            value = Literal(fact.object.value, datatype=URIRef(fact.object.datatype) if fact.object.datatype else None, lang=fact.object.language, normalize=False)
            if value.ill_typed:
                checks.append(False)
        if term:
            checks.extend(check(fact.subject, expr) for expr in term.domains)
            checks.append((term.role == "object_property") == (fact.object.kind == "resource"))
            for expr in term.ranges:
                if fact.object.kind == "resource":
                    checks.append(check(fact.object.value, expr))
                else:
                    checks.append(expr.get("iri") == (fact.object.datatype or "http://www.w3.org/2001/XMLSchema#string") if expr.get("kind") == "named" else None)
        elif not fact.predicate.startswith(ERP):
            checks.append(None)
        fact.validation = "violation" if False in checks else "unknown" if None in checks else "valid"
        if fact.validation == "violation":
            findings.append(Finding(code="fact_type_violation", severity="error", subjects=[fact.id], message="Explicit predicate, endpoint or literal typing contradicts the schema"))
    return findings
