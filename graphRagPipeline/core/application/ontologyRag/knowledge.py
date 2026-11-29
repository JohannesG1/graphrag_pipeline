from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from rdflib import Graph, Literal, OWL, RDF, URIRef

from .models import ERP, XSD, Fact, IndexOptions, OntologyBundle, Resource, SourceBlock, SourceRevision, Value, stable_id


NAME_COLUMNS = {"feld", "feldname", "name", "bezeichnung", "attribut", "attribute", "spalte", "parameter"}
FACETS = {"beschreibung": "description", "bedeutung": "description", "datentyp": "datatype", "typ": "datatype", "feldtyp": "controlType", "länge": "length", "laenge": "length", "feldlänge": "length", "feldkennzeichnung": "requiredness", "kennzeichnung": "requiredness", "herkunft": "origin", "vorbelegung": "defaultValue"}


def literal(value: str, numeric=False) -> Value:
    if numeric:
        try:
            number = Decimal(value.strip().replace(",", "."))
            if number.is_finite():
                return Value(kind="literal", value=str(number), datatype=XSD+"decimal")
        except InvalidOperation:
            pass
    return Value(kind="literal", value=value, datatype=XSD+"string")


def make_fact(subject, predicate, object_, evidence, scope="", authority="document", **extra):
    id_ = stable_id("fact", subject, predicate, object_.model_dump(), scope, extra.get("condition"), extra.get("polarity", "positive"))
    return Fact(id=id_, subject=subject, predicate=predicate, object=object_, evidence_ids=evidence, scope=scope, authority=authority, **extra)


def extract_structure(source: SourceRevision, blocks: list[SourceBlock], options: IndexOptions):
    resources, facts = {}, {}
    headings = {block.id: block for block in blocks if block.kind == "heading"}
    section_ids = {}
    for block in headings.values():
        name = re.sub(r"^\s*[#=]+\s*", "", block.text).strip()
        id_ = stable_id("resource", source.corpus_id, source.source_key, source.release, "section", block.heading_path, name, block.page, block.start)
        section_ids[block.id] = id_
        resource = Resource(id=id_, name=name, kind="section", types=[options.class_mapping.get("section", ERP+"Section")], evidence_ids=[block.id], owner_id=section_ids.get(block.parent_id), release=source.release)
        resources[id_] = resource
    root_id = stable_id("resource", source.corpus_id, source.source_key, source.release, "document")
    resources[root_id] = Resource(id=root_id, name=source.name, kind="document", types=[ERP+"Document"], release=source.release)
    for block in blocks:
        if block.kind != "table_row" or not block.cells:
            continue
        normalized = {name.strip().casefold(): value for name, value in block.cells.items()}
        name = next((value for column, value in normalized.items() if column in NAME_COLUMNS and value.strip()), None)
        if not name:
            continue
        owner = section_ids.get(block.parent_id, root_id)
        id_ = stable_id("resource", owner, "field", name)
        evidence = [block.id]
        resource = Resource(id=id_, name=name, kind="field", owner_id=owner, types=[options.class_mapping.get("field", ERP+"FieldDefinition")], evidence_ids=evidence, release=source.release)
        if id_ in resources:
            resource.evidence_ids = list(dict.fromkeys(resources[id_].evidence_ids + evidence))
        resources[id_] = resource
        fact = make_fact(owner, ERP+"hasField", Value(kind="resource", value=id_), evidence, source.release or "")
        if fact.id in facts:
            fact.evidence_ids = list(dict.fromkeys(facts[fact.id].evidence_ids + evidence))
        facts[fact.id] = fact
        for column, value in normalized.items():
            facet = FACETS.get(column)
            if facet and value.strip():
                fact = make_fact(id_, ERP+facet, literal(value, numeric=facet == "length"), evidence, source.release or "")
                if fact.id in facts:
                    fact.evidence_ids = list(dict.fromkeys(facts[fact.id].evidence_ids + evidence))
                facts[fact.id] = fact
    for block in blocks:
        if block.kind in {"step", "notice"}:
            owner = section_ids.get(block.parent_id, root_id)
            id_ = stable_id("resource", source.id, block.id, block.kind)
            resources[id_] = Resource(id=id_, name=block.text.strip(), kind=block.kind, owner_id=owner, types=[options.class_mapping.get(block.kind, ERP+block.kind.title())], evidence_ids=[block.id], release=source.release, position=(block.page or 0)*10000000+block.start)
    rows_by_owner, covered_by_owner = defaultdict(list), defaultdict(set)
    for block in blocks:
        if block.kind == "table_row":
            rows_by_owner[section_ids.get(block.parent_id, root_id)].append(block)
    for resource in resources.values():
        covered_by_owner[resource.owner_id].update(resource.evidence_ids)
    for owner_id, rows in rows_by_owner.items():
        resources[owner_id].complete = all(block.id in covered_by_owner[owner_id] and block.quality == "structured" for block in rows)
    return list(resources.values()), list(facts.values())


def reviewed_assertions(source, bundle, blocks, resources):
    facts = []
    resource_map = {resource.id: resource for resource in resources}
    predicates = {term.iri for term in bundle.terms if term.role in {"object_property", "datatype_property"}}
    for assertion in source.assertions:
        subjects = [resource for resource in resources if resource.name == assertion.subject_name and (assertion.owner_name is None or resource.owner_id in resource_map and resource_map[resource.owner_id].name == assertion.owner_name)]
        evidence = [block for block in blocks if assertion.quote in block.text]
        if len(subjects) != 1 or len(evidence) != 1:
            raise ValueError("Reviewed assertion requires one unambiguous subject and quote")
        if assertion.predicate not in predicates and not assertion.predicate.startswith(ERP):
            raise ValueError("Reviewed assertion uses an unknown predicate")
        if assertion.object.kind == "resource" and assertion.object.value not in resource_map:
            raise ValueError("Reviewed assertion uses an unknown object ID")
        if assertion.condition:
            _, missing = evaluate_condition(assertion.condition, {})
            if "unsupported_condition" in missing:
                raise ValueError("Unsupported reviewed condition expression")
        facts.append(make_fact(subjects[0].id, assertion.predicate, assertion.object, [evidence[0].id], source.release or "", condition=assertion.condition, polarity=assertion.polarity))
    return facts


def ontology_knowledge(bundle: OntologyBundle):
    graph = Graph().parse(data=bundle.rdf_turtle, format="turtle")
    properties = {term.iri for term in bundle.terms if term.role in {"object_property", "datatype_property"}}
    individuals = {term.iri: term for term in bundle.terms if term.role == "individual"}
    resources = [Resource(id=iri, name=term.labels[0] if term.labels else iri.rsplit("#", 1)[-1], kind="individual", types=term.types, aliases=term.aliases, authority="ontology") for iri, term in individuals.items()]
    facts = []
    for subject, predicate, object_ in graph:
        if str(subject) not in individuals or str(predicate) not in properties:
            continue
        if isinstance(object_, URIRef):
            value = Value(kind="resource", value=str(object_))
            if str(object_) not in individuals:
                resources.append(Resource(id=str(object_), name=str(object_), kind="reference", authority="ontology"))
        elif isinstance(object_, Literal):
            value = Value(kind="literal", value=str(object_), datatype=str(object_.datatype) if object_.datatype else None, language=object_.language)
        else:
            continue
        facts.append(make_fact(str(subject), str(predicate), value, [], bundle.id, authority="ontology"))
    return resources, facts


def rdf_data(resources: list[Resource], facts: list[Fact]) -> Graph:
    graph = Graph()
    for resource in resources:
        for type_ in resource.types:
            graph.add((URIRef(resource.id), RDF.type, URIRef(type_)))
    for fact in facts:
        if fact.support != "supported" or fact.condition or fact.polarity != "positive":
            continue
        object_ = URIRef(fact.object.value) if fact.object.kind == "resource" else Literal(fact.object.value, datatype=URIRef(fact.object.datatype) if fact.object.datatype else None, lang=fact.object.language, normalize=False)
        graph.add((URIRef(fact.subject), URIRef(fact.predicate), object_))
    return graph


def evaluate_condition(expression: dict, situation: dict, depth=0) -> tuple[bool | None, set[str]]:
    if not isinstance(expression, dict) or depth > 16:
        return None, {"unsupported_condition"}
    operation = expression.get("op")
    if operation in {"all", "any"}:
        args = expression.get("args", [])
        if not isinstance(args, list) or len(args) > 100:
            return None, {"unsupported_condition"}
        children = [evaluate_condition(child, situation, depth+1) for child in args]
        if not children:
            return None, {"unsupported_condition"}
        values = [item[0] for item in children]
        missing = set().union(*(item[1] for item in children))
        if operation == "all":
            return (False, set()) if False in values else (True, set()) if all(value is True for value in values) else (None, missing)
        return (True, set()) if True in values else (False, set()) if all(value is False for value in values) else (None, missing)
    if operation == "not":
        value, missing = evaluate_condition(expression.get("arg", {}), situation, depth+1)
        return (None if value is None else not value), missing
    if operation not in {"eq", "ne", "gt", "ge", "lt", "le"}:
        return None, {"unsupported_condition"}
    key = expression.get("key")
    if not isinstance(key, str) or key not in situation or situation[key] is None:
        return None, {key if isinstance(key, str) else "unsupported_condition"}
    actual, expected = situation[key], expression.get("value")
    if operation in {"eq", "ne"}:
        if type(actual) is not type(expected):
            return None, {key}
        return (actual == expected if operation == "eq" else actual != expected), set()
    try:
        if isinstance(actual, bool) or isinstance(expected, bool):
            return None, {key}
        left, right = Decimal(str(actual)), Decimal(str(expected))
        if not left.is_finite() or not right.is_finite():
            return None, {key}
        return {"gt": left > right, "ge": left >= right, "lt": left < right, "le": left <= right}[operation], set()
    except (InvalidOperation, TypeError):
        return None, {key}
