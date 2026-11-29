"""HotpotQA ontology with coarse classes and Refined 2.1 predicates.

Only the class hierarchy is reduced. Preserving the predicate vocabulary keeps
question-critical distinctions such as birth versus death and victory versus
nomination. This is a class-granularity variant, not the historical 12/10 schema.
"""

from __future__ import annotations

from .ontology import HardcodedOntology, OntologyClass, OntologyRelation
from .ontology_refined import HEAVY_REFINED_ONTOLOGY


if HEAVY_REFINED_ONTOLOGY.version != "2.1.0" or len(HEAVY_REFINED_ONTOLOGY.relations) != 34:
    raise ValueError("Small ontology requires the Refined 2.1.0 relation catalog")


_CLASS_GROUPS: dict[str, tuple[str, ...]] = {
    "entity": ("entity",),
    "agent": ("agent", "fictional_character"),
    "person": ("person", "artist", "actor", "director", "writer", "musician", "singer", "scientist", "athlete", "politician"),
    "organization": ("organization", "company", "institution", "educational_institution", "government_organization", "sports_team", "music_group"),
    "place": ("place", "geopolitical_entity", "country", "city", "region", "facility", "venue", "natural_place"),
    "work": ("work", "creative_work", "film", "television_work", "book", "article", "musical_work", "album", "song", "software"),
    "product": ("product",),
    "event": ("event", "competition", "award", "conflict", "scientific_event"),
    "time_expression": ("time_expression", "date", "year", "period"),
    "concept": ("concept", "discipline", "genre", "language", "occupation", "taxon", "position"),
    "biological_entity": ("biological_entity", "species", "disease"),
    "substance": ("chemical_substance",),
}

def _class_projection(groups: dict[str, tuple[str, ...]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for target, keys in groups.items():
        for key in keys:
            if key in result:
                raise ValueError(f"Duplicate refined ontology key: {key}")
            result[key] = target
    source_keys = set(HEAVY_REFINED_ONTOLOGY.classes)
    if set(result) != source_keys:
        missing = sorted(source_keys - set(result))
        extra = sorted(set(result) - source_keys)
        raise ValueError(f"Incomplete refined ontology projection: {missing=}, {extra=}")
    return result


SMALL_CLASS_BY_REFINED = _class_projection(_CLASS_GROUPS)


def _project_relation(relation: OntologyRelation) -> OntologyRelation:
    return OntologyRelation(
        key=relation.key,
        label=relation.label,
        description=relation.description,
        domain=tuple(dict.fromkeys(SMALL_CLASS_BY_REFINED[key] for key in relation.domain)),
        range=tuple(dict.fromkeys(SMALL_CLASS_BY_REFINED[key] for key in relation.range)),
        aliases=relation.aliases,
        symmetric=relation.symmetric,
    )


SMALL_ONTOLOGY = HardcodedOntology(
    name="hotpotqa_small_class_ontology",
    version="hotpotqa-small-1.0.0",
    classes=(
        OntologyClass("entity", "Entity", "Any identifiable graph item"),
        OntologyClass("agent", "Agent", "A person, group, or character that can act", "entity"),
        OntologyClass("person", "Person", "A human individual", "agent"),
        OntologyClass("organization", "Organization", "A company, institution, or group", "agent"),
        OntologyClass("place", "Place", "A geographic location or physical facility", "entity"),
        OntologyClass("work", "Work", "A creative, published, technical, or software work", "entity"),
        OntologyClass("product", "Product", "A produced good or service", "entity"),
        OntologyClass("event", "Event", "An occurrence, competition, or award", "entity"),
        OntologyClass("time_expression", "Time expression", "A date, year, or period", "entity"),
        OntologyClass("concept", "Concept", "A category, role, field, or abstract idea", "entity"),
        OntologyClass("biological_entity", "Biological entity", "A species, organism, or medical condition", "entity"),
        OntologyClass("substance", "Substance", "A chemical substance or drug", "entity"),
    ),
    relations=tuple(
        _project_relation(relation)
        for relation in HEAVY_REFINED_ONTOLOGY.relations.values()
    ),
)

SMALL_RELATION_BY_REFINED = {
    key: key for key in HEAVY_REFINED_ONTOLOGY.relations
}
