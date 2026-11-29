"""Additive relation variant of Refined 2.1 with one additional entity class.

Each new predicate denotes a fact that the existing specific predicates cannot
express without changing its meaning. The original ontology remains available
as an independent comparison baseline.
"""

from __future__ import annotations

from .ontology import HardcodedOntology, OntologyClass, OntologyRelation
from .ontology_refined import HEAVY_REFINED_ONTOLOGY


REFINED_EXTENDED_CLASSES = (
    OntologyClass(
        "material", "Material", "A physical material used to make an item",
        "entity", ("raw material",),
    ),
)


REFINED_EXTENDED_RELATIONS = (
    OntologyRelation(
        "sibling_of", "Sibling of", "Two people who are siblings",
        ("person",), ("person",), ("brother of", "sister of"), True,
    ),
    OntologyRelation(
        "portrayed_by", "Portrayed by", "An actor portraying a fictional character",
        ("fictional_character",), ("person",), ("played by actor", "acted by actor"),
    ),
    OntologyRelation(
        "influenced_by", "Influenced by", "An agent or work influenced by another agent or work",
        ("agent", "work"), ("agent", "work"), ("inspired by", "influence of"),
    ),
    OntologyRelation(
        "owned_by", "Owned by", "Ownership of an organization, work, product, or facility",
        ("organization", "work", "product", "facility"), ("agent",),
        ("property of", "belongs to owner"),
    ),
    OntologyRelation(
        "organized_by", "Organized by", "An agent organizing an event",
        ("event",), ("agent",), ("hosted by", "staged by"),
    ),
    OntologyRelation(
        "sponsored_by", "Sponsored by", "An agent providing sponsorship for an event",
        ("event",), ("agent",), ("backed by sponsor",),
    ),
    OntologyRelation(
        "about", "About", "The subject or topic discussed by a work",
        ("work",), ("entity",), ("subject of work", "work about"),
    ),
    OntologyRelation(
        "in_language", "In language", "The language of a work",
        ("work",), ("language",), ("written in language", "original language of work"),
    ),
    OntologyRelation(
        "official_language", "Official language", "An official language of a geopolitical entity",
        ("geopolitical_entity",), ("language",), ("official language of",),
    ),
    OntologyRelation(
        "led_by", "Led by", "A person leading an organization",
        ("organization",), ("person",), ("headed by", "leader of organization"),
    ),
    OntologyRelation(
        "lived_in", "Lived in", "A person's place of residence",
        ("person",), ("place",), ("resided in", "resident of"),
    ),
    OntologyRelation(
        "speaks_language", "Speaks language", "A language spoken by a person",
        ("person",), ("language",), ("speaks", "fluent in"),
    ),
    OntologyRelation(
        "died_of", "Died of", "A disease that caused a person's death",
        ("person",), ("disease",), ("cause of death", "died from"),
    ),
    OntologyRelation(
        "studied_field", "Studied field", "A discipline studied or researched by a person",
        ("person",), ("discipline",), ("researched field", "field of study"),
    ),
    OntologyRelation(
        "subsidiary_of", "Subsidiary of", "A company's parent organization",
        ("company",), ("organization",), ("subsidiary company of",),
    ),
    OntologyRelation(
        "place_of_founding", "Place of founding", "The place where an organization was founded",
        ("organization",), ("place",), ("established in place",),
    ),
    OntologyRelation(
        "operates_in", "Operates in", "A place where an organization operates",
        ("organization",), ("place",), ("active in region",),
    ),
    OntologyRelation(
        "dissolved_on", "Dissolved on", "The date when an organization ceased to exist",
        ("organization",), ("time_expression",), ("disbanded in", "closed in"),
    ),
    OntologyRelation(
        "sequel_to", "Sequel to", "A creative work continuing an earlier creative work",
        ("creative_work",), ("creative_work",), ("continuation of",),
    ),
    OntologyRelation(
        "translated_from", "Translated from", "A translation derived from another creative work",
        ("creative_work",), ("creative_work",), ("translation of",),
    ),
    OntologyRelation(
        "set_in", "Set in", "A place or period in which a creative work is set",
        ("creative_work",), ("place", "time_expression"), ("story set in",),
    ),
    OntologyRelation(
        "published_on", "Published on", "The publication date of a creative work",
        ("creative_work",), ("time_expression",), ("publication date",),
    ),
    OntologyRelation(
        "distributed_by", "Distributed by", "An organization distributing a creative work",
        ("creative_work",), ("organization",), ("film distributor",),
    ),
    OntologyRelation(
        "filmed_in", "Filmed in", "A place where a film or television work was filmed",
        ("film", "television_work"), ("place",), ("shot in", "filming location"),
    ),
    OntologyRelation(
        "composed_by", "Composed by", "The composer of a musical work",
        ("musical_work",), ("person",), ("music by", "composition by"),
    ),
    OntologyRelation(
        "held_in", "Held in", "The place where an event was held",
        ("event",), ("place",), ("event held at", "event venue"),
    ),
    OntologyRelation(
        "conferred_by", "Conferred by", "An agent granting an award",
        ("award",), ("agent",), ("awarded by", "prize granted by"),
    ),
    OntologyRelation(
        "borders", "Borders", "Two adjacent geopolitical entities sharing a boundary",
        ("geopolitical_entity",), ("geopolitical_entity",), ("shares border with",), True,
    ),
    OntologyRelation(
        "flows_into", "Flows into", "A natural watercourse flowing into another feature",
        ("natural_place",), ("natural_place",), ("empties into",),
    ),
    OntologyRelation(
        "named_after", "Named after", "An entity named in honor of a person, place, or event",
        ("place", "organization", "work", "product"), ("person", "place", "event"),
        ("namesake", "named for"),
    ),
    OntologyRelation(
        "sister_city_of", "Sister city of", "Two cities with a formal twinning agreement",
        ("city",), ("city",), ("twinned with",), True,
    ),
    OntologyRelation(
        "started_on", "Started on", "The start date of an event",
        ("event",), ("time_expression",), ("began on", "event began in"),
    ),
    OntologyRelation(
        "ended_on", "Ended on", "The end date of an event",
        ("event",), ("time_expression",), ("concluded on", "event ended in"),
    ),
    OntologyRelation(
        "treats", "Treats", "A drug or product used to treat a disease",
        ("chemical_substance", "product"), ("disease",), ("therapy for",),
    ),
    OntologyRelation(
        "inhabits", "Inhabits", "A place naturally inhabited by a species",
        ("species",), ("place",), ("found in habitat",),
    ),
    OntologyRelation(
        "manufactured_by", "Manufactured by", "An organization manufacturing a product",
        ("product",), ("organization",), ("maker of product",),
    ),
    OntologyRelation(
        "made_of", "Made of", "A material or substance composing a product or facility",
        ("product", "facility"), ("material", "chemical_substance"),
        ("constructed from", "composed of material"),
    ),
    OntologyRelation(
        "runs_on", "Runs on", "A platform or product required to run software",
        ("software",), ("software", "product"), ("compatible with platform",),
    ),
    OntologyRelation(
        "discovered_by", "Discovered by", "A person credited with a discovery",
        ("scientific_event", "species", "chemical_substance"), ("person",),
        ("discoverer",),
    ),
)


HEAVY_REFINED_EXTENDED_ONTOLOGY = HardcodedOntology(
    name="heavy_refined_extended_ontology",
    version="2.3.0",
    classes=(
        *HEAVY_REFINED_ONTOLOGY.classes.values(),
        *REFINED_EXTENDED_CLASSES,
    ),
    relations=(
        *HEAVY_REFINED_ONTOLOGY.relations.values(),
        *REFINED_EXTENDED_RELATIONS,
    ),
)
