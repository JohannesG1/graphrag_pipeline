"""Verfeinerte Heavy-Ontologie, aus den verworfenen Pfadschritten abgeleitet.

Grundlage: 350 endgueltig verworfene Schritte und 143 Fragen, an denen der
Fragetyp-Predictor scheitert, aus zwei Laeufen ueber je 2.000 HotpotQA-Fragen
(2026-08-31). `HEAVY_ONTOLOGY` bleibt unveraendert, damit beide Varianten
gepaart indexiert und verglichen werden koennen.

Entwurfsregel: Traegt die Zielklasse die Bedeutung, reicht **eine** Relation -
`has_type` unterscheidet Beruf, Genre und Taxon allein ueber die Zielklasse.
Traegt sie sie nicht, muss gespalten werden - `time_expression` sagt nicht, ob
ein Datum Geburt oder Tod meint, also gibt es `born_on` und `died_on` getrennt.

Gemessen gegen die verworfenen Schritte: Anteil der Klassenpaare, die
ueberhaupt ein spezifisches Praedikat verbindet, 52,9 % -> 97,4 %. Die mittlere
Zahl zulaessiger Praedikate je verbundenem Paar bleibt dabei 2,2 - die Abdeckung
steigt, die Mehrdeutigkeit je Paar nicht.
"""

from __future__ import annotations

from .ontology import (
    HardcodedOntology,
    OntologyClass,
    OntologyRelation,
)



REFINED_CLASSES = (
    OntologyClass("entity", "Entity", "Any identifiable graph item"),
    OntologyClass("agent", "Agent", "An actor capable of actions", "entity"),
    OntologyClass("person", "Person", "A human individual", "agent", ("human",)),
    OntologyClass("artist", "Artist", "A person creating or performing art", "person"),
    OntologyClass("actor", "Actor", "A screen or stage performer", "artist"),
    OntologyClass("director", "Director", "A director of a creative work", "artist"),
    OntologyClass("writer", "Writer", "An author or screenwriter", "artist", ("author",)),
    OntologyClass("musician", "Musician", "A performing or composing musician", "artist"),
    OntologyClass("singer", "Singer", "A vocal performer", "musician", ("vocalist",)),
    OntologyClass("scientist", "Scientist", "A researcher or scholar", "person", ("researcher",)),
    OntologyClass("athlete", "Athlete", "A competitive sportsperson", "person", ("player",)),
    OntologyClass("politician", "Politician", "A holder of political office", "person"),
    OntologyClass("organization", "Organization", "A formal group of agents", "agent"),
    OntologyClass("company", "Company", "A commercial organization", "organization", ("business",)),
    OntologyClass("institution", "Institution", "An established public or private body", "organization"),
    OntologyClass("educational_institution", "Educational institution", "A school, college, or university",
                  "institution", ("university", "school", "college")),
    OntologyClass("government_organization", "Government organization", "A government, agency, or public authority",
                  "institution", ("government agency",)),
    OntologyClass("sports_team", "Sports team", "An organized competitive sports team", "organization", ("club",)),
    OntologyClass("music_group", "Music group", "A band, orchestra, or musical ensemble", "organization",
                  ("band", "orchestra")),
    OntologyClass("place", "Place", "A geographic or physical location", "entity", ("location",)),
    OntologyClass("geopolitical_entity", "Geopolitical entity", "A politically defined place", "place"),
    OntologyClass("country", "Country", "A sovereign state", "geopolitical_entity", ("nation",)),
    OntologyClass("city", "City", "A city, town, or municipality", "geopolitical_entity", ("town", "municipality")),
    OntologyClass("region", "Region", "A subnational or geographic region", "geopolitical_entity",
                  ("state", "province")),
    OntologyClass("facility", "Facility", "A named building or constructed place", "place", ("building",)),
    OntologyClass("venue", "Venue", "A stadium, arena, theatre, or event location", "facility",
                  ("stadium", "arena", "theatre")),
    OntologyClass("natural_place", "Natural place", "A natural geographic feature", "place",
                  ("river", "mountain", "lake")),
    OntologyClass("work", "Work", "A published, creative, or technical work", "entity"),
    OntologyClass("creative_work", "Creative work", "A work of art or media", "work"),
    OntologyClass("film", "Film", "A motion picture", "creative_work", ("movie",)),
    OntologyClass("television_work", "Television work", "A television series, show, or episode", "creative_work",
                  ("tv series", "tv show")),
    OntologyClass("book", "Book", "A published book, novel, or play", "creative_work", ("novel", "play")),
    OntologyClass("article", "Article", "A published article or academic paper", "creative_work", ("paper",)),
    OntologyClass("musical_work", "Musical work", "A recorded or composed musical work", "creative_work"),
    OntologyClass("album", "Album", "A music album or EP", "musical_work", ("record",)),
    OntologyClass("song", "Song", "A song or musical composition", "musical_work", ("track",)),
    OntologyClass("software", "Software", "A software system or application", "work", ("program", "application")),
    OntologyClass("product", "Product", "A produced good or service", "entity"),
    OntologyClass("event", "Event", "An occurrence situated in time", "entity", ("occurrence",)),
    OntologyClass("competition", "Competition", "A tournament, contest, race, or match", "event",
                  ("tournament", "contest")),
    OntologyClass("award", "Award", "A prize, honor, or formal recognition", "event", ("prize", "honour")),
    OntologyClass("conflict", "Conflict", "A war, battle, or organized dispute", "event", ("war", "battle")),
    OntologyClass("scientific_event", "Scientific event", "A discovery, experiment, or scientific mission", "event",
                  ("discovery", "experiment")),
    OntologyClass("time_expression", "Time expression", "A temporal reference", "entity", ("time",)),
    OntologyClass("date", "Date", "A calendar date", "time_expression"),
    OntologyClass("year", "Year", "A calendar year", "time_expression"),
    OntologyClass("period", "Period", "A span or historical period", "time_expression", ("era",)),
    OntologyClass("concept", "Concept", "An abstract idea or category", "entity", ("topic",)),
    OntologyClass("discipline", "Discipline", "A field of study or practice", "concept", ("field",)),
    OntologyClass("genre", "Genre", "A stylistic or media category", "concept"),
    OntologyClass("language", "Language", "A natural or formal language", "concept"),
    OntologyClass("occupation", "Occupation", "A profession, role, or office", "concept", ("profession", "role")),
    OntologyClass("biological_entity", "Biological entity", "A living or biological item", "entity"),
    OntologyClass("species", "Species", "A biological species or organism class", "biological_entity", ("organism",)),
    OntologyClass("disease", "Disease", "A disease, disorder, or medical condition", "biological_entity",
                  ("condition", "disorder")),
    OntologyClass("chemical_substance", "Chemical substance", "A drug, element, or chemical compound", "entity",
                  ("drug", "compound", "element")),
    OntologyClass("taxon", "Taxon", "A biological classification such as a breed, genus, or family", "concept", ("breed", "genus", "family of species")),
    OntologyClass("position", "Position", "A named office or post a person holds", "concept", ("office", "post", "title")),
    OntologyClass("fictional_character", "Fictional character", "A character in a work of fiction", "entity", ("fictional character", "character")),
)


HEAVY_REFINED_ONTOLOGY = HardcodedOntology(
    name="heavy_refined_ontology",
    version="2.1.0",
    classes=REFINED_CLASSES,
    relations=(
        OntologyRelation("related_to", "Related to", "A general grounded association", ("entity",), ("entity",), ("associated with",), True),
        OntologyRelation("part_of", "Part of", "Membership or compositional containment", ("entity",), ("entity",), ("belongs to", "component of")),
        OntologyRelation("located_in", "Located in", "Physical or geographic location", ("entity",), ("place",), ("situated in", "positioned in", "head office in", "based in")),
        OntologyRelation("born_in", "Born in", "Place of birth", ("person",), ("place",), ("birth place", "born at")),
        OntologyRelation("died_in", "Died in", "Place of death", ("person",), ("place",), ("death place", "died at")),
        OntologyRelation("employed_by", "Employed by", "Employment by an organization", ("person",), ("organization",), ("works for", "worked for")),
        OntologyRelation("founded_by", "Founded by", "Founding of an organization", ("organization",), ("person",), ("established by", "co-founded by")),
        OntologyRelation("directed_by", "Directed by", "Direction of a creative work", ("creative_work",), ("person",), ("film direction",)),
        OntologyRelation("written_by", "Written by", "Authorship of a creative work", ("creative_work",), ("person",), ("authored by", "screenplay by")),
        OntologyRelation("produced_by", "Produced by", "Production of a creative work", ("creative_work",), ("agent",), ("production by",)),
        OntologyRelation("published_by", "Published by", "Publication by an organization", ("creative_work",), ("organization",), ("publisher",)),
        OntologyRelation("educated_at", "Educated at", "Education at an institution", ("person",), ("educational_institution",), ("studied at", "graduated from")),
        OntologyRelation("capital_of", "Capital of", "A city serving as a political capital", ("city",), ("country", "region"), ("capital city of",)),
        OntologyRelation("uses", "Uses", "Use of a method, work, product, or resource", ("entity",), ("entity",), ("employs", "applies")),
        OntologyRelation("causes", "Causes", "A grounded causal influence", ("entity",), ("entity",), ("leads to", "results in")),
        OntologyRelation("preceded_by", "Preceded by", "Temporal or ordinal predecessor", ("entity",), ("entity",), ("previously", "comes after")),
        OntologyRelation("same_as", "Same as", "Identity or exact equivalence", ("entity",), ("entity",), ("identical to", "also known as"), True),
        OntologyRelation("member_of", "Member of", "Membership in a group or organization", ("agent",), ("organization", "geopolitical_entity"), ("belongs to group", "joined", "played for", "signed with", "affiliated with", "represents")),
        OntologyRelation("created_by", "Created by", "Creation of a work", ("work", "product", "facility"), ("agent",), ("made by", "originated by")),
        OntologyRelation("performed_by", "Performed by", "Performance of a creative work", ("creative_work",), ("agent",), ("sung by", "acted by", "played by")),
        OntologyRelation("participated_in", "Participated in", "Participation in an event", ("agent", "work"), ("event",), ("competed in", "took part in", "fought in")),
        OntologyRelation("won", "Won", "Receipt of an award or victory", ("agent", "work"), ("event",), ("received", "winner of")),
        OntologyRelation("nominated_for", "Nominated for", "Nomination for an award", ("agent", "work"), ("event",), ("nominee for",)),
        OntologyRelation("holds_position", "Holds position", "A position or office a person holds", ("person",), ("position", "government_organization"), ("served as", "office held", "elected as")),
        OntologyRelation("has_type", "Has type", "The category, genre, occupation, or classification of an entity", ("entity",), ("concept",), ("genre", "classified as", "kind of", "profession", "occupation of")),
        OntologyRelation("born_on", "Born on", "Date of birth", ("person",), ("time_expression",), ("date of birth", "birth year")),
        OntologyRelation("died_on", "Died on", "Date of death", ("person",), ("time_expression",), ("date of death", "death year")),
        OntologyRelation("dated_on", "Dated on", "The defining date of a work, organization, event, or product", ("work", "organization", "event", "product", "facility"), ("time_expression",), ("released in", "founded in", "took place in", "premiered in", "opened in")),
        OntologyRelation("collaborated_with", "Collaborated with", "Joint work between two agents", ("agent",), ("agent",), ("worked with", "co-created with"), True),
        OntologyRelation("based_on", "Based on", "A work adapted or derived from another work", ("creative_work",), ("work",), ("adapted from", "adaptation of")),
        OntologyRelation("spouse_of", "Spouse of", "Marriage between two people", ("person",), ("person",), ("wife of", "husband of", "married to"), True),
        OntologyRelation("parent_of", "Parent of", "Parenthood; the incoming direction reaches the parent", ("person",), ("person",), ("father of", "mother of", "child of")),
        OntologyRelation("citizen_of", "Citizen of", "Citizenship or nationality", ("person",), ("country",), ("nationality", "country of citizenship")),
        OntologyRelation("appears_in", "Appears in", "A character or person appearing in a creative work", ("entity",), ("creative_work",), ("present in work", "featured in")),
    ),
)
