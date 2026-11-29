from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class OntologyClass:
    key: str
    label: str
    description: str
    parent: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class OntologyRelation:
    key: str
    label: str
    description: str
    domain: tuple[str, ...]
    range: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    symmetric: bool = False


class HardcodedOntology:
    """Validated, immutable ontology used by the indexing pipeline."""

    def __init__(
        self,
        *,
        name: str,
        version: str,
        classes: Iterable[OntologyClass],
        relations: Iterable[OntologyRelation],
        class_fallback: str = "entity",
        relation_fallback: str = "related_to",
    ) -> None:
        self.name = name.strip()
        self.version = version.strip()
        self.classes = _class_map(classes)
        self.relations = _relation_map(relations)
        self.class_fallback = normalize_identifier(class_fallback)
        self.relation_fallback = normalize_identifier(relation_fallback)
        self._validate()
        self._class_lookup = _term_lookup(self.classes.values())
        self._relation_lookup = _term_lookup(self.relations.values())

    def resolve_class(
        self, value: str, *, use_fallback: bool = True
    ) -> str | None:
        resolved = self._class_lookup.get(normalize_identifier(value))
        if resolved is not None or not use_fallback:
            return resolved
        return self.class_fallback

    def resolve_relation(
        self, value: str, *, use_fallback: bool = True
    ) -> str | None:
        resolved = self._relation_lookup.get(normalize_identifier(value))
        if resolved is not None or not use_fallback:
            return resolved
        return self.relation_fallback

    def lineage(self, value: str) -> list[str]:
        resolved = self.resolve_class(value)
        if resolved is None:
            return []
        result: list[str] = []
        current: str | None = resolved
        while current is not None:
            result.append(current)
            current = self.classes[current].parent
        return result

    def is_a(self, actual: str, expected: str) -> bool:
        resolved_actual = self.resolve_class(actual, use_fallback=False)
        resolved_expected = self.resolve_class(expected, use_fallback=False)
        return bool(
            resolved_actual
            and resolved_expected
            and resolved_expected in self.lineage(resolved_actual)
        )

    def accepts(
        self,
        relation: str,
        source_types: Iterable[str],
        target_types: Iterable[str],
    ) -> bool:
        relation_key = self.resolve_relation(relation, use_fallback=False)
        if relation_key is None:
            return False
        definition = self.relations[relation_key]
        sources = list(source_types) or [self.class_fallback]
        targets = list(target_types) or [self.class_fallback]
        direct = _matches_any(self, sources, definition.domain) and _matches_any(
            self, targets, definition.range
        )
        if direct or not definition.symmetric:
            return direct
        return _matches_any(self, targets, definition.domain) and _matches_any(
            self, sources, definition.range
        )

    def prompt_catalog(self) -> str:
        class_lines = [
            _class_prompt_line(item) for item in self.classes.values()
        ]
        relation_lines = [
            _relation_prompt_line(item) for item in self.relations.values()
        ]
        return "\n".join(
            ["Entity classes:", *class_lines, "Relation predicates:", *relation_lines]
        )

    def compact_prompt_catalog(self, descriptions: bool = True) -> str:
        """Derselbe Katalog fuer Aufgaben, die nur Schluessel und Signatur brauchen.

        Gegenueber `prompt_catalog` faellt weg, was ein Planer nicht lesen muss:
        die Aliasspalte (er soll exakte Schluessel nennen, und `resolve_class`
        loest einen Alias ohnehin erst nachtraeglich auf) und das Wort
        `symmetric`. Die Elternbeziehung steht als Einrueckung statt als
        `parent=`-Feld, die Signatur als `domain -> range`. Alle Schluessel
        bleiben enthalten - gekuerzt wird die Darstellung, nicht die Ontologie.

        `descriptions=False` streicht zusaetzlich die Beschreibungen. Das ist
        die kuerzeste Fassung, nimmt dem Modell aber die einzige Hilfe, mit der
        es zwischen benachbarten Praedikaten wie `written_by`, `created_by` und
        `produced_by` unterscheiden kann.

        Nicht fuer die Extraktion gedacht: die Indexierungsprompts benutzen
        `prompt_catalog`, und der bestehende Index wurde mit dessen Wortlaut
        gebaut.
        """
        children: dict[str, list[OntologyClass]] = {}
        roots: list[OntologyClass] = []
        for item in self.classes.values():
            if item.parent:
                children.setdefault(item.parent, []).append(item)
            else:
                roots.append(item)
        lines = ["Entity classes (indent = subclass of the line above):"]

        def walk(items: list[OntologyClass], depth: int) -> None:
            for item in items:
                lines.append("  " * depth + item.key + _comment(item, descriptions))
                walk(children.get(item.key, []), depth + 1)

        walk(roots, 0)
        lines.append("Relation predicates (key: domain -> range):")
        for relation in self.relations.values():
            lines.append(
                f"{relation.key}: {','.join(relation.domain)} -> "
                f"{','.join(relation.range)}{_comment(relation, descriptions)}"
            )
        return "\n".join(lines)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "class_fallback": self.class_fallback,
            "relation_fallback": self.relation_fallback,
            "class_count": len(self.classes),
            "relation_count": len(self.relations),
            "classes": [
                {
                    "key": item.key,
                    "label": item.label,
                    "description": item.description,
                    "parent": item.parent,
                    "aliases": list(item.aliases),
                }
                for item in self.classes.values()
            ],
            "relations": [
                {
                    "key": item.key,
                    "label": item.label,
                    "description": item.description,
                    "domain": list(item.domain),
                    "range": list(item.range),
                    "aliases": list(item.aliases),
                    "symmetric": item.symmetric,
                }
                for item in self.relations.values()
            ],
        }

    def _validate(self) -> None:
        if not self.name or not self.version:
            raise ValueError("Ontology name and version must be non-empty")
        if self.class_fallback not in self.classes:
            raise ValueError(f"Unknown class fallback: {self.class_fallback}")
        if self.relation_fallback not in self.relations:
            raise ValueError(f"Unknown relation fallback: {self.relation_fallback}")
        for key, item in self.classes.items():
            if item.parent is not None and item.parent not in self.classes:
                raise ValueError(f"Unknown parent {item.parent!r} for {key!r}")
            visited: set[str] = set()
            current: str | None = key
            while current is not None:
                if current in visited:
                    raise ValueError(f"Ontology cycle involving {key!r}")
                visited.add(current)
                current = self.classes[current].parent
        for key, item in self.relations.items():
            unknown = [
                value
                for value in (*item.domain, *item.range)
                if value not in self.classes
            ]
            if unknown:
                raise ValueError(f"Unknown class in relation {key!r}: {unknown}")


def normalize_identifier(value: str) -> str:
    cleaned = re.sub(r"[^\w]+", "_", (value or "").strip().casefold())
    return cleaned.strip("_")


def unique_phrases(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = re.sub(r"\s+", " ", str(value or "")).strip().strip("\"'`")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _class_map(values: Iterable[OntologyClass]) -> dict[str, OntologyClass]:
    result: dict[str, OntologyClass] = {}
    for value in values:
        key = normalize_identifier(value.key)
        if not key or key in result:
            raise ValueError(f"Invalid or duplicate ontology class: {value.key!r}")
        result[key] = OntologyClass(
            key=key,
            label=value.label.strip(),
            description=value.description.strip(),
            parent=normalize_identifier(value.parent) if value.parent else None,
            aliases=tuple(unique_phrases(value.aliases)),
        )
    return result


def _relation_map(
    values: Iterable[OntologyRelation],
) -> dict[str, OntologyRelation]:
    result: dict[str, OntologyRelation] = {}
    for value in values:
        key = normalize_identifier(value.key)
        if not key or key in result:
            raise ValueError(f"Invalid or duplicate ontology relation: {value.key!r}")
        result[key] = OntologyRelation(
            key=key,
            label=value.label.strip(),
            description=value.description.strip(),
            domain=tuple(normalize_identifier(item) for item in value.domain),
            range=tuple(normalize_identifier(item) for item in value.range),
            aliases=tuple(unique_phrases(value.aliases)),
            symmetric=value.symmetric,
        )
    return result


def _term_lookup(values: Iterable[OntologyClass | OntologyRelation]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        for candidate in (value.key, value.label, *value.aliases):
            normalized = normalize_identifier(candidate)
            previous = result.get(normalized)
            if previous is not None and previous != value.key:
                raise ValueError(
                    f"Ambiguous ontology alias {candidate!r}: {previous} and {value.key}"
                )
            result[normalized] = value.key
    return result


def _matches_any(
    ontology: HardcodedOntology,
    actual: Iterable[str],
    expected: Iterable[str],
) -> bool:
    return any(ontology.is_a(left, right) for left in actual for right in expected)


def _comment(item, descriptions: bool) -> str:
    description = getattr(item, "description", "")
    return f"  # {description}" if descriptions and description else ""


def _class_prompt_line(item: OntologyClass) -> str:
    parent = f"; parent={item.parent}" if item.parent else ""
    aliases = f"; aliases={', '.join(item.aliases)}" if item.aliases else ""
    return f"- {item.key}: {item.description}{parent}{aliases}"


def _relation_prompt_line(item: OntologyRelation) -> str:
    aliases = f"; aliases={', '.join(item.aliases)}" if item.aliases else ""
    symmetry = "; symmetric" if item.symmetric else ""
    return (
        f"- {item.key}: {item.description}; domain={','.join(item.domain)}; "
        f"range={','.join(item.range)}{aliases}{symmetry}"
    )


HEAVY_ONTOLOGY = HardcodedOntology(
    name="heavy_cross_domain_ontology",
    version="1.0.0",
    classes=(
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
        OntologyClass("educational_institution", "Educational institution", "A school, college, or university", "institution", ("university", "school", "college")),
        OntologyClass("government_organization", "Government organization", "A government, agency, or public authority", "institution", ("government agency",)),
        OntologyClass("sports_team", "Sports team", "An organized competitive sports team", "organization", ("club",)),
        OntologyClass("music_group", "Music group", "A band, orchestra, or musical ensemble", "organization", ("band", "orchestra")),
        OntologyClass("place", "Place", "A geographic or physical location", "entity", ("location",)),
        OntologyClass("geopolitical_entity", "Geopolitical entity", "A politically defined place", "place"),
        OntologyClass("country", "Country", "A sovereign state", "geopolitical_entity", ("nation",)),
        OntologyClass("city", "City", "A city, town, or municipality", "geopolitical_entity", ("town", "municipality")),
        OntologyClass("region", "Region", "A subnational or geographic region", "geopolitical_entity", ("state", "province")),
        OntologyClass("facility", "Facility", "A named building or constructed place", "place", ("building",)),
        OntologyClass("venue", "Venue", "A stadium, arena, theatre, or event location", "facility", ("stadium", "arena", "theatre")),
        OntologyClass("natural_place", "Natural place", "A natural geographic feature", "place", ("river", "mountain", "lake")),
        OntologyClass("work", "Work", "A published, creative, or technical work", "entity"),
        OntologyClass("creative_work", "Creative work", "A work of art or media", "work"),
        OntologyClass("film", "Film", "A motion picture", "creative_work", ("movie",)),
        OntologyClass("television_work", "Television work", "A television series, show, or episode", "creative_work", ("tv series", "tv show")),
        OntologyClass("book", "Book", "A published book, novel, or play", "creative_work", ("novel", "play")),
        OntologyClass("article", "Article", "A published article or academic paper", "creative_work", ("paper",)),
        OntologyClass("musical_work", "Musical work", "A recorded or composed musical work", "creative_work"),
        OntologyClass("album", "Album", "A music album or EP", "musical_work", ("record",)),
        OntologyClass("song", "Song", "A song or musical composition", "musical_work", ("track",)),
        OntologyClass("software", "Software", "A software system or application", "work", ("program", "application")),
        OntologyClass("product", "Product", "A produced good or service", "entity"),
        OntologyClass("event", "Event", "An occurrence situated in time", "entity", ("occurrence",)),
        OntologyClass("competition", "Competition", "A tournament, contest, race, or match", "event", ("tournament", "contest")),
        OntologyClass("award", "Award", "A prize, honor, or formal recognition", "event", ("prize", "honour")),
        OntologyClass("conflict", "Conflict", "A war, battle, or organized dispute", "event", ("war", "battle")),
        OntologyClass("scientific_event", "Scientific event", "A discovery, experiment, or scientific mission", "event", ("discovery", "experiment")),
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
        OntologyClass("disease", "Disease", "A disease, disorder, or medical condition", "biological_entity", ("condition", "disorder")),
        OntologyClass("chemical_substance", "Chemical substance", "A drug, element, or chemical compound", "entity", ("drug", "compound", "element")),
    ),
    relations=(
        OntologyRelation("related_to", "Related to", "A general grounded association", ("entity",), ("entity",), ("associated with",), True),
        OntologyRelation("part_of", "Part of", "Membership or compositional containment", ("entity",), ("entity",), ("belongs to", "component of")),
        OntologyRelation("located_in", "Located in", "Physical or geographic location", ("entity",), ("place",), ("situated in", "positioned in")),
        OntologyRelation("born_in", "Born in", "Place of birth", ("person",), ("place",), ("birth place", "born at")),
        OntologyRelation("died_in", "Died in", "Place of death", ("person",), ("place",), ("death place", "died at")),
        OntologyRelation("affiliated_with", "Affiliated with", "A general institutional affiliation", ("agent",), ("organization",), ("associated with organization",)),
        OntologyRelation("member_of", "Member of", "Membership in a group or organization", ("agent",), ("organization",), ("belongs to group", "joined")),
        OntologyRelation("employed_by", "Employed by", "Employment by an organization", ("person",), ("organization",), ("works for", "worked for")),
        OntologyRelation("founded_by", "Founded by", "Founding of an organization", ("organization",), ("person",), ("established by", "co-founded by")),
        OntologyRelation("created_by", "Created by", "Creation of a work", ("work",), ("agent",), ("made by", "originated by")),
        OntologyRelation("directed_by", "Directed by", "Direction of a creative work", ("creative_work",), ("person",), ("film direction",)),
        OntologyRelation("written_by", "Written by", "Authorship of a creative work", ("creative_work",), ("person",), ("authored by", "screenplay by")),
        OntologyRelation("performed_by", "Performed by", "Performance of a creative work", ("creative_work",), ("artist",), ("sung by", "acted by", "played by")),
        OntologyRelation("produced_by", "Produced by", "Production of a creative work", ("creative_work",), ("agent",), ("production by",)),
        OntologyRelation("published_by", "Published by", "Publication by an organization", ("creative_work",), ("organization",), ("publisher",)),
        OntologyRelation("released_in", "Released in", "Release at a date, year, or period", ("creative_work",), ("time_expression",), ("published in", "premiered in")),
        OntologyRelation("participated_in", "Participated in", "Participation in an event", ("agent",), ("event",), ("competed in", "appeared in")),
        OntologyRelation("won", "Won", "Receipt of an award or victory", ("entity",), ("award",), ("received", "winner of")),
        OntologyRelation("nominated_for", "Nominated for", "Nomination for an award", ("entity",), ("award",), ("nominee for",)),
        OntologyRelation("plays_for", "Plays for", "An athlete representing a sports team", ("athlete",), ("sports_team",), ("played for", "signed with")),
        OntologyRelation("educated_at", "Educated at", "Education at an institution", ("person",), ("educational_institution",), ("studied at", "graduated from")),
        OntologyRelation("holds_office", "Holds office", "A person holding a government role", ("person",), ("government_organization",), ("served in", "office in")),
        OntologyRelation("has_genre", "Has genre", "Genre classification of a creative work", ("creative_work",), ("genre",), ("genre", "classified as")),
        OntologyRelation("headquartered_in", "Headquartered in", "Headquarters or institutional base", ("organization",), ("place",), ("head office in", "based in")),
        OntologyRelation("capital_of", "Capital of", "A city serving as a political capital", ("city",), ("country", "region"), ("capital city of",)),
        OntologyRelation("uses", "Uses", "Use of a method, work, product, or resource", ("entity",), ("entity",), ("employs", "applies")),
        OntologyRelation("causes", "Causes", "A grounded causal influence", ("entity",), ("entity",), ("leads to", "results in")),
        OntologyRelation("treats", "Treats", "Treatment of a disease or condition", ("chemical_substance",), ("disease",), ("therapy for", "used against")),
        OntologyRelation("preceded_by", "Preceded by", "Temporal or ordinal predecessor", ("entity",), ("entity",), ("previously", "comes after")),
        OntologyRelation("same_as", "Same as", "Identity or exact equivalence", ("entity",), ("entity",), ("identical to", "also known as"), True),
    ),
)
