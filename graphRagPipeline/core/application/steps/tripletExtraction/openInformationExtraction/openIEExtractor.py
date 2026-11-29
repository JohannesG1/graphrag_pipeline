import re
from typing import Iterable

import dspy
from pydantic import BaseModel, Field

from objects import (
    BaseRelation,
    BaseTextEntity,
    EntityType,
    FoundEntitiesAndRelationsInChunk,
    TextChunk,
)


class OpenIETriple(BaseModel):
    """A schemaless, source-grounded OpenIE triple."""

    subject: str = Field(description="Concise noun phrase used as the relation subject.")
    subjectType: EntityType = Field(
        default="OTHER",
        description="Entity type of the subject noun phrase.",
    )
    predicate: str = Field(description="Concise phrase describing the relation.")
    object: str = Field(description="Concise noun phrase used as the relation object.")
    objectType: EntityType = Field(
        default="OTHER",
        description="Entity type of the object noun phrase.",
    )


class OpenIEExtraction(BaseModel):
    """Validated OpenIE result before conversion to the graph input model."""

    triples: list[OpenIETriple] = Field(default_factory=list)


class ExtractOpenIETriples(dspy.Signature):
    """
    Extract a schemaless knowledge graph from the source text in one step.

    Return source-grounded subject-predicate-object triples. Subjects and
    objects are concise noun phrases. They may be named entities or general
    concepts such as "private FM radio station", "music portal", "news", or
    "neuroscience of Alzheimer's". Do not restrict triple endpoints to
    conventional named entities.

    Rules:

    1. Extract only facts explicitly supported by the source text.
    2. Prefer triples containing at least one salient named entity or concrete
       concept from the source text.
    3. Resolve pronouns to the noun phrase they refer to when the reference is
       unambiguous in the source text.
    4. Use the smallest meaningful noun phrase while preserving compound
       concepts and official names.
    5. Keep predicates concise, specific, and active where possible.
    6. Split coordinated facts into separate triples.
    7. Include useful concepts introduced by predicates or descriptions even
       when they would not be returned by conventional NER.
    8. Do not add outside knowledge, inferred causes, or unsupported aliases.
    9. Do not emit empty triples, self-relations, or duplicate triples.
    10. Preserve the spelling of subject and object phrases from the source
        text except when resolving a pronoun to an explicit source phrase.

    Classify every subject and object with exactly one of these types:

    - PERSON: Named individual, fictional character, or identifiable person.
    - ORGANIZATION: Company, institution, agency, team, nonprofit, political
      party, band, media outlet, or organized group.
    - LOCATION: Non-governmental geographic or physical location, landmark,
      building, venue, region, river, or mountain.
    - GPE: Country, city, state, province, municipality, or other politically
      governed place.
    - PRODUCT: Named commercial product, service, model, software product,
      food item, vehicle, website, portal, or consumer offering.
    - EVENT: Named historical, cultural, political, sporting, or social event.
    - WORK_OF_ART: Explicit title of a book, film, song, album, television
      series, game, or another creative work.
    - LAW: Named law, regulation, treaty, legal case, constitutional provision,
      or formally named legal instrument.
    - LANGUAGE: Name of a human or programming language.
    - NORP: Nationality, ethnic group, religious group, political group, or
      ideological group.
    - DATE: Calendar date, year, month, day, or relative date expression.
    - TIME: Clock time or time-of-day expression.
    - MONEY: Monetary amount or financial value.
    - PERCENT: Percentage value.
    - QUANTITY: Measured value with units, dimensions, weight, volume,
      distance, temperature, or another measurable unit.
    - ORDINAL: Ordinal number or rank.
    - CARDINAL: Cardinal number that does not fit a more specific numeric type.
    - OTHER: General noun phrase, abstract concept, category, occupation,
      attribute, relationship concept, or any useful OpenIE node that does not
      fit one of the types above.

    Type rules:

    - Use OTHER for free OpenIE concepts such as "private FM radio station",
      "music portal", "neuroscience", "news", or "young adult".
    - Do not force a general concept into PRODUCT, ORGANIZATION, or
      WORK_OF_ART merely because it participates in a relation.
    - Use the same type consistently when the same noun phrase occurs in
      multiple triples.

    Example:

    Source text:
    "Radio City is India's first private FM radio station. It launched the
    music portal PlanetRadiocity.com."

    Triples:
    - (Radio City [ORGANIZATION], located_in, India [GPE])
    - (Radio City [ORGANIZATION], is, private FM radio station [OTHER])
    - (Radio City [ORGANIZATION], launched, PlanetRadiocity.com [PRODUCT])
    - (PlanetRadiocity.com [PRODUCT], is, music portal [OTHER])
    """

    source_text: str = dspy.InputField(
        desc="Passage from which a schemaless knowledge graph is extracted."
    )
    triples: list[OpenIETriple] = dspy.OutputField(
        desc="Source-grounded OpenIE triples with noun-phrase endpoints."
    )


class OpenIETripletExtractor(dspy.Module):
    """Single-stage DSPy OpenIE extractor with graph-model adapters."""

    def __init__(self):
        super().__init__()
        self.extraction = dspy.ChainOfThought(ExtractOpenIETriples)

    def forward(self, text: str) -> OpenIEExtraction:
        if not text or not text.strip():
            return OpenIEExtraction()

        prediction = self.extraction(source_text=text)
        return OpenIEExtraction(
            triples=self.normalize_triples(prediction.triples),
        )

    def extract(self, text: str) -> OpenIEExtraction:
        return self(text)

    def extract_for_chunk(
            self,
            text_chunk: TextChunk,
    ) -> FoundEntitiesAndRelationsInChunk:
        extraction = self.extract(text_chunk.text)
        return self.to_graph_input(
            text_chunk=text_chunk,
            triples=extraction.triples,
        )

    @classmethod
    def normalize_triples(
            cls,
            triples: Iterable[OpenIETriple],
    ) -> list[OpenIETriple]:
        """Clean, validate, and deterministically deduplicate LLM output."""
        normalized: list[OpenIETriple] = []
        seen: set[tuple[str, str, str]] = set()

        for triple in triples or []:
            subject = cls._normalize_phrase(triple.subject)
            predicate = cls._normalize_predicate(triple.predicate)
            object_name = cls._normalize_phrase(triple.object)

            if not subject or not predicate or not object_name:
                continue
            if subject.casefold() == object_name.casefold():
                continue

            key = (
                subject.casefold(),
                predicate.casefold(),
                object_name.casefold(),
            )
            if key in seen:
                continue

            seen.add(key)
            normalized.append(
                OpenIETriple(
                    subject=subject,
                    subjectType=triple.subjectType,
                    predicate=predicate,
                    object=object_name,
                    objectType=triple.objectType,
                )
            )

        return normalized

    @classmethod
    def to_graph_input(
            cls,
            text_chunk: TextChunk,
            triples: Iterable[OpenIETriple],
    ) -> FoundEntitiesAndRelationsInChunk:
        """Convert OpenIE triples to the models consumed by structureData."""
        normalized_triples = cls.normalize_triples(triples)
        entities_by_key: dict[str, BaseTextEntity] = {}
        relations: list[BaseRelation] = []

        for triple in normalized_triples:
            for phrase, entity_type in (
                (triple.subject, triple.subjectType),
                (triple.object, triple.objectType),
            ):
                entity_key = f"{phrase}_{entity_type}"
                entities_by_key.setdefault(
                    entity_key,
                    BaseTextEntity(
                        name=phrase,
                        entityType=entity_type,
                    ),
                )

            relations.append(
                BaseRelation(
                    subject=triple.subject,
                    subjectType=triple.subjectType,
                    predicate=triple.predicate,
                    object=triple.object,
                    objectType=triple.objectType,
                )
            )

        return FoundEntitiesAndRelationsInChunk(
            entities=list(entities_by_key.values()),
            relations=relations,
            textChunk=text_chunk,
        )

    @staticmethod
    def _normalize_phrase(value: str) -> str:
        if not isinstance(value, str):
            return ""
        return re.sub(r"\s+", " ", value).strip().strip("\"'`")

    @staticmethod
    def _normalize_predicate(value: str) -> str:
        if not isinstance(value, str):
            return ""

        predicate = re.sub(r"\s+", " ", value).strip().casefold()
        predicate = re.sub(r"[^\w]+", "_", predicate, flags=re.UNICODE)
        predicate = predicate.strip("_")

        if predicate and predicate[0].isdigit():
            predicate = f"relation_{predicate}"

        return predicate
