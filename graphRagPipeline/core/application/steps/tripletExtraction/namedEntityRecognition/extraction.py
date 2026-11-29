import dspy
from typing import List

from dspy import Prediction

from objects import TextEntity, BaseTextEntity

NER_INSTRUCTIONS = """
    Perform Named Entity Recognition (NER) on the source text.
    Extract named entities and categorize them strictly into one of the following types:

    - PERSON: A named individual, fictional character, or identifiable person.
      Examples: "Meryl Streep", "Nelson Mandela", "Sherlock Holmes".

    - ORGANIZATION: A company, institution, agency, team, nonprofit, political party, band, media outlet, or other organized group.
      Examples: "Apple", "United Nations", "Pearl Jam".

    - LOCATION: A non-governmental physical or geographic location, including regions, landmarks, buildings, facilities, mountains, rivers, and venues.
     Examples: "Mount Everest", "Coors Field", "the Sahara".

    - GPE: A geopolitical entity, such as a country, city, state, province, municipality, or other place governed as a political unit.
    Examples: "Germany", "Berlin", "California".

    - PRODUCT: A named commercial product, service, model, software product, food item, vehicle, or consumer offering.
     Examples: "iPhone", "Windows 11", "Tesla Model 3".

    - EVENT
    A named historical, cultural, political, sporting, or social event.
    Examples: "World War II", "the Olympics", "Super Bowl LX"

    - WORK_OF_ART
    The title of a creative work, including books, films, songs, albums,
    paintings, TV series, games, and similar works.
    Examples: "The Great Gatsby", "Starry Night", "The Last of Us"

    - LAW
    A named law, regulation, treaty, legal case, constitutional provision,
    or formally named legal instrument.
    Examples: "GDPR", "The Clean Air Act", "Roe v. Wade"

    - LANGUAGE
    The name of a human or programming language.
    Examples: "English", "Arabic", "Python"

    - NORP
    A nationality, ethnic group, religious group, political group,
    or ideological group.
    Examples: "Dutch", "Buddhist", "Democrat"

    - DATE
    A calendar date, year, month, day, or relative date expression.
    Examples: "June 28, 2026", "Monday", "last year"

    - TIME
    A clock time or time-of-day expression.
    Examples: "3:30 PM", "noon", "midnight"

    - MONEY
    A monetary amount or financial value.
    Examples: "$25", "€1.5 million"

    - PERCENT
    A percentage value.
    Examples: "15%", "two percent"

    - QUANTITY
    A measured value with units, dimensions, weight, volume, distance,
    temperature, or another measurable unit.
    Examples: "10 km", "5 liters", "22°C"

    - ORDINAL
    An ordinal number or rank.
    Examples: "first", "42nd", "third place"

    - CARDINAL
    A cardinal number that does not fit a more specific numeric category.
    Examples: "three", "1,200"

    - OTHER
    A entity or abstract concept that does not fit any category above.
    Use only as a last resort.

    Rules:
    - Extract only entities explicitly present in the source text.
    - Preserve the exact original spelling, capitalization, and punctuation.
    - Keep boundaries exact. Do not include leading articles such as "the",
      "a", or "an" unless they are part of the official entity name.
    - Do not infer, normalize, expand abbreviations, or add outside knowledge.
    - Use GPE for countries, cities, states, provinces, and municipalities.
    - Use LOCATION for landmarks, buildings, venues, regions, rivers,
      mountains, and other non-political places.
    - For more abstract concepts such as genres use OTHER
    - Use null for description when the source does not provide useful context.
    - Do not invent descriptions or facts not supported by the source.
    - Deduplicate identical repeated mentions.

    Output only the structured entities matching the declared output schema.
""".strip()


def make_named_entities_signature(
    include_descriptions: bool,
) -> type[dspy.Signature]:
    entity_model = (
        TextEntity
        if include_descriptions
        else BaseTextEntity
    )
    description_instruction = (
        """
        For every entity, provide a short source-grounded description.
        Use null when the source provides no useful descriptive context.
        """
        if include_descriptions
        else
        """
        Do not generate entity descriptions.
        Return only the entity name and entity type.
        """
    )

    # A dynamic type is intentional here.
    entities_type = list[entity_model]  # type: ignore[valid-type]

    return dspy.make_signature(
        {
            "source_text": (
                str,
                dspy.InputField(
                    desc="The text from which named entities are extracted."
                ),
            ),
            "entities": (
                entities_type,
                dspy.OutputField(
                    desc="Named entities extracted from the source text."
                ),
            ),
        },
        instructions=f"{NER_INSTRUCTIONS}\n\n{description_instruction.strip()}",
        signature_name=(
            "NamedEntitiesWithDescriptions"
            if include_descriptions
            else "NamedEntitiesWithoutDescriptions"
        ),
    )


class NamedEntities(dspy.Signature):

    source_text: str = dspy.InputField(desc="The text from which named entities should be extracted.")
    entities: List[TextEntity] = dspy.OutputField(
        desc=(
        "Extracted named entities. Each item must include an exact source name, "
        "a valid entityType, and an optional source-grounded description."
    ))



class NerEntityLlmExtractor(dspy.Module):
    def __init__(self):
        super().__init__()
        self.retriesIfZeroLength = 2
        signature = make_named_entities_signature(include_descriptions=False)
        self.extraction = dspy.ChainOfThought(signature)

    def forward(self, text: str) -> List[BaseTextEntity]:
        attempts = 0
        while attempts <= self.retriesIfZeroLength:
            result: Prediction = self.extraction(source_text=text)
            if (len(result.entities) == 0):
                print(result.reasoning)
                attempts += 1
            else:
                return result.entities
        return []


class NerEntityLlmExtractorWithDescription(dspy.Module):
    def __init__(self):
        super().__init__()
        signature = make_named_entities_signature(include_descriptions=True)
        self.extraction = dspy.ChainOfThought(signature)

    def forward(self, text: str) -> List[TextEntity]:
        result = self.extraction(source_text=text)
        return result.entities

    def extract(self, text: str) -> List[TextEntity]:
        return self(text)
