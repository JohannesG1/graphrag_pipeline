import dspy
from typing import List

from objects import TextEntity


class QuestionSeedEntities(dspy.Signature):
    """
    Extract retrieval seed entities and concepts from a question.

    Unlike conventional Named Entity Recognition, seed extraction includes
    both proper named entities and abstract phrases that may help retrieve,
    filter, or identify the answer.

    Every extracted seed must use exactly one of these entity types:

    - PERSON
      A named individual, fictional character, or identifiable person.

    - ORGANIZATION
      A named company, institution, agency, team, nonprofit, political party,
      band, media outlet, or organized group.

    - LOCATION
      A non-governmental physical or geographic location, such as a landmark,
      building, venue, region, river, or mountain.

    - GPE
      A geopolitical entity, such as a country, city, state, province,
      municipality, or politically governed place.

    - PRODUCT
      A named commercial product, service, model, software product, food item,
      vehicle, or consumer offering.

    - EVENT
      A named historical, cultural, political, sporting, or social event.

    - WORK_OF_ART
      The explicit title of a creative work, such as a book, film, song,
      album, television series, or game.

    - LAW
      A named law, regulation, treaty, legal case, constitutional provision,
      or formally named legal instrument.

    - LANGUAGE
      The name of a human or programming language.

    - NORP
      A nationality, ethnic group, religious group, political group,
      or ideological group.

    - DATE
      A calendar date, year, month, day, or relative date expression.

    - TIME
      A clock time or time-of-day expression.

    - MONEY
      A monetary amount or financial value.

    - PERCENT
      A percentage value.

    - QUANTITY
      A measured value with units, dimensions, weight, volume, distance,
      temperature, or another measurable unit.

    - ORDINAL
      An ordinal number or rank.

    - CARDINAL
      A cardinal number that does not fit a more specific numeric category.

    - OTHER
      An explicit abstract concept, descriptive constraint, answer category,
      genre, audience, narrative style, theme, relationship phrase, or entity
      class that is useful for retrieving the answer but does not fit another
      type.

      Examples:
      - "science fantasy"
      - "young adult"
      - "series"
      - "first person"
      - "companion books"
      - "enslaved worlds"
      - "alien species"

    Rules:

    1. Extract phrases useful for finding, filtering, or identifying the
       answer to the question.

    2. Extract both:
       - conventional named entities
       - explicit abstract concepts and constraints

    3. Use only the declared entity types. Do not create new types.

    4. Use OTHER for abstract retrieval concepts that do not naturally fit
       another declared type.

    5. Do not classify an unnamed category as WORK_OF_ART.
       For example:
       - "The Lord of the Rings" -> WORK_OF_ART
       - "series" -> OTHER
       - "companion books" -> OTHER

    6. Do not classify an audience such as "young adult" as NORP.
       Use OTHER unless it is actually a nationality, ethnicity, religion,
       political group, or ideology.

    7. Extract only phrases explicitly present in the question.

    8. Preserve the exact original spelling, capitalization, and punctuation.

    9. Do not infer the answer or add titles, authors, synonyms, expansions,
       or outside knowledge.

    10. Prefer the smallest meaningful phrase while preserving compound
        concepts.

        Keep:
        - "science fantasy"
        - "young adult"
        - "first person"
        - "alien species"

        Do not split:
        - "science fantasy" into "science" and "fantasy"
        - "first person" into separate words

    11. Separate phrases containing independent retrieval constraints.

        Example:
        "science fantasy young adult series"

        Extract:
        - "science fantasy"
        - "young adult"
        - "series"

    12. Remove unnecessary articles and surrounding question language.

        Prefer:
        - "companion books"

        Instead of:
        - "a set of companion books"

    13. Do not extract generic grammatical words such as:
        - "what"
        - "which"
        - "has"
        - "the"
        - "of"

    14. A relationship phrase may be extracted as OTHER when it contributes
        meaningful retrieval information.

        Example:
        - "narrating the stories of"

    15. Deduplicate identical repeated seeds.

    16. The description must explain only the role or context explicitly
        provided by the question.

    17. Use null for description when the question provides no useful context.

    Output only the structured entities matching the declared output schema.
    """

    question: str = dspy.InputField(
        desc="The question from which retrieval seed entities are extracted."
    )

    entities: List[TextEntity] = dspy.OutputField(
        desc=(
            "Named entities and abstract retrieval seeds explicitly present "
            "in the question. Each item must contain an exact source name, "
            "one of the permitted entity types, and an optional "
            "source-grounded description."
        )
    )


class QuestionSeedEntityExtractor(dspy.Module):

    def __init__(self):
        super().__init__()
        self.extraction = dspy.Predict(QuestionSeedEntities)

    def forward(self, question: str) -> List[TextEntity]:
        result = self.extraction(question=question)
        return result.entities

    def extract(self, question: str) -> List[TextEntity]:
        return self(question)

