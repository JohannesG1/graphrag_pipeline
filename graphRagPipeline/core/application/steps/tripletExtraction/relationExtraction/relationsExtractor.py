import dspy

from objects import Relation, TextEntity, RelationRef, BaseTextEntity, BaseRelation

DESCRIPTIONRULE = "3. Write a brief description explaining the context of the relationship as mentioned in the text."

BASE_INSTRUCTION = """
    Carefully analyze the source text and identify relationships between the provided entities.
    For each relationship:
    1. Identify the subject and object using their index in the 'entities' list.
    2. Define a clear predicate that captures the essence of the relationship.
    """

INSTRUCTION_WITH_DESCRIPTION = BASE_INSTRUCTION + DESCRIPTIONRULE

RULES_INSTRUCTION = """
    Rules:
    - Use ONLY the provided entity indices.
    - Do not invent entities.
    - Be as specific as possible with predicates.
    - Only extract relationships that are clearly supported by the text.
""".strip()


class ExtractTextRelations(dspy.Signature):
    source_text: str = dspy.InputField()
    entities: list[TextEntity] = dspy.InputField(
        desc="Allowed entities with fixed positions in the list"
    )
    relations: list[RelationRef] = dspy.OutputField()


def _doeEntitiesInRelationExist(relation: Relation, names: list[str]):
    return relation.subject in names and relation.object in names


def make_predicate_detection_signature(include_descriptions: bool) -> type[dspy.Signature]:
    description_instruction = (
        INSTRUCTION_WITH_DESCRIPTION
        if include_descriptions
        else
        BASE_INSTRUCTION
    )
    rules = RULES_INSTRUCTION
    completeInstruction = description_instruction + rules
    inputEntityType: type = list[TextEntity if include_descriptions else BaseTextEntity]
    outputRelationType: type = list[Relation if include_descriptions else BaseRelation]
    withDescriptionSignatureTitle = "ExtractTextRelationsWithDescription" if include_descriptions else "ExtractTextRelations"
    signature = {
        "source_text": (
            str,
            dspy.InputField(
                desc="The text from which the relations are extracted."
            ),
        ),
        "entities": (
            inputEntityType,
            dspy.InputField(
                desc="Entities that are found in the text")
        ),
        "relations": (
            outputRelationType, dspy.OutputField(desc="Found Relations")
        )
    }
    return dspy.make_signature(signature=signature, instructions=completeInstruction, signature_name=withDescriptionSignatureTitle)


class RelationExtractor(dspy.Module):
    def __init__(self, description: bool = True):
        super().__init__()
        signature = make_predicate_detection_signature(include_descriptions=description)
        self.extraction = dspy.ChainOfThought(signature)

    def forward (self, text: str, entities: list[TextEntity|BaseTextEntity]) -> list[Relation|BaseRelation]:
        result = self.extraction(source_text=text, entities=entities)
        return result.relations


    # def forward(self, text: str, entities: list[TextEntity]) -> list[Relation]:
    #     result = self.extraction(source_text=text, entities=entities)
    #     found_relations: list[Relation] = []
    #
    #     for rel in result.relations:
    #         if 0 <= rel.subject_idx < len(entities) and 0 <= rel.object_idx < len(entities):
    #             found_relations.append(
    #                 Relation(
    #                     subject=entities[rel.subject_idx].name,
    #                     subjectType=entities[rel.subject_idx].entityType,
    #                     predicate=str(rel.predicate).lower().replace(" ", "_"),
    #                     object=entities[rel.object_idx].name,
    #                     description=rel.description,
    #                     objectType=entities[rel.object_idx].entityType
    #                 )
    #             )
    #         else:
    #             print(f"detected invalid entity index {rel}")
    #
    #     return found_relations
