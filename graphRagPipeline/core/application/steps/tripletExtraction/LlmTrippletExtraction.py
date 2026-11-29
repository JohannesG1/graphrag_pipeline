import dspy
from objects import TextEntity, Relation
from typing import List, Tuple

INSTRUCTIONS = """
Extract entities and factual subject-predicate-object triples from the source text.

Rules:
- Be faithful to the source text.
- Do not invent facts or entities not supported by the text.
- Extract entities first, then use those entities in the relations.
- Entities do not require relations.
- Every relation subject and object must match one of the extracted entity names exactly.
- Keep entity names concise and canonical.
- Prefer explicit facts over inferred ones.
- If something is ambiguous, omit it.
- CRITICAL: Subjects and objects MUST be single strings. Do NOT use lists or arrays (e.g., never output ['A', 'B']). Create separate relations instead.
- CRITICAL: Never leave a subject, predicate, or object as null/None. If a relation is incomplete, omit it entirely.
"""

class ExtractEntitiesAndRelations(dspy.Signature):
    __doc__ = INSTRUCTIONS
    source_text: str = dspy.InputField(desc="Source text")
    entities: List[str] = dspy.OutputField(desc="Entities found in the text.")
    relations: List[Relation] = dspy.OutputField(
        desc="Factual subject-predicate-object triples using only the extracted entities."
    )


class ExtractEntitiesAndRelationsWithDescription(dspy.Signature):
    __doc__ = INSTRUCTIONS
    source_text: str = dspy.InputField(desc="Source text")
    entities: List[TextEntity] = dspy.OutputField(desc="Entities found in the text, with a short description.")
    relations: List[Relation] = dspy.OutputField(
        desc="Factual subject-predicate-object triples using only the extracted entities."
    )

class SingleStepExtractEntitiesAndRelations(dspy.Module):

    def __init__(self, description: bool = False):
        super().__init__()
        self.description = description
        if description:
            self.extract = dspy.Predict(ExtractEntitiesAndRelationsWithDescription)
        else:
            self.extract = dspy.Predict(ExtractEntitiesAndRelations)

    def forward(self, text) -> Tuple[List[Relation], List[TextEntity]]:
        result = self.extract(source_text=text)
        allEntities = []
        if self.description:
            for entity in result.entities:
                allEntities.append(entity)
            for relation in result.relations:
                allNames = [ent.name for ent in allEntities]
                if relation.subject not in allNames:
                    allEntities.append(TextEntity(name=relation.subject, entityType=None, description=""))
                if relation.object not in allNames:
                    allEntities.append(TextEntity(name=relation.object, entityType=None, description=""))
        else:
            for entity in result.entities:
                allEntities.append(TextEntity(name=entity, entityType=None, description=""))
            for relation in result.relations:
                if relation.subject not in allEntities:
                    allEntities.append(TextEntity(name=relation.subject, entityType=None, description=""))
                if relation.object not in allEntities:
                    allEntities.append(TextEntity(name=relation.object, entityType=None, description=""))
        return result.relations, allEntities

