import spacy
from typing import List
from objects import TextEntity

SPACEY_LARGE = 'en_core_web_lg'
SPACEY_MED = 'en_core_web_md'
SPACEY_SMALL = 'en_core_web_sm'
SPACEY_OTHER = 'en_core_web_trf'

class SpaceyEntityExtractor:
    def __init__(self, model: str = 'en_core_web_md'):
        self.model = spacy.load(model)

        # objects.EntityType has no PER/ORG/LOC/MISC members, so spaCy's OntoNotes
        # labels are collapsed onto the closest valid EntityType values instead.
        self.label_map = {
            "PERSON": "PERSON",
            "ORG": "ORGANIZATION",
            "GPE": "LOCATION",
            "LOC": "LOCATION",
            "FAC": "LOCATION",
            "NORP": "OTHER",
            "EVENT": "OTHER",
            "WORK_OF_ART": "OTHER",
            "LAW": "OTHER",
            "LANGUAGE": "OTHER"
        }

    def extract(self, text: str) -> List[TextEntity]:
        entities = []
        doc = self.model(text)

        for ent in doc.ents:
            # Look up the mapped EntityType
            entity_type = self.label_map.get(ent.label_)

            # Only add the entity if it matches one of our 4 target classes
            if entity_type:
                ent_text = ent.text
                lower_text = ent_text.lower()
                if lower_text.startswith(("the ", "a ", "an ")):
                    ent_text = ent_text.split(" ", 1)[1]

                entities.append(
                    TextEntity(
                        name=ent_text,
                        description="",
                        entityType=entity_type
                    )
                )

        return entities
