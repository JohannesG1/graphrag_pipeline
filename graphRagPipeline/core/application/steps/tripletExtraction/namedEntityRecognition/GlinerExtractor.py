from gliner import GLiNER
from typing import List


from objects import TextEntity
from steps.tripletExtraction.namedEntityRecognition.AbstractEntityExtractor import AbstractEntityExtractor

GLINER_LARGE = "urchade/gliner_large-v2.1"
GLINER_MEDIUM = "urchade/gliner_mediumv2.1"
GLINER_XLARGE = "knowledgator/gliner-x-large"


class GlinerEntityExtractor(AbstractEntityExtractor):
    def __init__(self, model):
        super().__init__()
        self.model = GLiNER.from_pretrained(model)
        self.gliner_labels = ["person", "organization", "location", "miscellaneous"]
        # objects.EntityType has no PER/ORG/LOC/MISC members, so these zero-shot
        # labels map onto the closest valid EntityType values.
        self.label_map = {
            "person": "PERSON",
            "organization": "ORGANIZATION",
            "location": "LOCATION",
            "miscellaneous": "OTHER"
        }

    def extract(self, text: str) -> List[TextEntity]:
        entities = []
        sentences = self.getSentences(text)
        for sentence in sentences:
            predictions = self.model.predict_entities(sentence, labels=self.gliner_labels)
            for pred in predictions:
                ent_text = pred["text"]
                predicted_label = pred["label"].lower()
                entity_type = self.label_map.get(predicted_label, "OTHER")
                lower_text = ent_text.lower()
                if lower_text.startswith(("the ", "a ", "an ")):
                    ent_text = ent_text.split(" ", 1)[1]
                entities.append(
                    TextEntity(
                        name=ent_text,
                        description=f"Confidence: {pred.get('score', 0.0):.2f}",
                        entityType=entity_type
                    )
                )
        return entities
