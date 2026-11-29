from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from typing import List

from objects import TextEntity
from steps.tripletExtraction.namedEntityRecognition.AbstractEntityExtractor import AbstractEntityExtractor

BERT_BASE_NER = "dslim/bert-base-NER"
BERT_LARGE_NER = "dslim/bert-large-NER"
distilbert_NER = "dslim/distilbert-NER"

# dslim/*-NER predicts the CoNLL-2003 4-class scheme; objects.EntityType has no
# PER/ORG/LOC/MISC members, so these map onto the closest valid EntityType values.
_ENTITY_TYPE_MAP = {
    "PER": "PERSON",
    "ORG": "ORGANIZATION",
    "LOC": "LOCATION",
    "MISC": "OTHER",
}

class BertEntityExtractor(AbstractEntityExtractor):
    def __init__(self, model_name=BERT_BASE_NER):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)
        self.nlp = pipeline("ner", model=self.model, tokenizer=self.tokenizer, aggregation_strategy="simple")

    def extract(self, text: str) -> List[TextEntity]:
        entities = []
        sentences = self.getSentences(text)
        for sentence in sentences:
            predictions = self.nlp(sentence)
            for pred in predictions:
                ent_text = pred["word"]
                entity_type = _ENTITY_TYPE_MAP.get(pred["entity_group"], "OTHER")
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
