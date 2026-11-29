import spacy
from glirel import GLiREL

# Assuming these are your objects
from objects import Relation, TextEntity


class GLiRELRelationExtractor:
    def __init__(self, allowed_relations: list[str], threshold: float = 0.1):

        self.model = GLiREL.from_pretrained("jackboyla/glirel-large-v0")
        self.nlp = spacy.load("en_core_web_sm")

        self.allowed_relations = allowed_relations
        self.threshold = threshold

    def _find_token_indices(self, tokens: list[str], entity_text: str) -> tuple[int, int]:
        ent_doc = self.nlp(entity_text)
        ent_tokens = [t.text for t in ent_doc]
        ent_len = len(ent_tokens)

        for i in range(len(tokens) - ent_len + 1):
            if tokens[i:i + ent_len] == ent_tokens:
                # IMPORTANT: GLiREL expects INCLUSIVE end indices, so subtract 1
                return i, i + ent_len - 1
        return -1, -1




    def forward(self, text: str, entities: list[TextEntity]) -> list[Relation]:
        doc = self.nlp(text)
        tokens = [token.text for token in doc]
        ner = []
        for ent in entities:
            start_idx, end_idx = self._find_token_indices(tokens, ent.name)
            if start_idx != -1:
                ner.append([start_idx, end_idx, "ENTITY", ent.name])
        if len(ner) < 2:
            return []
        predictions = self.model.predict_relations(
            tokens,
            self.allowed_relations,
            threshold=self.threshold,
            ner=ner,
            top_k=5
        )
        found_relations: list[Relation] = []
        for pred in predictions:
            # You can lower self.threshold to 0.2 to ensure these pass
            if pred["score"] >= self.threshold:
                rel = Relation(
                    # Join the list of tokens back into a standard string
                    subject=" ".join(pred['head_text']),
                    predicate=pred['label'],
                    object=" ".join(pred['tail_text']),
                    description=""
                )
                found_relations.append(rel)

        return found_relations