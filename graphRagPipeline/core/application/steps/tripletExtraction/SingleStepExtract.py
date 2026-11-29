from typing import Tuple, List, Set
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from objects import TextChunk, Relation, TextEntity


def extract_triplets(text: str) -> Tuple[List[Relation], List[TextEntity]]:
    relations: List[Relation] = []
    entities: List[TextEntity] = []

    # Track uniqueness
    seen_relations: Set[Tuple[str, str, str]] = set()
    seen_entities: Set[str] = set()

    predicate, subject, object_ = '', '', ''
    text = text.strip()
    current = 'x'

    def save_triplet(sub: str, pred: str, obj: str):
        sub, pred, obj = sub.strip(), pred.strip(), obj.strip()
        if not sub or not pred or not obj:
            return
        rel_key = (sub, pred, obj)
        if rel_key not in seen_relations:
            seen_relations.add(rel_key)
            relations.append(Relation(subject=sub, predicate=pred, object=obj, description=""))
        if sub not in seen_entities:
            seen_entities.add(sub)
            entities.append(TextEntity(name=sub, entityType=None, description=None))
        if obj not in seen_entities:
            seen_entities.add(obj)
            entities.append(TextEntity(name=obj, entityType=None, description=None))

    for token in text.replace("<s>", "").replace("<pad>", "").replace("</s>", "").split():
        if token == "<triplet>":
            current = 't'
            if predicate != '':
                save_triplet(subject, predicate, object_)
                predicate = ''
            subject = ''
        elif token == "<subj>":
            current = 's'
            if predicate != '':
                save_triplet(subject, predicate, object_)
            object_ = ''
        elif token == "<obj>":
            current = 'o'
            predicate = ''
        else:
            if current == 't':
                subject += ' ' + token
            elif current == 's':
                object_ += ' ' + token
            elif current == 'o':
                predicate += ' ' + token
    if subject != '' and predicate != '' and object_ != '':
        save_triplet(subject, predicate, object_)

    return relations, entities


class SingleStepExtractor:

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("Babelscape/rebel-large")
        self.gen_kwargs = {
            "max_length": 256,
            "length_penalty": 0,
            "num_beams": 3,
            "num_return_sequences": 3,
        }

    def extract(self, text) -> Tuple[List[Relation], List[TextEntity]]:
        model_inputs = self.tokenizer(text, max_length=256, padding=True, truncation=True, return_tensors='pt')
        generated_tokens = self.model.generate(
            model_inputs["input_ids"].to(self.model.device),
            attention_mask=model_inputs["attention_mask"].to(self.model.device),
            **self.gen_kwargs,
        )
        decoded_preds = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=False)
        all_relations: List[Relation] = []
        all_entities: List[TextEntity] = []
        seen_rel_keys: Set[Tuple[str, str, str]] = set()
        seen_ent_names: Set[str] = set()

        for sentence in decoded_preds:
            rels, ents = extract_triplets(sentence)
            for r in rels:
                rel_key = (r.subject, r.predicate, r.object)
                if rel_key not in seen_rel_keys:
                    seen_rel_keys.add(rel_key)
                    all_relations.append(r)
            for e in ents:
                if e.name not in seen_ent_names:
                    seen_ent_names.add(e.name)
                    all_entities.append(e)

        return all_relations, all_entities


def getText () -> str:
    return """Kochlöffel

    Artikel
    Diskussion

    Lesen
    Bearbeiten
    Quelltext bearbeiten
    Versionsgeschichte

Werkzeuge

Erscheinungsbild
Text

    Klein
    Standard
    Groß

Breite

    Standard
    Breit

Farbe (Beta)

    Automatisch
    Hell
    Dunkel

Dieser Artikel beschreibt das Küchengerät Kochlöffel. Für die gleichnamige Fast-Food-Kette siehe Kochlöffel (Schnellrestaurant).
Kochlöffel
Spezieller Kochlöffel für Risotto-Gerichte

Der Kochlöffel (im Schweizerdeutschen auch Kelle oder Holzkelle genannt) ist ein Küchengerät zum Umrühren von Suppen und anderen Speisen, um die Zutaten zu mischen und ein Anbrennen oder Verklumpen während der Zubereitung zu vermeiden. Auch dient er zum Aufnehmen von Flüssigkeiten und weichen Speisen zum Zwecke des Kostens. Er besteht aus einer flachen Schale mit Stiel in unterschiedlichen Längen, passend zum jeweils verwendeten Topf. Oft besitzt der Kochlöffel eine spitz zulaufende Ecke, um besser in die Unterkante des Kochtopfes gelangen zu können. Die Variante mit Loch wird auch Rührlöffel oder Lochkelle genannt.

Die Kochlöffel waren früher stets aus Holz (meist Ahorn), heute gibt es sie in vielen Formen und Farben auch aus Kunststoff.

Manchmal zieren Kochmütze und Kochlöffel die Fassade eines Restaurants, um anzuzeigen, dass dort warme Küche geboten wird. Die große Wäsche, die früher noch in wannengroßen Kübeln gekocht wurde, wurde ebenfalls mit einem etwa 1,20 m langen hölzernen Kochlöffel umgewendet, gerührt und herausgenommen.
"""

if __name__ == "__main__":
    text = getText()
    relations, entities = SingleStepExtractor().extract(TextChunk(text=text, chunkNr=1, document="1", embedding=None))
    print(entities)
    print(relations)