from typing import Optional
import spacy

class AbstractEntityExtractor:

    def __init__(self):
        self.nlp_spacy = spacy.blank("en")
        self.nlp_spacy.add_pipe("sentencizer")

    def getSentences(self, text: str):
        doc = self.nlp_spacy(text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        return sentences
