from objects import Relation, TextChunk, TextEntity
from typing import List, Tuple


class TripletExtraction:
    def __init__(self):
        pass

    def extract (self, chunk: TextChunk) -> Tuple[List[Relation], List[TextEntity]]:
        pass

class ExtractTripletsSingleStep(TripletExtraction):

    def __init__(self, extractor):
        super().__init__()
        self.singleStepExtractor = extractor

    def extract (self, chunk: TextChunk) -> Tuple[List[Relation], List[TextEntity]]:
        result: Tuple[List[Relation], List[TextEntity]] = self.singleStepExtractor.extract(chunk.text)
        return result


class ExtractTripletsSingleStepLLM(TripletExtraction):

    def __init__(self, extractor):
        super().__init__()
        self.singleStepExtractor = extractor

    def extract(self, chunk: TextChunk) -> Tuple[List[Relation], List[TextEntity]]:
        result: Tuple[List[Relation], List[TextEntity]] = self.singleStepExtractor(chunk.text)
        return result


class MultiStepExtractor(TripletExtraction):
    def __init__(self, entityExtractor, relationExtractor):
        super().__init__()
        self.entityExtractor = entityExtractor
        self.relationExtractor = relationExtractor

    def extract (self, chunk: TextChunk) -> Tuple[List[Relation], List[TextEntity]]:
        textEntities: List[TextEntity] = self.entityExtractor.extract(text=chunk.text)
        relations: List[Relation] = self.relationExtractor(text=chunk.text, entities=textEntities)
        return relations, textEntities