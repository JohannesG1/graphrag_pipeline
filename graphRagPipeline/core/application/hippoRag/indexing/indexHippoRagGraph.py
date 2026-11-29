from objects import BaseTextEntity, TextChunk, FoundEntitiesAndRelationsInChunk, BaseRelation, Entity, Graph
from steps.structureEntities import structureData
from steps.tripletExtraction.namedEntityRecognition.extraction import NerEntityLlmExtractor
from steps.tripletExtraction.relationExtraction.relationsExtractor import RelationExtractor
from utils.embedding import getRemoteEmbedder
from typing import List
import dspy
from llm import get_llm_provider

class HippoRagIndexing ():
    def __init__(self):
        self.embeddingSvc = getRemoteEmbedder()
        self.entityExtractor: NerEntityLlmExtractor =  NerEntityLlmExtractor()
        self.relationExtractor: RelationExtractor = RelationExtractor(description=False)

    def createGraphFromText(self, textChunk: TextChunk):
        detectedEntities: List[BaseTextEntity] = self.entityExtractor(text=textChunk.text)
        relations: List[BaseRelation] = self.relationExtractor(text=textChunk.text, entities=detectedEntities)
        foundEntitiesInChunk = FoundEntitiesAndRelationsInChunk(entities=detectedEntities, relations=relations, textChunk=textChunk)
        de_duplicatedEntities: List[Entity] = structureData(entitiesAndRelationsInChunks=[foundEntitiesInChunk])
        if (len(de_duplicatedEntities) == 0):
            return Graph(foundEntitiesAndRelationsInChunks=[foundEntitiesInChunk], entities=de_duplicatedEntities,
                     communities=[], document=None)
        entities_with_embeddings = self._generate_embeddings(de_duplicatedEntities)
        return Graph(foundEntitiesAndRelationsInChunks=[foundEntitiesInChunk], entities=entities_with_embeddings,
                     communities=[], document=None)


    def _generate_embeddings (self, entities: List[Entity]) -> list[Entity]:

        embeddings = self.embeddingSvc.batch_encode_documents(documents=[str(entity) for entity in entities])
        for embedding, entity in zip(embeddings, entities):
            entity.embedding = embedding
        return entities


def get_HippoRagIndexing():
    return HippoRagIndexing()

if __name__ == "__main__":
    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    textchunk = TextChunk.createFromText(text="Estelle geht mit Lupo spazieren")
    h = HippoRagIndexing()
    h.createGraphFromText(textChunk=textchunk)
