from EntityRelationExtraction import get_EntityRelationService, EntityRelationService
from steps.chunking import get_chunker, Chunker
from objects import Document, Graph, Entity, TextChunk
from steps.structureEntities import structureData
from typing import List
from utils.embedding import Embedder, getRemoteEmbedder


class GraphCreationService:

    def __init__(self, chunker: Chunker, entityRelationService: EntityRelationService, embeddingService: Embedder):
        self.chunker: Chunker = chunker
        self.entityRelationService: EntityRelationService = entityRelationService
        self.localEmbeddingService: Embedder = embeddingService

    def createGraph(self, document: Document) -> Graph:
        from steps.CommunityCreation import findCommunities

        chunks = self.chunker.chunkTextAndCreateEmbedding(text=document.text, documentName=document.name)
        foundEntitiesAndRelationsInChunks = self.entityRelationService.extractTripplets(chunks=chunks)
        entities: List[Entity] = structureData(foundEntitiesAndRelationsInChunks)
        communities = findCommunities(entities=entities)
        return Graph(foundEntitiesAndRelationsInChunks=foundEntitiesAndRelationsInChunks, entities=entities,
                     communities=communities, document=document)


    def createGraphFromChunk(self, chunk: TextChunk, extractCommunities: bool = False,
                             calculateEmbeddingsForRelations: bool = False,
                             calculateEmbeddingsForEntities: bool = True) -> Graph:
        foundEntitiesAndRelationsInChunks = self.entityRelationService.extractTrippletsForChunk(chunk=chunk)
        entities: List[Entity] = structureData([foundEntitiesAndRelationsInChunks])
        if entities is None:
            return Graph.empty()
        entities = self._handleEntityEmbeddingCreation(calculateEmbeddingsForEntities, entities)
        entities = self._handleRelationEmbeddingCreation(calculateEmbeddingsForRelations, entities)
        communities = self._handleCommunityCreationIfRequired(extractCommunities, entities)

        return Graph(foundEntitiesAndRelationsInChunks=[foundEntitiesAndRelationsInChunks], entities=entities,
                     communities=communities, document=None)

    def createGraphFromText(self, text: str, extractCommunities: bool = False, createEmbedding=True) -> Graph:
        chunk = TextChunk(text=text, chunkNr=0, document="",
                          embedding=self.chunker.createEmbedding(text=text) if createEmbedding else [])
        return self.createGraphFromChunk(chunk=chunk, extractCommunities=extractCommunities)

    def _handleRelationEmbeddingCreation(self, createEmbeddings, entities: List[Entity]):
        if createEmbeddings:
            for entity in entities:
                for relation in entity.relations:
                    relation.embedding = self.localEmbeddingService.encode_document(document=relation.description)
        return entities

    def _handleCommunityCreationIfRequired(self, extractCommunities, entities: List[Entity]):
        if extractCommunities:
            from steps.CommunityCreation import findCommunities

            return findCommunities(entities=entities)
        else:
            return []

    def _handleEntityEmbeddingCreation(self, createEmbeddings, entities: List[Entity]):
        if createEmbeddings:
            for entity in entities:
                entity.embedding = self.localEmbeddingService.encode_document(document='\n'.join(entity.descriptions))
        return entities


def get_GraphCreationService(
) -> GraphCreationService:
    return GraphCreationService(
        chunker=get_chunker(),
        entityRelationService=get_EntityRelationService(),
        embeddingService=getRemoteEmbedder(),
    )
