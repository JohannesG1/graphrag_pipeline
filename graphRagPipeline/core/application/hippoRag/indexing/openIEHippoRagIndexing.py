from objects import Entity, Graph, TextChunk
from steps.structureEntities import structureData
from steps.tripletExtraction.openInformationExtraction.openIEExtractor import (
    OpenIETripletExtractor,
)
from utils.embedding import Embedder, getRemoteEmbedder


class OpenIEHippoRagIndexing:
    """Alternative HippoRAG indexer using one single-stage OpenIE call."""

    def __init__(
            self,
            open_ie_extractor: OpenIETripletExtractor | None = None,
            embedding_service: Embedder | None = None,
    ):
        self.open_ie_extractor = open_ie_extractor or OpenIETripletExtractor()
        self.embedding_service = embedding_service or getRemoteEmbedder()

    def createGraphFromText(self, textChunk: TextChunk) -> Graph:
        found_entities_and_relations = self.open_ie_extractor.extract_for_chunk(
            text_chunk=textChunk,
        )
        entities = structureData(
            entitiesAndRelationsInChunks=[found_entities_and_relations],
        )

        if entities:
            self._generate_embeddings(entities)

        return Graph(
            foundEntitiesAndRelationsInChunks=[found_entities_and_relations],
            entities=entities,
            communities=[],
            document=None,
        )

    def _generate_embeddings(self, entities: list[Entity]) -> list[Entity]:
        embeddings = self.embedding_service.batch_encode_documents(
            documents=[entity.entityName for entity in entities],
        )
        for entity, embedding in zip(entities, embeddings):
            entity.embedding = embedding
        return entities


def get_OpenIEHippoRagIndexing() -> OpenIEHippoRagIndexing:
    return OpenIEHippoRagIndexing()
