import json
import re
from typing import Annotated, List

from db.DbConnection import getDbConnection, Neo4jConnection
from objects import (
    Entity,
    TextChunk,
    Document,
    FoundEntitiesAndRelationsInChunk,
    CommunityNode
)
from objects import EntityType


class EntityProcessService:

    def __init__(self, dbConnection: Neo4jConnection):
        self.dbConnection: Neo4jConnection = dbConnection

    def handleInsertion(
            self,
            foundEntitiesAndRelationsInChunks: List[FoundEntitiesAndRelationsInChunk] = None,
            document: Document = None,
            entities: List[Entity] = None,
            communities: list[CommunityNode] = None
    ):
        if document:
            self.insertDocument(document=document)
        if foundEntitiesAndRelationsInChunks and len(foundEntitiesAndRelationsInChunks) > 0:
            self.insertChunks(chunk_entities=foundEntitiesAndRelationsInChunks)
        if document:
            for textchunkFoundObjects in foundEntitiesAndRelationsInChunks:
                self.insertDocumentChunkRelation(chunk=textchunkFoundObjects.textChunk)
        if entities and len(entities) > 0:
            self.insertEntities(entities=entities)
        if communities and len(communities) > 0:
            self.insertCommunities(communities=communities)

    def insertEntities(self, entities: List[Entity]):
        for entity in entities:
            self._insertEntity(entity=entity)
        for entity in entities:
            for relation in entity.relations:
                self.insertRelation(
                    subject=entity.entityName,
                    subjectType=entity.type,
                    predicate=relation.predicate,
                    object=relation.object,
                    description=relation.description,
                    objectType=relation.objectType,
                    weight=relation.weight,embedding=relation.embedding
                )
            for reference in entity.references:
                self.insertChunkRelation(subject=entity.entityName, chunkNr=reference.chunkNr,
                                         document=reference.document, entityType=entity.type,
                                         occurrenceCount=self._countEntityOccurrences(
                                             entityName=entity.entityName,
                                             text=reference.text,
                                         ))

    def insertCommunities(self, communities: List[CommunityNode]):
        for community in communities:
            self.insertCommunityNode(community=community)
        for community in communities:
            if community.parent is not None:
                self.insertParentRelation(parent=community.parent, child=community.cluster)
            for entity in community.entitiesIDs:
                self.insertCommunityEntityRelation(community=community.cluster, entity=entity)

    def insertCommunityEntityRelation(self, community: int, entity: str):
        query = """
            MATCH (a:Entity {name: $entityName, entityType: $entityType}), (b:Community {cluster: $communityCluster})
            MERGE (a)-[r:part_of_community]->(b)
            MERGE (b)-[p:entity_in_community]->(a)
            RETURN r, p
        """
        self.dbConnection.execute_query(
            query=query,
            params={"communityCluster": community, "entityName": entity, "entityType": ""}, # todo update the entityType this implementation is old the unique key is no longer only the name
        )

    def insertParentRelation(self, parent: int, child: int):
        try:
            query = """
                   MATCH (a:Community {cluster: $clusterParent}), (b:Community {cluster: $clusterChild})
                   MERGE (b)-[r:children]->(a)
                   MERGE (a)-[p:parent]->(b)
                   RETURN r, p
                   """
            self.dbConnection.execute_query(
                query=query,
                params={"clusterParent": parent, "clusterChild": child},
            )
        except Exception as e:
            print(e)

    def insertCommunityNode(self, community: CommunityNode):
        query = """
        MERGE (p:Community {cluster: $cluster, level: $level})
        RETURN p 
        """
        self.dbConnection.execute_query(
            query=query,
            params={"cluster": community.cluster, "level": community.level},
        )

    def insertChunks(self, chunk_entities: List[FoundEntitiesAndRelationsInChunk]):
        for chunk_entitie in chunk_entities:
            if chunk_entitie.textChunk.meta is not None:
                self.insertChunk(chunk=chunk_entitie.textChunk, meta=json.dumps(chunk_entitie.textChunk.meta))
            else:
                self.insertChunk(chunk=chunk_entitie.textChunk)
        self.insertChunksReferencesNextChunk(chunks=chunk_entities)

    def insertChunksReferencesNextChunk(self, chunks: List[FoundEntitiesAndRelationsInChunk]):
        textchunks: List[TextChunk] = [chunk.textChunk for chunk in chunks]
        lastChunk = max([chunk.chunkNr for chunk in textchunks])
        for textchunk in textchunks:
            if textchunk.chunkNr != lastChunk:
                self.insertChunkReferencesNextChunk(
                    document=textchunk.document,
                    firstChunk=textchunk.chunkNr,
                    nextChunk=textchunk.chunkNr + 1,
                )

    def insertChunkReferencesNextChunk(
            self, document: str, firstChunk: int, nextChunk: int
    ):
        query = """
        MATCH (a:Chunk {document: $document, chunkNr: $chunkA}), (b:Chunk {document: $document, chunkNr: $chunkB})
        MERGE (a)-[r:next]->(b)
        RETURN r
        """
        self.dbConnection.execute_query(
            query=query,
            params={"document": document, "chunkA": firstChunk, "chunkB": nextChunk},
        )

    def insertDocument(self, document: Document):
        query = """
        MERGE (p:Document {document: $document})
        RETURN p
        """
        self.dbConnection.execute_query(query=query, params={"document": document.name})

    def insertDocumentChunkRelation(self, chunk: TextChunk):
        query = """
        MATCH (a:Document {document: $document}), (b:Chunk {chunkNr: $chunkNr, document: $document})
        MERGE (b)-[r:PART_OF]->(a)
        RETURN r
        """
        self.dbConnection.execute_query(
            query=query, params={"document": chunk.document, "chunkNr": chunk.chunkNr}
        )

    def insertChunk(self, chunk: TextChunk, meta: str = None):
        query = """
        MERGE (c:Chunk {chunkNr: $chunkNr, document: $document, text: $text, embedding: $embedding, meta: $meta})
        RETURN c
        """
        self.dbConnection.execute_query(
            query=query,
            params={
                "chunkNr": chunk.chunkNr,
                "document": chunk.document,
                "text": chunk.text,
                "embedding": chunk.embedding,
                "meta": meta
            },
        )

    def _insertEntity(self, entity: Entity):
        descriptions = list(
            dict.fromkeys(
                description.strip()
                for description in entity.descriptions
                if description and description.strip()
            )
        )

        query = """
        MERGE (p:Entity {
            name: $name,
            entityType: $entityType
        })
        ON CREATE SET
            p.descriptions = $descriptions,
            p.weight = $weight,
            p.embedding = $embedding
        ON MATCH SET
            p.weight = p.weight + $weight,
            p.embedding = $embedding,
            p.descriptions = reduce(
                existing = coalesce(p.descriptions, []),
                newDescription IN $descriptions |
                CASE
                    WHEN newDescription IN existing THEN existing
                    ELSE existing + newDescription
                END
            )
        RETURN p
        """

        return self.dbConnection.execute_query(
            query=query,
            params={
                "name": entity.entityName,
                "entityType": entity.type,
                "descriptions": descriptions,
                "weight": entity.weight if entity.weight > 0 else 1,
                "embedding": entity.embedding
            },
        )

    @staticmethod
    def _countEntityOccurrences(entityName: str, text: str) -> int:
        """Count exact surface-form mentions for the HippoRAG P matrix."""
        if not entityName or not entityName.strip() or not text:
            return 1

        pattern = rf"(?<!\w){re.escape(entityName.strip())}(?!\w)"
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        return max(len(matches), 1)

    def insertChunkRelation(self, subject: str, chunkNr: int, document: str, entityType,
                            occurrenceCount: int = 1):
        query = """
        MATCH (a:Entity {name: $entityName, entityType: $entityType}), (b:Chunk {chunkNr: $chunkNr, document: $document})
        MERGE (a)-[r:referenced_in]->(b)
        SET r.occurrenceCount = $occurrenceCount
        RETURN r
        """
        self.dbConnection.execute_query(
            query=query,
            params={
                "entityName": subject,
                "chunkNr": chunkNr,
                "document": document,
                "entityType": entityType,
                "occurrenceCount": occurrenceCount,
            },
        )

    def insertRelation(
            self,
            subject: str,
            subjectType: EntityType,
            predicate: str,
            object: str,
            objectType: EntityType,
            description: str,
            weight: int,
            embedding: List[float]
    ) -> None:
        query = """
        MATCH (a:Entity {
            name: $subjectName,
            entityType: $subjectType
        })
        MATCH (b:Entity {
            name: $objectName,
            entityType: $objectType
        })
        MERGE (a)-[r:$($predicate)]->(b)
        ON CREATE SET
            r.weight = 1
        ON MATCH SET
            r.weight = coalesce(r.weight, 0) + 1
        SET
            r.description = $description,
            r.embedding = $embedding
        RETURN r
        """

        self.dbConnection.execute_query(
            query=query,
            params={
                "predicate": predicate,
                "weight": weight,
                "subjectName": subject,
                "subjectType": subjectType,
                "objectName": object,
                "objectType": objectType,
                "description": description,
                "embedding": embedding
            },
        )


def getEntityProcessService():
    return EntityProcessService(getDbConnection())
