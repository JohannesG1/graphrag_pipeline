from db.DbConnection import Neo4jConnection, getDbConnection
from objects import (
    Entity,
    TextChunk,
    TextEntity,
    FoundEntitiesAndRelationsInChunk,
    CommunityNode, EntityRelation, EntityRef, NodeWeightInfo, EntityType
)

from typing import List, Dict, Any

from utils.embedding import Embedder, getRemoteEmbedder


class EntityQueryService:

    def __init__(self, dbConnection: Neo4jConnection, embedder: Embedder):
        self.dbConnection: Neo4jConnection = dbConnection
        self.embedder: Embedder = embedder


    def retrieveEntities(self, entityKeys: List[EntityRef], fetchChunkReferences: bool = False) -> list[Entity]:
        foundEntities: List[Entity] = []
        for entity in entityKeys:
            foundEntity = self.selectEntity(
                name=entity.entityName,
                type=entity.type,
                fetchRelations=True,
                fetchChunkReferences=fetchChunkReferences)
            if foundEntity:
                foundEntities.append(foundEntity)
        return foundEntities

    def selectRelationsForEntity(
            self,
            name: str,
            type: EntityType,
    ) -> List[EntityRelation]:
        query = """
        MATCH (e:Entity {
            name: $name,
            entityType: $entityType
        })-[r]-(other:Entity)
        RETURN
            startNode(r).name AS subject,
            startNode(r).entityType AS subjectType,
            type(r) AS predicate,
            endNode(r).name AS object,
            endNode(r).entityType AS objectType,
            r.description AS description,
            0, 1.0 AS weight,
            CASE
                WHEN startNode(r) = e THEN "outgoing"
                ELSE "incoming"
              END AS direction

        """
        data = self.dbConnection.execute_query(
            query=query,
            params={
                "name": name,
                "entityType": type,
            },
        )
        return [
            EntityRelation(**found_relation)
            for found_relation in (data or [])
        ]


    def selectEntityByCosine (self, embedding, fetchRelations=False, fetchChunkReferences: bool = False) -> Entity:
        query = """
        CALL db.index.vector.queryNodes(
        'entity_embedding_cosine',
          1,
          $queryEmbedding
        )
        YIELD node, score
        OPTIONAL MATCH (node)-[r:referenced_in]-()
        RETURN
            node.entityType AS type,
            node.name AS entityName,
            coalesce(node.weight, 1) AS weight,
            coalesce(node.descriptions, []) AS descriptions,
            count(r) AS referenced_in_documents,
            score AS retrievalScore
        """
        params = {
            "queryEmbedding": embedding,
        }
        result = self.dbConnection.execute_query(
            query,
            params=params,
        )
        if not result or len(result) == 0:
            return None
        entity = Entity(**result[0])
        if fetchRelations:
            entity.relations = self.selectRelationsForEntity(name=entity.entityName, type=entity.type)
        if fetchChunkReferences:
            entity.references = self.selectTextReferencesForEntity(name=entity.entityName, type=entity.type)
        return entity

    def selectEntity(self, name, type, fetchRelations = False, fetchChunkReferences: bool = False) -> Entity | None:
        query = """
        MATCH (e:Entity {
          name: $name,
          entityType: $entityType
        })
        OPTIONAL MATCH (e)-[r:referenced_in]-()
        RETURN
          e.name AS entityName,
          e.entityType AS type,
          coalesce(e.weight, 1) AS weight,
          coalesce(e.descriptions, []) AS descriptions,
          count(r) AS referenced_in_documents,
          1 AS retrievalScore
        """
        data = self.dbConnection.execute_query(
            query=query, params={"name": name, "entityType": type}
        )
        if not data:
            return None
        responseEntity = Entity(**data[0])
        if fetchRelations:
            responseEntity.relations = self.selectRelationsForEntity(name=name, type=type)
        if fetchChunkReferences:
            responseEntity.references = self.selectTextReferencesForEntity(name=name, type=type)
        return responseEntity

    def selectEntityWithFallbackToCosine(self, entity: TextEntity, fetchChunkReferences: bool = False) -> Entity | None:
        entityInGraph = self.selectEntity(name=entity.name, type=entity.entityType,
                                                             fetchRelations=True)
        if entityInGraph is None:
            entityInGraph: Entity = self.selectEntityByCosine(
                embedding=self.embedder.encode_document(entity.getTextRepresentation()), fetchRelations=True,
                fetchChunkReferences=fetchChunkReferences)
        return entityInGraph

    def selectTextReferencesForEntity (self,  name: str, type: EntityType) -> List[TextChunk]:
        query = """
            MATCH (e:Entity {name: $name, entityType: $type})-[:referenced_in]->(c:Chunk)
            RETURN DISTINCT
            elementId(c) as id,
            c.chunkNr AS chunkNr,
            c.document AS document,
            c.text AS text,
            c.meta AS meta;
        """
        data = self.dbConnection.execute_query(
            query=query, params={"name": name, "type": type}
        )
        response: List[TextChunk] = []
        if not data or len(data) == 0:
            return response
        for row in data:
            response.append(TextChunk(**row))
        return response


    def selectGlobalNodeWeightInformations (self) -> List[NodeWeightInfo]:
        query = """
         MATCH (n:Entity)
            WHERE n.name IS NOT NULL
            RETURN
        n.name AS entityName,
        n.entityType AS type,
        coalesce(n.weight, 1) AS weight
        """
        data = self.dbConnection.execute_query(query=query)
        response = []
        if not data:
            return response
        for row in data:
            response.append(NodeWeightInfo(**row))
        return response

    def selectNearbyEntities (self, name, type, hops: int = 3) -> List[NodeWeightInfo]:
        query = f"""
        MATCH p =
          (e:Entity {{
            name: $name,
            entityType: $entityType
          }})-[*1..{hops}]-(other:Entity)
        UNWIND nodes(p) AS n
        WITH DISTINCT n
        WHERE n:Entity AND n.name IS NOT NULL
        RETURN 
          n.name AS entityName,
          n.entityType AS type,
          coalesce(n.weight, 1) AS weight
        """

        data = self.dbConnection.execute_query(
            query=query,
            params={
                "name": name,
                "entityType": type,
            },
        )
        response = []
        if not data:
            return response
        for row in data:
            response.append(NodeWeightInfo(**row))
        return response

    def select_k_hop_subgraph(
            self,
            seed_entities: List[Dict[str, str]],
            max_hops: int,
    ) -> Dict[str, Any] | None:

        query = f"""
           UNWIND $seedEntities AS seed

           MATCH (entryNode:Entity {{
               name: seed.name,
               entityType: seed.entityType
           }})

           WITH collect(DISTINCT entryNode) AS entryNodes

           CALL (entryNodes) {{
               UNWIND entryNodes AS entry

               MATCH path = (entry)-[*0..{max_hops}]-(node:Entity)
               WHERE all(pathNode IN nodes(path) WHERE pathNode:Entity)

               WITH
                   entryNodes,
                   node,
                   min(length(path)) AS hopDistance

               RETURN collect({{
                   neo4jId: elementId(node),
                   entityName: node.name,
                   descriptions: coalesce(node.descriptions, []),
                   type: node.entityType,
                   hopDistance: hopDistance,
                   isEntryPoint: elementId(node) IN [
                       entryNode IN entryNodes | elementId(entryNode)
                   ]
               }}) AS entityRecords
           }}

           CALL (entityRecords) {{
               WITH [
                   entity IN entityRecords | entity.neo4jId
               ] AS entityIds

               UNWIND entityIds AS entityId

               MATCH (source:Entity)
               WHERE elementId(source) = entityId

               MATCH (source)-[r]-(target:Entity)
               WHERE elementId(target) IN entityIds

               WITH DISTINCT r

               RETURN collect({{
                   relationshipId: elementId(r),
                   description: r.description,
                   subject: startNode(r).name,
                   subjectType: startNode(r).entityType,
                   predicate: type(r),
                   object: endNode(r).name,
                   objectType: endNode(r).entityType,
                   weight: coalesce(properties(r)["weight"], 1.0)
               }}) AS relations
           }}

           RETURN
               [
                   entryNode IN entryNodes |
                   {{
                       entityName: entryNode.name,
                       type: entryNode.entityType
                   }}
               ] AS entryPointEntityKeys,

               [
                   entity IN entityRecords |
                   {{
                       entityName: entity.entityName,
                       descriptions: entity.descriptions,
                       type: entity.type,
                       hopDistance: entity.hopDistance,
                       isEntryPoint: entity.isEntryPoint
                   }}
               ] AS entities,

               relations
           """
        params = {
            "seedEntities": seed_entities,
        }
        result = self.dbConnection.execute_query(
            query,
            params=params,
        )
        if not result:
            return None

        return result[0]

    def select_text_references_for_entities_bulk(
            self,
            entity_refs: List[EntityRef],
    ) -> dict[str, List[TextChunk]]:
        if not entity_refs:
            return {}
        unique_params: dict[str, dict[str, str]] = {}
        for entity_ref in entity_refs:
            unique_params[entity_ref.getKey()] = {
                "name": entity_ref.entityName,
                "entityType": entity_ref.type,
            }
        query = """
        UNWIND $entities AS requestedEntity
        MATCH (entity:Entity {
            name: requestedEntity.name,
            entityType: requestedEntity.entityType
        })
        OPTIONAL MATCH
            (entity)-[:referenced_in]->(chunk:Chunk)

        RETURN
            entity.name AS entityName,
            entity.entityType AS type,
            collect(
                DISTINCT CASE
                    WHEN chunk IS NULL THEN null
                    ELSE {
                        id: elementId(chunk),
                        chunkNr: chunk.chunkNr,
                        document: chunk.document,
                        text: coalesce(chunk.text, ""),
                        meta: chunk.meta
                    }
                END
            ) AS references
        """

        rows = self.dbConnection.execute_query(
            query=query,
            params={
                "entities": list(unique_params.values()),
            },
        )

        references_by_entity: dict[str, List[TextChunk]] = {}

        for row in rows or []:
            entity_ref = EntityRef(
                entityName=row["entityName"],
                type=row["type"],
            )

            references_by_entity[entity_ref.getKey()] = [
                TextChunk(**reference_data)
                for reference_data in row.get("references", [])
                if reference_data is not None
            ]
        return references_by_entity

    def select_top_text_references_by_entity_scores(
            self,
            entity_scores: list[tuple[EntityRef, float]],
            limit: int,
    ) -> list[TextChunk]:
        """Rank chunks by multiplying PPR node scores with node-chunk counts."""
        if limit <= 0 or not entity_scores:
            return []

        scores_by_entity: dict[str, dict[str, str | float]] = {}
        for entity_ref, score in entity_scores:
            if score <= 0:
                continue

            entity_key = entity_ref.getKey()
            if entity_key not in scores_by_entity:
                scores_by_entity[entity_key] = {
                    "name": entity_ref.entityName,
                    "entityType": entity_ref.type,
                    "score": float(score),
                }
            else:
                scores_by_entity[entity_key]["score"] = (
                    float(scores_by_entity[entity_key]["score"])
                    + float(score)
                )

        if not scores_by_entity:
            return []

        query = """
        UNWIND $scoredEntities AS scoredEntity

        MATCH (entity:Entity {
            name: scoredEntity.name,
            entityType: scoredEntity.entityType
        })-[reference:referenced_in]->(chunk:Chunk)

        WITH
            chunk,
            sum(
                scoredEntity.score
                * coalesce(reference.occurrenceCount, 1)
            ) AS passageScore

        ORDER BY
            passageScore DESC,
            chunk.document ASC,
            chunk.chunkNr ASC,
            elementId(chunk) ASC

        LIMIT $limit

        RETURN
            elementId(chunk) AS id,
            chunk.chunkNr AS chunkNr,
            chunk.document AS document,
            coalesce(chunk.text, "") AS text,
            chunk.meta AS meta
        """

        rows = self.dbConnection.execute_query(
            query=query,
            params={
                "scoredEntities": list(scores_by_entity.values()),
                "limit": limit,
            },
        )

        return [TextChunk(**row) for row in (rows or [])]

    def select_unique_entities_within_hops(
            self,
            seed_entities: List[EntityRef],
            max_hops: int,
            max_nodes: int,
            fetch_chunk_references: bool = False,
    ) -> List[Entity]:
        """
        Retrieve a bounded multi-seed Entity subgraph.

        Returns unique Entity objects. Each relationship is attached to both
        incident entities, with direction relative to the respective entity.
        """
        unique_seed_params: dict[str, dict[str, str]] = {}

        for seed in seed_entities:
            unique_seed_params[seed.getKey()] = {
                "name": seed.entityName,
                "entityType": seed.type,
            }

        query = """
          UNWIND $seedEntities AS seed

          MATCH (entry:Entity {
              name: seed.name,
              entityType: seed.entityType
          })

          WITH collect(DISTINCT entry) AS entryNodes

          CALL apoc.path.subgraphAll(entryNodes, {
              minLevel: 0,
              maxLevel: $maxHops,
              labelFilter: "+Entity",
              bfs: true,
              uniqueness: "NODE_GLOBAL",
              limit: $maxNodes
          })
          YIELD nodes, relationships

          RETURN
              [
                  node IN nodes
                  WHERE node:Entity AND node.name IS NOT NULL
                  |
                  {
                      entityName: node.name,
                      type: node.entityType,
                      weight: coalesce(node.weight, 1),
                      descriptions: coalesce(node.descriptions, [])
                  }
              ] AS entities,

              [
                  relation IN relationships
                  |
                  {
                      relationshipId: elementId(relation),
                      subject: startNode(relation).name,
                      subjectType: startNode(relation).entityType,
                      predicate: type(relation),
                      object: endNode(relation).name,
                      objectType: endNode(relation).entityType,
                      description: relation.description,
                      weight: coalesce(relation.weight, 1.0)
                  }
              ] AS relations
          """
        rows = self.dbConnection.execute_query(
            query=query,
            params={
                "seedEntities": list(unique_seed_params.values()),
                "maxHops": max_hops,
                "maxNodes": max_nodes,
            },
        )
        if not rows:
            return []
        row = rows[0]
        entity_by_key: dict[str, Entity] = {}
        for entity_data in row.get("entities", []):
            if not entity_data.get("entityName"):
                continue

            entity = Entity(
                entityName=entity_data["entityName"],
                type=entity_data["type"],
                weight=entity_data.get("weight", 1),
                descriptions=entity_data.get("descriptions", []),
                retrievalScore=1.0,
                relations=[],
                references=[],
            )

            entity_by_key[entity.getKey()] = entity

        # A relationship can theoretically be returned more than once.
        relation_ids_seen: set[str] = set()

        for relation_data in row.get("relations", []):
            relationship_id = relation_data.get("relationshipId")

            if relationship_id and relationship_id in relation_ids_seen:
                continue

            if relationship_id:
                relation_ids_seen.add(relationship_id)

            subject_ref = EntityRef(
                entityName=relation_data["subject"],
                type=relation_data["subjectType"],
            )
            object_ref = EntityRef(
                entityName=relation_data["object"],
                type=relation_data["objectType"],
            )
            subject_entity = entity_by_key.get(subject_ref.getKey())
            object_entity = entity_by_key.get(object_ref.getKey())
            if subject_entity is None or object_entity is None:
                continue
            common_relation_data = {
                "subject": relation_data["subject"],
                "subjectType": relation_data["subjectType"],
                "predicate": relation_data["predicate"],
                "object": relation_data["object"],
                "objectType": relation_data["objectType"],
                "description": relation_data.get("description"),
                "weight": float(relation_data.get("weight", 1.0)),
            }

            subject_entity.relations.append(
                EntityRelation(
                    **common_relation_data,
                    direction="outgoing",
                )
            )
            object_entity.relations.append(
                EntityRelation(
                    **common_relation_data,
                    direction="incoming",
                )
            )
        if fetch_chunk_references and entity_by_key:
            references_by_entity = (
                self.select_text_references_for_entities_bulk(
                    entity_refs=[
                        EntityRef(
                            entityName=entity.entityName,
                            type=entity.type,
                        )
                        for entity in entity_by_key.values()
                    ]
                )
            )

            for entity_key, entity in entity_by_key.items():
                entity.references = references_by_entity.get(
                    entity_key,
                    [],
                )

        # Sorting makes the result deterministic across executions.
        return sorted(
            entity_by_key.values(),
            key=lambda entity: entity.getKey(),
        )

    def selectNearestEntityByEmbedding(
            self,
            entity: Entity,
            min_similarity: float = 0.85,
            same_type_only: bool = True,
            candidate_limit: int = 20,
    ) -> list[Entity]:
        query = """
        CALL db.index.vector.queryNodes(
            'entity_embedding_cosine',
            $candidatePoolSize,
            $queryEmbedding
        )
        YIELD node, score
        WHERE score >= $minSimilarity
          AND NOT (
              node.name = $sourceName
              AND node.entityType = $sourceType
          )
          AND (
              $sameTypeOnly = false
              OR node.entityType = $sourceType
          )
        RETURN
            node.name AS entityName,
            node.entityType AS type,
            coalesce(node.weight, 1) AS weight,
            coalesce(node.descriptions, []) AS descriptions,
            coalesce(node.embedding, []) AS embedding,
            score AS retrievalScore

        ORDER BY score DESC
        LIMIT $resultLimit
        """

        rows = self.dbConnection.execute_query(
            query=query,
            params={
                "queryEmbedding": entity.embedding,
                "sourceName": entity.entityName,
                "sourceType": entity.type,
                "minSimilarity": min_similarity,
                "sameTypeOnly": same_type_only,
                "candidatePoolSize": candidate_limit,
                "resultLimit": candidate_limit,
            },
        )

        return [
            Entity(**row)
            for row in (rows or [])
        ]


def getEntityQueryService():
    db_connection = getDbConnection()
    embeddingSvc: Embedder = getRemoteEmbedder()
    return EntityQueryService(dbConnection=db_connection,
                       embedder=embeddingSvc)
