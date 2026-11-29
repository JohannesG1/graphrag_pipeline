from typing import Dict, List
from objects import Entity, Relation, FoundEntitiesAndRelationsInChunk, EntityRelation, TextEntity, BaseRelation, \
    BaseTextEntity


def structureData(
        entitiesAndRelationsInChunks: List[FoundEntitiesAndRelationsInChunk],
) -> List[Entity]:
    found_entities: Dict[str, Entity] = _getAllEntities(entitiesAndRelationsInChunks)

    for entity_relation_inChunk in entitiesAndRelationsInChunks:
        for relation in entity_relation_inChunk.relations:
            entity = _getEntityById(
                entityId=f"{relation.subject}_{relation.subjectType}",
                entities=found_entities
            )
            targetEntity = _getEntityById(entityId=f"{relation.object}_{relation.objectType}",
                                          entities=found_entities)
            if entity is not None:
                _updateEdge(relation, entity, targetEntity)
    return list(found_entities.values())


def _updateEdge(relation: Relation, entity: Entity, targetEntity: Entity):
    existingRelation: EntityRelation = getRelationFromEntityIfAlreadyExists(entity, relation)
    entity.weight = entity.weight + 1
    targetEntity.weight = targetEntity.weight + 1
    if existingRelation is not None:
        existingRelation.weight = existingRelation.weight + 1
    else:
        entity.relations.append(
            EntityRelation(predicate=relation.predicate,
                           subjectType=relation.subjectType,
                           objectType=relation.objectType,
                           subject=relation.subject,
                           object=relation.object,
                           weight=1,
                           description=getDescriptionIfAvaliableForRelation(relation), direction=None, embedding=[]))


def getRelationFromEntityIfAlreadyExists(entity: Entity, relation: Relation) -> EntityRelation | None:
    for exitingRelation in entity.relations:
        if exitingRelation.predicate == relation.predicate and exitingRelation.object == relation.object and exitingRelation.subject == relation.subject:
            return exitingRelation
    return None


def _getEntityById(entityId: str, entities: Dict[str, Entity]) -> Entity | None:
    if entityId in entities:
        return entities[entityId]
    print(f"Entity {entityId} wurde nicht gefunden")  # todo das sollte nicht passieren
    return None


def getDescriptionIfAvaliableForRelation(relation: Relation | BaseRelation):
    return relation.description if hasattr(relation, "description") else None


def getDescriptionIfAvaliableForEntity(entity: TextEntity | BaseTextEntity):
    return entity.description if hasattr(entity, "description") else None


def _getAllEntities(
        entitiesAndRelationsInChunk: List[FoundEntitiesAndRelationsInChunk],
) -> Dict[str, Entity]:
    found_entities: Dict[str, Entity] = {}

    for entitiesAndRelationsInChunkItem in entitiesAndRelationsInChunk:
        for entity in entitiesAndRelationsInChunkItem.entities:
            entity_key = entity.getKey()
            if entity_key not in found_entities:
                found_entities[entity_key] = Entity(
                    weight=0,
                    entityName=entity.name,
                    descriptions=[getDescriptionIfAvaliableForEntity(entity)] if getDescriptionIfAvaliableForEntity(
                        entity) is not None else [],
                    references=[entitiesAndRelationsInChunkItem.textChunk],
                    type=entity.entityType,
                    embedding=[],
                    retrievalScore=None
                )
            else:
                # found_entities[entity_key].weight = found_entities[entity_key].weight + 1
                found_entities[entity_key].references.append(entitiesAndRelationsInChunkItem.textChunk)
                description = getDescriptionIfAvaliableForEntity(entity)
                if description is not None:
                    found_entities[entity_key].descriptions.append(description)
    return found_entities
