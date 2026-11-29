import time
from dataclasses import dataclass

from db.DbConnection import getDbConnection
from db.EntityQueryService import EntityQueryService
from hippoRag.questionEntityDetection import QuestionSeedEntityExtractor
from objects import HipoRAG_Node, Entity, EntityRef, EntityType, EntityRelation, HippoRagRetrieval, TextEntity, \
    NodeWeightInfo, HybridKgRetrieval
from collections import defaultdict
import math
from typing import List
from utils.embedding import Embedder, getRemoteEmbedder


@dataclass
class HippoNodeRanking:
    seed_entities: list[TextEntity]
    entities_by_key: dict[str, Entity]
    node_scores: list[tuple[str, float]]
    message: str | None = None


def getRelationPartner(relation: EntityRelation, baseEntityName: str, baseEntityType: EntityType) -> EntityRef:
    if relation.subjectType == baseEntityType and relation.subject == baseEntityName:
        return EntityRef(entityName=relation.object, type=relation.objectType)
    else:
        return EntityRef(entityName=relation.subject, type=relation.subjectType)


def build_start_vector(seedEntities: list[tuple[Entity, HipoRAG_Node]]) -> dict[str, float]:
    raw = {}

    for entity, node in seedEntities:
        raw[entity.getKey()] = raw.get(entity.getKey(), 0.0) + node.w

    total = sum(raw.values())

    if total == 0:
        return {}

    return {
        key: value / total
        for key, value in raw.items()
    }


def transition_graph(
        localNodes: dict[str, Entity],
) -> dict[str, list[tuple[str, float]]]:
    transitions: dict[str, list[tuple[str, float]]] = {}
    localNodeKeys = set(localNodes.keys())
    for entityKey, entity in localNodes.items():
        neighborWeights: dict[str, float] = defaultdict(float)
        for relation in entity.relations:
            partner = getRelationPartner(
                relation=relation,
                baseEntityName=entity.entityName,
                baseEntityType=entity.type
            )
            partnerKey = partner.getKey()
            if partnerKey not in localNodeKeys:
                continue
            neighborWeights[partnerKey] += relation.weight
        totalWeight = sum(neighborWeights.values())
        if totalWeight == 0:
            transitions[entityKey] = []
            continue
        transitions[entityKey] = [
            (neighborKey, weight / totalWeight)
            for neighborKey, weight in neighborWeights.items()
        ]

    return transitions


def compute_personalized_pagerank(
        transition_graph: dict[str, list[tuple[str, float]]],
        restart_distribution: dict[str, float],
        restart_probability: float = 0.5,
        max_iterations: int = 30,
        convergence_tolerance: float = 1e-8,
) -> dict[str, float]:
    all_node_keys = set(transition_graph.keys()) | set(restart_distribution.keys())
    for outgoing_transitions in transition_graph.values():
        for target_node_key, _ in outgoing_transitions:
            all_node_keys.add(target_node_key)
    current_node_scores = {
        node_key: restart_distribution.get(node_key, 0.0)
        for node_key in all_node_keys
    }
    for _ in range(max_iterations):
        next_node_scores = {
            node_key: restart_probability * restart_distribution.get(node_key, 0.0)
            for node_key in all_node_keys
        }
        dangling_node_mass = 0.0
        for source_node_key, source_score in current_node_scores.items():
            outgoing_transitions = transition_graph.get(source_node_key, [])
            if not outgoing_transitions:
                dangling_node_mass += source_score
                continue
            propagated_score = (1.0 - restart_probability) * source_score
            for target_node_key, transition_probability in outgoing_transitions:
                next_node_scores[target_node_key] += (
                        propagated_score * transition_probability
                )
        # Redistribute score from nodes without outgoing transitions back to the restart seeds.
        for seed_node_key, seed_weight in restart_distribution.items():
            next_node_scores[seed_node_key] += (
                    (1.0 - restart_probability)
                    * dangling_node_mass
                    * seed_weight
            )
        score_delta = sum(
            abs(next_node_scores[node_key] - current_node_scores[node_key])
            for node_key in all_node_keys
        )
        current_node_scores = next_node_scores
        if score_delta < convergence_tolerance:
            break
    return current_node_scores


class HippoGraphService:

    def __init__(self, embedder: Embedder, entityQueryService: EntityQueryService,
                 questionEntityRetriever: QuestionSeedEntityExtractor):
        self.questionEntityRetriever: QuestionSeedEntityExtractor = questionEntityRetriever
        self.embedder: Embedder = embedder
        self.entityQueryService = entityQueryService

    def retrieve_subgraph_hippo_entities(self, question: str, topk: int, fetchOnlyLocalGraph: bool,
                                         hops: int, max_nodes: int) -> HippoRagRetrieval:
        ranking = self._rank_graph_nodes(
            question=question,
            fetchOnlyLocalGraph=fetchOnlyLocalGraph,
            hops=hops,
            max_nodes=max_nodes,
        )
        if ranking.message is not None:
            return HippoRagRetrieval.createEmpty(question, message=ranking.message)

        topnodes = ranking.node_scores[:topk]
        topEntities = []

        loadedTextChunksByEntity = self.entityQueryService.select_text_references_for_entities_bulk(
            entity_refs=[ranking.entities_by_key[node].getRef() for node, _ in topnodes])
        for node, score in topnodes:
            entity = ranking.entities_by_key[node]
            entity.references = loadedTextChunksByEntity.get(entity.getKey(), [])
            topEntities.append((score, entity))

        return HippoRagRetrieval(
            seedEntities=ranking.seed_entities,
            question=question,
            retrievedEntities=topEntities,
        )

    def _rank_graph_nodes(self, question: str, fetchOnlyLocalGraph: bool,
                          hops: int, max_nodes: int) -> HippoNodeRanking:
        start = time.time()
        print(f"start retrieving {start}")
        text_entities: list[TextEntity] = self.questionEntityRetriever.extract(question=question)
        if text_entities is None or len(text_entities) == 0:
            return HippoNodeRanking([], {}, [], message="No Seed Entities found in question")

        timeForSeed = time.time() - start
        print(f"extracting seed entities took{timeForSeed}")

        startVectorData: list[tuple[Entity, HipoRAG_Node]] = self._buildStartVector(text_entities=text_entities)
        startVector = build_start_vector(startVectorData)
        if len(startVector) == 0 or not startVector:
            return HippoNodeRanking(text_entities, {}, [], message="No Seed Entities could be linked")
        timeForStartVector = time.time() - start - timeForSeed

        print(f"building startvector took {timeForStartVector}")

        if not fetchOnlyLocalGraph:
            transitionGraphEntities: dict[str, Entity] = self._loadTransitionEntities(startVectorData=startVectorData,
                                                                                      fetchLocalGraph=fetchOnlyLocalGraph,
                                                                                      hops=hops)
        else:
            transitionGraphEntities: dict[str, Entity] = self._loadTransitionEntitiesWithBatchLoading(
                startVectorData=startVectorData,
                hops=hops,
                max_nodes=max_nodes)
        transition = transition_graph(transitionGraphEntities)

        timeForTransitionGraph = time.time() - start - timeForStartVector
        print(f"building transition graph took {timeForTransitionGraph}")

        node_scores = compute_personalized_pagerank(transition_graph=transition, restart_distribution=startVector)
        node_scores = sorted(
            node_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        timeforPPP = time.time() - start - timeForTransitionGraph
        print(f"doing ppp took: {timeforPPP}")
        return HippoNodeRanking(
            seed_entities=text_entities,
            entities_by_key=transitionGraphEntities,
            node_scores=node_scores,
        )

    def retrieve_subgraph_hippo_passages(self, question: str, topKDocuments: int, top_k_entities: int,
                                         hops: int, fetchOnlyLocalGraph: bool, max_nodes: int) -> HybridKgRetrieval:
        timeStart = time.time()
        ranking = self._rank_graph_nodes(
            question=question,
            fetchOnlyLocalGraph=fetchOnlyLocalGraph,
            hops=hops,
            max_nodes=max_nodes,
        )
        if ranking.message is not None:
            return HybridKgRetrieval.createEmpty(question)

        # Kept in the public signature for API compatibility. Passage ranking
        # deliberately uses every PPR-scored node, not this former cutoff.
        _ = top_k_entities

        print("ranking chunks from all PPR nodes")
        top_chunks = self.entityQueryService.select_top_text_references_by_entity_scores(
            entity_scores=[
                (ranking.entities_by_key[node_key].getRef(), score)
                for node_key, score in ranking.node_scores
            ],
            limit=topKDocuments,
        )
        print(f"fetching chunks took: {time.time() - timeStart}")
        return HybridKgRetrieval(text=question, textchunks=top_chunks)

    def _loadTransitionEntitiesWithBatchLoading(self, startVectorData: list[tuple[Entity, HipoRAG_Node]], hops: int,
                                                max_nodes: int):
        result: dict[str, Entity] = {}
        startVectorEntityRefs: list[EntityRef] = [entity.getRef() for entity, _ in startVectorData]
        transitionGraphEntities = self.entityQueryService.select_unique_entities_within_hops(
            seed_entities=startVectorEntityRefs, max_hops=hops, fetch_chunk_references=False,
            max_nodes=max_nodes)
        for entity in transitionGraphEntities:
            result[entity.getKey()] = entity
        return result

    def _loadTransitionEntities(self, startVectorData: list[tuple[Entity, HipoRAG_Node]], fetchLocalGraph: bool,
                                hops: int):
        result: dict[str, Entity] = {}
        nearbyUniqueNodes = {}

        if fetchLocalGraph:
            nearbyNodesByEntity: dict[str, list[NodeWeightInfo]] = {}
            for entity, _ in startVectorData:
                nearbyNodesByEntity[entity.getKey()] = self.entityQueryService.selectNearbyEntities(entity.entityName,
                                                                                                    entity.type,
                                                                                                    hops=hops)
            for entityKey, nearbyNodes in nearbyNodesByEntity.items():
                for node in nearbyNodes:
                    if node.getKey() not in nearbyUniqueNodes:
                        nearbyUniqueNodes[node.getKey()] = node
        else:
            nodeWeights: List[NodeWeightInfo] = self.entityQueryService.selectGlobalNodeWeightInformations()
            for node in nodeWeights:
                nearbyUniqueNodes[node.getKey()] = node

        transitionGraphEntities = self.entityQueryService.retrieveEntities(
            entityKeys=[node.getRef() for node in list(nearbyUniqueNodes.values())],
            fetchChunkReferences=False)
        for entity in transitionGraphEntities:
            result[entity.getKey()] = entity
        return result

    def _buildStartVector(self, text_entities: list[TextEntity]) -> list[
        tuple[Entity, HipoRAG_Node]]:
        startVectorData: list[tuple[Entity, HipoRAG_Node]] = []
        startValue = 1 / len(text_entities)
        for entity in text_entities:
            entityInGraph = self.entityQueryService.selectEntityWithFallbackToCosine(entity=entity,
                                                                                     fetchChunkReferences=False)
            if entityInGraph:
                specificity = 1 / entityInGraph.referenced_in_documents
                startVectorData.append((entityInGraph, HipoRAG_Node(
                    basis=startValue,
                    specificity=specificity,
                    retrievalScore=entityInGraph.retrievalScore,
                    w=startValue * specificity * entityInGraph.retrievalScore)))
        return startVectorData


def getHippoGraphService():
    db_connection = getDbConnection()
    embeddingSvc: Embedder = getRemoteEmbedder()
    ner_service = EntityQueryService(dbConnection=db_connection, embedder=embeddingSvc)
    return HippoGraphService(embedder=embeddingSvc, entityQueryService=ner_service,
                             questionEntityRetriever=QuestionSeedEntityExtractor())
