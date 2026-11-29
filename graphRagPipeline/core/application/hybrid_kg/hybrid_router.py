from db.EntityQueryService import EntityQueryService, getEntityQueryService
from hippoRag.hippoRag import getHippoGraphService, HippoGraphService
from hippoRag.indexing.tools import selectNearestEntitiesByEmbedding
from objects import TextChunk, HybridKgRetrieval, EntityRelation
from hippoRag.indexing.openIEHippoRagIndexing import OpenIEHippoRagIndexing, get_OpenIEHippoRagIndexing
from fastapi import APIRouter, Depends, Query
from GraphCreation import get_GraphCreationService, GraphCreationService
from db.EntityProcessService import getEntityProcessService, EntityProcessService

hybridRouter = APIRouter(prefix="/hybridKG", tags=["hybrid"])


@hybridRouter.post("/process_text")
async def process_text_chunk_to_hybrid_kg(
        text_chunk: TextChunk,
        graph_creation_service: GraphCreationService = Depends(get_GraphCreationService),
        entity_process_service: EntityProcessService = Depends(getEntityProcessService)
):
    """
    Processes a single text chunk, creates a graph, and handles entity/relation insertion.
    """
    graph = graph_creation_service.createGraphFromChunk(chunk=text_chunk)
    entity_process_service.handleInsertion(
        document=None,
        foundEntitiesAndRelationsInChunks=graph.foundEntitiesAndRelationsInChunks,
        entities=graph.entities,
        communities=None
    )
    return {"status": "processing started"}


@hybridRouter.post("/hippo_rag/graph")
async def process_text_chunk_to_hybrid_kg_faithfull_toHippoRAG(
        text_chunk: TextChunk,
        openIeIndexing: OpenIEHippoRagIndexing = Depends(get_OpenIEHippoRagIndexing),
        entity_process_service: EntityProcessService = Depends(getEntityProcessService),
        entity_query_service: EntityQueryService = Depends(getEntityQueryService)
):
    """
    Processes a single text chunk, creates a graph, and handles entity/relation insertion.
    """
    graph = openIeIndexing.createGraphFromText(textChunk=text_chunk)

    for entity in graph.entities:
        similarEntities = selectNearestEntitiesByEmbedding(entity=entity, entities=graph.entities, min_similarity=0.925)
        similarEntities.extend(entity_query_service.selectNearestEntityByEmbedding(entity=entity, min_similarity=0.925))
        for acronym in similarEntities:
            entity.relations.append(EntityRelation(subject=entity.entityName, weight=1, subjectType=entity.type, predicate="acronym",
                                             object=acronym.entityName, objectType=acronym.type,
                                             description="acronym or abrev.", direction= None))

    entity_process_service.handleInsertion(
        document=None,
        foundEntitiesAndRelationsInChunks=graph.foundEntitiesAndRelationsInChunks,
        entities=graph.entities,
        communities=None
    )

    return {"status": "processing started"}


@hybridRouter.get("/hippo_rag", response_model=HybridKgRetrieval)
async def retrieve_chunks_for_question_by_hippo_rag(
        top_k_documents: int = 5,
        top_k_entities: int = Query(
            default=100,
            deprecated=True,
            description=(
                "Retained for API compatibility; passage ranking now uses "
                "all PPR-scored entities."
            ),
        ),
        hops: int = 2,
        fetchOnlyLocalGraph: bool = True,
        max_nodes: int = 1000,
        request: str =
        "Were Scott Derrickson and Ed Wood of the same nationality?",
        retrieval_service: HippoGraphService = Depends(
            getHippoGraphService
        )
):
    return retrieval_service.retrieve_subgraph_hippo_passages(
        question=request, topKDocuments=top_k_documents, top_k_entities=top_k_entities, hops=hops,
        fetchOnlyLocalGraph=fetchOnlyLocalGraph, max_nodes=max_nodes
    )
