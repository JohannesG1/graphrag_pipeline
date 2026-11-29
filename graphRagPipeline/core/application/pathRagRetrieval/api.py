from functools import partial
from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from utils.retrieval_http import run_retrieval
from utils.retrieval_budget import phase

from .models import PathRagRetrieval
from .retrieval import PathRagRetriever, get_path_rag_retriever
from .preparation import path_graph_preparation

pathRagRouter = APIRouter(prefix="/pathRag", tags=["path-rag"])


class PathRagRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    timeout_seconds: float = Field(default=150.0, gt=0.0, le=600.0)
    # N and K from the paper's experiments; overridable for sweeps.
    top_k_nodes: int = Field(default=40, ge=1, le=500)
    top_k_paths: int = Field(default=15, ge=1, le=200)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    # False is the faithful configuration - PathRAG has no reranker.
    enable_rerank: bool = True
    top_k_rerank_candidates: int | None = Field(default=None, ge=1, le=1000)


async def _retriever_factory():
    return get_path_rag_retriever


@pathRagRouter.post("/prepare")
def prepare_path_rag(retriever: PathRagRetriever = Depends(get_path_rag_retriever)):
    path_graph_preparation.start(retriever.graph_reader, retriever.max_neighbours_per_node, retry_failed=True)
    return path_graph_preparation.status(retriever.graph_reader, retriever.max_neighbours_per_node)


@pathRagRouter.get("/ready")
def path_rag_readiness(retriever: PathRagRetriever = Depends(get_path_rag_retriever)):
    return path_graph_preparation.status(retriever.graph_reader, retriever.max_neighbours_per_node)


@pathRagRouter.post("/retrieve", response_model=PathRagRetrieval)
async def retrieve_path_rag_context(
    request: PathRagRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
) -> PathRagRetrieval:
    return await run_retrieval(http_request, "pathrag", request.timeout_seconds, partial(_retrieve, retriever_factory, request))


def _retrieve(retriever_factory, request: PathRagRetrieveRequest) -> PathRagRetrieval:
    with phase("initialization"):
        retriever: PathRagRetriever = retriever_factory()
    with phase("graph_readiness"):
        graph = path_graph_preparation.graph(retriever.graph_reader, retriever.max_neighbours_per_node)
        if graph is None:
            path_graph_preparation.start(retriever.graph_reader, retriever.max_neighbours_per_node)
            raise HTTPException(503, detail={
                "message": "PathRAG graph is not ready; prepare it before starting retrieval",
                "preparation": path_graph_preparation.status(retriever.graph_reader, retriever.max_neighbours_per_node),
            }, headers={"Retry-After": "2"})
        retriever = replace(retriever, prepared_graph=graph)
    return retriever.retrieve(
        question=request.question,
        top_k_nodes=request.top_k_nodes,
        top_k_paths=request.top_k_paths,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        top_k_rerank_candidates=request.top_k_rerank_candidates,
    )
