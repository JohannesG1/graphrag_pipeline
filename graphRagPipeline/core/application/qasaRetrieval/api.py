from typing import Literal
from functools import partial

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from utils.retrieval_http import run_retrieval
from utils.retrieval_budget import phase

from .models import QasaRetrieval
from .retrieval import QasaRetriever, get_qasa_retriever


qasaRouter = APIRouter(prefix="/qasa", tags=["qasa"])


class QasaRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    timeout_seconds: float = Field(default=150.0, gt=0.0, le=600.0)
    top_k_entities: int = Field(default=30, ge=1, le=500)
    top_k_paths: int = Field(default=30, ge=1, le=500)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    top_k_rerank_candidates: int | None = Field(default=None, ge=1, le=1000)
    max_steps: int = Field(default=3, ge=1, le=10)
    decay: float = Field(default=0.7, gt=0.0, le=1.0)
    threshold: float = Field(default=0.01, ge=0.0, le=10.0)
    enable_gate: bool = True
    max_neighbours_per_node: int = Field(default=80, ge=1, le=10_000)
    # Randomisierter Fan-out-Deckel je Quellknoten gegen die Frontier-Explosion; None/0 = kein Cap, muss sonst >= max_neighbours_per_node sein.
    neighbour_cap: int | None = Field(default=None, ge=1, le=100_000)
    max_active_nodes: int = Field(default=2_000, ge=1, le=100_000)
    # Deckel auf die pro Schritt expandierte Frontier; None oder 0 = kein Deckel.
    max_frontier_nodes: int | None = Field(default=None, ge=0, le=100_000)
    use_search_hints: bool = True
    # Flacher Relationsblock im Kontext. None = die Felder des Retrievers
    # gelten (Default `expanded`).
    context_relations: Literal["none", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)


async def _retriever_factory():
    return get_qasa_retriever


@qasaRouter.post("/retrieve", response_model=QasaRetrieval)
async def retrieve_qasa_context(
    request: QasaRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
) -> QasaRetrieval:
    return await run_retrieval(
        http_request, "qasa", request.timeout_seconds,
        partial(_retrieve, retriever_factory, request),
    )


def _retrieve(
    retriever_factory,
    request: QasaRetrieveRequest,
) -> QasaRetrieval:
    with phase("initialization"):
        retriever: QasaRetriever = retriever_factory()
    return retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_paths=request.top_k_paths,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        top_k_rerank_candidates=request.top_k_rerank_candidates,
        max_steps=request.max_steps,
        decay=request.decay,
        threshold=request.threshold,
        enable_gate=request.enable_gate,
        max_neighbours_per_node=request.max_neighbours_per_node,
        neighbour_cap=request.neighbour_cap,
        max_active_nodes=request.max_active_nodes,
        max_frontier_nodes=request.max_frontier_nodes,
        use_search_hints=request.use_search_hints,
        context_relations=request.context_relations,
        context_relation_limit=request.context_relation_limit,
    )
