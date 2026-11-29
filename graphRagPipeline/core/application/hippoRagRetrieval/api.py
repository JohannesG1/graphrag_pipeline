from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from .models import HippoRagRetrieval
from .retrieval import HippoRagRetriever, get_hippo_rag_retriever


hippoRagRouter = APIRouter(prefix="/hippoRag", tags=["hippo-rag"])


class HippoRagRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k_entities: int = Field(default=60, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    top_k_rerank_candidates: int | None = Field(default=None, ge=1, le=1000)
    context_relations: Literal["none", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)


@hippoRagRouter.post("/retrieve", response_model=HippoRagRetrieval)
def retrieve_hippo_rag_context(
    request: HippoRagRetrieveRequest,
    retriever: HippoRagRetriever = Depends(get_hippo_rag_retriever),
) -> HippoRagRetrieval:
    return retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        top_k_rerank_candidates=request.top_k_rerank_candidates,
        context_relations=request.context_relations,
        context_relation_limit=request.context_relation_limit,
    )
