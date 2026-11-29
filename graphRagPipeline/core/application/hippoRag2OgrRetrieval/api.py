from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from hippoRag2Retrieval.models import HippoRag2Overrides

from .models import HippoRag2OgrRetrieval
from .retrieval import (
    HippoRag2OgrRetriever,
    get_hippo_rag_2_ogr_retriever,
)


hippoRag2OgrRouter = APIRouter(
    prefix="/hippoRag2Ogr", tags=["hippo-rag-2-ogr"]
)


class HippoRag2OgrRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k_entities: int = Field(default=60, ge=1, le=1000)
    top_k_chunks: int = Field(default=5, ge=1, le=100)
    max_context_characters: int = Field(default=30_000, ge=1, le=200_000)
    enable_rerank: bool = True
    enable_triple_filter: bool = True
    # Aus entspricht exakt /hippoRag2/retrieve und ist die Kontrollbedingung.
    enable_ontology_channel: bool | None = None
    normalize_candidate_budget: bool | None = None
    require_grounded: bool | None = None
    allow_fallback_predicate: bool | None = None
    allow_domain_range_violation: bool | None = None
    # Faktenblock im gerenderten Kontext, wie bei /hippoRag2/retrieve.
    context_relations: Literal["none", "matched", "expanded"] | None = None
    context_relation_limit: int | None = Field(default=None, ge=0, le=500)


@hippoRag2OgrRouter.post("/retrieve", response_model=HippoRag2OgrRetrieval)
def retrieve_hippo_rag_2_ogr_context(
    request: HippoRag2OgrRetrieveRequest,
    retriever: HippoRag2OgrRetriever = Depends(
        get_hippo_rag_2_ogr_retriever
    ),
) -> HippoRag2OgrRetrieval:
    if request.enable_ontology_channel is not None:
        retriever.enable_ontology_channel = request.enable_ontology_channel
    if request.normalize_candidate_budget is not None:
        retriever.normalize_candidate_budget = (
            request.normalize_candidate_budget
        )
    retriever.gate = _gate_with_overrides(retriever, request)
    return retriever.retrieve(
        question=request.question,
        top_k_entities=request.top_k_entities,
        top_k_chunks=request.top_k_chunks,
        max_context_characters=request.max_context_characters,
        enable_rerank=request.enable_rerank,
        enable_triple_filter=request.enable_triple_filter,
        overrides=HippoRag2Overrides(
            context_relations=request.context_relations,
            context_relation_limit=request.context_relation_limit,
        ),
    )


def _gate_with_overrides(
    retriever: HippoRag2OgrRetriever, request: HippoRag2OgrRetrieveRequest
):
    import dataclasses

    overrides = {
        name: value
        for name, value in (
            ("require_grounded", request.require_grounded),
            ("allow_fallback_predicate", request.allow_fallback_predicate),
            (
                "allow_domain_range_violation",
                request.allow_domain_range_violation,
            ),
        )
        if value is not None
    }
    if not overrides:
        return retriever.gate
    return dataclasses.replace(retriever.gate, **overrides)
